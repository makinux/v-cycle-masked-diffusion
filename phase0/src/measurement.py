"""W2 blinded-pilot state generation and device-side measurement core.

The public helpers in this module deliberately do not load real checkpoints or
read the sealed arm map.  A caller supplies an adapter and an in-memory blind
assignment; the JSON-facing result contains only ``arm_A``/``arm_B`` labels.
This separation is what allows :mod:`phase0.scripts.w2_neval` to analyse the
pilot without ever opening ``pilot_blind_map.json``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from .approximators import APPROXIMATORS
from .flops import MatchSolution, solve_i_match
from .hooks import FunctionalAttentionHook, NoOpAttentionHook
from .metrics import logits_metric_suite_torch
from .schedulers import SchedulerOutput, SchedulerTraceStep


PILOT_RHO = 1.0 / 8.0
HIGH_MASK_BAND = (0.75, 0.95)
PILOT_MEMBERS = {"pool": "mean_pool_mc", "sparse": "ba_att"}
ARM_LABELS = ("arm_A", "arm_B")


@dataclass(frozen=True)
class SampledState:
    """One S-gen snapshot selected from an official scheduler trace."""

    state: Tensor
    history_index: int
    scheduler_step: int
    mask_ratio: float
    top_k: int


def equally_spaced_indices(count: int, requested: int) -> tuple[int, ...]:
    """Select ``requested`` deterministic indices, including both endpoints."""

    if count < 0 or requested <= 0:
        raise ValueError("count must be nonnegative and requested must be positive")
    if count < requested:
        raise ValueError(
            f"trace has only {count} eligible states; {requested} were requested"
        )
    if requested == 1:
        return (count // 2,)
    # With count >= requested this integer construction is strictly increasing
    # and avoids platform-dependent floating point rounding in np.linspace.
    return tuple(i * (count - 1) // (requested - 1) for i in range(requested))


def _generated_mask_ratio(state: Tensor, prompt_length: int, mask_token_id: int) -> float:
    if state.ndim != 2 or state.shape[0] != 1:
        raise ValueError("pilot scheduler states must have shape [1, length]")
    if not 0 <= prompt_length < state.shape[-1]:
        raise ValueError("prompt_length must leave a nonempty generated suffix")
    suffix = state[:, prompt_length:]
    return float(suffix.eq(mask_token_id).to(torch.float32).mean().item())


def sample_high_band_states(
    output: SchedulerOutput,
    *,
    prompt_length: int,
    mask_token_id: int,
    states_per_traj: int = 8,
    mask_ratio_band: tuple[float, float] = HIGH_MASK_BAND,
) -> tuple[SampledState, ...]:
    """Equally sample trace snapshots whose generated-suffix mask rate is high.

    ``history`` contains post-transition states for both official scheduler
    wrappers.  The next transition's transfer count is retained as the
    state-specific top-K component used by the unmask-set Jaccard metric.
    """

    low, high = mask_ratio_band
    if not 0 <= low <= high <= 1:
        raise ValueError("mask_ratio_band must lie in [0, 1]")
    if len(output.history) != len(output.trace):
        raise ValueError("scheduler history and trace lengths differ")
    eligible: list[SampledState] = []
    for index, state in enumerate(output.history):
        ratio = _generated_mask_ratio(state, prompt_length, mask_token_id)
        if low <= ratio <= high:
            decision_trace = output.trace[min(index + 1, len(output.trace) - 1)]
            transferred = (
                decision_trace.transfer_indices[0]
                if decision_trace.transfer_indices
                else ()
            )
            remaining = int(state[:, prompt_length:].eq(mask_token_id).sum().item())
            eligible.append(
                SampledState(
                    state=state.detach().clone(),
                    history_index=index,
                    scheduler_step=int(decision_trace.step),
                    mask_ratio=ratio,
                    top_k=max(1, min(len(transferred), remaining)),
                )
            )
    selected = equally_spaced_indices(len(eligible), states_per_traj)
    return tuple(eligible[index] for index in selected)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_sgen_states(
    adapter: Any,
    prompt_ids: Tensor,
    *,
    model_name: str,
    trajectory_seed: int,
    gen_length: int = 256,
    steps: int = 64,
    states_per_traj: int = 8,
) -> tuple[SampledState, ...]:
    """Run the checkpoint's official scheduler and select high-band S-gen states."""

    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("prompt_ids must have shape [1, prompt_length]")
    if gen_length <= 0 or steps <= 0:
        raise ValueError("gen_length and steps must be positive")
    _seed_everything(int(trajectory_seed))
    scheduler = adapter.scheduler()
    if model_name == "llada":
        raw = scheduler.generate(
            prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=gen_length,
            temperature=0.0,
            cfg_scale=0.0,
            remasking="low_confidence",
            return_trace=True,
        )
    elif model_name == "dream":
        raw = scheduler.generate(
            prompt_ids,
            max_new_tokens=gen_length,
            steps=steps,
            temperature=0.0,
            alg="entropy",
            alg_temp=0.0,
            return_trace=True,
        )
    else:
        raise ValueError(f"unsupported model: {model_name}")
    if not isinstance(raw, SchedulerOutput):
        raise TypeError("return_trace=True did not produce SchedulerOutput")
    return sample_high_band_states(
        raw,
        prompt_length=prompt_ids.shape[-1],
        mask_token_id=int(adapter.mask_token_id),
        states_per_traj=states_per_traj,
    )


def make_blind_assignment(seed: int) -> dict[str, dict[str, str]]:
    """Return a fixed-seed random arm assignment for the two pilot families."""

    families = list(PILOT_MEMBERS)
    random.Random(int(seed)).shuffle(families)
    return {
        arm: {"family": family, "member": PILOT_MEMBERS[family]}
        for arm, family in zip(ARM_LABELS, families, strict=True)
    }


def seal_blind_map(
    path: str | Path,
    assignment: Mapping[str, Mapping[str, str]],
    *,
    seed: int,
) -> Path:
    """Write or validate the separate arm correspondence file.

    This is an operational seal rather than cryptographic encryption.  An
    existing file is never silently replaced with a different assignment.
    """

    destination = Path(path)
    expected_arms = set(ARM_LABELS)
    if set(assignment) != expected_arms:
        raise ValueError(f"assignment must contain exactly {sorted(expected_arms)}")
    payload = {
        "schema_version": 1,
        "sealed": True,
        "purpose": "W2 pilot arm correspondence; do not open during analysis",
        "blind_seed": int(seed),
        "assignment": {arm: dict(assignment[arm]) for arm in ARM_LABELS},
    }
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if (
            existing.get("blind_seed") != payload["blind_seed"]
            or existing.get("assignment") != payload["assignment"]
        ):
            raise RuntimeError(
                f"refusing to overwrite conflicting sealed blind map: {destination}"
            )
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def _member_hook(member: str, length: int, rho: float) -> tuple[FunctionalAttentionHook, MatchSolution]:
    solution = solve_i_match(member, length, rho)
    value = int(solution.value)
    if member == "mean_pool_mc":
        kwargs = {"group_size": value}
    elif member == "ba_att":
        kwargs = {
            "block_size": int(solution.parameters["block_size"]),
            "num_blocks": value,
        }
    else:
        raise ValueError(f"unsupported pilot member: {member}")
    return FunctionalAttentionHook(
        APPROXIMATORS[member], approximator_kwargs=kwargs
    ), solution


@contextmanager
def _installed(adapter: Any, hook: Any) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _forward(adapter: Any, state: Tensor, hook: Any, *, step: int) -> Tensor:
    with _installed(adapter, hook):
        return adapter.forward_logits(state, step=step)


def _finite_median(values: Tensor) -> Tensor:
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return torch.full((), torch.nan, dtype=torch.float32, device=values.device)
    return finite.median()


def _host_scalars(values: Mapping[str, Tensor]) -> dict[str, float | int]:
    names = tuple(values)
    tensors = [values[name].detach().to(torch.float64).reshape(()) for name in names]
    host = torch.stack(tensors).cpu().tolist()
    result: dict[str, float | int] = {}
    for name, value in zip(names, host, strict=True):
        result[name] = int(round(value)) if name.endswith("_count") else float(value)
    return result


def measure_sampled_states(
    adapter: Any,
    sampled_states: Sequence[SampledState],
    *,
    prompt_length: int,
    blind_assignment: Mapping[str, Mapping[str, str]],
    rho: float = PILOT_RHO,
) -> dict[str, Any]:
    """Measure one document/trajectory and aggregate positions to one JSON row.

    The returned object contains state-level scalar components so ICC and
    estimator correlations remain identifiable, but no family/member name is
    copied from ``blind_assignment``.
    """

    if not sampled_states:
        raise ValueError("at least one sampled state is required")
    if set(blind_assignment) != set(ARM_LABELS):
        raise ValueError("blind_assignment must contain arm_A and arm_B")

    mask_token_id = int(adapter.mask_token_id)
    length = int(sampled_states[0].state.shape[-1])
    hooks: dict[str, FunctionalAttentionHook] = {}
    solutions: dict[str, MatchSolution] = {}
    for arm in ARM_LABELS:
        member = str(blind_assignment[arm]["member"])
        hook, solution = _member_hook(member, length, rho)
        hooks[arm] = hook
        solutions[arm] = solution

    columns: dict[str, dict[str, list[Tensor]]] = {
        arm: {"kl": [], "nkl": [], "excluded": [], "jaccard": []}
        for arm in ARM_LABELS
    }
    state_rows: list[dict[str, Any]] = []

    for sampled in sampled_states:
        state = sampled.state
        if state.shape[-1] != length:
            raise ValueError("all sampled states must have the same sequence length")
        measurement_positions = state[0].eq(mask_token_id)
        measurement_positions[:prompt_length] = False
        position_count = int(measurement_positions.sum().item())
        if position_count == 0:
            raise ValueError("sampled high-band state has no masked generated positions")

        teacher_logits = _forward(
            adapter, state, NoOpAttentionHook(), step=sampled.scheduler_step
        )
        per_arm: dict[str, dict[str, float | int]] = {}
        state_arm_columns: dict[str, Any] = {}
        for arm in ARM_LABELS:
            approximate_logits = _forward(
                adapter, state, hooks[arm], step=sampled.scheduler_step
            )
            teacher_selected = teacher_logits[0, measurement_positions]
            approximate_selected = approximate_logits[0, measurement_positions]
            metric = logits_metric_suite_torch(
                teacher_selected,
                approximate_selected,
                top_k=min(sampled.top_k, position_count),
            )
            metric_columns = metric.columns
            columns[arm]["kl"].append(metric_columns.paired_kl)
            columns[arm]["nkl"].append(metric_columns.entropy_normalized_kl)
            columns[arm]["excluded"].append(metric_columns.excluded)
            columns[arm]["jaccard"].append(metric.topk_jaccard.reshape(1))
            state_arm_columns[arm] = metric_columns
            per_arm[arm] = _host_scalars(
                {
                    "delta_kl_median": metric_columns.paired_kl.median(),
                    "nkl_median": _finite_median(metric_columns.entropy_normalized_kl),
                    "topk_jaccard": metric.topk_jaccard,
                    "entropy_floor_exclusion_rate": metric_columns.exclusion_rate,
                    "included_position_count": (~metric_columns.excluded).sum(),
                }
            )
            del approximate_logits

        left = state_arm_columns["arm_A"]
        right = state_arm_columns["arm_B"]
        included_both = ~left.excluded & ~right.excluded
        paired_nkl = (
            right.entropy_normalized_kl[included_both]
            - left.entropy_normalized_kl[included_both]
        )
        state_rows.append(
            {
                "history_index": sampled.history_index,
                "scheduler_step": sampled.scheduler_step,
                "generated_suffix_mask_ratio": sampled.mask_ratio,
                "top_k": min(sampled.top_k, position_count),
                "position_count": position_count,
                "arms": per_arm,
                "arm_B_minus_arm_A": _host_scalars(
                    {
                        "delta_kl_median": (
                            right.paired_kl - left.paired_kl
                        ).median(),
                        "delta_nkl_median": _finite_median(paired_nkl),
                        "delta_jaccard": (
                            columns["arm_B"]["jaccard"][-1]
                            - columns["arm_A"]["jaccard"][-1]
                        ).reshape(()),
                    }
                ),
            }
        )
        del teacher_logits

    arm_rows: dict[str, Any] = {}
    for arm in ARM_LABELS:
        kl = torch.cat(columns[arm]["kl"])
        nkl = torch.cat(columns[arm]["nkl"])
        excluded = torch.cat(columns[arm]["excluded"])
        jaccard = torch.cat(columns[arm]["jaccard"])
        solution = solutions[arm]
        arm_rows[arm] = {
            **_host_scalars(
                {
                    "delta_kl_median": kl.median(),
                    "nkl_median": _finite_median(nkl),
                    "topk_jaccard_median": _finite_median(jaccard),
                    "entropy_floor_exclusion_rate": excluded.to(torch.float32).mean(),
                    "position_count": torch.tensor(
                        kl.numel(), dtype=torch.float64, device=kl.device
                    ),
                    "included_position_count": (~excluded).sum(),
                }
            ),
            # Generic names preserve the blind while retaining the I-match audit.
            "i_match": {
                "rho": float(rho),
                "parameter_value": float(solution.value),
                "interactions": int(solution.interactions),
                "target_interactions": float(solution.target_interactions),
                "achieved_ratio": float(solution.achieved_ratio),
                "relative_error": float(solution.relative_error),
            },
        }

    pair_kl_parts = [
        columns["arm_B"]["kl"][index] - columns["arm_A"]["kl"][index]
        for index in range(len(sampled_states))
    ]
    pair_nkl_parts: list[Tensor] = []
    for index in range(len(sampled_states)):
        a_nkl = columns["arm_A"]["nkl"][index]
        b_nkl = columns["arm_B"]["nkl"][index]
        keep = torch.isfinite(a_nkl) & torch.isfinite(b_nkl)
        pair_nkl_parts.append(b_nkl[keep] - a_nkl[keep])
    pair_nkl = (
        torch.cat(pair_nkl_parts)
        if any(part.numel() for part in pair_nkl_parts)
        else columns["arm_A"]["nkl"][0].new_empty((0,))
    )
    pair_j = torch.cat(columns["arm_B"]["jaccard"]) - torch.cat(
        columns["arm_A"]["jaccard"]
    )

    return {
        "failed": False,
        "states_measured": len(sampled_states),
        "sequence_length": length,
        "prompt_length": int(prompt_length),
        "arms": arm_rows,
        "arm_B_minus_arm_A": _host_scalars(
            {
                "delta_kl_median": torch.cat(pair_kl_parts).median(),
                "delta_nkl_median": _finite_median(pair_nkl),
                "delta_jaccard_median": _finite_median(pair_j),
            }
        ),
        "state_values": state_rows,
    }


__all__ = [
    "ARM_LABELS",
    "HIGH_MASK_BAND",
    "PILOT_MEMBERS",
    "PILOT_RHO",
    "SampledState",
    "equally_spaced_indices",
    "generate_sgen_states",
    "make_blind_assignment",
    "measure_sampled_states",
    "sample_high_band_states",
    "seal_blind_map",
]
