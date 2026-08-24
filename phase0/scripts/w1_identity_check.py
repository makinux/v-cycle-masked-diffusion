"""Protocol-v1.4 W1 bf16 real-model identity acceptance check.

The teacher forward is run through :class:`NoOpAttentionHook` on deterministic
S-fwd states at t=0.75.  Teacher and candidate forwards therefore share the
same materialized-SDPA numerical path on every model.  Every candidate is a
mathematically dense endpoint; the check deliberately still executes the
approximator implementation rather than substituting the already-computed
dense attention output.

Examples (from the repository root on dev187)::

    python phase0/scripts/w1_identity_check.py --model llada
    python phase0/scripts/w1_identity_check.py --model dream
    python phase0/scripts/w1_identity_check.py --model llada --random-ids
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w1_dryrun import (
    BenchmarkConfig,
    S_FWD_MASK_RATE,
    _load_real_adapter,
    _synchronize,
    i_match_configuration,
    load_benchmark_documents,
    make_s_fwd_states,
)
from phase0.src.approximators import APPROXIMATORS
from phase0.src.hooks import (
    AttentionReplacementHook,
    FunctionalAttentionHook,
    NoOpAttentionHook,
)


W1_LOGITS_ATOL = 1e-2
BA_ATT_I_MATCH_RHO = 1.0 / 8.0
DEFAULT_CORPUS_DIR = Path("phase0/data/corpus")


@dataclass(frozen=True)
class DegenerateCondition:
    """One full-attention endpoint and the hook used to exercise it."""

    name: str
    hook: AttentionReplacementHook | None
    parameters: Mapping[str, Any]
    required: bool = True
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        if (self.hook is None) != (self.skip_reason is not None):
            raise ValueError("a condition must have either a hook or a skip reason")


@dataclass(frozen=True)
class IdentityMetrics:
    """Sufficient statistics for the two frozen W1 acceptance criteria."""

    max_abs_delta: float
    top1_matches: int
    masked_positions: int
    tolerance: float = W1_LOGITS_ATOL

    @property
    def top1_agreement(self) -> float:
        return self.top1_matches / self.masked_positions

    @property
    def passed(self) -> bool:
        return (
            math.isfinite(self.max_abs_delta)
            and self.max_abs_delta <= self.tolerance
            and self.top1_matches == self.masked_positions
        )


@dataclass(frozen=True)
class ConditionResult:
    """Printable result for one hooked condition."""

    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    parameters: Mapping[str, Any]
    required: bool
    metrics: IdentityMetrics | None = None
    reason: str | None = None


def _functional_condition(
    name: str,
    member: str,
    parameters: Mapping[str, Any],
) -> DegenerateCondition:
    return DegenerateCondition(
        name=name,
        hook=FunctionalAttentionHook(
            APPROXIMATORS[member], approximator_kwargs=dict(parameters)
        ),
        parameters=dict(parameters),
    )


def build_full_degenerate_conditions(seq_len: int) -> tuple[DegenerateCondition, ...]:
    """Build the protocol's full endpoints for a sequence of length ``L``.

    BA-Att keeps the block size produced by the same I-match helper used by
    :mod:`w1_dryrun`, then raises ``num_blocks`` to ``ceil(L / block_size)``.
    The faithful implementation recognizes that as its exact dense endpoint.
    If a future BA-Att parameterization cannot express this endpoint, it is the
    only optional condition and carries an auditable skip reason.
    """

    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    conditions = [
        DegenerateCondition("no-op hook", NoOpAttentionHook(), {}),
        _functional_condition("mean_pool g=1", "mean_pool", {"group_size": 1}),
        _functional_condition(
            "sliding_window w=L",
            "sliding_window",
            {"window_width": seq_len},
        ),
        _functional_condition(
            "topk k=L",
            "topk",
            {"top_k": seq_len, "routing": "G-a"},
        ),
        _functional_condition(
            "nystrom m=L",
            "nystrom",
            {"num_landmarks": seq_len},
        ),
    ]

    try:
        _, i_match_parameters = i_match_configuration(
            "ba_att", seq_len, rho=BA_ATT_I_MATCH_RHO
        )
        block_size = int(i_match_parameters["block_size"])
        if block_size <= 0:
            raise ValueError("I-match produced a non-positive block size")
        parameters = {
            "block_size": block_size,
            "num_blocks": math.ceil(seq_len / block_size),
        }
        conditions.append(
            _functional_condition("ba_att all blocks", "ba_att", parameters)
        )
    except (KeyError, TypeError, ValueError) as error:
        conditions.append(
            DegenerateCondition(
                name="ba_att all blocks",
                hook=None,
                parameters={},
                required=False,
                skip_reason=f"full BA-Att endpoint is not parameterizable: {error}",
            )
        )
    return tuple(conditions)


def evaluate_identity(
    teacher_logits: Tensor,
    hooked_logits: Tensor,
    masked_positions: Tensor,
    *,
    tolerance: float = W1_LOGITS_ATOL,
) -> IdentityMetrics:
    """Evaluate max absolute logit error and masked-position top-1 identity."""

    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative")
    if teacher_logits.shape != hooked_logits.shape:
        raise ValueError("teacher and hooked logits must have identical shapes")
    if teacher_logits.ndim < 2:
        raise ValueError("logits must have at least position and vocabulary axes")

    masked = torch.as_tensor(
        masked_positions, dtype=torch.bool, device=teacher_logits.device
    )
    if tuple(masked.shape) != tuple(teacher_logits.shape[:-1]):
        raise ValueError("masked_positions must match every non-vocabulary logits axis")
    total = int(masked.sum().item())
    if total == 0:
        raise ValueError("identity evaluation requires at least one masked position")

    # Cast before subtraction so the reported delta is the exact difference
    # between the two representable bf16 values, accumulated in fp32.
    max_abs_delta = float(
        (teacher_logits.float() - hooked_logits.float()).abs().amax().item()
    )
    teacher_top1 = teacher_logits.argmax(dim=-1)
    hooked_top1 = hooked_logits.argmax(dim=-1)
    matches = int((teacher_top1[masked] == hooked_top1[masked]).sum().item())
    return IdentityMetrics(
        max_abs_delta=max_abs_delta,
        top1_matches=matches,
        masked_positions=total,
        tolerance=tolerance,
    )


def _combine_metrics(
    left: IdentityMetrics | None,
    right: IdentityMetrics,
) -> IdentityMetrics:
    if left is None:
        return right
    if left.tolerance != right.tolerance:
        raise ValueError("cannot combine identity metrics with different tolerances")
    if math.isnan(left.max_abs_delta) or math.isnan(right.max_abs_delta):
        max_abs_delta = math.nan
    else:
        max_abs_delta = max(left.max_abs_delta, right.max_abs_delta)
    return IdentityMetrics(
        max_abs_delta=max_abs_delta,
        top1_matches=left.top1_matches + right.top1_matches,
        masked_positions=left.masked_positions + right.masked_positions,
        tolerance=left.tolerance,
    )


def run_identity_check(
    adapter: Any,
    states: Sequence[Tensor],
    attention_masks: Sequence[Tensor | None],
    token_masks: Sequence[Tensor],
    *,
    conditions: Sequence[DegenerateCondition] | None = None,
    tolerance: float = W1_LOGITS_ATOL,
    progress: Callable[[str], None] | None = None,
) -> tuple[ConditionResult, ...]:
    """Run no-op teacher and candidate forwards on one numerical SDPA path."""

    if not states or not (
        len(states) == len(attention_masks) == len(token_masks)
    ):
        raise ValueError("states, attention_masks, and token_masks need equal nonzero lengths")
    if getattr(adapter, "_hook", None) is not None:
        raise RuntimeError("identity check requires an adapter with no installed hook")
    if conditions is None:
        conditions = build_full_degenerate_conditions(states[0].shape[-1])
    if not conditions:
        raise ValueError("at least one degenerate condition is required")

    device = torch.device(adapter.device)
    teacher_logits: list[Tensor] = []
    teacher_handle = adapter.install(adapter.model, NoOpAttentionHook())
    try:
        for document, (state, attention_mask) in enumerate(
            zip(states, attention_masks, strict=True), start=1
        ):
            if progress is not None:
                progress(f"no-op teacher forward {document}/{len(states)}")
            logits = adapter.forward_logits(state, attention_mask=attention_mask)
            _synchronize(device)
            teacher_logits.append(logits.detach())
    finally:
        adapter.remove(teacher_handle)

    results: list[ConditionResult] = []
    for condition_index, condition in enumerate(conditions, start=1):
        if condition.hook is None:
            results.append(
                ConditionResult(
                    name=condition.name,
                    status="SKIP",
                    parameters=condition.parameters,
                    required=condition.required,
                    reason=condition.skip_reason,
                )
            )
            continue

        if progress is not None:
            progress(
                f"condition {condition_index}/{len(conditions)}: {condition.name}"
            )
        aggregate: IdentityMetrics | None = None
        error_message: str | None = None
        handle = adapter.install(adapter.model, condition.hook)
        try:
            for teacher, state, attention_mask, token_mask in zip(
                teacher_logits,
                states,
                attention_masks,
                token_masks,
                strict=True,
            ):
                hooked = adapter.forward_logits(state, attention_mask=attention_mask)
                _synchronize(device)
                aggregate = _combine_metrics(
                    aggregate,
                    evaluate_identity(
                        teacher,
                        hooked,
                        token_mask,
                        tolerance=tolerance,
                    ),
                )
                del hooked
        except Exception as error:  # Preserve the remaining table on one bad endpoint.
            error_message = f"{type(error).__name__}: {error}"
        finally:
            adapter.remove(handle)

        if error_message is not None:
            results.append(
                ConditionResult(
                    name=condition.name,
                    status="FAIL",
                    parameters=condition.parameters,
                    required=condition.required,
                    reason=error_message,
                )
            )
        else:
            if aggregate is None:  # Defensive: the input validation makes this unreachable.
                raise RuntimeError("condition produced no identity metrics")
            results.append(
                ConditionResult(
                    name=condition.name,
                    status="PASS" if aggregate.passed else "FAIL",
                    parameters=condition.parameters,
                    required=condition.required,
                    metrics=aggregate,
                )
            )
    return tuple(results)


def identity_check_passed(results: Sequence[ConditionResult]) -> bool:
    """Return true when all required conditions pass and optional ones pass/skip."""

    return bool(results) and all(
        result.status == "PASS"
        or (result.status == "SKIP" and not result.required)
        for result in results
    )


def _format_parameters(parameters: Mapping[str, Any]) -> str:
    return "-" if not parameters else json.dumps(dict(parameters), sort_keys=True)


def print_results(results: Sequence[ConditionResult]) -> None:
    """Print one auditable row per full-degenerate configuration."""

    header = (
        f"{'condition':<26} {'status':<6} {'max|delta|':>12} "
        f"{'masked top-1':>15} {'matches':>15}  parameters/reason"
    )
    print("\n" + header)
    print("-" * len(header))
    for result in results:
        if result.metrics is None:
            delta = "-"
            agreement = "-"
            matches = "-"
        else:
            delta = f"{result.metrics.max_abs_delta:.6g}"
            agreement = f"{100.0 * result.metrics.top1_agreement:.6f}%"
            matches = (
                f"{result.metrics.top1_matches}/{result.metrics.masked_positions}"
            )
        detail = result.reason or _format_parameters(result.parameters)
        print(
            f"{result.name:<26} {result.status:<6} {delta:>12} "
            f"{agreement:>15} {matches:>15}  {detail}"
        )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--seq-len", type=_positive_int, default=2048)
    parser.add_argument("--docs", type=_positive_int, default=2)
    parser.add_argument(
        "--random-ids",
        action="store_true",
        help="use deterministic random token IDs instead of the frozen tuning manifest",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "the real-model CLI requires CUDA/ROCm; use run_identity_check with a toy adapter for CPU tests"
        )

    adapter = _load_real_adapter(args.model)
    config = BenchmarkConfig(seq_len=args.seq_len, docs=args.docs)
    documents, attention_masks, input_info = load_benchmark_documents(
        adapter,
        config,
        random_ids=args.random_ids,
        corpus_dir=DEFAULT_CORPUS_DIR,
    )
    if input_info.get("automatic_fallback") and not args.random_ids:
        raise RuntimeError(
            f"{input_info.get('fallback_reason', 'frozen tuning data unavailable')}; "
            "rerun explicitly with --random-ids"
        )
    states, token_masks = make_s_fwd_states(
        documents,
        attention_masks,
        mask_token_id=int(adapter.mask_token_id),
        mask_rate=S_FWD_MASK_RATE,
    )

    print(
        f"W1 identity check: model={args.model}, L={args.seq_len}, docs={args.docs}, "
        f"source={input_info['source']}, S-fwd t={S_FWD_MASK_RATE}, "
        f"bf16 atol={W1_LOGITS_ATOL:g}"
    )
    results = run_identity_check(
        adapter,
        states,
        attention_masks,
        token_masks,
        tolerance=W1_LOGITS_ATOL,
        progress=lambda message: print(f"[identity] {message}", flush=True),
    )
    print_results(results)
    passed = identity_check_passed(results)
    print(f"\nW1 IDENTITY CHECK {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
