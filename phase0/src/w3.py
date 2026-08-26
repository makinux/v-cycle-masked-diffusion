"""W3 configuration expansion and FLOPs-recording real-model hook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

import torch
from torch import Tensor

from .approximators import APPROXIMATORS, AttentionResult, HybridTopKState
from .faithful import BAAttState, PulseColState, pulsecol_refresh_steps
from .flops import FlopCount
from .hooks import AttentionReplacementHook, BatchedHookContext


DEFAULT_MEMBERS = (
    "mean_pool",
    "mean_pool_mc",
    "nystrom",
    "hybrid_pool",
    "random_projection",
    "sliding_window",
    "ba_att",
    "pulsecol",
    "hybrid_topk",
)
R_GRID_MEMBERS = frozenset(("ba_att", "hybrid_topk"))
PULSECOL_REFRESH_BUDGET = {"llada": 16, "dream": 8}


@dataclass(frozen=True)
class W3Configuration:
    configuration_id: str
    member: str
    rho: float
    refresh_period: int | None
    refresh_policy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "configuration_id": self.configuration_id,
            "member": self.member,
            "rho": float(self.rho),
            "R": self.refresh_period,
            "refresh_policy": self.refresh_policy,
        }


def _rho_label(rho: float) -> str:
    return format(float(rho), ".12g").replace(".", "p")


def expand_configurations(
    members: Sequence[str],
    rhos: Sequence[float],
    r_grid: Sequence[int],
    *,
    model_name: str,
) -> tuple[W3Configuration, ...]:
    if model_name not in PULSECOL_REFRESH_BUDGET:
        raise ValueError(f"unsupported model: {model_name}")
    unknown = set(members) - set(DEFAULT_MEMBERS)
    if unknown:
        raise ValueError(f"unknown/non-deployable W3 members: {sorted(unknown)}")
    if any(not 0 < float(rho) <= 1 for rho in rhos):
        raise ValueError("all rho values must be in (0,1]")
    if not r_grid or any(int(value) <= 0 for value in r_grid):
        raise ValueError("R grid must contain positive periods")
    rows: list[W3Configuration] = []
    for member in members:
        if member in R_GRID_MEMBERS:
            periods: tuple[int | None, ...] = tuple(int(value) for value in r_grid)
            policy = "grid"
        elif member == "pulsecol":
            periods = (PULSECOL_REFRESH_BUDGET[model_name],)
            policy = "official"
        else:
            periods = (None,)
            policy = "not_applicable"
        for rho in rhos:
            for period in periods:
                r_label = "na" if period is None else str(period)
                rows.append(
                    W3Configuration(
                        configuration_id=(
                            f"{member}__rho_{_rho_label(float(rho))}__R_{r_label}"
                        ),
                        member=member,
                        rho=float(rho),
                        refresh_period=period,
                        refresh_policy=policy,
                    )
                )
    return tuple(rows)


def approximator_kwargs(
    member: str,
    parameters: Mapping[str, int | float],
    *,
    model_name: str,
) -> dict[str, Any]:
    if member in {"mean_pool", "mean_pool_mc"}:
        return {"group_size": int(parameters["g"])}
    if member == "nystrom":
        return {"num_landmarks": int(parameters["m"])}
    if member == "hybrid_pool":
        return {
            "group_size": int(parameters["g"]),
            "window_width": int(parameters["w"]),
        }
    if member == "random_projection":
        return {"rank": int(parameters["r"]), "seed": 0, "routing": "G-a"}
    if member == "sliding_window":
        return {"window_width": int(parameters["w"])}
    if member == "ba_att":
        return {
            "block_size": int(parameters["block_size"]),
            "num_blocks": int(parameters["blocks"]),
        }
    if member == "pulsecol":
        return {
            "num_columns": int(parameters["k"]),
            "query_group_size": 32,
            "total_steps": 128,
            "refresh_window_ratio": 0.30,
            "refresh_budget": PULSECOL_REFRESH_BUDGET[model_name],
        }
    if member == "hybrid_topk":
        return {
            "window_width": int(parameters["w"]),
            "far_top_k": int(parameters["k"]),
            "routing": "G-a",
        }
    raise ValueError(f"unsupported W3 member: {member}")


class W3AccountingHook(AttentionReplacementHook):
    """All-head hook that retains stateful refresh metadata and actual FLOPs."""

    def __init__(
        self,
        member: str,
        kwargs: Mapping[str, Any],
        *,
        refresh_period: int | None,
        head_ids: Collection[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.member = member
        self.kwargs = dict(kwargs)
        self.refresh_period = refresh_period
        self.head_ids = (
            None
            if head_ids is None
            else frozenset((int(layer), int(head)) for layer, head in head_ids)
        )
        if self.head_ids is not None and any(
            layer < 0 or head < 0 for layer, head in self.head_ids
        ):
            raise ValueError("head_ids must contain nonnegative (layer, head) pairs")
        self._replacement_ordinal = 0
        self._official_step = 1
        self._states: dict[
            tuple[int, int], BAAttState | PulseColState | HybridTopKState
        ] = {}
        self._flops: list[FlopCount] = []

    def reset_trajectory(self) -> None:
        self._states.clear()
        self._flops.clear()

    def begin_forward(self, *, replacement_ordinal: int, official_step: int) -> None:
        if replacement_ordinal < 0 or official_step <= 0:
            raise ValueError("invalid W3 trajectory step")
        self._replacement_ordinal = int(replacement_ordinal)
        self._official_step = int(official_step)
        self._flops.clear()

    @property
    def last_forward_flops(self) -> FlopCount:
        result = FlopCount()
        for value in self._flops:
            result = result + value
        return result

    def replace(self, dense_output: Tensor, context: Any, **attention_inputs: Any) -> Tensor:
        raise NotImplementedError("W3AccountingHook requires the batched adapter path")

    def apply_batched(
        self,
        dense_output: Tensor,
        context: BatchedHookContext,
        *,
        q: Tensor | None = None,
        k: Tensor | None = None,
        v: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
        token_masked: Tensor | None = None,
    ) -> Tensor:
        if q is None or k is None or v is None:
            raise ValueError("W3 replacement requires Q/K/V")
        if self.head_ids is not None and not any(
            layer == int(context.layer) for layer, _ in self.head_ids
        ):
            return dense_output
        batch = dense_output.shape[0]
        outputs: list[Tensor] = []
        approximator = APPROXIMATORS[self.member]
        for batch_index in range(batch):
            kwargs = dict(self.kwargs)
            state_key = (batch_index, int(context.layer))
            if self.member == "ba_att":
                refresh = (
                    state_key not in self._states
                    or self._replacement_ordinal % int(self.refresh_period or 1) == 0
                )
                kwargs.update(
                    {
                        "refresh": refresh,
                        "state": self._states.get(state_key),
                    }
                )
            elif self.member == "hybrid_topk":
                refresh = (
                    state_key not in self._states
                    or self._replacement_ordinal % int(self.refresh_period or 1) == 0
                )
                kwargs.update(
                    {
                        "refresh": refresh,
                        "state": self._states.get(state_key),
                    }
                )
            elif self.member == "pulsecol":
                kwargs.update(
                    {
                        "step": self._official_step,
                        "state": self._states.get(state_key),
                    }
                )
            result: AttentionResult = approximator(
                q=q[batch_index],
                k=k[batch_index],
                v=v[batch_index],
                key_valid_mask=self._batch_input(
                    key_valid_mask, batch_index, batch=batch
                ),
                token_masked=self._batch_input(
                    token_masked, batch_index, batch=batch
                ),
                **kwargs,
            )
            next_state = result.metadata.get("state")
            if isinstance(next_state, (BAAttState, PulseColState, HybridTopKState)):
                self._states[state_key] = next_state
            self._flops.append(result.flops)
            outputs.append(result.output)
        replacement = outputs[0].unsqueeze(0) if batch == 1 else torch.stack(outputs)
        if replacement.shape != dense_output.shape or replacement.dtype != v.dtype:
            raise ValueError("W3 approximator output violates the adapter contract")
        if self.head_ids is not None:
            selected_heads = sorted(
                head for layer, head in self.head_ids if layer == int(context.layer)
            )
            if not selected_heads:
                return dense_output
            if selected_heads[-1] >= dense_output.shape[1]:
                raise ValueError("head_ids contains a query head outside the model layer")
            selected = torch.zeros(
                (dense_output.shape[1],),
                dtype=torch.bool,
                device=dense_output.device,
            )
            selected[selected_heads] = True
            replacement = torch.where(
                selected[None, :, None, None], replacement, dense_output
            )
        return replacement


def required_forward_steps(
    member: str,
    replacement_steps: Sequence[int],
    sampled_steps: Sequence[int],
    *,
    refresh_period: int | None,
    model_name: str,
) -> tuple[int, ...]:
    """Return official steps needed for metrics plus state refresh priming."""

    replacement = tuple(int(value) for value in replacement_steps)
    sampled = frozenset(int(value) for value in sampled_steps)
    if not sampled:
        return ()
    support = set(sampled)
    maximum = max(sampled)
    if member in {"ba_att", "hybrid_topk"}:
        period = int(refresh_period or 1)
        for ordinal, step in enumerate(replacement):
            if step > maximum:
                break
            if ordinal % period == 0:
                support.add(step)
    elif member == "pulsecol":
        official = pulsecol_refresh_steps(
            128, 0.30, PULSECOL_REFRESH_BUDGET[model_name]
        )
        support.update(step for step in official if step <= maximum)
    return tuple(sorted(support))


__all__ = [
    "DEFAULT_MEMBERS",
    "PULSECOL_REFRESH_BUDGET",
    "R_GRID_MEMBERS",
    "W3AccountingHook",
    "W3Configuration",
    "approximator_kwargs",
    "expand_configurations",
    "required_forward_steps",
]
