"""FLOPs accounting and numerical budget matching for phase 0.

The counter uses one convention throughout: a length-``d`` dot product costs
``2*d`` FLOPs and a softmax entry costs five FLOPs (max/subtract, exp,
reduction, and division).  The convention is deliberately explicit; wall
clock speed is outside the scope of this module.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import ceil
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class FlopCount:
    """Separated FLOPs categories required by protocol sections 4.2 and 7."""

    qk: int = 0
    softmax: int = 0
    av: int = 0
    scatter: int = 0
    selection: int = 0
    preprocessing: int = 0

    @property
    def total(self) -> int:
        return sum(getattr(self, f.name) for f in fields(self))

    def __add__(self, other: "FlopCount") -> "FlopCount":
        if not isinstance(other, FlopCount):
            return NotImplemented
        return FlopCount(**{
            f.name: getattr(self, f.name) + getattr(other, f.name)
            for f in fields(self)
        })

    def __mul__(self, factor: int) -> "FlopCount":
        if not isinstance(factor, int) or factor < 0:
            return NotImplemented
        return FlopCount(**{f.name: getattr(self, f.name) * factor for f in fields(self)})

    __rmul__ = __mul__

    def as_dict(self) -> dict[str, int]:
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        result["total"] = self.total
        return result


def attention_flops(interactions: int, head_dim: int, *, scatter: int = 0) -> FlopCount:
    """Return application FLOPs for a specified number of attention edges."""

    if interactions < 0 or head_dim <= 0 or scatter < 0:
        raise ValueError("interactions/scatter must be nonnegative and head_dim positive")
    return FlopCount(
        qk=2 * head_dim * interactions,
        softmax=5 * interactions,
        av=2 * head_dim * interactions,
        scatter=scatter,
    )


def dense_attention_closed_form(
    length: int,
    head_dim: int,
    *,
    heads: int = 1,
    query_length: int | None = None,
    valid_keys: int | Sequence[int] | None = None,
) -> FlopCount:
    """Closed form for dense QK + softmax + AV (no approximation overhead).

    ``valid_keys`` may be one shared key count or one count per query head.
    Padding keys are not counted because implementations mask them before the
    kernels measured by this phase-0 counter.
    """

    if length < 0 or head_dim <= 0 or heads <= 0:
        raise ValueError("invalid attention dimensions")
    q_len = length if query_length is None else query_length
    if q_len < 0:
        raise ValueError("query_length must be nonnegative")
    if valid_keys is None:
        interactions = heads * q_len * length
    elif isinstance(valid_keys, int):
        if not 0 <= valid_keys <= length:
            raise ValueError("valid_keys is outside the sequence")
        interactions = heads * q_len * valid_keys
    else:
        counts = list(valid_keys)
        if len(counts) != heads or any(not 0 <= n <= length for n in counts):
            raise ValueError("valid_keys must contain one valid count per head")
        interactions = q_len * sum(counts)
    return attention_flops(interactions, head_dim)


@dataclass(frozen=True)
class MetadataAccounting:
    """Three-way trajectory metadata accounting fixed by protocol v1.4."""

    every_step: int = 0
    refresh: int = 0
    trajectory_invariant: int = 0
    refresh_period: int = 1

    def __post_init__(self) -> None:
        if min(self.every_step, self.refresh, self.trajectory_invariant) < 0:
            raise ValueError("metadata FLOPs must be nonnegative")
        if self.refresh_period <= 0:
            raise ValueError("refresh_period must be positive")

    def total_for_steps(self, steps: int) -> int:
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if steps == 0:
            return 0
        return (
            steps * self.every_step
            + ceil(steps / self.refresh_period) * self.refresh
            + self.trajectory_invariant
        )


def trajectory_flops(
    step_flops: Sequence[FlopCount | int | float],
    metadata: MetadataAccounting | None = None,
) -> float:
    """Sum application FLOPs and the separately classified metadata cost."""

    values = [float(v.total if isinstance(v, FlopCount) else v) for v in step_flops]
    if any(v < 0 for v in values):
        raise ValueError("FLOPs cannot be negative")
    extra = 0 if metadata is None else metadata.total_for_steps(len(values))
    return sum(values) + extra


def trajectory_budget(
    dense_step_flops: Sequence[FlopCount | int | float], rho: float
) -> float:
    """B_{rho,i} = rho times dense FLOPs over the replacement steps."""

    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    return rho * trajectory_flops(dense_step_flops)


@dataclass(frozen=True)
class CMatchAudit:
    total_ratio: float
    average_constraint_met: bool
    trajectory_within_cap: tuple[bool, ...]
    budgets: tuple[float, ...]
    approximate_totals: tuple[float, ...]

    @property
    def all_constraints_met(self) -> bool:
        return self.average_constraint_met and all(self.trajectory_within_cap)


def audit_c_match(
    dense_trajectories: Sequence[Sequence[FlopCount | int | float]],
    approximate_trajectories: Sequence[Sequence[FlopCount | int | float]],
    rho: float,
    *,
    approximate_metadata: Sequence[MetadataAccounting | None] | None = None,
    cap_multiplier: float = 1.15,
) -> CMatchAudit:
    """Audit a tuning cell using a ratio of totals, never a mean of ratios."""

    if len(dense_trajectories) != len(approximate_trajectories) or not dense_trajectories:
        raise ValueError("dense and approximate trajectories must have equal nonzero length")
    if cap_multiplier <= 0:
        raise ValueError("cap_multiplier must be positive")
    metadata = list(approximate_metadata or [None] * len(approximate_trajectories))
    if len(metadata) != len(approximate_trajectories):
        raise ValueError("one metadata record is required per trajectory")
    dense_totals = [trajectory_flops(x) for x in dense_trajectories]
    approx_totals = [trajectory_flops(x, m) for x, m in zip(approximate_trajectories, metadata)]
    if sum(dense_totals) <= 0:
        raise ValueError("dense total must be positive")
    budgets = [rho * x for x in dense_totals]
    ratio = sum(approx_totals) / sum(dense_totals)
    caps = tuple(a <= cap_multiplier * b for a, b in zip(approx_totals, budgets))
    return CMatchAudit(
        total_ratio=ratio,
        average_constraint_met=ratio <= rho,
        trajectory_within_cap=caps,
        budgets=tuple(budgets),
        approximate_totals=tuple(approx_totals),
    )


@dataclass(frozen=True)
class EvalBudgetAudit:
    valid: tuple[bool, ...]
    missing_rate: float
    disqualified: bool
    budgets: tuple[float, ...]
    approximate_totals: tuple[float, ...]
    masked_results: tuple[Any | None, ...] | None = None


def audit_eval_budgets(
    dense_totals: Sequence[float],
    approximate_totals: Sequence[float],
    rho: float,
    *,
    cap_multiplier: float = 1.15,
    disqualification_threshold: float = 0.05,
    results: Sequence[Any] | None = None,
) -> EvalBudgetAudit:
    """Mask violating eval trajectories and apply the strict ``>5%`` rule."""

    if len(dense_totals) != len(approximate_totals) or not dense_totals:
        raise ValueError("cost lists must have equal nonzero length")
    if results is not None and len(results) != len(dense_totals):
        raise ValueError("results must contain one value per trajectory")
    if not 0 <= disqualification_threshold <= 1:
        raise ValueError("invalid disqualification threshold")
    if any(d <= 0 for d in dense_totals) or any(a < 0 for a in approximate_totals):
        raise ValueError("invalid trajectory FLOPs")
    budgets = tuple(rho * float(d) for d in dense_totals)
    approx = tuple(float(a) for a in approximate_totals)
    valid = tuple(a <= cap_multiplier * b for a, b in zip(approx, budgets))
    # Count violations directly so the exact 1/20 = 5% boundary is not turned
    # into 0.050000000000000044 by subtractive floating-point cancellation.
    missing_rate = valid.count(False) / len(valid)
    return EvalBudgetAudit(
        valid=valid,
        missing_rate=missing_rate,
        disqualified=missing_rate > disqualification_threshold,
        budgets=budgets,
        approximate_totals=approx,
        masked_results=None if results is None else tuple(
            value if keep else None for value, keep in zip(results, valid)
        ),
    )


@dataclass(frozen=True)
class MatchSolution:
    method: str
    parameter: str
    value: int | float
    interactions: int
    target_interactions: float
    achieved_ratio: float
    relative_error: float
    parameters: Mapping[str, int | float]


def _groups(length: int, group_size: int, offset: int = 0) -> int:
    if length == 0:
        return 0
    return len({(i + offset) // group_size for i in range(length)})


def interaction_count(
    method: str,
    length: int,
    parameter: int | float,
    *,
    block_size: int = 16,
    local_width: int = 0,
    offset: int = 0,
) -> int:
    """Diagnostic I-match edge count for a candidate member configuration."""

    if length <= 0:
        raise ValueError("length must be positive")
    name = method.lower()
    if name in {"mean_pool", "mean_pool_mc"}:
        g = int(parameter)
        groups = _groups(length, g, offset)
        if name == "mean_pool_mc":
            # Without a concrete state, two non-empty mask channels per block
            # is the preregistered conservative interaction estimate.
            groups = min(length, 2 * groups)
        return length * groups
    if name in {"nystrom", "random_projection"}:
        return length * min(length, int(parameter))
    if name in {"sliding_window", "topk", "column_sparse", "pulsecol", "random_sparse_null"}:
        return length * min(length, int(parameter))
    if name in {"block_sparse", "ba_att"}:
        selected_blocks = int(parameter)
        return length * min(length, selected_blocks * block_size)
    if name == "hybrid_topk":
        return length * min(length, local_width + int(parameter))
    if name == "hybrid_pool":
        g = int(parameter)
        far = max(0, length - local_width)
        return length * min(length, local_width + ceil(far / g))
    raise ValueError(f"unknown approximation method: {method}")


def solve_i_match(
    method: str,
    length: int,
    rho: float,
    *,
    block_size: int | None = None,
    local_width: int | None = None,
    offset: int = 0,
) -> MatchSolution:
    """Numerically choose the discrete member parameter nearest ``rho*L^2``."""

    if length <= 0 or not 0 < rho <= 1:
        raise ValueError("length must be positive and rho in (0, 1]")
    name = method.lower()
    target = rho * length * length
    # When a compound member is not frozen by the caller, choose a feasible
    # local/block scale first and solve its remaining discrete parameter.  This
    # avoids silently missing low rho points solely because an arbitrary
    # default block/window was larger than the I-match target.
    resolved_block_size = block_size
    resolved_local_width = local_width
    if name in {"block_sparse", "ba_att"} and resolved_block_size is None:
        resolved_block_size = max(1, min(length, round(rho * length)))
    if name in {"hybrid_pool", "hybrid_topk"} and resolved_local_width is None:
        per_query_target = rho * length
        resolved_local_width = max(1, min(length - 1, int(per_query_target // 2)))
    if resolved_block_size is None:
        resolved_block_size = 16
    if resolved_local_width is None:
        resolved_local_width = 0
    if name in {"mean_pool", "mean_pool_mc", "hybrid_pool"}:
        parameter_name = "g"
        candidates: Iterable[int | float] = range(1, length + 1)
    elif name == "nystrom":
        parameter_name = "m"
        candidates = range(1, length + 1)
    elif name in {"sliding_window", "hybrid_pool"}:
        parameter_name = "w"
        candidates = range(1, length + 1)
    elif name in {"topk", "column_sparse", "pulsecol", "random_sparse_null", "hybrid_topk"}:
        parameter_name = "k"
        candidates = range(1, length + 1)
    elif name == "random_projection":
        parameter_name = "r"
        candidates = range(1, length + 1)
    elif name in {"block_sparse", "ba_att"}:
        parameter_name = "blocks"
        candidates = range(1, ceil(length / resolved_block_size) + 1)
    else:
        raise ValueError(f"unknown approximation method: {method}")
    scored = [
        (
            abs(interaction_count(
                name, length, x, block_size=resolved_block_size,
                local_width=resolved_local_width, offset=offset,
            ) - target),
            x,
        )
        for x in candidates
    ]
    _, best = min(scored, key=lambda item: (item[0], item[1]))
    interactions = interaction_count(
        name, length, best, block_size=resolved_block_size,
        local_width=resolved_local_width, offset=offset,
    )
    rel_error = abs(interactions - target) / target
    parameters: dict[str, int | float] = {parameter_name: best}
    if name in {"block_sparse", "ba_att"}:
        parameters["block_fraction"] = min(1.0, int(best) / ceil(length / resolved_block_size))
        parameters["block_size"] = resolved_block_size
    if name in {"hybrid_pool", "hybrid_topk"}:
        parameters["w"] = resolved_local_width
    return MatchSolution(
        method=name,
        parameter=parameter_name,
        value=best,
        interactions=interactions,
        target_interactions=target,
        achieved_ratio=interactions / (length * length),
        relative_error=rel_error,
        parameters=parameters,
    )
