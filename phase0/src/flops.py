"""FLOPs accounting and numerical budget matching for phase 0.

The counter uses one convention throughout: a length-``d`` dot product costs
``2*d`` FLOPs and a softmax entry costs five FLOPs (max/subtract, exp,
reduction, and division).  The convention is deliberately explicit; wall
clock speed is outside the scope of this module.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import ceil, floor, log2
from typing import Any, Iterable, Mapping, Sequence


# A0-frozen BA-Att candidate grid (faithful_baselines.md, section 3.3).
# These are search candidates only; the paper-derived scoring and attention
# semantics remain unchanged.
BA_ATT_BLOCK_SIZE_GRID = (64, 128)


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


@dataclass(frozen=True)
class CMatchShape:
    """Attention-only model shape used by the trajectory C-match ledger."""

    length: int
    query_heads: int
    kv_heads: int
    head_dim: int
    layers: int = 1

    def __post_init__(self) -> None:
        if min(
            self.length,
            self.query_heads,
            self.kv_heads,
            self.head_dim,
            self.layers,
        ) <= 0:
            raise ValueError("all C-match shape fields must be positive")
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be divisible by kv_heads")


@dataclass(frozen=True)
class CMatchTrajectory:
    """The replacement-step masks for one tuning trajectory.

    Each row is the token mask at the input to one official scheduler step in
    ``S_repl``.  Keeping the actual masks is necessary for ``mean_pool_mc``:
    its number of non-empty mask/clean channels changes during generation and
    is explicitly classified as an every-step cost by protocol v1.4.
    """

    masked: tuple[tuple[bool, ...], ...]
    step_numbers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.masked:
            raise ValueError("a C-match trajectory needs at least one replacement step")
        length = len(self.masked[0])
        if length <= 0 or any(len(row) != length for row in self.masked):
            raise ValueError("all trajectory mask rows must have one common positive length")
        if self.step_numbers and len(self.step_numbers) != len(self.masked):
            raise ValueError("step_numbers must align with replacement mask rows")
        if self.step_numbers and any(step <= 0 for step in self.step_numbers):
            raise ValueError("step_numbers use positive one-indexed scheduler steps")

    @property
    def length(self) -> int:
        return len(self.masked[0])

    @property
    def steps(self) -> int:
        return len(self.masked)


@dataclass(frozen=True)
class CMatchCostBreakdown:
    """Trajectory FLOPs split by the frozen metadata recomputation classes."""

    application: float
    every_step: float
    refresh_amortized: float
    trajectory_invariant: float

    @property
    def total(self) -> float:
        return (
            self.application
            + self.every_step
            + self.refresh_amortized
            + self.trajectory_invariant
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "application": float(self.application),
            "every_step": float(self.every_step),
            "refresh_amortized": float(self.refresh_amortized),
            "trajectory_invariant": float(self.trajectory_invariant),
            "total": float(self.total),
        }


@dataclass(frozen=True)
class CMatchSolution:
    """A deterministic, audited numerical solution to a trajectory budget."""

    method: str
    rho: float
    refresh_period: int | None
    feasible: bool
    parameters: Mapping[str, int | float]
    dense_totals: tuple[float, ...]
    approximate_totals: tuple[float, ...]
    total_ratio: float
    average_constraint_met: bool
    trajectory_within_cap: tuple[bool, ...]
    cost_breakdowns: tuple[CMatchCostBreakdown, ...]
    target_total: float
    slack: float
    reason: str | None = None

    @property
    def all_constraints_met(self) -> bool:
        return self.feasible and self.average_constraint_met and all(
            self.trajectory_within_cap
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "rho": float(self.rho),
            "refresh_period": self.refresh_period,
            "feasible": bool(self.feasible),
            "parameters": dict(self.parameters),
            "dense_totals": list(self.dense_totals),
            "approximate_totals": list(self.approximate_totals),
            "total_ratio": float(self.total_ratio),
            "average_constraint_met": bool(self.average_constraint_met),
            "trajectory_within_cap": list(self.trajectory_within_cap),
            "all_constraints_met": bool(self.all_constraints_met),
            "cost_breakdowns": [item.as_dict() for item in self.cost_breakdowns],
            "target_total": float(self.target_total),
            "slack": float(self.slack),
            "reason": self.reason,
        }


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


def _window_edges(length: int, width: int) -> int:
    """Exact number of edges in the centered finite sliding window."""

    width = max(1, min(int(width), length))
    if width >= length:
        return length * length
    left = (width - 1) // 2
    right = width - left - 1
    return sum(
        max(0, min(length - 1, row + right) - max(0, row - left) + 1)
        for row in range(length)
    )


def _sort_comparisons(length: int) -> int:
    return 0 if length <= 1 else length * ceil(log2(length))


def _mc_group_channels(masked: Sequence[bool], group_size: int) -> int:
    """Count non-empty (position block, mask/clean channel) pairs exactly."""

    prefix = [0]
    for value in masked:
        prefix.append(prefix[-1] + int(bool(value)))
    channels = 0
    for start in range(0, len(masked), group_size):
        end = min(start + group_size, len(masked))
        masked_count = prefix[end] - prefix[start]
        channels += int(masked_count > 0) + int(masked_count < end - start)
    return channels


def _hybrid_pool_geometry(length: int, group_size: int, window_width: int) -> tuple[int, int, int]:
    """Return components, scatter edges, and once-per-head pooling work.

    The local/far component geometry is query dependent, so the first value is
    accumulated over query rows.  K/V segment aggregation is not: the fixed
    far-field blocks are pooled once per head and scheduler step.  Consequently
    its work is ``L + ceil(L/g)``, not the sum of far tokens over all rows.
    """

    window_width = max(1, min(window_width, length))
    if window_width >= length:
        return length * length, 0, 0
    left = (window_width - 1) // 2
    right = window_width - left - 1
    block_count = ceil(length / group_size)
    components = 0
    for row in range(length):
        local_start = max(0, row - left)
        local_end = min(length, row + right + 1)
        local = local_end - local_start
        first_inside = ceil(local_start / group_size)
        last_inside_exclusive = (
            block_count
            if local_end == length
            else floor(local_end / group_size)
        )
        wholly_local_blocks = max(
            0,
            min(block_count, last_inside_exclusive)
            - min(block_count, first_inside),
        )
        # Any block not wholly contained in the exact window retains at least
        # one far token and therefore contributes one pooled component.
        far_groups = block_count - wholly_local_blocks
        components += local + far_groups
    pooling_work = length + block_count
    return components, length * length, pooling_work


def _pulsecol_refresh_set(total_steps: int, refresh_budget: int, ratio: float = 0.30) -> frozenset[int]:
    window = floor(ratio * total_steps)
    if total_steps <= 0 or refresh_budget <= 0 or refresh_budget > window:
        raise ValueError("invalid official PulseCol refresh schedule")
    if refresh_budget == 1:
        return frozenset((1,))
    return frozenset(
        1 + floor((index - 1) * (window - 1) / (refresh_budget - 1))
        for index in range(1, refresh_budget + 1)
    )


def dense_c_match_step_flops(shape: CMatchShape) -> float:
    """Dense QK+softmax+AV cost for every replaced layer and query head."""

    l, h, d = shape.length, shape.query_heads, shape.head_dim
    return float(shape.layers * h * l * l * (4 * d + 5))


def c_match_trajectory_cost(
    method: str,
    parameters: Mapping[str, int | float],
    shape: CMatchShape,
    trajectory: CMatchTrajectory,
    *,
    refresh_period: int | None = None,
    pulsecol_refresh_budget: int = 16,
    pulsecol_total_steps: int = 128,
    pulsecol_query_group_size: int = 32,
) -> CMatchCostBreakdown:
    """Evaluate one configuration with the protocol's three-way ledger.

    The formulas mirror the category counters returned by the public
    approximators.  BA-Att uses the conservative maximum selected block width
    for its application term; therefore a solved configuration cannot become
    invalid merely because the final short block happened not to be selected.
    """

    name = method.lower()
    if trajectory.length != shape.length:
        raise ValueError("trajectory and C-match shape lengths differ")
    if refresh_period is not None and refresh_period <= 0:
        raise ValueError("refresh_period must be positive")
    l, hq, hkv, d, layers = (
        shape.length,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.layers,
    )
    steps = trajectory.steps
    edge_cost = 4 * d + 5
    application = every = refresh = invariant = 0.0

    if name in {"mean_pool", "mean_pool_mc"}:
        g = int(parameters["g"])
        if g <= 0:
            raise ValueError("g must be positive")
        for mask in trajectory.masked:
            groups = ceil(l / g) if name == "mean_pool" else _mc_group_channels(mask, g)
            application += layers * (hq * l * groups * edge_cost + hq * l * l)
            every += layers * 2 * d * hkv * (l + groups)
    elif name == "nystrom":
        m = max(1, min(int(parameters["m"]), l))
        if m >= l:
            application = steps * dense_c_match_step_flops(shape)
        else:
            qk_terms = hq * (2 * l * m + m * m)
            application = steps * layers * (
                (2 * d + 5) * qk_terms + 2 * d * hq * l * l
            )
            every = steps * layers * hq * (
                2 * d * l + 4 * l * m * m + 8 * m**3
            )
    elif name == "hybrid_pool":
        g = int(parameters["g"])
        w = int(parameters["w"])
        components, scatter, far_work = _hybrid_pool_geometry(l, g, w)
        application = steps * layers * hq * (components * edge_cost + scatter)
        every = steps * layers * hq * 2 * d * far_work
    elif name == "random_projection":
        rank = max(1, min(int(parameters["r"]), l))
        application = steps * layers * hq * l * rank * edge_cost
        every = steps * layers * 4 * hkv * rank * l * d
        invariant = layers * 5 * hkv * rank * l
    elif name == "sliding_window":
        width = int(parameters["w"])
        edges = _window_edges(l, width)
        scatter = 0 if width >= l else edges
        application = steps * layers * hq * (edges * edge_cost + scatter)
    elif name == "ba_att":
        block_size = int(parameters["block_size"])
        selected_blocks = int(parameters["blocks"])
        if block_size <= 0 or selected_blocks <= 0:
            raise ValueError("BA-Att block parameters must be positive")
        key_blocks = ceil(l / block_size)
        query_blocks = ceil(l / block_size)
        retained = min(l, selected_blocks * block_size)
        if selected_blocks >= key_blocks:
            # faithful.ba_att deliberately bypasses routing metadata at the
            # exact dense endpoint.
            application = steps * dense_c_match_step_flops(shape)
            return CMatchCostBreakdown(
                application=float(application),
                every_step=0.0,
                refresh_amortized=0.0,
                trajectory_invariant=0.0,
            )
        edges = hq * l * retained
        application = steps * layers * (edges * edge_cost + edges)
        selections = ceil(steps / int(refresh_period or 1))
        pairs = hq * query_blocks * key_blocks
        selection_cost = pairs * (10 * d + 8)
        preprocessing = (
            hq * (6 * d * l + 2 * d * query_blocks + _sort_comparisons(l))
            + hkv * (6 * d * l + 2 * d * key_blocks + _sort_comparisons(l))
        )
        refresh = selections * layers * (selection_cost + preprocessing)
    elif name == "hybrid_topk":
        width = int(parameters["w"])
        far_k = int(parameters["k"])
        local_edges = _window_edges(l, width)
        retained_edges = sum(
            min(l, local + far_k)
            for local in (
                max(0, min(l - 1, row + (width - (width - 1) // 2 - 1)) - max(0, row - (width - 1) // 2) + 1)
                for row in range(l)
            )
        )
        del local_edges  # retained_edges already contains the exact local part.
        edges = hq * retained_edges
        scatter_edges = 0 if retained_edges == l * l else edges
        application = steps * layers * (edges * edge_cost + scatter_edges)
        selections = ceil(steps / int(refresh_period or 1))
        # G-a refresh scores every query/key pair.  The retained QK portion is
        # already in application and is replaced, not added, at refresh.
        extra_qk = max(0, 2 * d * hq * l * l - 2 * d * edges)
        comparisons = hq * l * l
        refresh = selections * layers * (extra_qk + comparisons)
    elif name == "pulsecol":
        columns = max(1, min(int(parameters["k"]), l))
        groups = ceil(l / pulsecol_query_group_size)
        official = _pulsecol_refresh_set(
            pulsecol_total_steps, pulsecol_refresh_budget
        )
        if trajectory.step_numbers:
            refresh_count = sum(step in official for step in trajectory.step_numbers)
        else:
            # A caller without absolute scheduler steps gets the conservative
            # prefix schedule rather than silently assuming no refresh.
            refresh_count = sum(step in official for step in range(1, steps + 1))
        sparse_steps = steps - refresh_count
        sparse_edges = hq * l * columns
        sparse_scatter = 0 if columns >= l else sparse_edges
        application = sparse_steps * layers * (
            sparse_edges * edge_cost + sparse_scatter
        )
        application += refresh_count * dense_c_match_step_flops(shape)
        refresh = refresh_count * layers * hq * l * (l + 2 * groups)
    else:
        raise ValueError(f"unknown C-match method: {method}")

    return CMatchCostBreakdown(
        application=float(application),
        every_step=float(every),
        refresh_amortized=float(refresh),
        trajectory_invariant=float(invariant),
    )


def _c_match_candidates(
    method: str, shape: CMatchShape, rho: float
) -> tuple[dict[str, int | float], ...]:
    name = method.lower()
    l = shape.length
    if name in {"mean_pool", "mean_pool_mc"}:
        return tuple({"g": value} for value in range(1, l + 1))
    if name == "nystrom":
        return tuple({"m": value} for value in range(1, l + 1))
    if name == "hybrid_pool":
        width = max(1, min(l - 1, int(rho * l // 2)))
        return tuple({"g": value, "w": width} for value in range(1, l + 1))
    if name == "random_projection":
        return tuple({"r": value} for value in range(1, l + 1))
    if name == "sliding_window":
        return tuple({"w": value} for value in range(1, l + 1))
    if name == "ba_att":
        # Production W3 lengths use the A0-frozen {64,128} grid.  Retain a
        # proportional fallback only for tiny synthetic unit-test shapes where
        # both frozen kernel block sizes exceed the complete sequence.
        block_sizes = tuple(value for value in BA_ATT_BLOCK_SIZE_GRID if value < l)
        if not block_sizes:
            block_sizes = (max(1, min(l, round(rho * l))),)
        return tuple(
            {"blocks": value, "block_size": block_size}
            for block_size in block_sizes
            for value in range(1, ceil(l / block_size) + 1)
        )
    if name == "pulsecol":
        return tuple({"k": value} for value in range(1, l + 1))
    if name == "hybrid_topk":
        width = max(1, min(l - 1, int(rho * l // 2)))
        return tuple({"k": value, "w": width} for value in range(1, l + 1))
    raise ValueError(f"unknown C-match method: {method}")


def solve_c_match(
    method: str,
    shape: CMatchShape,
    trajectories: Sequence[CMatchTrajectory],
    rho: float,
    *,
    refresh_period: int | None = None,
    cap_multiplier: float = 1.15,
    pulsecol_refresh_budget: int = 16,
    pulsecol_total_steps: int = 128,
    pulsecol_query_group_size: int = 32,
) -> CMatchSolution:
    """Numerically fill the largest feasible trajectory C-match budget.

    Feasibility is evaluated on the complete tuning cell: the primary check is
    a ratio of summed FLOPs, while every trajectory must also respect the
    frozen ``1.15 * B_{rho,i}`` cap.  A no-solution result is returned rather
    than raising so W3 can transparently retain infeasible grid members.
    """

    if not trajectories:
        raise ValueError("solve_c_match needs at least one tuning trajectory")
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    if cap_multiplier <= 0:
        raise ValueError("cap_multiplier must be positive")
    if any(item.length != shape.length for item in trajectories):
        raise ValueError("all trajectories must match the requested sequence length")

    dense_step = dense_c_match_step_flops(shape)
    dense_totals = tuple(dense_step * item.steps for item in trajectories)
    dense_sum = sum(dense_totals)
    target = rho * dense_sum
    mc_breakdowns: list[dict[int, CMatchCostBreakdown]] | None = None
    if method.lower() == "mean_pool_mc":
        mc_breakdowns = []
        l, hq, hkv, d, layers = (
            shape.length,
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.layers,
        )
        edge_cost = 4 * d + 5
        for trajectory in trajectories:
            prefixes: list[list[int]] = []
            for mask in trajectory.masked:
                prefix = [0]
                for value in mask:
                    prefix.append(prefix[-1] + int(bool(value)))
                prefixes.append(prefix)
            by_group: dict[int, CMatchCostBreakdown] = {}
            for group_size in range(1, l + 1):
                channel_sum = 0
                for prefix in prefixes:
                    for start in range(0, l, group_size):
                        end = min(start + group_size, l)
                        masked_count = prefix[end] - prefix[start]
                        channel_sum += int(masked_count > 0) + int(
                            masked_count < end - start
                        )
                application = layers * (
                    hq * l * channel_sum * edge_cost
                    + trajectory.steps * hq * l * l
                )
                every = layers * 2 * d * hkv * (
                    trajectory.steps * l + channel_sum
                )
                by_group[group_size] = CMatchCostBreakdown(
                    application=float(application),
                    every_step=float(every),
                    refresh_amortized=0.0,
                    trajectory_invariant=0.0,
                )
            mc_breakdowns.append(by_group)
    evaluated: list[
        tuple[
            bool,
            float,
            tuple[int | float, ...],
            Mapping[str, int | float],
            tuple[CMatchCostBreakdown, ...],
            tuple[float, ...],
            tuple[bool, ...],
        ]
    ] = []
    cost_cache: dict[
        tuple[tuple[tuple[str, int | float], ...], Any], CMatchCostBreakdown
    ] = {}
    for parameters in _c_match_candidates(method, shape, rho):
        key = tuple(sorted(parameters.items()))
        breakdown_list: list[CMatchCostBreakdown] = []
        for trajectory_index, trajectory in enumerate(trajectories):
            if mc_breakdowns is not None:
                breakdown_list.append(
                    mc_breakdowns[trajectory_index][int(parameters["g"])]
                )
                continue
            if method.lower() == "mean_pool_mc":
                # The complete membership pattern affects the channel count;
                # use the trajectory index rather than hashing a large mask.
                signature: Any = ("mask", trajectory_index)
            elif method.lower() == "pulsecol":
                signature = (trajectory.steps, trajectory.step_numbers)
            else:
                signature = trajectory.steps
            cache_key = (key, signature)
            breakdown = cost_cache.get(cache_key)
            if breakdown is None:
                breakdown = c_match_trajectory_cost(
                    method,
                    parameters,
                    shape,
                    trajectory,
                    refresh_period=refresh_period,
                    pulsecol_refresh_budget=pulsecol_refresh_budget,
                    pulsecol_total_steps=pulsecol_total_steps,
                    pulsecol_query_group_size=pulsecol_query_group_size,
                )
                cost_cache[cache_key] = breakdown
            breakdown_list.append(breakdown)
        breakdowns = tuple(breakdown_list)
        totals = tuple(item.total for item in breakdowns)
        ratio = sum(totals) / dense_sum
        caps = tuple(
            approx <= cap_multiplier * rho * dense + max(1.0, dense) * 1e-12
            for approx, dense in zip(totals, dense_totals)
        )
        feasible = ratio <= rho + 1e-12 and all(caps)
        parameter_order = tuple(value for _, value in sorted(parameters.items()))
        evaluated.append(
            (
                feasible,
                sum(totals),
                parameter_order,
                parameters,
                breakdowns,
                totals,
                caps,
            )
        )

    feasible_rows = [row for row in evaluated if row[0]]
    if feasible_rows:
        # Highest spent budget is the deterministic capacity/fidelity proxy.
        # Parameter values only settle exact cost ties.
        chosen = max(feasible_rows, key=lambda row: (row[1], row[2]))
        reason = None
    else:
        # Retain the cheapest attempted configuration for an auditable failure.
        chosen = min(evaluated, key=lambda row: (row[1], row[2]))
        reason = "no discrete configuration satisfies both cell-total and trajectory-cap constraints"
    feasible, approximate_sum, _, parameters, breakdowns, totals, caps = chosen
    ratio = approximate_sum / dense_sum
    return CMatchSolution(
        method=method.lower(),
        rho=float(rho),
        refresh_period=refresh_period,
        feasible=bool(feasible),
        parameters=dict(parameters),
        dense_totals=dense_totals,
        approximate_totals=totals,
        total_ratio=float(ratio),
        average_constraint_met=bool(ratio <= rho + 1e-12),
        trajectory_within_cap=caps,
        cost_breakdowns=breakdowns,
        target_total=float(target),
        slack=float(target - approximate_sum),
        reason=reason,
    )
