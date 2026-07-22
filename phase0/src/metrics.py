"""Protocol-v1.4 fidelity, decision, and document-cluster metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

ArrayLike = np.ndarray | Sequence[float]


def relative_l2_error(full: ArrayLike, approximate: ArrayLike, *, epsilon: float = 1e-12) -> np.ndarray:
    """M1 relative L2 error over the final vector dimension."""

    a = np.asarray(full, dtype=np.float64)
    b = np.asarray(approximate, dtype=np.float64)
    if a.shape != b.shape or a.ndim == 0:
        raise ValueError("full and approximate outputs must have equal non-scalar shapes")
    numerator = np.linalg.norm(a - b, axis=-1)
    denominator = np.maximum(np.linalg.norm(a, axis=-1), epsilon)
    return numerator / denominator


def _probabilities(values: ArrayLike, *, from_logits: bool) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 0:
        raise ValueError("probabilities need a final class dimension")
    if from_logits:
        x = x - np.max(x, axis=-1, keepdims=True)
        x = np.exp(x)
    if np.any(x < 0) or not np.all(np.isfinite(x)):
        raise ValueError("probabilities must be finite and nonnegative")
    total = x.sum(axis=-1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("probability rows must have positive mass")
    return x / total


def paired_kl(
    p_full: ArrayLike,
    p_approx: ArrayLike,
    *,
    from_logits: bool = False,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Per-position ``KL(p_full || p_approx)`` in float64."""

    p = _probabilities(p_full, from_logits=from_logits)
    q = _probabilities(p_approx, from_logits=from_logits)
    if p.shape != q.shape:
        raise ValueError("full and approximate distributions must have the same shape")
    terms = np.where(p > 0, p * (np.log(np.clip(p, epsilon, None)) - np.log(np.clip(q, epsilon, None))), 0.0)
    # Roundoff can create tiny negative values despite Gibbs' inequality.
    return np.maximum(terms.sum(axis=-1), 0.0)


def entropy(p_full: ArrayLike, *, from_logits: bool = False, epsilon: float = 1e-12) -> np.ndarray:
    p = _probabilities(p_full, from_logits=from_logits)
    return -np.where(p > 0, p * np.log(np.clip(p, epsilon, None)), 0.0).sum(axis=-1)


@dataclass(frozen=True)
class NKLResult:
    values: np.ndarray
    entropy: np.ndarray
    excluded: np.ndarray
    exclusion_rate: float

    @property
    def included_values(self) -> np.ndarray:
        return self.values[~self.excluded]


def entropy_normalized_kl(
    p_full: ArrayLike,
    p_approx: ArrayLike,
    *,
    entropy_floor: float = 0.5,
    from_logits: bool = False,
) -> NKLResult:
    """NKL with the preregistered ``H(p_full) < 0.5 nat`` exclusion."""

    h = entropy(p_full, from_logits=from_logits)
    kl = paired_kl(p_full, p_approx, from_logits=from_logits)
    excluded = h < entropy_floor
    values = np.full_like(kl, np.nan, dtype=np.float64)
    np.divide(kl, h, out=values, where=~excluded)
    return NKLResult(values, h, excluded, float(excluded.mean()) if excluded.size else 0.0)


@dataclass(frozen=True)
class NullFResult:
    values: Mapping[str, np.ndarray]
    reportable: Mapping[str, bool]
    small_null_fraction: Mapping[str, float]
    threshold: float


def null_relative_f(
    kl_approx: ArrayLike,
    null_kls: Mapping[str, ArrayLike],
    *,
    minimum_null_kl: float = 1e-6,
) -> NullFResult:
    """Compute descriptive ``F=1-KL/KL_null`` for all four null cells.

    A cell is not reportable when any denominator is below the preregistered
    numerical floor.  Values at those positions are NaN; ``F`` must not be
    interpreted as a fraction of information.
    """

    required = {"uniform", "mean_pattern", "random_sparse", "position_shuffle"}
    if set(null_kls) != required:
        raise ValueError(f"null_kls must contain exactly {sorted(required)}")
    approx = np.asarray(kl_approx, dtype=np.float64)
    values: dict[str, np.ndarray] = {}
    reportable: dict[str, bool] = {}
    fractions: dict[str, float] = {}
    for name, raw in null_kls.items():
        denominator = np.asarray(raw, dtype=np.float64)
        if denominator.shape != approx.shape:
            raise ValueError("all KL arrays must have the same shape")
        good = np.isfinite(denominator) & (denominator >= minimum_null_kl)
        cell = np.full_like(approx, np.nan)
        np.divide(approx, denominator, out=cell, where=good)
        cell[good] = 1.0 - cell[good]
        values[name] = cell
        reportable[name] = bool(good.all())
        fractions[name] = float(1.0 - good.mean()) if good.size else 0.0
    return NullFResult(values, reportable, fractions, minimum_null_kl)


def _top_indices(scores: ArrayLike, k: int) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    if k < 0:
        raise ValueError("k must be nonnegative")
    k = min(k, x.size)
    # stable sort makes ties deterministic by original position.
    return np.argsort(-x, kind="stable")[:k]


def topk_jaccard(full_scores: ArrayLike, approx_scores: ArrayLike, k: int) -> float:
    """Jaccard overlap of the two top-K unmask-position sets."""

    a = set(_top_indices(full_scores, k).tolist())
    b = set(_top_indices(approx_scores, k).tolist())
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def kendall_tau_b(x: ArrayLike, y: ArrayLike) -> float:
    """Kendall tau-b including ties, without a SciPy dependency."""

    a = np.asarray(x).reshape(-1)
    b = np.asarray(y).reshape(-1)
    if a.shape != b.shape or a.size < 2:
        return np.nan
    concordant = discordant = ties_a = ties_b = 0
    for i in range(a.size - 1):
        for j in range(i + 1, a.size):
            da = np.sign(a[i] - a[j])
            db = np.sign(b[i] - b[j])
            if da == 0 and db == 0:
                continue
            if da == 0:
                ties_a += 1
            elif db == 0:
                ties_b += 1
            elif da == db:
                concordant += 1
            else:
                discordant += 1
    denominator = np.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    return np.nan if denominator == 0 else (concordant - discordant) / denominator


def top2k_kendall_tau_b(full_scores: ArrayLike, approx_scores: ArrayLike, k: int) -> float:
    """Tau-b on the reference distribution's top-2K positions."""

    full = np.asarray(full_scores, dtype=np.float64).reshape(-1)
    approx = np.asarray(approx_scores, dtype=np.float64).reshape(-1)
    if full.shape != approx.shape:
        raise ValueError("score vectors must have the same shape")
    selected = _top_indices(full, 2 * k)
    return kendall_tau_b(full[selected], approx[selected])


@dataclass(frozen=True)
class AggregateResult:
    document_values: Mapping[str, float]
    estimate: float


def aggregate_positions_by_document(
    values: Mapping[str, ArrayLike],
    *,
    within: Callable[[np.ndarray], float] = np.nanmedian,
    between: Callable[[np.ndarray], float] = np.nanmedian,
) -> AggregateResult:
    """Position -> within-document median -> between-document median."""

    docs: dict[str, float] = {}
    for doc_id, raw in values.items():
        array = np.asarray(raw, dtype=np.float64)
        finite = array[np.isfinite(array)]
        docs[str(doc_id)] = float(within(finite)) if finite.size else np.nan
    usable = np.asarray([v for v in docs.values() if np.isfinite(v)], dtype=np.float64)
    estimate = float(between(usable)) if usable.size else np.nan
    return AggregateResult(docs, estimate)


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    samples: np.ndarray
    confidence: float


def cluster_bootstrap_ci(
    document_values: Mapping[str, float | ArrayLike],
    *,
    b: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    within: Callable[[np.ndarray], float] = np.nanmedian,
    between: Callable[[np.ndarray], float] = np.nanmedian,
) -> BootstrapResult:
    """Resample document clusters, preserving all positions inside each draw."""

    if b <= 0 or not 0 < confidence < 1:
        raise ValueError("b must be positive and confidence in (0,1)")
    clusters = []
    for raw in document_values.values():
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            clusters.append(arr)
    if not clusters:
        raise ValueError("no finite document clusters")
    doc_stats = np.asarray([within(x) for x in clusters], dtype=np.float64)
    estimate = float(between(doc_stats))
    rng = np.random.default_rng(seed)
    samples = np.empty(b, dtype=np.float64)
    for i in range(b):
        indices = rng.integers(0, len(clusters), size=len(clusters))
        samples[i] = between(np.asarray([within(clusters[j]) for j in indices]))
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(samples, [alpha, 1 - alpha])
    return BootstrapResult(estimate, float(lower), float(upper), samples, confidence)


def spearman_rho(x: ArrayLike, y: ArrayLike) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size < 2:
        return np.nan
    ra, rb = _rankdata(a), _rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass(frozen=True)
class E5Result:
    rho_by_document: Mapping[str, float]
    accepted_documents: tuple[str, ...]
    rejected_reasons: Mapping[str, tuple[str, ...]]
    acceptance_rate: float
    acceptance_requirement_met: bool
    estimate: float


def e5_spearman(
    adv_by_document: Mapping[str, Mapping[float, ArrayLike]],
    exclusion_by_document: Mapping[str, Mapping[float, float | ArrayLike]],
    *,
    max_exclusion_rate: float = 0.30,
    minimum_valid_points: int = 8,
    required_high: Sequence[float] = (0.75, 0.95),
    low_threshold: float = 0.25,
    minimum_low_points: int = 2,
    minimum_acceptance_rate: float = 0.70,
) -> E5Result:
    """Compute document-level E5 after all v1.4 validity/range gates.

    Each ``adv_by_document[d][t]`` sequence contains seed-level document
    summaries.  Seeds are averaged before Spearman is computed.
    """

    if set(adv_by_document) != set(exclusion_by_document):
        raise ValueError("advantage and exclusion mappings need identical documents")
    rhos: dict[str, float] = {}
    accepted: list[str] = []
    reasons_by_doc: dict[str, tuple[str, ...]] = {}
    for doc_id, by_t in adv_by_document.items():
        exclusion = exclusion_by_document[doc_id]
        valid_t: list[float] = []
        adv: list[float] = []
        for t in sorted(by_t):
            if t not in exclusion:
                continue
            exc = float(np.mean(np.asarray(exclusion[t], dtype=np.float64)))
            values = np.asarray(by_t[t], dtype=np.float64)
            finite = values[np.isfinite(values)]
            if exc <= max_exclusion_rate and finite.size:
                valid_t.append(float(t))
                adv.append(float(np.mean(finite)))  # seed average before rho
        reasons: list[str] = []
        if len(valid_t) < minimum_valid_points:
            reasons.append("too_few_valid_points")
        for required in required_high:
            if not any(np.isclose(t, required) for t in valid_t):
                reasons.append(f"missing_t_{required:g}")
        if sum(t <= low_threshold for t in valid_t) < minimum_low_points:
            reasons.append("insufficient_low_band")
        rho = spearman_rho(valid_t, adv) if not reasons else np.nan
        if not np.isfinite(rho):
            reasons.append("undefined_spearman")
        if reasons:
            reasons_by_doc[str(doc_id)] = tuple(dict.fromkeys(reasons))
        else:
            rhos[str(doc_id)] = rho
            accepted.append(str(doc_id))
    rate = len(accepted) / len(adv_by_document) if adv_by_document else 0.0
    estimate = float(np.median(list(rhos.values()))) if rhos else np.nan
    return E5Result(
        rho_by_document=rhos,
        accepted_documents=tuple(accepted),
        rejected_reasons=reasons_by_doc,
        acceptance_rate=rate,
        acceptance_requirement_met=rate >= minimum_acceptance_rate,
        estimate=estimate,
    )


@dataclass(frozen=True)
class E6Result:
    paired_differences: Mapping[str, float]
    estimate: float
    high_damage: float
    low_damage: float
    damage_ratio: float
    ratio_descriptive: bool = True


def e6_paired_nll_damage(
    high_band: Mapping[str, ArrayLike],
    low_band: Mapping[str, ArrayLike],
) -> E6Result:
    """Pair per-token NLL differences; the ratio is explicitly descriptive."""

    if set(high_band) != set(low_band) or not high_band:
        raise ValueError("high and low bands need identical nonempty pair IDs")
    high_means: dict[str, float] = {}
    low_means: dict[str, float] = {}
    differences: dict[str, float] = {}
    for pair_id in high_band:
        h = np.asarray(high_band[pair_id], dtype=np.float64)
        l = np.asarray(low_band[pair_id], dtype=np.float64)
        h = h[np.isfinite(h)]
        l = l[np.isfinite(l)]
        if not h.size or not l.size:
            differences[str(pair_id)] = np.nan
            continue
        high_means[str(pair_id)] = float(np.mean(h))
        low_means[str(pair_id)] = float(np.mean(l))
        differences[str(pair_id)] = high_means[str(pair_id)] - low_means[str(pair_id)]
    finite_d = [x for x in differences.values() if np.isfinite(x)]
    high_damage = float(np.median(list(high_means.values()))) if high_means else np.nan
    low_damage = float(np.median(list(low_means.values()))) if low_means else np.nan
    ratio = high_damage / low_damage if np.isfinite(low_damage) and low_damage != 0 else np.nan
    return E6Result(
        differences,
        float(np.median(finite_d)) if finite_d else np.nan,
        high_damage,
        low_damage,
        ratio,
        True,
    )
