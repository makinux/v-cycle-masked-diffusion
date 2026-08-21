"""Protocol-v1.4 fidelity, decision, and document-cluster metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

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


# ---------------------------------------------------------------------------
# Device-resident metric path.
#
# The NumPy functions above are deliberately retained as the protocol
# reference implementation.  The functions below implement the same frozen
# equations with torch operations so full-vocabulary model outputs never need
# to leave their originating device.  In particular, logits are always
# promoted to fp32 before the vocabulary reduction (model outputs are normally
# bf16 on the phase-0 GPU workers).


@dataclass(frozen=True)
class TorchNKLResult:
    values: Tensor
    entropy: Tensor
    excluded: Tensor
    exclusion_rate: Tensor

    @property
    def included_values(self) -> Tensor:
        return self.values[~self.excluded]


@dataclass(frozen=True)
class TorchNullFResult:
    values: Mapping[str, Tensor]
    reportable: Mapping[str, Tensor]
    small_null_fraction: Mapping[str, Tensor]
    threshold: float


@dataclass(frozen=True)
class LogitsMetricColumns:
    """Per-position device tensors produced from a full-vocabulary pair."""

    paired_kl: Tensor
    entropy: Tensor
    entropy_normalized_kl: Tensor
    excluded: Tensor
    full_confidence: Tensor
    approximate_confidence: Tensor

    @property
    def exclusion_rate(self) -> Tensor:
        if self.excluded.numel() == 0:
            return torch.zeros((), dtype=torch.float32, device=self.excluded.device)
        return self.excluded.to(torch.float32).mean()


@dataclass(frozen=True)
class TorchMetricSuiteResult:
    """All device-side outputs needed by the phase-0 logit metrics."""

    columns: LogitsMetricColumns
    topk_jaccard: Tensor
    top2k_kendall_tau_b: Tensor
    null_relative_f: TorchNullFResult | None = None


def _torch_probabilities(values: Tensor, *, from_logits: bool) -> Tensor:
    if not isinstance(values, Tensor):
        raise TypeError("the torch metric path requires torch.Tensor inputs")
    if values.ndim == 0:
        raise ValueError("probabilities need a final class dimension")
    x = values.detach().to(torch.float32)
    if from_logits:
        x = torch.softmax(x, dim=-1)
    if bool(torch.any(x < 0).item()) or not bool(torch.all(torch.isfinite(x)).item()):
        raise ValueError("probabilities must be finite and nonnegative")
    total = x.sum(dim=-1, keepdim=True)
    if bool(torch.any(total <= 0).item()):
        raise ValueError("probability rows must have positive mass")
    return x / total


def paired_kl_torch(
    p_full: Tensor,
    p_approx: Tensor,
    *,
    from_logits: bool = False,
    epsilon: float = 1e-12,
) -> Tensor:
    """Per-position ``KL(p_full || p_approx)`` on the input device in fp32."""

    if p_full.device != p_approx.device:
        raise ValueError("full and approximate distributions must be on the same device")
    p = _torch_probabilities(p_full, from_logits=from_logits)
    q = _torch_probabilities(p_approx, from_logits=from_logits)
    if p.shape != q.shape:
        raise ValueError("full and approximate distributions must have the same shape")
    terms = p * (p.clamp_min(epsilon).log() - q.clamp_min(epsilon).log())
    return terms.sum(dim=-1).clamp_min(0.0)


def entropy_torch(
    p_full: Tensor,
    *,
    from_logits: bool = False,
    epsilon: float = 1e-12,
) -> Tensor:
    """Reference-equivalent entropy reduced on the input device in fp32."""

    p = _torch_probabilities(p_full, from_logits=from_logits)
    return -(p * p.clamp_min(epsilon).log()).sum(dim=-1)


def entropy_normalized_kl_torch(
    p_full: Tensor,
    p_approx: Tensor,
    *,
    entropy_floor: float = 0.5,
    from_logits: bool = False,
) -> TorchNKLResult:
    """Torch NKL with the frozen ``H(p_full) < 0.5 nat`` exclusion rule."""

    h = entropy_torch(p_full, from_logits=from_logits)
    kl = paired_kl_torch(p_full, p_approx, from_logits=from_logits)
    excluded = h < entropy_floor
    values = torch.where(excluded, torch.full_like(kl, torch.nan), kl / h)
    rate = (
        excluded.to(torch.float32).mean()
        if excluded.numel()
        else torch.zeros((), dtype=torch.float32, device=excluded.device)
    )
    return TorchNKLResult(values, h, excluded, rate)


def null_relative_f_torch(
    kl_approx: Tensor,
    null_kls: Mapping[str, Tensor],
    *,
    minimum_null_kl: float = 1e-6,
) -> TorchNullFResult:
    """Device-side descriptive ``F=1-KL/KL_null`` for all four null cells."""

    required = {"uniform", "mean_pattern", "random_sparse", "position_shuffle"}
    if set(null_kls) != required:
        raise ValueError(f"null_kls must contain exactly {sorted(required)}")
    if not isinstance(kl_approx, Tensor):
        raise TypeError("the torch metric path requires torch.Tensor inputs")
    approx = kl_approx.detach().to(torch.float32)
    values: dict[str, Tensor] = {}
    reportable: dict[str, Tensor] = {}
    fractions: dict[str, Tensor] = {}
    for name, raw in null_kls.items():
        if not isinstance(raw, Tensor):
            raise TypeError("the torch metric path requires torch.Tensor inputs")
        if raw.device != approx.device:
            raise ValueError("all KL arrays must be on the same device")
        denominator = raw.detach().to(torch.float32)
        if denominator.shape != approx.shape:
            raise ValueError("all KL arrays must have the same shape")
        good = torch.isfinite(denominator) & (denominator >= minimum_null_kl)
        values[name] = torch.where(
            good,
            1.0 - approx / denominator,
            torch.full_like(approx, torch.nan),
        )
        reportable[name] = good.all()
        fractions[name] = (
            1.0 - good.to(torch.float32).mean()
            if good.numel()
            else torch.zeros((), dtype=torch.float32, device=good.device)
        )
    return TorchNullFResult(values, reportable, fractions, minimum_null_kl)


def _top_indices_torch(scores: Tensor, k: int) -> Tensor:
    if not isinstance(scores, Tensor):
        raise TypeError("the torch metric path requires torch.Tensor inputs")
    x = scores.detach().reshape(-1)
    if k < 0:
        raise ValueError("k must be nonnegative")
    k = min(k, x.numel())
    # Stable sorting freezes the NumPy reference's lower-position tie break.
    return torch.argsort(x, descending=True, stable=True)[:k]


def topk_jaccard_torch(full_scores: Tensor, approx_scores: Tensor, k: int) -> Tensor:
    """Device-side Jaccard overlap of the two stable top-K position sets."""

    if full_scores.device != approx_scores.device:
        raise ValueError("score vectors must be on the same device")
    a = _top_indices_torch(full_scores, k)
    b = _top_indices_torch(approx_scores, k)
    if a.numel() + b.numel() == 0:
        return torch.ones((), dtype=torch.float32, device=full_scores.device)
    intersection = (a[:, None] == b[None, :]).any(dim=1).sum()
    union = a.numel() + b.numel() - intersection
    return intersection.to(torch.float32) / union.to(torch.float32)


def kendall_tau_b_torch(x: Tensor, y: Tensor) -> Tensor:
    """Device-side Kendall tau-b, preserving ties exactly as the CPU reference."""

    if not isinstance(x, Tensor) or not isinstance(y, Tensor):
        raise TypeError("the torch metric path requires torch.Tensor inputs")
    if x.device != y.device:
        raise ValueError("score vectors must be on the same device")
    a = x.detach().reshape(-1)
    b = y.detach().reshape(-1)
    if a.shape != b.shape or a.numel() < 2:
        return torch.full((), torch.nan, dtype=torch.float32, device=a.device)
    upper = torch.triu(
        torch.ones((a.numel(), a.numel()), dtype=torch.bool, device=a.device),
        diagonal=1,
    )
    da = torch.sign(a[:, None] - a[None, :])
    db = torch.sign(b[:, None] - b[None, :])
    both_ranked = upper & (da != 0) & (db != 0)
    concordant = (both_ranked & (da == db)).sum()
    discordant = (both_ranked & (da != db)).sum()
    ties_a = (upper & (da == 0) & (db != 0)).sum()
    ties_b = (upper & (da != 0) & (db == 0)).sum()
    ranked = concordant + discordant
    denominator = torch.sqrt(
        (ranked + ties_a).to(torch.float64) * (ranked + ties_b).to(torch.float64)
    )
    numerator = (concordant - discordant).to(torch.float64)
    tau = torch.where(
        denominator == 0,
        torch.full_like(denominator, torch.nan),
        numerator / denominator,
    )
    return tau.to(torch.float32)


def top2k_kendall_tau_b_torch(
    full_scores: Tensor,
    approx_scores: Tensor,
    k: int,
) -> Tensor:
    """Device-side tau-b on the reference distribution's stable top-2K set."""

    if full_scores.device != approx_scores.device:
        raise ValueError("score vectors must be on the same device")
    full = full_scores.detach().reshape(-1)
    approx = approx_scores.detach().reshape(-1)
    if full.shape != approx.shape:
        raise ValueError("score vectors must have the same shape")
    selected = _top_indices_torch(full, 2 * k)
    return kendall_tau_b_torch(full[selected], approx[selected])


def _as_logits_matrix_torch(logits: Tensor) -> Tensor:
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be torch.Tensor inputs")
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"metric logits must be [L,V] (or [1,L,V]), got {tuple(logits.shape)}")
    return logits.detach()


def logits_metric_columns_torch(
    teacher_logits: Tensor,
    approximate_logits: Tensor,
    *,
    entropy_floor: float = 0.5,
    epsilon: float = 1e-12,
    maximum_chunk_elements: int = 64_000_000,
) -> LogitsMetricColumns:
    """Reduce a logits pair to fp32 per-position columns on its input device.

    Position chunking bounds fp32 workspace without changing the vocabulary
    reduction.  Each chunk uses fp32 ``log_softmax`` even when the input logits
    are bf16, and implements the NumPy reference's probability floor in log
    space.  No tensor returned here retains the vocabulary dimension.
    """

    full = _as_logits_matrix_torch(teacher_logits)
    approx = _as_logits_matrix_torch(approximate_logits)
    if full.device != approx.device:
        raise ValueError("teacher and approximate logits must be on the same device")
    if full.shape != approx.shape:
        raise ValueError("teacher and approximate logits must have identical shapes")
    if maximum_chunk_elements <= 0:
        raise ValueError("maximum_chunk_elements must be positive")
    length, vocab = full.shape
    if vocab == 0:
        raise ValueError("the vocabulary dimension must be nonempty")
    rows_per_chunk = max(1, maximum_chunk_elements // vocab)
    log_epsilon = float(np.log(epsilon))
    kl_chunks: list[Tensor] = []
    entropy_chunks: list[Tensor] = []
    nkl_chunks: list[Tensor] = []
    excluded_chunks: list[Tensor] = []
    full_confidence_chunks: list[Tensor] = []
    approx_confidence_chunks: list[Tensor] = []

    with torch.inference_mode():
        for start in range(0, length, rows_per_chunk):
            end = min(length, start + rows_per_chunk)
            log_p = F.log_softmax(full[start:end], dim=-1, dtype=torch.float32)
            p = log_p.exp()
            full_confidence_chunks.append(log_p.amax(dim=-1).exp())

            # Clamp after exp: p remains the true fp32 softmax mass while the
            # logarithm follows log(clip(p, epsilon, None)) from the reference.
            log_p.clamp_min_(log_epsilon)
            h = -(p * log_p).sum(dim=-1)

            log_q = F.log_softmax(approx[start:end], dim=-1, dtype=torch.float32)
            approx_confidence_chunks.append(log_q.amax(dim=-1).exp())
            log_q.clamp_min_(log_epsilon)
            log_p.sub_(log_q).mul_(p)
            kl = log_p.sum(dim=-1).clamp_min_(0.0)
            excluded = h < entropy_floor
            nkl = torch.where(excluded, torch.full_like(kl, torch.nan), kl / h)

            kl_chunks.append(kl)
            entropy_chunks.append(h)
            nkl_chunks.append(nkl)
            excluded_chunks.append(excluded)

    def concatenate(chunks: list[Tensor], *, dtype: torch.dtype) -> Tensor:
        if chunks:
            return torch.cat(chunks)
        return torch.empty((0,), dtype=dtype, device=full.device)

    return LogitsMetricColumns(
        paired_kl=concatenate(kl_chunks, dtype=torch.float32),
        entropy=concatenate(entropy_chunks, dtype=torch.float32),
        entropy_normalized_kl=concatenate(nkl_chunks, dtype=torch.float32),
        excluded=concatenate(excluded_chunks, dtype=torch.bool),
        full_confidence=concatenate(full_confidence_chunks, dtype=torch.float32),
        approximate_confidence=concatenate(approx_confidence_chunks, dtype=torch.float32),
    )


def logits_metric_suite_torch(
    teacher_logits: Tensor,
    approximate_logits: Tensor,
    *,
    top_k: int,
    entropy_floor: float = 0.5,
    epsilon: float = 1e-12,
    maximum_chunk_elements: int = 64_000_000,
    null_kls: Mapping[str, Tensor] | None = None,
    minimum_null_kl: float = 1e-6,
) -> TorchMetricSuiteResult:
    """Compute all logit-pair metrics before any optional host transfer."""

    columns = logits_metric_columns_torch(
        teacher_logits,
        approximate_logits,
        entropy_floor=entropy_floor,
        epsilon=epsilon,
        maximum_chunk_elements=maximum_chunk_elements,
    )
    k = min(int(top_k), columns.paired_kl.numel())
    null_result = (
        null_relative_f_torch(
            columns.paired_kl,
            null_kls,
            minimum_null_kl=minimum_null_kl,
        )
        if null_kls is not None
        else None
    )
    return TorchMetricSuiteResult(
        columns=columns,
        topk_jaccard=topk_jaccard_torch(
            columns.full_confidence,
            columns.approximate_confidence,
            k,
        ),
        top2k_kendall_tau_b=top2k_kendall_tau_b_torch(
            columns.full_confidence,
            columns.approximate_confidence,
            k,
        ),
        null_relative_f=null_result,
    )


def summarize_logits_metric_suite_torch(
    result: TorchMetricSuiteResult,
) -> dict[str, Tensor]:
    """Reduce device columns to scalar tensors suitable for a tiny transfer."""

    columns = result.columns
    included = ~columns.excluded
    included_count = included.sum()
    nkl_sum = torch.where(
        included,
        columns.entropy_normalized_kl,
        torch.zeros_like(columns.entropy_normalized_kl),
    ).sum()
    summary = {
        "paired_kl_mean": columns.paired_kl.sum() / max(1, columns.paired_kl.numel()),
        "entropy_floor_nkl_mean": nkl_sum / included_count.clamp_min(1),
        "entropy_floor_exclusion_rate": columns.exclusion_rate,
        "topk_jaccard": result.topk_jaccard,
        "top2k_kendall_tau_b": result.top2k_kendall_tau_b,
    }
    if result.null_relative_f is not None:
        for name, values in result.null_relative_f.values.items():
            finite = torch.isfinite(values)
            count = finite.sum()
            value_sum = torch.where(finite, values, torch.zeros_like(values)).sum()
            summary[f"null_relative_f_{name}_mean"] = torch.where(
                count > 0,
                value_sum / count.clamp_min(1),
                torch.full_like(value_sum, torch.nan),
            )
            summary[f"null_relative_f_{name}_reportable"] = (
                result.null_relative_f.reportable[name].to(torch.float32)
            )
            summary[f"null_relative_f_{name}_small_fraction"] = (
                result.null_relative_f.small_null_fraction[name]
            )
    return summary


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
