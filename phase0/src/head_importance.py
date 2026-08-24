"""M5 mean-ablation head importance and E7 kappa eligibility measurement.

The real-model adapters expose every layer's post-attention-value output as a
``[batch, query_head, position, head_dim]`` tensor.  This module uses that
contract in two passes:

* :class:`HeadMeanCollectorHook` accumulates one tuning-only mean vector for
  every ``(layer, query head)``; and
* :class:`MeanAblationHook` replaces selected query-head outputs with those
  frozen vectors.  Its per-batch target table is what lets one forward measure
  a different single head in every batch element.

All public measurement helpers are adapter-agnostic, which also makes the
batched implementation testable with a small CPU SDPA model.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Collection, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .hooks import (
    AttentionReplacementHook,
    BatchedHookContext,
    HookContext,
    NoOpAttentionHook,
)


TOP_HEAD_FRACTION = 0.20
KAPPA_NAT = 0.10
KAPPA_SENSITIVITY_NAT = (0.05, 0.20)


@dataclass(frozen=True, order=True)
class HeadId:
    """A query-head identifier; KV heads are intentionally not identifiers."""

    layer: int
    head: int

    def __post_init__(self) -> None:
        if self.layer < 0 or self.head < 0:
            raise ValueError("head layer and index must be nonnegative")

    @property
    def canonical(self) -> str:
        return f"L{self.layer}:H{self.head}"


@dataclass(frozen=True)
class HeadMeasurementState:
    """One high-band S-gen state and the tokens entering the KL aggregation."""

    document_id: str
    state: Tensor
    measurement_mask: Tensor
    step: int | None = None

    def __post_init__(self) -> None:
        if self.state.ndim != 2 or self.state.shape[0] != 1:
            raise ValueError("state must have shape [1, sequence_length]")
        if self.measurement_mask.dtype != torch.bool:
            raise ValueError("measurement_mask must be boolean")
        if self.measurement_mask.ndim != 1:
            raise ValueError("measurement_mask must have shape [sequence_length]")
        if self.measurement_mask.shape[0] != self.state.shape[1]:
            raise ValueError("measurement_mask length must match state")
        if not bool(self.measurement_mask.any().item()):
            raise ValueError("measurement_mask must select at least one token")


@dataclass(frozen=True)
class HeadMeanCollection:
    """Frozen fp32 mean vectors and their contributing scalar-vector counts."""

    means: Mapping[HeadId, Tensor]
    counts: Mapping[HeadId, int]
    states: int


@dataclass(frozen=True)
class HeadImportanceResult:
    """Document-aggregated importance for every measured query head."""

    importance: Mapping[HeadId, float]
    per_document: Mapping[HeadId, Mapping[str, float]]
    document_position_counts: Mapping[str, int]
    ablated_forward_count: int
    full_forward_count: int


@dataclass(frozen=True)
class AggregatedKL:
    """Within-document medians followed by their between-document median."""

    per_document: Mapping[str, float]
    document_position_counts: Mapping[str, int]
    median: float
    ablated_forward_count: int
    full_forward_count: int


def _standard_median(values: Tensor) -> Tensor:
    """Return the conventional median (midpoint of the two central values)."""

    flat = values.reshape(-1)
    if flat.numel() == 0:
        raise ValueError("cannot take the median of an empty tensor")
    if not bool(torch.isfinite(flat).all().item()):
        raise ValueError("KL aggregation received a non-finite value")
    ordered = flat.sort().values
    lower = ordered[(ordered.numel() - 1) // 2]
    upper = ordered[ordered.numel() // 2]
    return (lower + upper) * 0.5


def _validate_means(
    means: Mapping[HeadId, Tensor],
    *,
    require_nonempty: bool = True,
) -> dict[HeadId, Tensor]:
    normalized: dict[HeadId, Tensor] = {}
    for raw_id, raw_mean in means.items():
        if not isinstance(raw_id, HeadId):
            raise TypeError("head means must be keyed by HeadId")
        mean = torch.as_tensor(raw_mean).detach()
        if mean.ndim != 1 or mean.numel() == 0:
            raise ValueError(f"mean for {raw_id.canonical} must be a nonempty vector")
        if not bool(torch.isfinite(mean).all().item()):
            raise ValueError(f"mean for {raw_id.canonical} contains non-finite values")
        normalized[raw_id] = mean.to(device="cpu", dtype=torch.float32).contiguous()
    if require_nonempty and not normalized:
        raise ValueError("at least one head mean is required")
    return normalized


class HeadMeanCollectorHook(AttentionReplacementHook):
    """Identity hook that accumulates tuning means in one state pass."""

    def __init__(self) -> None:
        super().__init__()
        self._sums: dict[HeadId, Tensor] = {}
        self._counts: dict[HeadId, int] = {}
        self._states = 0
        self._layers_this_state: set[int] = set()

    def start_state(self) -> None:
        if self._layers_this_state:
            raise RuntimeError("finish_state() was not called for the preceding state")

    def finish_state(self) -> None:
        if not self._layers_this_state:
            raise RuntimeError("collector saw no attention layers in this state")
        self._states += 1
        self._layers_this_state.clear()

    def replace(
        self, dense_output: Tensor, context: HookContext, **attention_inputs: Any
    ) -> Tensor:
        # Direct scalar-hook integrations retain the same collection semantics.
        if dense_output.ndim != 2:
            raise ValueError("scalar head output must have shape [position, head_dim]")
        head_id = HeadId(context.layer, context.query_head)
        value = dense_output.detach().to(torch.float32).sum(dim=0).to("cpu", torch.float64)
        if head_id in self._sums and self._sums[head_id].shape != value.shape:
            raise ValueError(f"head dimension changed for {head_id.canonical}")
        self._sums[head_id] = self._sums.get(head_id, torch.zeros_like(value)) + value
        self._counts[head_id] = self._counts.get(head_id, 0) + dense_output.shape[0]
        self._layers_this_state.add(context.layer)
        return dense_output

    def apply_batched(
        self,
        dense_output: Tensor,
        context: BatchedHookContext,
        **attention_inputs: Any,
    ) -> Tensor:
        if dense_output.ndim != 4:
            raise ValueError("batched attention output must be [B,H,L,D]")
        batch, heads, length, _ = dense_output.shape
        query_heads, _, _, _ = self._batched_metadata(
            context, (batch, heads), dense_output.device
        )
        expected = torch.arange(heads, device=dense_output.device).expand(batch, -1)
        if not torch.equal(query_heads, expected):
            raise ValueError("collector requires each query head exactly once per layer")
        if context.layer in self._layers_this_state:
            raise RuntimeError(f"layer {context.layer} emitted attention more than once")
        # Reduce on-device before the tiny [H,D] accumulator transfer.  fp64 is
        # used only for cross-state accumulation; saved means are frozen fp32.
        layer_sums = (
            dense_output.detach()
            .to(torch.float32)
            .sum(dim=(0, 2))
            .to(device="cpu", dtype=torch.float64)
        )
        count = batch * length
        for head in range(heads):
            head_id = HeadId(context.layer, head)
            value = layer_sums[head]
            if head_id in self._sums and self._sums[head_id].shape != value.shape:
                raise ValueError(f"head dimension changed for {head_id.canonical}")
            self._sums[head_id] = self._sums.get(
                head_id, torch.zeros_like(value)
            ) + value
            self._counts[head_id] = self._counts.get(head_id, 0) + count
        self._layers_this_state.add(context.layer)
        return dense_output

    def collection(self) -> HeadMeanCollection:
        if self._layers_this_state:
            raise RuntimeError("finish_state() must be called before freezing means")
        if self._states <= 0 or not self._sums:
            raise RuntimeError("no attention outputs were collected")
        means = {
            head_id: (total / self._counts[head_id]).to(torch.float32).contiguous()
            for head_id, total in sorted(self._sums.items())
        }
        return HeadMeanCollection(means, dict(self._counts), self._states)


class MeanAblationHook(AttentionReplacementHook):
    """Replace a potentially different set of query heads per batch element."""

    def __init__(
        self,
        means: Mapping[HeadId, Tensor],
        targets_by_batch: Sequence[Collection[HeadId]],
    ) -> None:
        super().__init__()
        self.means = _validate_means(means)
        self.targets_by_batch = tuple(frozenset(targets) for targets in targets_by_batch)
        if not self.targets_by_batch:
            raise ValueError("targets_by_batch must not be empty")
        unknown = set().union(*self.targets_by_batch) - set(self.means)
        if unknown:
            labels = ", ".join(head.canonical for head in sorted(unknown))
            raise ValueError(f"ablation targets have no frozen mean: {labels}")

    def replace(
        self, dense_output: Tensor, context: HookContext, **attention_inputs: Any
    ) -> Tensor:
        if len(self.targets_by_batch) != 1:
            raise ValueError("scalar apply requires exactly one target batch")
        head_id = HeadId(context.layer, context.query_head)
        if head_id not in self.targets_by_batch[0]:
            return dense_output
        mean = self.means[head_id].to(
            device=dense_output.device, dtype=dense_output.dtype
        )
        if dense_output.shape[-1] != mean.numel():
            raise ValueError(f"head dimension mismatch for {head_id.canonical}")
        return mean.expand_as(dense_output)

    def apply_batched(
        self,
        dense_output: Tensor,
        context: BatchedHookContext,
        **attention_inputs: Any,
    ) -> Tensor:
        if dense_output.ndim != 4:
            raise ValueError("batched attention output must be [B,H,L,D]")
        batch, heads, _, dim = dense_output.shape
        if len(self.targets_by_batch) != batch:
            raise ValueError(
                "targets_by_batch length must equal the model input batch size"
            )
        query_heads, _, _, _ = self._batched_metadata(
            context, (batch, heads), dense_output.device
        )
        output: Tensor | None = None
        for batch_index, targets in enumerate(self.targets_by_batch):
            layer_targets = sorted(
                (target for target in targets if target.layer == context.layer),
                key=lambda target: target.head,
            )
            for target in layer_targets:
                matching = torch.nonzero(
                    query_heads[batch_index].eq(target.head), as_tuple=False
                ).flatten()
                if matching.numel() != 1:
                    raise ValueError(
                        f"query head {target.canonical} was not emitted exactly once"
                    )
                mean = self.means[target].to(
                    device=dense_output.device, dtype=dense_output.dtype
                )
                if mean.numel() != dim:
                    raise ValueError(f"head dimension mismatch for {target.canonical}")
                if output is None:
                    output = dense_output.clone()
                output[batch_index, int(matching.item())] = mean.view(1, dim)
        return dense_output if output is None else output


@contextmanager
def _installed(adapter: Any, hook: AttentionReplacementHook) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _forward(adapter: Any, state: Tensor, hook: AttentionReplacementHook, step: int | None) -> Tensor:
    with _installed(adapter, hook):
        return adapter.forward_logits(state, step=step)


def collect_head_means(
    adapter: Any,
    states: Sequence[HeadMeasurementState],
    *,
    progress: Callable[[str], None] | None = None,
) -> HeadMeanCollection:
    """Collect position x state mean outputs in exactly one forward per state."""

    if not states:
        raise ValueError("at least one tuning state is required")
    emit = progress or (lambda _message: None)
    collector = HeadMeanCollectorHook()
    total = len(states)
    with _installed(adapter, collector):
        for index, item in enumerate(states):
            collector.start_state()
            adapter.forward_logits(item.state, step=item.step)
            collector.finish_state()
            emit(
                f"[means] state={index + 1}/{total} document={item.document_id}"
            )
    return collector.collection()


def save_head_means(
    path: str | Path,
    collection: HeadMeanCollection,
    *,
    model: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a plain-tensor, weights-only-loadable frozen mean artifact."""

    means = _validate_means(collection.means)
    head_ids = sorted(means)
    dimensions = {means[head_id].numel() for head_id in head_ids}
    if len(dimensions) != 1:
        raise ValueError("the serialized mean matrix requires a common head dimension")
    payload = {
        "schema_version": 1,
        "protocol": "phase0-prereg-A0R M5/E7 mean-output ablation",
        "model": str(model),
        "head_ids": torch.tensor(
            [[head.layer, head.head] for head in head_ids], dtype=torch.int64
        ),
        "means": torch.stack([means[head] for head in head_ids]),
        "counts": torch.tensor(
            [int(collection.counts[head]) for head in head_ids], dtype=torch.int64
        ),
        "states": int(collection.states),
        "metadata": dict(metadata or {}),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def load_head_means(path: str | Path) -> HeadMeanCollection:
    """Load and validate an artifact written by :func:`save_head_means`."""

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch
        payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported head-mean artifact")
    ids = torch.as_tensor(payload.get("head_ids"), dtype=torch.int64)
    matrix = torch.as_tensor(payload.get("means"), dtype=torch.float32)
    counts = torch.as_tensor(payload.get("counts"), dtype=torch.int64)
    if ids.ndim != 2 or ids.shape[1] != 2:
        raise ValueError("head_ids must have shape [heads,2]")
    if matrix.ndim != 2 or matrix.shape[0] != ids.shape[0]:
        raise ValueError("means must have shape [heads,head_dim]")
    if counts.ndim != 1 or counts.shape[0] != ids.shape[0]:
        raise ValueError("counts must have shape [heads]")
    head_ids = [HeadId(int(row[0]), int(row[1])) for row in ids.tolist()]
    if len(set(head_ids)) != len(head_ids) or bool(torch.any(counts <= 0).item()):
        raise ValueError("head IDs must be unique and counts positive")
    means = _validate_means(
        {head_id: matrix[index] for index, head_id in enumerate(head_ids)}
    )
    count_map = {
        head_id: int(counts[index].item()) for index, head_id in enumerate(head_ids)
    }
    states = int(payload.get("states", 0))
    if states <= 0:
        raise ValueError("artifact state count must be positive")
    return HeadMeanCollection(means, count_map, states)


def _per_token_kl(full_logits: Tensor, ablated_logits: Tensor) -> Tensor:
    """Device-side fp32 ``KL(p_full || p_ablated)`` for every token."""

    if full_logits.shape != ablated_logits.shape:
        raise ValueError("full and ablated logits must have identical shape")
    full_log_prob = F.log_softmax(full_logits.detach().to(torch.float32), dim=-1)
    ablated_log_prob = F.log_softmax(
        ablated_logits.detach().to(torch.float32), dim=-1
    )
    values = torch.sum(
        full_log_prob.exp() * (full_log_prob - ablated_log_prob), dim=-1
    )
    return values.clamp_min(0.0)


def _document_aggregate(
    raw: Mapping[Any, Mapping[str, Sequence[Tensor]]],
) -> tuple[dict[Any, dict[str, float]], dict[Any, float], dict[str, int]]:
    if not raw:
        raise ValueError("no KL values were supplied")
    per_key: dict[Any, dict[str, float]] = {}
    aggregate: dict[Any, float] = {}
    position_counts: dict[str, int] = {}
    for key, documents in raw.items():
        if not documents:
            raise ValueError("every aggregate key needs at least one document")
        document_values: dict[str, float] = {}
        for document_id, parts in documents.items():
            if not parts:
                raise ValueError(f"document {document_id} has no KL values")
            combined = torch.cat([part.reshape(-1).to(torch.float64) for part in parts])
            value = float(_standard_median(combined).item())
            document_values[str(document_id)] = value
            count = combined.numel()
            previous = position_counts.setdefault(str(document_id), count)
            if previous != count:
                raise ValueError("position counts differ between head ablations")
        per_key[key] = document_values
        aggregate[key] = float(
            _standard_median(
                torch.tensor(list(document_values.values()), dtype=torch.float64)
            ).item()
        )
    return per_key, aggregate, position_counts


def measure_batched_head_importance(
    adapter: Any,
    states: Sequence[HeadMeasurementState],
    means: Mapping[HeadId, Tensor],
    *,
    batch_heads: int = 8,
    progress: Callable[[str], None] | None = None,
) -> HeadImportanceResult:
    """Measure B distinct single-head ablations in every expanded forward."""

    if not states:
        raise ValueError("at least one tuning state is required")
    if batch_heads <= 0:
        raise ValueError("batch_heads must be positive")
    normalized_means = _validate_means(means)
    head_ids = sorted(normalized_means)
    emit = progress or (lambda _message: None)
    raw: dict[HeadId, dict[str, list[Tensor]]] = {
        head_id: {} for head_id in head_ids
    }
    chunks = math.ceil(len(head_ids) / batch_heads)
    total_chunks = len(states) * chunks
    progress_started = time.perf_counter()
    ablated_forwards = 0
    full_forwards = 0
    for state_index, item in enumerate(states):
        full_logits = _forward(adapter, item.state, NoOpAttentionHook(), item.step)
        full_forwards += 1
        mask = item.measurement_mask.to(device=full_logits.device)
        selected_full = full_logits[:, mask]
        for chunk_index, start in enumerate(range(0, len(head_ids), batch_heads)):
            batch_started = time.perf_counter()
            chunk = head_ids[start : start + batch_heads]
            batch = len(chunk)
            expanded = item.state.expand(batch, -1).contiguous()
            hook = MeanAblationHook(
                normalized_means, tuple((head_id,) for head_id in chunk)
            )
            ablated_logits = _forward(adapter, expanded, hook, item.step)
            ablated_forwards += 1
            selected_ablated = ablated_logits[:, mask]
            repeated_full = selected_full.expand(batch, -1, -1)
            kl = _per_token_kl(repeated_full, selected_ablated).to("cpu")
            for batch_index, head_id in enumerate(chunk):
                raw[head_id].setdefault(item.document_id, []).append(kl[batch_index])
            completed_chunks = state_index * chunks + chunk_index + 1
            elapsed = time.perf_counter() - progress_started
            eta = elapsed / completed_chunks * (total_chunks - completed_chunks)
            emit(
                f"[importance] state={state_index + 1}/{len(states)} "
                f"document={item.document_id} head_batch={chunk_index + 1}/{chunks} "
                f"heads={chunk[0].canonical}..{chunk[-1].canonical} B={batch} "
                f"seconds={time.perf_counter() - batch_started:.3f} "
                f"completed={completed_chunks}/{total_chunks} eta_seconds={eta:.1f}"
            )
            del ablated_logits, selected_ablated, repeated_full, kl
        del full_logits, selected_full
    per_document, importance, position_counts = _document_aggregate(raw)
    return HeadImportanceResult(
        importance=importance,
        per_document=per_document,
        document_position_counts=position_counts,
        ablated_forward_count=ablated_forwards,
        full_forward_count=full_forwards,
    )


def select_top_heads(
    importance: Mapping[HeadId, float],
    *,
    fraction: float = TOP_HEAD_FRACTION,
) -> tuple[HeadId, ...]:
    """Select ``ceil(fraction*N)`` heads, breaking ties by canonical ID."""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0,1]")
    if not importance:
        raise ValueError("importance must not be empty")
    for head_id, value in importance.items():
        if not isinstance(head_id, HeadId):
            raise TypeError("importance must be keyed by HeadId")
        if not math.isfinite(float(value)):
            raise ValueError(f"importance for {head_id.canonical} is not finite")
    count = max(1, math.ceil(len(importance) * fraction))
    ranked = sorted(
        importance,
        key=lambda head_id: (
            -float(importance[head_id]),
            head_id.layer,
            head_id.head,
        ),
    )
    return tuple(ranked[:count])


def measure_simultaneous_ablation(
    adapter: Any,
    states: Sequence[HeadMeasurementState],
    means: Mapping[HeadId, Tensor],
    selected_heads: Collection[HeadId],
    *,
    progress: Callable[[str], None] | None = None,
) -> AggregatedKL:
    """Ablate the frozen head set simultaneously and apply the E7 aggregation."""

    if not states:
        raise ValueError("at least one tuning state is required")
    selected = frozenset(selected_heads)
    if not selected:
        raise ValueError("selected_heads must not be empty")
    normalized_means = _validate_means(means)
    emit = progress or (lambda _message: None)
    raw: dict[str, dict[str, list[Tensor]]] = {"simultaneous": {}}
    for index, item in enumerate(states):
        full_logits = _forward(adapter, item.state, NoOpAttentionHook(), item.step)
        hook = MeanAblationHook(normalized_means, (selected,))
        ablated_logits = _forward(adapter, item.state, hook, item.step)
        mask = item.measurement_mask.to(device=full_logits.device)
        kl = _per_token_kl(full_logits[:, mask], ablated_logits[:, mask])[0].to("cpu")
        raw["simultaneous"].setdefault(item.document_id, []).append(kl)
        emit(
            f"[kappa] state={index + 1}/{len(states)} "
            f"document={item.document_id} heads={len(selected)}"
        )
        del full_logits, ablated_logits, kl
    per_key, aggregate, position_counts = _document_aggregate(raw)
    return AggregatedKL(
        per_document=per_key["simultaneous"],
        document_position_counts=position_counts,
        median=aggregate["simultaneous"],
        ablated_forward_count=len(states),
        full_forward_count=len(states),
    )


def kappa_decisions(
    value: float,
    *,
    primary: float = KAPPA_NAT,
    sensitivity: Sequence[float] = KAPPA_SENSITIVITY_NAT,
) -> dict[str, Any]:
    """Return primary and sensitivity decisions using the frozen inclusive floor."""

    if not math.isfinite(float(value)):
        raise ValueError("kappa value must be finite")
    thresholds = (float(primary), *(float(item) for item in sensitivity))
    if any(item < 0 for item in thresholds):
        raise ValueError("kappa thresholds must be nonnegative")
    return {
        "primary": {
            "threshold_nat": float(primary),
            "passed": bool(value >= primary),
            "decision": "PASS" if value >= primary else "FAIL",
        },
        "sensitivity": {
            f"{threshold:g}": {
                "threshold_nat": threshold,
                "passed": bool(value >= threshold),
                "decision": "PASS" if value >= threshold else "FAIL",
            }
            for threshold in sensitivity
        },
    }


__all__ = [
    "AggregatedKL",
    "HeadId",
    "HeadImportanceResult",
    "HeadMeanCollection",
    "HeadMeanCollectorHook",
    "HeadMeasurementState",
    "KAPPA_NAT",
    "KAPPA_SENSITIVITY_NAT",
    "MeanAblationHook",
    "TOP_HEAD_FRACTION",
    "collect_head_means",
    "kappa_decisions",
    "load_head_means",
    "measure_batched_head_importance",
    "measure_simultaneous_ablation",
    "save_head_means",
    "select_top_heads",
]
