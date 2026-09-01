"""Exploratory W7 measurements of dense-attention rank and key selection.

The commands consume the frozen W3 tuning trajectory cache and reconstruct
teacher attention weights from Q/K/V via the existing approximator helpers::

    python phase0/scripts/w7_mechanism.py spectrum --model llada
    python phase0/scripts/w7_mechanism.py selection --model dream

Reports are written atomically after every measured head, so rerunning the
same command resumes at the first incomplete sample.  This module deliberately
does not import or alter any frozen report artifact.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w1_dryrun import model_shape
from phase0.src.approximators import _dense_weights, _prepare
from phase0.src.hooks import AttentionReplacementHook, BatchedHookContext, HookContext
from phase0.src.measurement import equally_spaced_indices
from phase0.src.trajectory_cache import LazyTrajectoryCache, file_sha256


PURPOSE = "exploratory mechanism measurement for the analysis report"
W7_SEED = 6_107_041
CACHE_DOCUMENTS = 32
DOCUMENT_LIMIT = 8
STATES_PER_DOCUMENT = 4
LAYERS_PER_MODEL = 4
HEADS_PER_LAYER = 4
SEQUENCE_LENGTH = 2048
MODEL_LAYOUTS = {
    "llada": {"layers": 32, "attention_heads": 32},
    "dream": {"layers": 28, "attention_heads": 28},
}
TARGET_MASK_RATIOS = (0.945, 0.883, 0.820, 0.750)
ENERGY_RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
TOP_FAR = 58
TOP_TOTAL = 186
PAIR_COUNT = 256
UNION_QUERY_COUNT = 128
LOCAL_RADIUS = 64
BLOCK_SIZE = 16


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with older torch
        return torch.load(path, map_location="cpu")


def _cache_path(cache_dir: Path, index: int) -> Path:
    return cache_dir / f"trajectory_{index:03d}.pt"


def _load_index(cache_dir: Path, *, model: str) -> dict[str, Any]:
    path = cache_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing W3 tuning cache index: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    signature = payload.get("signature")
    if not isinstance(signature, Mapping):
        raise RuntimeError("W3 tuning cache index has no signature")
    expected = {
        "model": model,
        "docs": CACHE_DOCUMENTS,
        "states_per_doc": STATES_PER_DOCUMENT,
        "sequence_length": SEQUENCE_LENGTH,
        "split": "tuning",
    }
    differences = {
        key: {"expected": value, "actual": signature.get(key)}
        for key, value in expected.items()
        if signature.get(key) != value
    }
    if differences:
        raise RuntimeError(f"W3 tuning cache signature mismatch: {differences}")
    rows = payload.get("trajectories")
    if not isinstance(rows, list) or len(rows) != CACHE_DOCUMENTS:
        raise RuntimeError(
            f"W3 tuning cache contains {0 if not isinstance(rows, list) else len(rows)} "
            f"trajectories, expected {CACHE_DOCUMENTS}"
        )
    return payload


def _lazy_cache(index: Mapping[str, Any], cache_dir: Path) -> LazyTrajectoryCache:
    return LazyTrajectoryCache(
        index,
        cache_dir,
        default_path=_cache_path,
        load_payload=_torch_load,
        digest_error_label="W7 tuning cache digest mismatch",
    )


def _git_state() -> dict[str, Any]:
    def run(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        status = run("status", "--porcelain", "--untracked-files=normal").splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        return {"commit": None, "dirty": None, "status_error": str(error)}
    return {"commit": commit, "dirty": bool(status), "status_porcelain": status}


def _script_provenance() -> dict[str, Any]:
    script = Path(__file__).resolve()
    return {
        "script": str(script),
        "script_sha256": file_sha256(script),
        "git": _git_state(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def _cache_provenance(
    index: Mapping[str, Any], cache_dir: Path, *, documents: int
) -> dict[str, Any]:
    return {
        "directory": str(cache_dir),
        "index": str(cache_dir / "index.json"),
        "index_sha256": file_sha256(cache_dir / "index.json"),
        "signature": dict(index["signature"]),
        "selected_trajectories": [
            {
                "trajectory_index": int(row["trajectory_index"]),
                "document_id": str(row.get("document_id", "")),
                "cache_sha256": str(row["cache_sha256"]),
            }
            for row in list(index["trajectories"])[:documents]
        ],
    }


def _require_cuda(task: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"W7 {task} requires CUDA/ROCm; torch.cuda.is_available() is False"
        )


def selected_layers(layer_count: int, requested: int = LAYERS_PER_MODEL) -> tuple[int, ...]:
    """Return deterministic depth-spaced layers, including both endpoints."""

    return equally_spaced_indices(layer_count, requested)


def selected_heads(
    layers: Sequence[int], head_count: int, *, seed: int = W7_SEED
) -> dict[int, tuple[int, ...]]:
    """Draw four heads per layer from one fixed, platform-independent RNG."""

    if head_count < HEADS_PER_LAYER:
        raise ValueError(f"at least {HEADS_PER_LAYER} attention heads are required")
    generator = random.Random(seed)
    return {
        int(layer): tuple(sorted(generator.sample(range(head_count), HEADS_PER_LAYER)))
        for layer in layers
    }


def _distribution(values: Tensor) -> dict[str, float | int]:
    flat = values.detach().to(device="cpu", dtype=torch.float64).flatten()
    if flat.numel() == 0:
        raise ValueError("cannot summarize an empty distribution")
    quantiles = torch.quantile(
        flat, torch.tensor((0.05, 0.25, 0.5, 0.75, 0.95), dtype=torch.float64)
    )
    return {
        "count": int(flat.numel()),
        "min": float(flat.min().item()),
        "q05": float(quantiles[0].item()),
        "q25": float(quantiles[1].item()),
        "median": float(quantiles[2].item()),
        "q75": float(quantiles[3].item()),
        "q95": float(quantiles[4].item()),
        "max": float(flat.max().item()),
        "mean": float(flat.mean().item()),
    }


def _effective_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build one teacher head and restrict it to valid query/key positions."""

    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
        raise ValueError("one-head Q/K/V must have shape [L,d]")
    prepared = _prepare(q, k, v, key_valid_mask, token_masked)
    weights, _ = _dense_weights(prepared)
    column_valid = prepared.valid.index_select(0, prepared.head_map)[0]
    column_positions = torch.nonzero(column_valid, as_tuple=False).flatten()
    if q.shape[-2] == k.shape[-2]:
        row_positions = column_positions
    else:
        row_positions = torch.arange(q.shape[-2], device=q.device)
    if row_positions.numel() == 0 or column_positions.numel() == 0:
        raise ValueError("attention sample has no valid rows or columns")
    effective = weights[0].index_select(0, row_positions).index_select(
        1, column_positions
    )
    return effective, row_positions, column_positions


def spectrum_metrics(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
) -> dict[str, Any]:
    """Measure effective rank from synthetic or captured one-head Q/K/V."""

    attention, rows, columns = _effective_attention(
        q, k, v, key_valid_mask, token_masked
    )
    singular = torch.linalg.svdvals(attention)
    squared = singular.square()
    total = squared.sum()
    if not bool(torch.isfinite(singular).all()) or float(total.item()) <= 0.0:
        raise FloatingPointError("SVD produced non-finite or zero attention energy")
    cumulative = squared.cumsum(0) / total

    def capture(rank: int) -> float:
        index = min(int(rank), int(cumulative.numel())) - 1
        return float(cumulative[index].item())

    def threshold_rank(threshold: float) -> int:
        reached = torch.nonzero(cumulative >= threshold, as_tuple=False)
        return int(reached[0, 0].item()) + 1

    sigma_sum = singular.sum()
    return {
        "effective_rows": int(rows.numel()),
        "effective_columns": int(columns.numel()),
        "stable_rank": float((total / squared[0]).item()),
        "participation_ratio": float((sigma_sum.square() / total).item()),
        "energy_capture": {str(rank): capture(rank) for rank in ENERGY_RANKS},
        "rank90": threshold_rank(0.90),
        "rank99": threshold_rank(0.99),
    }


def _selection_seed(
    trajectory_index: int, sample_index: int, layer: int, head: int
) -> int:
    # Decimal fields are intentionally disjoint for the registered dimensions.
    return (
        W7_SEED
        + int(trajectory_index) * 100_000
        + int(sample_index) * 10_000
        + int(layer) * 100
        + int(head)
    )


def selection_metrics(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    seed: int = W7_SEED,
) -> dict[str, Any]:
    """Measure concentration, cross-query overlap, and positional structure."""

    attention, row_positions, column_positions = _effective_attention(
        q, k, v, key_valid_mask, token_masked
    )
    query_count, key_count = attention.shape
    top_far = min(TOP_FAR, key_count)
    top_total = min(TOP_TOTAL, key_count)
    sorted_weights, sorted_indices = torch.sort(attention, dim=-1, descending=True)
    top_far_indices = sorted_indices[:, :top_far]

    entropy = -torch.xlogy(attention, attention).sum(dim=-1)
    normalized_entropy = (
        entropy / math.log(key_count) if key_count > 1 else torch.zeros_like(entropy)
    ).clamp(0.0, 1.0)
    # Float32 softmax rows can sum a few ulps above one.  These are probability
    # summaries, so serialize their mathematical range rather than that noise.
    mass_far = sorted_weights[:, :top_far].sum(dim=-1).clamp(0.0, 1.0)
    mass_total = sorted_weights[:, :top_total].sum(dim=-1).clamp(0.0, 1.0)

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if query_count > 1:
        left_cpu = torch.randint(query_count, (PAIR_COUNT,), generator=generator)
        right_cpu = torch.randint(query_count - 1, (PAIR_COUNT,), generator=generator)
        right_cpu += (right_cpu >= left_cpu).to(right_cpu.dtype)
    else:
        left_cpu = torch.zeros(PAIR_COUNT, dtype=torch.long)
        right_cpu = torch.zeros(PAIR_COUNT, dtype=torch.long)
    left = left_cpu.to(attention.device)
    right = right_cpu.to(attention.device)
    left_keys = top_far_indices.index_select(0, left)
    right_keys = top_far_indices.index_select(0, right)
    intersections = (
        left_keys[:, :, None].eq(right_keys[:, None, :]).any(dim=-1).sum(dim=-1)
    )
    unions = 2 * top_far - intersections
    jaccard = intersections.to(torch.float64) / unions.clamp_min(1)

    union_queries = min(UNION_QUERY_COUNT, query_count)
    sampled_queries_cpu = torch.randperm(query_count, generator=generator)[:union_queries]
    sampled_queries = sampled_queries_cpu.to(attention.device)
    union_size = int(
        torch.unique(top_far_indices.index_select(0, sampled_queries)).numel()
    )
    union_coverage = union_size / (union_queries * top_far)

    selected_original_positions = column_positions.index_select(
        0, top_far_indices.reshape(-1)
    ).reshape(query_count, top_far)
    locality = (
        selected_original_positions.sub(row_positions[:, None]).abs() <= LOCAL_RADIUS
    ).to(torch.float64).mean(dim=-1)
    block_ids = torch.div(
        selected_original_positions, BLOCK_SIZE, rounding_mode="floor"
    )
    sorted_blocks = block_ids.sort(dim=-1).values
    block_counts = torch.ones(query_count, dtype=torch.long, device=attention.device)
    if top_far > 1:
        block_counts += sorted_blocks[:, 1:].ne(sorted_blocks[:, :-1]).sum(dim=-1)

    return {
        "effective_rows": int(query_count),
        "effective_columns": int(key_count),
        "top_key_counts": {"far": int(top_far), "total": int(top_total)},
        "entropy_nat": _distribution(entropy),
        "normalized_entropy": _distribution(normalized_entropy),
        "top58_mass": _distribution(mass_far),
        "top186_mass": _distribution(mass_total),
        "top58_pair_jaccard": _distribution(jaccard),
        "top58_union_coverage": float(union_coverage),
        "top58_union_size": union_size,
        "union_sampled_queries": int(union_queries),
        "top58_local_fraction_pm64": _distribution(locality),
        "top58_distinct_g16_blocks": _distribution(block_counts),
    }


def _flatten_metrics(
    payload: Mapping[str, Any], prefix: tuple[str, ...] = ()
) -> dict[tuple[str, ...], float]:
    flattened: dict[tuple[str, ...], float] = {}
    for key, value in payload.items():
        path = prefix + (str(key),)
        if isinstance(value, Mapping):
            flattened.update(_flatten_metrics(value, path))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[path] = float(value)
    return flattened


def _unflatten_metrics(payload: Mapping[tuple[str, ...], float]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path, value in payload.items():
        cursor = result
        for key in path[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[path[-1]] = value
    return result


def _median_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    flattened = [_flatten_metrics(row) for row in rows]
    paths = set(flattened[0])
    if any(set(row) != paths for row in flattened[1:]):
        raise RuntimeError("metric schemas differ across W7 samples")
    medians = {
        path: float(statistics.median(row[path] for row in flattened))
        for path in sorted(paths)
    }
    return _unflatten_metrics(medians)


def aggregate_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the registered head -> layer -> (document,state) medians."""

    grouped_heads: dict[tuple[int, int, int], list[Mapping[str, Any]]] = {}
    metadata: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    for sample in samples:
        key = (
            int(sample["trajectory_index"]),
            int(sample["sample_index"]),
            int(sample["layer"]),
        )
        grouped_heads.setdefault(key, []).append(sample["metrics"])
        metadata[key] = sample

    layer_rows: list[dict[str, Any]] = []
    for key in sorted(grouped_heads):
        source = metadata[key]
        layer_rows.append(
            {
                "trajectory_index": key[0],
                "document_id": str(source["document_id"]),
                "sample_index": key[1],
                "state_index": int(source["state_index"]),
                "mask_ratio": float(source["mask_ratio"]),
                "layer": key[2],
                "head_count": len(grouped_heads[key]),
                "metrics": _median_metrics(grouped_heads[key]),
            }
        )

    grouped_layers: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    document_metadata: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in layer_rows:
        key = (int(row["trajectory_index"]), int(row["sample_index"]))
        grouped_layers.setdefault(key, []).append(row["metrics"])
        document_metadata[key] = row
    document_state_rows: list[dict[str, Any]] = []
    for key in sorted(grouped_layers):
        source = document_metadata[key]
        document_state_rows.append(
            {
                "trajectory_index": key[0],
                "document_id": str(source["document_id"]),
                "sample_index": key[1],
                "state_index": int(source["state_index"]),
                "mask_ratio": float(source["mask_ratio"]),
                "layer_count": len(grouped_layers[key]),
                "metrics": _median_metrics(grouped_layers[key]),
            }
        )

    by_layer: dict[int, list[Mapping[str, Any]]] = {}
    for row in layer_rows:
        by_layer.setdefault(int(row["layer"]), []).append(row["metrics"])
    layer_breakdown = [
        {
            "layer": layer,
            "document_state_count": len(by_layer[layer]),
            "metrics": _median_metrics(by_layer[layer]),
        }
        for layer in sorted(by_layer)
    ]
    return {
        "order": "head median -> layer median -> document-state median",
        "layer_records": layer_rows,
        "document_state_records": document_state_rows,
        "overall": _median_metrics([row["metrics"] for row in document_state_rows]),
        "layer_breakdown": layer_breakdown,
    }


class MechanismHook(AttentionReplacementHook):
    """Identity hook that measures selected captured Q/K/V heads in-place."""

    def __init__(
        self,
        *,
        task: str,
        heads_by_layer: Mapping[int, Sequence[int]],
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        super().__init__(layers=heads_by_layer.keys())
        self.task = task
        self.heads_by_layer = {
            int(layer): tuple(int(head) for head in heads)
            for layer, heads in heads_by_layer.items()
        }
        self.callback = callback
        self.context: dict[str, Any] | None = None
        self.pending: set[tuple[int, int]] = set()

    def begin_state(self, context: Mapping[str, Any], pending: set[tuple[int, int]]) -> None:
        self.context = dict(context)
        self.pending = set(pending)

    def finish_state(self) -> set[tuple[int, int]]:
        missing = set(self.pending)
        self.context = None
        self.pending.clear()
        return missing

    def replace(
        self, dense_output: Tensor, context: HookContext, **attention_inputs: Any
    ) -> Tensor:
        return dense_output

    @staticmethod
    def _head_mask(mask: Tensor | None, *, kv_head: int, kv_heads: int) -> Tensor | None:
        if mask is None:
            return None
        if mask.ndim >= 3:
            return mask[0, kv_head]
        if mask.ndim == 2 and mask.shape[0] == 1:
            return mask[0]
        if mask.ndim == 2 and mask.shape[0] == kv_heads:
            return mask[kv_head]
        return mask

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
        layer = int(context.layer)
        if self.context is None or layer not in self.heads_by_layer:
            return dense_output
        if q is None or k is None or v is None:
            raise RuntimeError("W7 mechanism hook requires captured Q/K/V")
        if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or q.shape[0] != 1:
            raise RuntimeError("W7 mechanism hook requires batch-one [B,H,L,d] Q/K/V")
        query_heads = q.shape[1]
        kv_heads = k.shape[1]
        if query_heads % kv_heads:
            raise RuntimeError("query heads are not divisible by KV heads")
        q_per_kv = query_heads // kv_heads
        for head in self.heads_by_layer[layer]:
            sample_key = (layer, head)
            if sample_key not in self.pending:
                continue
            kv_head = head // q_per_kv
            valid = self._head_mask(
                key_valid_mask, kv_head=kv_head, kv_heads=kv_heads
            )
            masked = self._head_mask(token_masked, kv_head=kv_head, kv_heads=kv_heads)
            if self.task == "spectrum":
                metrics = spectrum_metrics(
                    q[0, head], k[0, kv_head], v[0, kv_head], valid, masked
                )
            elif self.task == "selection":
                metrics = selection_metrics(
                    q[0, head],
                    k[0, kv_head],
                    v[0, kv_head],
                    valid,
                    masked,
                    seed=_selection_seed(
                        int(self.context["trajectory_index"]),
                        int(self.context["sample_index"]),
                        layer,
                        head,
                    ),
                )
            else:  # pragma: no cover - guarded by argparse and constructor callers
                raise ValueError(self.task)
            row = {
                **self.context,
                "layer": layer,
                "head": head,
                "kv_head": kv_head,
                "metrics": metrics,
            }
            self.callback(row)
            self.pending.remove(sample_key)
        return dense_output


@contextmanager
def _installed(adapter: Any, hook: AttentionReplacementHook) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _sample_design(model: str, *, documents: int) -> dict[str, Any]:
    layout = MODEL_LAYOUTS[model]
    layers = selected_layers(layout["layers"])
    heads = selected_heads(layers, layout["attention_heads"])
    return {
        "document_selection": {
            "source_count": CACHE_DOCUMENTS,
            "rule": "first trajectories in cache order",
            "count": documents,
            "indices": list(range(documents)),
        },
        "states": {
            "per_document": STATES_PER_DOCUMENT,
            "rule": "all four cached W3 tuning samples in cache order",
            "target_mask_ratios": list(TARGET_MASK_RATIOS),
        },
        "layers": {
            "model_depth": layout["layers"],
            "count": LAYERS_PER_MODEL,
            "rule": "integer equally spaced, both endpoints included",
            "indices": list(layers),
        },
        "heads": {
            "model_head_count": layout["attention_heads"],
            "per_layer": HEADS_PER_LAYER,
            "rule": "random.sample without replacement, sorted for execution",
            "by_layer": {str(layer): list(heads[layer]) for layer in layers},
        },
        "expected_sample_count": (
            documents * STATES_PER_DOCUMENT * LAYERS_PER_MODEL * HEADS_PER_LAYER
        ),
    }


def _task_conventions(task: str) -> dict[str, Any]:
    common: dict[str, Any] = {
        "teacher_weights": (
            "phase0.src.approximators._prepare + _dense_weights on captured Q/K/V"
        ),
        "validity": "dense matrix restricted to valid query rows and valid key columns",
        "aggregation": "head -> layer -> (document,state), median at every transition",
        "precision": "teacher score/softmax and reductions use float32 unless torch.linalg requires otherwise",
    }
    if task == "spectrum":
        common.update(
            {
                "energy_ranks": list(ENERGY_RANKS),
                "interpretation_anchor": {
                    "frozen_representative": "hybrid_pool(g=16, w=128)",
                    "interactions_retained_per_query": 248,
                    "registered_comparison": (
                        "rank90 substantially above 248 means attention is not low-rank "
                        "under the available interaction budget"
                    ),
                },
            }
        )
    else:
        common.update(
            {
                "selection_sizes": {
                    "far_top_k": TOP_FAR,
                    "total_retained": TOP_TOTAL,
                    "frozen_representative": "hybrid_topk(k=58, w=128)",
                },
                "query_pairs": PAIR_COUNT,
                "union_queries": UNION_QUERY_COUNT,
                "local_window": "query position +/-64 inclusive",
                "block_size": BLOCK_SIZE,
            }
        )
    return common


def _initialize_report(
    *,
    task: str,
    model: str,
    documents: int,
    cache_dir: Path,
    index: Mapping[str, Any],
) -> dict[str, Any]:
    design = _sample_design(model, documents=documents)
    return {
        "schema_version": 1,
        "task": task,
        "model": model,
        "confirmatory": False,
        "purpose": PURPOSE,
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "complete": False,
        "inputs": {"trajectory_cache": _cache_provenance(index, cache_dir, documents=documents)},
        "seed": {
            "base": W7_SEED,
            "head_selection": "single random.Random(base) stream over ascending selected layers",
            "selection_sample": (
                "base + trajectory_index*100000 + sample_index*10000 + layer*100 + head"
            ),
        },
        "sample_design": design,
        "conventions": _task_conventions(task),
        "reproducibility": _script_provenance(),
        "samples": [],
        "aggregate": aggregate_samples([]),
        "execution": {
            "completed_samples": 0,
            "expected_samples": design["expected_sample_count"],
            "trajectory_cache_peak_resident_payloads": 0,
            "forward_states": 0,
            "runs": [],
        },
    }


def _validate_resume(
    report: Mapping[str, Any],
    *,
    task: str,
    model: str,
    documents: int,
    cache_dir: Path,
    index: Mapping[str, Any],
) -> None:
    expected_design = _sample_design(model, documents=documents)
    actual_cache = report.get("inputs", {}).get("trajectory_cache", {})
    expected_cache = _cache_provenance(index, cache_dir, documents=documents)
    checks = {
        "task": (report.get("task"), task),
        "model": (report.get("model"), model),
        "confirmatory": (report.get("confirmatory"), False),
        "purpose": (report.get("purpose"), PURPOSE),
        "sample_design": (report.get("sample_design"), expected_design),
        "cache_signature": (actual_cache.get("signature"), expected_cache["signature"]),
        "cache_index_sha256": (
            actual_cache.get("index_sha256"),
            expected_cache["index_sha256"],
        ),
        "cache_trajectories": (
            actual_cache.get("selected_trajectories"),
            expected_cache["selected_trajectories"],
        ),
    }
    mismatches = {
        key: {"actual": actual, "expected": expected}
        for key, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise RuntimeError(f"refusing incompatible W7 resume: {mismatches}")


def _heads_from_design(design: Mapping[str, Any]) -> dict[int, tuple[int, ...]]:
    return {
        int(layer): tuple(int(head) for head in heads)
        for layer, heads in design["heads"]["by_layer"].items()
    }


def run(args: argparse.Namespace) -> int:
    _require_cuda(args.task)
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/w3_{args.model}_L{SEQUENCE_LENGTH}_D{CACHE_DOCUMENTS}_S{STATES_PER_DOCUMENT}"
    )
    output = args.out or Path(f"phase0/data/w7_{args.task}_{args.model}.json")
    index = _load_index(cache_dir, model=args.model)
    caches = _lazy_cache(index, cache_dir)
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        _validate_resume(
            report,
            task=args.task,
            model=args.model,
            documents=args.documents,
            cache_dir=cache_dir,
            index=index,
        )
    else:
        report = _initialize_report(
            task=args.task,
            model=args.model,
            documents=args.documents,
            cache_dir=cache_dir,
            index=index,
        )
        _atomic_json(output, report)

    expected_samples = int(report["sample_design"]["expected_sample_count"])
    if report.get("complete") and len(report.get("samples", ())) == expected_samples:
        print(f"[W7 {args.task}] already complete: {output}", flush=True)
        return 0

    samples: list[dict[str, Any]] = list(report.get("samples", []))
    completed = {
        (
            int(row["trajectory_index"]),
            int(row["sample_index"]),
            int(row["layer"]),
            int(row["head"]),
        )
        for row in samples
    }
    if len(completed) != len(samples):
        raise RuntimeError("W7 partial report contains duplicate sample keys")

    def preserve(row: dict[str, Any]) -> None:
        key = (
            int(row["trajectory_index"]),
            int(row["sample_index"]),
            int(row["layer"]),
            int(row["head"]),
        )
        if key in completed:
            raise RuntimeError(f"W7 attempted to duplicate sample {key}")
        samples.append(row)
        samples.sort(
            key=lambda item: (
                int(item["trajectory_index"]),
                int(item["sample_index"]),
                int(item["layer"]),
                int(item["head"]),
            )
        )
        completed.add(key)
        report["samples"] = samples
        report["aggregate"] = aggregate_samples(samples)
        report["execution"]["completed_samples"] = len(samples)
        report["updated_at_utc"] = _utc_now()
        _atomic_json(output, report)
        print(
            f"[W7 {args.task}] {len(samples):04d}/{expected_samples:04d} "
            f"doc={row['trajectory_index']} state={row['sample_index']} "
            f"layer={row['layer']} head={row['head']}",
            flush=True,
        )

    heads_by_layer = _heads_from_design(report["sample_design"])
    adapter = _load_real_adapter(args.model)
    shape = model_shape(adapter, SEQUENCE_LENGTH)
    expected_layout = MODEL_LAYOUTS[args.model]
    for key in ("layers", "attention_heads"):
        if int(shape[key]) != int(expected_layout[key]):
            raise RuntimeError(
                f"loaded {args.model} {key}={shape[key]}, expected {expected_layout[key]}"
            )
    hook = MechanismHook(task=args.task, heads_by_layer=heads_by_layer, callback=preserve)
    started = time.perf_counter()
    forwards_this_run = 0
    with _installed(adapter, hook):
        for cache_position in range(args.documents):
            with caches.open(cache_position) as cache:
                states: Tensor = cache.pop("trajectory_states")
                cache.pop("teacher_logits", None)
                sample_rows = list(cache["samples"])
                if len(sample_rows) != STATES_PER_DOCUMENT:
                    raise RuntimeError(
                        f"trajectory {cache_position} has {len(sample_rows)} cached states, "
                        f"expected {STATES_PER_DOCUMENT}"
                    )
                document_id = str(cache["document_id"])
                trajectory_index = int(cache["trajectory_index"])
                mask_token_id = int(cache["mask_token_id"])
                prompt_length = int(cache["prompt_length"])
                for sample_index, sample in enumerate(sample_rows):
                    pending = {
                        (layer, head)
                        for layer, heads in heads_by_layer.items()
                        for head in heads
                        if (trajectory_index, sample_index, layer, head) not in completed
                    }
                    if not pending:
                        continue
                    state_index = int(sample["state_index"])
                    state_cpu = states[state_index : state_index + 1]
                    suffix = state_cpu[0, prompt_length:]
                    observed_ratio = float(
                        suffix.eq(mask_token_id).to(torch.float32).mean().item()
                    )
                    cached_ratio = float(sample["mask_ratio"])
                    if abs(observed_ratio - cached_ratio) > 1e-7:
                        raise RuntimeError("cached W3 state mask ratio does not match token IDs")
                    context = {
                        "trajectory_index": trajectory_index,
                        "document_id": document_id,
                        "sample_index": sample_index,
                        "state_index": state_index,
                        "official_step": int(sample["official_step"]),
                        "mask_ratio": cached_ratio,
                    }
                    hook.begin_state(context, pending)
                    state = state_cpu.to(adapter.device)
                    logits = adapter.forward_logits(state, step=state_index)
                    del logits, state
                    forwards_this_run += 1
                    missing = hook.finish_state()
                    if missing:
                        raise RuntimeError(
                            f"model forward did not expose requested layer/head samples: "
                            f"{sorted(missing)}"
                        )
                    del state_cpu, suffix
                # Do not retain a view into this payload while the next lazy
                # trajectory is opened.
                del states, sample_rows
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(samples) != expected_samples:
        raise RuntimeError(
            f"W7 completed model forwards but has {len(samples)}/{expected_samples} samples"
        )
    elapsed = time.perf_counter() - started
    report["complete"] = True
    report["updated_at_utc"] = _utc_now()
    report["aggregate"] = aggregate_samples(samples)
    report["execution"]["completed_samples"] = len(samples)
    report["execution"]["trajectory_cache_peak_resident_payloads"] = (
        caches.peak_resident_payloads
    )
    report["execution"]["forward_states"] = int(
        report["execution"].get("forward_states", 0)
    ) + forwards_this_run
    report["execution"].setdefault("runs", []).append(
        {
            "finished_at_utc": _utc_now(),
            "forward_states": forwards_this_run,
            "elapsed_seconds": elapsed,
        }
    )
    _atomic_json(output, report)
    print(f"[W7 {args.task}] complete: {output}", flush=True)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="task", required=True)
    for task in ("spectrum", "selection"):
        command = subparsers.add_parser(task)
        command.add_argument("--model", choices=tuple(MODEL_LAYOUTS), required=True)
        command.add_argument(
            "--documents",
            type=int,
            default=DOCUMENT_LIMIT,
            help="use the first N tuning documents; reduce this rather than layer count",
        )
        command.add_argument("--cache-dir", type=Path, default=None)
        command.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.documents <= DOCUMENT_LIMIT:
        parser.error(f"--documents must be in [1,{DOCUMENT_LIMIT}]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
