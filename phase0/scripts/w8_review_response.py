"""Exploratory W8 measurements requested by the adversarial peer review.

The four commands consume existing W3 tuning or W4 eval trajectory caches and
never modify a frozen script or artifact::

    python phase0/scripts/w8_review_response.py subspace --model llada
    python phase0/scripts/w8_review_response.py selection_masked --model llada
    python phase0/scripts/w8_review_response.py pool_grid --model llada
    python phase0/scripts/w8_review_response.py pool_best_eval --model llada

Every report is written atomically after the smallest useful unit of work so a
rerun resumes without repeating preserved head or document measurements.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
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
from phase0.scripts.w3_tuning_grid import (
    _cost_audit,
    _measure_document,
    _profiles,
)
from phase0.scripts.w4_eval import _measure_hook_document
from phase0.scripts.w6_followup import solve_fixed_width_hybrid_pool
from phase0.scripts.w7_mechanism import (
    W7_SEED,
    _distribution,
    _effective_attention,
    _sample_design,
    aggregate_samples,
)
from phase0.src.flops import CMatchShape, interaction_count
from phase0.src.hooks import AttentionReplacementHook, BatchedHookContext, HookContext
from phase0.src.trajectory_cache import LazyTrajectoryCache, file_sha256
from phase0.src.w3 import W3AccountingHook


PURPOSE = "measurements requested by the adversarial peer review"
W8_SEED = 6_108_041
RHO = 1.0 / 8.0
CAP_MULTIPLIER = 1.15
SEQUENCE_LENGTH = 2048
TUNING_DOCUMENTS = 32
EVAL_DOCUMENTS = 180
STATES_PER_DOCUMENT = 4
MECHANISM_DOCUMENTS = 8
MODEL_LAYOUTS = {
    "llada": {"layers": 32, "attention_heads": 32},
    "dream": {"layers": 28, "attention_heads": 28},
}
SUBSPACE_CONFIGURATIONS = ((16, 128), (16, 32))
POOL_WIDTHS = (8, 16, 24, 32, 48, 64, 96, 128, 160, 197, 228, 251)
POOL_DENSE_WIDTHS = (32, 64, 128)
POOL_GROUP_SIZES = (4, 8, 16, 32, 64, 128)
FAR_TOP_K = 58
LOCAL_RADIUS = 64
PAIR_COUNT = 256
UNION_QUERY_COUNT = 128
POSITION_BLOCK_SIZE = 16
BA_BLOCK_SIZE = 64
RANDOM_DRAWS = 3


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


def _load_index(
    cache_dir: Path,
    *,
    model: str,
    split: str,
    documents: int,
) -> dict[str, Any]:
    path = cache_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {split} trajectory cache index: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    signature = payload.get("signature")
    if not isinstance(signature, Mapping):
        raise RuntimeError("trajectory cache index has no signature")
    expected = {
        "model": model,
        "docs": documents,
        "states_per_doc": STATES_PER_DOCUMENT,
        "sequence_length": SEQUENCE_LENGTH,
        "split": split,
    }
    differences = {
        key: {"expected": value, "actual": signature.get(key)}
        for key, value in expected.items()
        if signature.get(key) != value
    }
    if differences:
        raise RuntimeError(f"trajectory cache signature mismatch: {differences}")
    rows = payload.get("trajectories")
    if not isinstance(rows, list) or len(rows) != documents:
        raise RuntimeError(
            f"trajectory cache contains {0 if not isinstance(rows, list) else len(rows)}, "
            f"expected {documents}"
        )
    return payload


def _lazy_cache(
    index: Mapping[str, Any], cache_dir: Path, *, label: str
) -> LazyTrajectoryCache:
    return LazyTrajectoryCache(
        index,
        cache_dir,
        default_path=_cache_path,
        load_payload=_torch_load,
        digest_error_label=label,
    )


def _cache_provenance(
    index: Mapping[str, Any], cache_dir: Path, *, selected: int | None = None
) -> dict[str, Any]:
    rows = list(index["trajectories"])
    if selected is not None:
        rows = rows[:selected]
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
            for row in rows
        ],
    }


def _file_provenance(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": file_sha256(path)}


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


def _base_report(
    *,
    task: str,
    model: str,
    arguments: Mapping[str, Any],
    inputs: Mapping[str, Any],
    seed: Mapping[str, Any] | int,
    conventions: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "task": task,
        "model": model,
        "confirmatory": False,
        "purpose": PURPOSE,
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "complete": False,
        "arguments": dict(arguments),
        "inputs": dict(inputs),
        "seed": seed,
        "conventions": dict(conventions),
        "reproducibility": _script_provenance(),
        "execution": {},
    }


def _resume_report(
    output: Path,
    fresh: Mapping[str, Any],
    *,
    identity_keys: Sequence[str] = (
        "task",
        "model",
        "confirmatory",
        "purpose",
        "arguments",
        "inputs",
        "seed",
        "conventions",
        "split",
        "eval_accessed",
        "confirmatory_decision_frozen",
        "g0_core_changed",
    ),
) -> dict[str, Any]:
    if not output.is_file():
        report = dict(fresh)
        _atomic_json(output, report)
        return report
    report = json.loads(output.read_text(encoding="utf-8"))
    mismatches = {
        key: {"actual": report.get(key), "expected": fresh.get(key)}
        for key in identity_keys
        if report.get(key) != fresh.get(key)
    }
    if mismatches:
        raise RuntimeError(f"refusing incompatible W8 resume: {mismatches}")
    return report


def _require_cuda(task: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"W8 {task} requires CUDA/ROCm; torch.cuda.is_available() is False"
        )


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _shape(adapter: Any) -> CMatchShape:
    raw = model_shape(adapter, SEQUENCE_LENGTH)
    heads = int(raw["attention_heads"])
    hidden = int(raw["hidden_size"])
    if hidden % heads:
        raise RuntimeError("hidden size is not divisible by attention heads")
    return CMatchShape(
        length=SEQUENCE_LENGTH,
        query_heads=heads,
        kv_heads=int(raw.get("kv_heads", heads)),
        head_dim=hidden // heads,
        layers=int(raw["layers"]),
    )


@contextmanager
def _installed(adapter: Any, hook: Any) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _masked_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    measurement_positions: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return dense attention restricted to cached KL measurement rows."""

    attention, row_positions, column_positions = _effective_attention(
        q, k, v, key_valid_mask, token_masked
    )
    requested = torch.as_tensor(
        measurement_positions, dtype=torch.long, device=row_positions.device
    ).flatten()
    if requested.numel() == 0:
        raise ValueError("measurement_positions must not be empty")
    keep = torch.isin(row_positions, requested)
    selected = torch.nonzero(keep, as_tuple=False).flatten()
    if selected.numel() != torch.unique(requested).numel():
        available = set(int(value) for value in row_positions.detach().cpu().tolist())
        missing = sorted(
            set(int(value) for value in requested.detach().cpu().tolist()) - available
        )
        raise ValueError(f"measurement rows are not valid attention rows: {missing[:16]}")
    return attention.index_select(0, selected), row_positions.index_select(0, selected), column_positions


def _local_mask(
    query_position: int,
    column_positions: Tensor,
    *,
    window_width: int,
) -> Tensor:
    """Match the finite centered-window convention used by hybrid_pool."""

    left = (int(window_width) - 1) // 2
    right = int(window_width) - left - 1
    return (column_positions >= query_position - left) & (
        column_positions <= query_position + right
    )


def _row_block_projection(
    rows: Tensor,
    row_positions: Tensor,
    column_positions: Tensor,
    *,
    group_size: int,
    window_width: int,
) -> tuple[Tensor, Tensor]:
    """Squared norm after each row's exact-local/far-block projector."""

    if rows.ndim != 2 or rows.shape[0] != row_positions.numel():
        raise ValueError("rows and row_positions do not align")
    block_ids = torch.div(column_positions, group_size, rounding_mode="floor")
    unique_blocks, inverse = torch.unique(block_ids, sorted=True, return_inverse=True)
    energies: list[Tensor] = []
    dimensions: list[int] = []
    for index, query in enumerate(row_positions.tolist()):
        vector = rows[index]
        local = _local_mask(int(query), column_positions, window_width=window_width)
        far = ~local
        local_energy = vector[local].square().sum()
        sums = torch.zeros(
            unique_blocks.numel(), dtype=vector.dtype, device=vector.device
        )
        counts = torch.zeros_like(sums)
        sums.scatter_add_(0, inverse, vector.masked_fill(~far, 0))
        counts.scatter_add_(0, inverse, far.to(vector.dtype))
        far_energy = (sums.square() / counts.clamp_min(1)).masked_fill(
            counts == 0, 0
        ).sum()
        energies.append(local_energy + far_energy)
        dimensions.append(int(local.sum().item() + counts.gt(0).sum().item()))
    return torch.stack(energies), torch.tensor(dimensions, dtype=torch.long)


def _right_subspace_block_overlap(
    right_basis: Tensor,
    row_positions: Tensor,
    column_positions: Tensor,
    *,
    group_size: int,
    window_width: int,
) -> tuple[Tensor, Tensor]:
    """Mean cos^2 against the row-specific hybrid_pool positional spaces."""

    if right_basis.ndim != 2 or right_basis.shape[1] != column_positions.numel():
        raise ValueError("right_basis and column_positions do not align")
    rank = int(right_basis.shape[0])
    if rank == 0:
        raise ValueError("right_basis must contain at least one vector")
    block_ids = torch.div(column_positions, group_size, rounding_mode="floor")
    unique_blocks, inverse = torch.unique(block_ids, sorted=True, return_inverse=True)
    full_sums = torch.zeros(
        (rank, unique_blocks.numel()),
        dtype=right_basis.dtype,
        device=right_basis.device,
    )
    full_sums.scatter_add_(1, inverse[None, :].expand(rank, -1), right_basis)
    full_counts = torch.zeros(
        unique_blocks.numel(), dtype=right_basis.dtype, device=right_basis.device
    )
    full_counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=right_basis.dtype))
    values: list[Tensor] = []
    dimensions: list[int] = []
    for query in row_positions.tolist():
        local = _local_mask(int(query), column_positions, window_width=window_width)
        local_values = right_basis[:, local]
        local_energy = local_values.square().sum()
        local_sums = torch.zeros_like(full_sums)
        local_counts = torch.zeros_like(full_counts)
        local_inverse = inverse[local]
        if local_inverse.numel():
            local_sums.scatter_add_(
                1,
                local_inverse[None, :].expand(rank, -1),
                local_values,
            )
            local_counts.scatter_add_(
                0,
                local_inverse,
                torch.ones_like(local_inverse, dtype=right_basis.dtype),
            )
        far_counts = full_counts - local_counts
        far_sums = full_sums - local_sums
        far_energy = (far_sums.square() / far_counts.clamp_min(1)[None, :]).masked_fill(
            far_counts[None, :] == 0, 0
        ).sum()
        block_dimension = int(local.sum().item() + far_counts.gt(0).sum().item())
        values.append((local_energy + far_energy) / min(rank, block_dimension))
        dimensions.append(block_dimension)
    return torch.stack(values), torch.tensor(dimensions, dtype=torch.long)


_RANDOM_BASIS_CACHE: dict[tuple[int, int, int, str, str], Tensor] = {}


def _random_orthonormal_basis(
    columns: int,
    rank: int,
    seed: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return a fixed CPU-generated Gaussian orthobasis, cached per device."""

    effective_rank = min(int(columns), int(rank))
    key = (int(columns), effective_rank, int(seed), str(device), str(dtype))
    cached = _RANDOM_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    gaussian = torch.randn(
        (columns, effective_rank), generator=generator, dtype=work_dtype
    )
    basis, _ = torch.linalg.qr(gaussian, mode="reduced")
    result = basis.to(device=device, dtype=dtype)
    _RANDOM_BASIS_CACHE[key] = result
    return result


def subspace_metrics_from_attention(
    attention: Tensor,
    row_positions: Tensor,
    column_positions: Tensor,
    *,
    configurations: Sequence[tuple[int, int]] = SUBSPACE_CONFIGURATIONS,
    seed: int = W8_SEED,
) -> dict[str, Any]:
    """Compare optimal, positional-block, and random capture at equal rank."""

    if attention.ndim != 2 or attention.shape != (
        row_positions.numel(),
        column_positions.numel(),
    ):
        raise ValueError("attention positions do not match its matrix shape")
    if not bool(torch.isfinite(attention).all()):
        raise FloatingPointError("attention contains non-finite values")
    total = attention.square().sum()
    if float(total.item()) <= 0:
        raise FloatingPointError("attention has zero Frobenius energy")
    _, singular, vh = torch.linalg.svd(attention, full_matrices=False)
    squared = singular.square()
    cumulative = squared.cumsum(0) / squared.sum()
    cells: dict[str, Any] = {}
    key_count = int(attention.shape[1])
    for group_size, window_width in configurations:
        rank_block = min(
            key_count,
            int(window_width) + math.ceil(max(0, key_count - int(window_width)) / int(group_size)),
        )
        optimal_rank_used = min(rank_block, int(cumulative.numel()))
        captured_optimal = min(
            1.0, max(0.0, float(cumulative[optimal_rank_used - 1].item()))
        )
        block_energy, block_dimensions = _row_block_projection(
            attention,
            row_positions,
            column_positions,
            group_size=int(group_size),
            window_width=int(window_width),
        )
        block_capture = min(
            1.0, max(0.0, float((block_energy.sum() / total).item()))
        )
        draw_values: list[float] = []
        draw_seeds: list[int] = []
        for draw in range(RANDOM_DRAWS):
            draw_seed = int(seed) + int(group_size) * 10_000 + int(window_width) * 10 + draw
            basis = _random_orthonormal_basis(
                key_count,
                rank_block,
                draw_seed,
                device=attention.device,
                dtype=attention.dtype,
            )
            captured = attention @ basis
            draw_values.append(
                min(1.0, max(0.0, float((captured.square().sum() / total).item())))
            )
            draw_seeds.append(draw_seed)
        right_rank = min(rank_block, int(vh.shape[0]))
        angle_values, angle_dimensions = _right_subspace_block_overlap(
            vh[:right_rank],
            row_positions,
            column_positions,
            group_size=int(group_size),
            window_width=int(window_width),
        )
        angle_values = angle_values.clamp(0.0, 1.0)
        identifier = f"g{int(group_size)}_w{int(window_width)}"
        cells[identifier] = {
            "g": int(group_size),
            "w": int(window_width),
            "r_block": rank_block,
            "optimal_rank_used": optimal_rank_used,
            "captured_optimal": captured_optimal,
            "captured_optimal_r_block": captured_optimal,
            "captured_block": block_capture,
            "captured_random": float(statistics.fmean(draw_values)),
            "captured_random_draws": draw_values,
            "captured_random_draw_seeds": draw_seeds,
            "principal_cos2_mean": float(angle_values.mean().item()),
            "principal_cos2_by_query": _distribution(angle_values),
            "principal_top_right_dimension": right_rank,
            "block_dimension_by_query": _distribution(block_dimensions),
            "principal_block_dimension_by_query": _distribution(angle_dimensions),
        }
    return {
        "effective_rows": int(attention.shape[0]),
        "effective_columns": key_count,
        "configurations": cells,
    }


def subspace_metrics(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    measurement_positions: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    configurations: Sequence[tuple[int, int]] = SUBSPACE_CONFIGURATIONS,
    seed: int = W8_SEED,
) -> dict[str, Any]:
    attention, rows, columns = _masked_attention(
        q, k, v, measurement_positions, key_valid_mask, token_masked
    )
    return subspace_metrics_from_attention(
        attention, rows, columns, configurations=configurations, seed=seed
    )


def _selection_seed(
    trajectory_index: int, sample_index: int, layer: int, head: int
) -> int:
    return (
        W8_SEED
        + int(trajectory_index) * 100_000
        + int(sample_index) * 10_000
        + int(layer) * 100
        + int(head)
    )


def selection_masked_metrics_from_attention(
    attention: Tensor,
    row_positions: Tensor,
    column_positions: Tensor,
    *,
    seed: int = W8_SEED,
) -> dict[str, Any]:
    """Measure the actual hybrid_topk far selection on cached masked rows."""

    if attention.ndim != 2 or attention.shape != (
        row_positions.numel(),
        column_positions.numel(),
    ):
        raise ValueError("attention positions do not match its matrix shape")
    query_count, key_count = attention.shape
    if query_count == 0 or key_count == 0:
        raise ValueError("attention must have non-empty rows and columns")
    distances = (column_positions[None, :] - row_positions[:, None]).abs()
    # This deliberately follows the review's registered +/-64 definition.
    local = distances <= LOCAL_RADIUS
    far_valid = ~local
    far_count = min(FAR_TOP_K, int(far_valid.sum(dim=-1).min().item()))
    if far_count <= 0:
        raise ValueError("no far-field key is available")
    far_scores = attention.masked_fill(~far_valid, -torch.inf)
    top_values, top_indices = torch.topk(
        far_scores, far_count, dim=-1, largest=True, sorted=True
    )
    selected_positions = column_positions.index_select(0, top_indices.reshape(-1)).reshape(
        query_count, far_count
    )

    entropy = -torch.xlogy(attention, attention).sum(dim=-1)
    normalized_entropy = (
        entropy / math.log(key_count) if key_count > 1 else torch.zeros_like(entropy)
    ).clamp(0.0, 1.0)
    far_mass = top_values.sum(dim=-1).clamp(0.0, 1.0)
    local_mass = attention.masked_fill(~local, 0).sum(dim=-1).clamp(0.0, 1.0)

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if query_count > 1:
        left_cpu = torch.randint(query_count, (PAIR_COUNT,), generator=generator)
        right_cpu = torch.randint(query_count - 1, (PAIR_COUNT,), generator=generator)
        right_cpu += (right_cpu >= left_cpu).to(right_cpu.dtype)
    else:
        left_cpu = torch.zeros(PAIR_COUNT, dtype=torch.long)
        right_cpu = torch.zeros(PAIR_COUNT, dtype=torch.long)
    left_keys = selected_positions.index_select(0, left_cpu.to(attention.device))
    right_keys = selected_positions.index_select(0, right_cpu.to(attention.device))
    intersections = (
        left_keys[:, :, None].eq(right_keys[:, None, :]).any(dim=-1).sum(dim=-1)
    )
    unions = 2 * far_count - intersections
    jaccard = intersections.to(torch.float64) / unions.clamp_min(1)

    union_queries = min(UNION_QUERY_COUNT, query_count)
    sampled_cpu = torch.randperm(query_count, generator=generator)[:union_queries]
    sampled = sampled_cpu.to(attention.device)
    union_size = int(torch.unique(selected_positions.index_select(0, sampled)).numel())
    union_coverage = union_size / (union_queries * far_count)

    def distinct(block_size: int) -> Tensor:
        block_ids = torch.div(selected_positions, block_size, rounding_mode="floor")
        sorted_ids = block_ids.sort(dim=-1).values
        counts = torch.ones(query_count, dtype=torch.long, device=attention.device)
        if far_count > 1:
            counts += sorted_ids[:, 1:].ne(sorted_ids[:, :-1]).sum(dim=-1)
        return counts

    distinct16 = distinct(POSITION_BLOCK_SIZE)
    distinct64 = distinct(BA_BLOCK_SIZE)
    denominator16 = math.ceil(max(0, key_count - 2 * LOCAL_RADIUS) / POSITION_BLOCK_SIZE)
    denominator64 = math.ceil(max(0, key_count - 2 * LOCAL_RADIUS) / BA_BLOCK_SIZE)
    return {
        "effective_rows": int(query_count),
        "effective_columns": int(key_count),
        "far_key_count": int(far_count),
        "normalized_entropy": _distribution(normalized_entropy),
        "far58_mass": _distribution(far_mass),
        "local_window_mass": _distribution(local_mass),
        "far58_pair_jaccard": _distribution(jaccard),
        "far58_union_size": union_size,
        "far58_union_coverage": float(union_coverage),
        "union_sampled_queries": int(union_queries),
        "far58_distinct_blocks": _distribution(distinct16),
        "far58_distinct_blocks_denominator": int(denominator16),
        "far58_distinct_blocks_fraction": _distribution(
            distinct16.to(torch.float64) / max(1, denominator16)
        ),
        "far58_distinct_blocks_bs64": _distribution(distinct64),
        "far58_distinct_blocks_bs64_denominator": int(denominator64),
        "far58_distinct_blocks_bs64_fraction": _distribution(
            distinct64.to(torch.float64) / max(1, denominator64)
        ),
    }


def selection_masked_metrics(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    measurement_positions: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    seed: int = W8_SEED,
) -> dict[str, Any]:
    attention, rows, columns = _masked_attention(
        q, k, v, measurement_positions, key_valid_mask, token_masked
    )
    return selection_masked_metrics_from_attention(
        attention, rows, columns, seed=seed
    )


class ReviewMechanismHook(AttentionReplacementHook):
    """Identity hook that measures selected captured Q/K/V heads in-place."""

    def __init__(
        self,
        *,
        task: str,
        heads_by_layer: Mapping[int, Sequence[int]],
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        super().__init__(layers=heads_by_layer.keys())
        if task not in {"subspace", "selection_masked"}:
            raise ValueError(task)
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
            raise RuntimeError("W8 mechanism hook requires captured Q/K/V")
        if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or q.shape[0] != 1:
            raise RuntimeError("W8 mechanism hook requires batch-one [B,H,L,d] Q/K/V")
        query_heads = int(q.shape[1])
        kv_heads = int(k.shape[1])
        if query_heads % kv_heads:
            raise RuntimeError("query heads are not divisible by KV heads")
        q_per_kv = query_heads // kv_heads
        for head in self.heads_by_layer[layer]:
            sample_key = (layer, head)
            if sample_key not in self.pending:
                continue
            kv_head = head // q_per_kv
            valid = self._head_mask(key_valid_mask, kv_head=kv_head, kv_heads=kv_heads)
            masked = self._head_mask(token_masked, kv_head=kv_head, kv_heads=kv_heads)
            measurement_positions = self.context["measurement_positions"]
            if self.task == "subspace":
                metrics = subspace_metrics(
                    q[0, head],
                    k[0, kv_head],
                    v[0, kv_head],
                    measurement_positions,
                    valid,
                    masked,
                    seed=W8_SEED,
                )
            else:
                metrics = selection_masked_metrics(
                    q[0, head],
                    k[0, kv_head],
                    v[0, kv_head],
                    measurement_positions,
                    valid,
                    masked,
                    seed=_selection_seed(
                        int(self.context["trajectory_index"]),
                        int(self.context["sample_index"]),
                        layer,
                        head,
                    ),
                )
            public_context = {
                key: value
                for key, value in self.context.items()
                if key != "measurement_positions"
            }
            self.callback(
                {
                    **public_context,
                    "layer": layer,
                    "head": head,
                    "kv_head": kv_head,
                    "metrics": metrics,
                }
            )
            self.pending.remove(sample_key)
        return dense_output


def _mechanism_conventions(task: str) -> dict[str, Any]:
    common: dict[str, Any] = {
        "split": "tuning only",
        "teacher_weights": "w7_mechanism._effective_attention using approximators._prepare + _dense_weights",
        "rows": "exact cached sample.measurement_positions: masked generated-suffix positions used by KL",
        "columns": "all valid key positions",
        "aggregation": "head median -> layer median -> document-state median",
        "decision_scope": "exploratory only; the frozen G0-core/S2 decision is not reopened",
    }
    if task == "subspace":
        common.update(
            {
                "configurations": [
                    {"g": group_size, "w": width}
                    for group_size, width in SUBSPACE_CONFIGURATIONS
                ],
                "block_projector": (
                    "for every masked query row, exact local coordinate columns plus "
                    "normalized indicators of nonempty g-wide far-field position blocks"
                ),
                "principal_angles": (
                    "mean cos^2 = trace(V_r P_block(query) V_r^T) divided by the "
                    "smaller subspace dimension, "
                    "then mean over masked query rows"
                ),
                "interpretation_anchor": {
                    "frozen_representative": {
                        "g": 16,
                        "w": 128,
                        "r_block_at_L2048": 248,
                    },
                    "positive_pattern": (
                        "captured_optimal_r_block (captured_optimal(248) for g=16,w=128) "
                        "high and captured_block substantially lower "
                        "directly supports low-rank attention whose subspace is not the positional-block subspace"
                    ),
                    "negative_pattern": (
                        "captured_optimal_r_block close to captured_block means section 7.1(1) "
                        "is wrong and subspace mismatch is not the failure cause"
                    ),
                    "random_control": (
                        "captured_random tests that an arbitrary low-dimensional subspace is insufficient"
                    ),
                },
            }
        )
    else:
        common.update(
            {
                "far_selection": "top 58 attention weights strictly outside the +/-64 local window",
                "local_window": "absolute key/query position distance <=64",
                "position_block_size": POSITION_BLOCK_SIZE,
                "far_position_block_denominator_at_L2048": 120,
                "ba_att_block_size": BA_BLOCK_SIZE,
                "pair_draws": PAIR_COUNT,
                "union_query_draws": UNION_QUERY_COUNT,
            }
        )
    return common


def run_mechanism(args: argparse.Namespace) -> int:
    _require_cuda(args.task)
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/w3_{args.model}_L{SEQUENCE_LENGTH}_D{TUNING_DOCUMENTS}_S{STATES_PER_DOCUMENT}"
    )
    output = args.out or Path(f"phase0/data/w8_{args.task}_{args.model}.json")
    index = _load_index(
        cache_dir,
        model=args.model,
        split="tuning",
        documents=TUNING_DOCUMENTS,
    )
    caches = _lazy_cache(index, cache_dir, label=f"W8 {args.task} cache digest mismatch")
    design = _sample_design(args.model, documents=args.documents)
    fresh = _base_report(
        task=args.task,
        model=args.model,
        arguments={"model": args.model, "documents": args.documents},
        inputs={
            "trajectory_cache": _cache_provenance(
                index, cache_dir, selected=args.documents
            )
        },
        seed={
            "base": W8_SEED,
            "head_selection_seed": W7_SEED,
            "head_selection": "same deterministic W7 random.Random stream and selected heads",
            "selection_sample": "base + trajectory_index*100000 + sample_index*10000 + layer*100 + head",
            "random_subspaces": (
                "base + g*10000 + w*10 + draw; three fixed Gaussian QR draws reused across samples"
            ),
        },
        conventions=_mechanism_conventions(args.task),
    )
    fresh["sample_design"] = design
    fresh["split"] = "tuning"
    fresh["eval_accessed"] = False
    fresh["samples"] = []
    fresh["aggregate"] = aggregate_samples([])
    fresh["execution"] = {
        "expected_samples": int(design["expected_sample_count"]),
        "completed_samples": 0,
        "forward_states": 0,
        "trajectory_cache_peak_resident_payloads": 0,
        "runs": [],
    }
    report = _resume_report(
        output,
        fresh,
        identity_keys=(
            "task",
            "model",
            "confirmatory",
            "purpose",
            "arguments",
            "inputs",
            "seed",
            "conventions",
            "sample_design",
            "split",
            "eval_accessed",
        ),
    )
    expected_samples = int(design["expected_sample_count"])
    samples: list[dict[str, Any]] = list(report.setdefault("samples", []))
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
        raise RuntimeError("W8 partial report contains duplicate mechanism sample keys")
    if report.get("complete") and len(samples) == expected_samples:
        print(f"[W8 {args.task}] already complete: {output}", flush=True)
        return 0

    def preserve(row: dict[str, Any]) -> None:
        key = (
            int(row["trajectory_index"]),
            int(row["sample_index"]),
            int(row["layer"]),
            int(row["head"]),
        )
        if key in completed:
            raise RuntimeError(f"W8 attempted to duplicate mechanism sample {key}")
        samples.append(row)
        samples.sort(
            key=lambda value: (
                int(value["trajectory_index"]),
                int(value["sample_index"]),
                int(value["layer"]),
                int(value["head"]),
            )
        )
        completed.add(key)
        report["samples"] = samples
        report["aggregate"] = aggregate_samples(samples)
        report["execution"]["completed_samples"] = len(samples)
        report["updated_at_utc"] = _utc_now()
        _atomic_json(output, report)
        print(
            f"[W8 {args.task}] {len(samples):04d}/{expected_samples:04d} "
            f"doc={row['trajectory_index']} state={row['sample_index']} "
            f"layer={row['layer']} head={row['head']}",
            flush=True,
        )

    heads_by_layer = {
        int(layer): tuple(int(head) for head in heads)
        for layer, heads in design["heads"]["by_layer"].items()
    }
    adapter = _load_real_adapter(args.model)
    raw_shape = model_shape(adapter, SEQUENCE_LENGTH)
    expected_layout = MODEL_LAYOUTS[args.model]
    for name in ("layers", "attention_heads"):
        if int(raw_shape[name]) != int(expected_layout[name]):
            raise RuntimeError(
                f"loaded {args.model} {name}={raw_shape[name]}, expected {expected_layout[name]}"
            )
    hook = ReviewMechanismHook(
        task=args.task, heads_by_layer=heads_by_layer, callback=preserve
    )
    started = time.perf_counter()
    forwards_this_run = 0
    with _installed(adapter, hook):
        for cache_position in range(args.documents):
            with caches.open(cache_position) as cache:
                states: Tensor = cache.pop("trajectory_states")
                cache.pop("teacher_logits", None)
                sample_rows = list(cache["samples"])
                if len(sample_rows) != STATES_PER_DOCUMENT:
                    raise RuntimeError("cached trajectory does not contain four sampled states")
                trajectory_index = int(cache["trajectory_index"])
                document_id = str(cache["document_id"])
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
                    measurement_positions = sample["measurement_positions"]
                    if int(measurement_positions.numel()) == 0:
                        raise RuntimeError("cached sample has no KL measurement rows")
                    context = {
                        "trajectory_index": trajectory_index,
                        "document_id": document_id,
                        "sample_index": sample_index,
                        "state_index": state_index,
                        "official_step": int(sample["official_step"]),
                        "mask_ratio": float(sample["mask_ratio"]),
                        "measurement_position_count": int(measurement_positions.numel()),
                        "measurement_positions": measurement_positions,
                    }
                    hook.begin_state(context, pending)
                    state = states[state_index : state_index + 1].to(adapter.device)
                    logits = adapter.forward_logits(state, step=state_index)
                    del logits, state
                    forwards_this_run += 1
                    missing = hook.finish_state()
                    if missing:
                        raise RuntimeError(
                            "model forward did not expose requested layer/head samples: "
                            f"{sorted(missing)}"
                        )
                del states, sample_rows
            torch.cuda.empty_cache()

    if len(samples) != expected_samples:
        raise RuntimeError(
            f"W8 completed forwards but preserved {len(samples)}/{expected_samples} samples"
        )
    report["complete"] = True
    report["aggregate"] = aggregate_samples(samples)
    report["updated_at_utc"] = _utc_now()
    report["execution"]["completed_samples"] = len(samples)
    report["execution"]["forward_states"] = int(
        report["execution"].get("forward_states", 0)
    ) + forwards_this_run
    report["execution"]["trajectory_cache_peak_resident_payloads"] = (
        caches.peak_resident_payloads
    )
    report["execution"].setdefault("runs", []).append(
        {
            "finished_at_utc": _utc_now(),
            "forward_states": forwards_this_run,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    _atomic_json(output, report)
    print(f"[W8 {args.task}] complete: {output}", flush=True)
    return 0


def _fidelity(documents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [row for row in documents if row.get("status", "ok") == "ok"]
    if not valid:
        return {}
    finite_nkl = [
        float(row["entropy_normalized_kl_median"])
        for row in valid
        if math.isfinite(float(row["entropy_normalized_kl_median"]))
    ]
    return {
        "aggregation_unit": "document",
        "position_pair_kl_document_median_then_across_documents_median": float(
            statistics.median(float(row["position_pair_kl_median"]) for row in valid)
        ),
        "entropy_normalized_kl_document_median_then_across_documents_median": (
            float(statistics.median(finite_nkl)) if finite_nkl else None
        ),
        "topk_jaccard_document_median": float(
            statistics.median(float(row["topk_jaccard_median"]) for row in valid)
        ),
        "documents_successful": len(valid),
        "documents_failed": len(documents) - len(valid),
    }


def _pool_specifications(
    shape: CMatchShape,
    profiles: Sequence[Any],
) -> list[dict[str, Any]]:
    """Build the frontier plus explicit non-monotone grid, deduplicated by (g,w)."""

    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for width in POOL_WIDTHS:
        solution = solve_fixed_width_hybrid_pool(shape, profiles, width=width, rho=RHO)
        group_size = int(solution.parameters["g"])
        cells[(group_size, width)] = {
            "point_id": f"g_{group_size}_w_{width}",
            "g": group_size,
            "w": width,
            "sources": ["fixed_width_maximum_spent_flops"],
        }
    for width in POOL_DENSE_WIDTHS:
        for group_size in POOL_GROUP_SIZES:
            key = (group_size, width)
            if key in cells:
                cells[key]["sources"].append("explicit_nonmonotone_grid")
            else:
                cells[key] = {
                    "point_id": f"g_{group_size}_w_{width}",
                    "g": group_size,
                    "w": width,
                    "sources": ["explicit_nonmonotone_grid"],
                }
    return [cells[key] for key in sorted(cells, key=lambda value: (value[1], value[0]))]


def run_pool_grid(args: argparse.Namespace) -> int:
    _require_cuda("pool_grid")
    started = time.perf_counter()
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/w3_{args.model}_L{SEQUENCE_LENGTH}_D{TUNING_DOCUMENTS}_S{STATES_PER_DOCUMENT}"
    )
    output = args.out or Path(f"phase0/data/w8_pool_grid_{args.model}.json")
    index = _load_index(
        cache_dir,
        model=args.model,
        split="tuning",
        documents=TUNING_DOCUMENTS,
    )
    caches = _lazy_cache(index, cache_dir, label="W8 pool_grid cache digest mismatch")
    profiles = _profiles(caches)
    fresh = _base_report(
        task="pool_grid",
        model=args.model,
        arguments={
            "model": args.model,
            "documents": TUNING_DOCUMENTS,
            "states_per_document": STATES_PER_DOCUMENT,
            "sequence_length": SEQUENCE_LENGTH,
            "rho": RHO,
            "widths": list(POOL_WIDTHS),
            "dense_grid_widths": list(POOL_DENSE_WIDTHS),
            "dense_grid_group_sizes": list(POOL_GROUP_SIZES),
        },
        inputs={"trajectory_cache": _cache_provenance(index, cache_dir)},
        seed={
            "trajectory": "cached W3 tuning trajectory_seed",
            "pool_routing": "deterministic; no stochastic routing",
        },
        conventions={
            "split": "tuning only; eval is not opened by this command",
            "frontier_solver": (
                "w6 solve_fixed_width_hybrid_pool: among feasible g, maximize spent "
                "C-match FLOPs under cell rho and every-trajectory 1.15 cap"
            ),
            "explicit_grid": "all requested (g,w), including infeasible cells",
            "infeasible_status": "status=infeasible and no forward measurement",
            "fidelity": (
                "W3 position-pair KL / entropy-normalized KL / top-K Jaccard; "
                "within-document median then across-document median"
            ),
            "decision_scope": "exploratory only; the frozen G0-core/S2 decision is not reopened",
        },
    )
    fresh["results"] = []
    fresh["split"] = "tuning"
    fresh["eval_accessed"] = False
    report = _resume_report(output, fresh)
    results: list[dict[str, Any]] = list(report.setdefault("results", []))

    adapter = _load_real_adapter(args.model)
    shape = _shape(adapter)
    specifications = _pool_specifications(shape, profiles)
    report["grid"] = {
        "point_count": len(specifications),
        "points": [
            {key: value for key, value in row.items() if key != "sources"} | {"sources": row["sources"]}
            for row in specifications
        ],
    }
    _atomic_json(output, report)

    for point_index, specification in enumerate(specifications):
        point_id = str(specification["point_id"])
        row = next((value for value in results if value.get("point_id") == point_id), None)
        solution = solve_fixed_width_hybrid_pool(
            shape,
            profiles,
            width=int(specification["w"]),
            group_size=int(specification["g"]),
            rho=RHO,
            cap_multiplier=CAP_MULTIPLIER,
        )
        if row is None:
            row = {
                **specification,
                "solved_parameters": dict(solution.parameters),
                "retained_interactions_per_query": int(
                    interaction_count(
                        "hybrid_pool",
                        shape.length,
                        int(solution.parameters["g"]),
                        local_width=int(solution.parameters["w"]),
                    )
                    // shape.length
                ),
                "cost_audit": _cost_audit(solution),
                "status": "in_progress" if solution.feasible else "infeasible",
                "tuning_fidelity": {},
                "documents": [],
                "failures": [],
            }
            results.append(row)
            report["results"] = results
            _atomic_json(output, report)
        else:
            identity = {
                key: row.get(key)
                for key in ("point_id", "g", "w", "sources", "solved_parameters", "cost_audit")
            }
            expected = {
                "point_id": point_id,
                "g": int(specification["g"]),
                "w": int(specification["w"]),
                "sources": specification["sources"],
                "solved_parameters": dict(solution.parameters),
                "cost_audit": _cost_audit(solution),
            }
            if identity != expected:
                raise RuntimeError(f"pool_grid resume metadata changed for {point_id}")
        if row.get("status") in {"completed", "completed_with_failures", "infeasible"}:
            print(f"[W8 pool_grid] cached {point_id}", flush=True)
            continue
        if not solution.feasible:
            row["status"] = "infeasible"
            row["finished_at_utc"] = _utc_now()
            _atomic_json(output, report)
            continue

        measured = {str(value["document_id"]): value for value in row["documents"]}
        kwargs = {
            "group_size": int(solution.parameters["g"]),
            "window_width": int(solution.parameters["w"]),
        }
        for cache_position in range(len(caches)):
            index_row = caches.index_row(cache_position)
            document_id = str(index_row.get("document_id", cache_position))
            if document_id in measured:
                continue
            document_started = time.perf_counter()
            try:
                with caches.open(cache_position) as cache:
                    document, timing = _measure_document(
                        adapter,
                        cache,
                        member="hybrid_pool",
                        kwargs=kwargs,
                        refresh_period=None,
                    )
                document["status"] = "ok"
                document["timing"] = timing
            except Exception as error:
                document = {
                    "trajectory_index": int(index_row["trajectory_index"]),
                    "document_id": document_id,
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error)[:2000],
                }
                row["failures"].append(dict(document))
                torch.cuda.empty_cache()
            document["elapsed_seconds"] = time.perf_counter() - document_started
            measured[document_id] = document
            row["documents"] = [
                measured[str(value["document_id"])]
                for value in index["trajectories"]
                if str(value["document_id"]) in measured
            ]
            row["documents_preserved"] = len(row["documents"])
            report["updated_at_utc"] = _utc_now()
            report["execution"]["last_document_finished_at_utc"] = _utc_now()
            _atomic_json(output, report)
            print(
                f"[W8 pool_grid] {point_index + 1}/{len(specifications)} {point_id} "
                f"document {cache_position + 1}/{len(caches)}",
                flush=True,
            )
        row["tuning_fidelity"] = _fidelity(row["documents"])
        row["status"] = "completed" if not row["failures"] else "completed_with_failures"
        row["finished_at_utc"] = _utc_now()
        _atomic_json(output, report)

    eligible = [
        row
        for row in results
        if row.get("status") == "completed" and row.get("tuning_fidelity")
    ]
    if not eligible:
        raise RuntimeError("pool_grid produced no fully completed feasible point")
    best = min(
        eligible,
        key=lambda row: (
            float(
                row["tuning_fidelity"][
                    "position_pair_kl_document_median_then_across_documents_median"
                ]
            ),
            int(row["w"]),
            int(row["g"]),
        ),
    )
    report["selection"] = {
        "criterion": (
            "minimum tuning position-pair KL document median then across-document median "
            "among feasible points with all 32 documents successful; ties by (w,g)"
        ),
        "best": {
            "point_id": str(best["point_id"]),
            "g": int(best["g"]),
            "w": int(best["w"]),
            "tuning_fidelity": dict(best["tuning_fidelity"]),
        },
    }
    terminal = {"completed", "completed_with_failures", "infeasible"}
    report["complete"] = len(results) == len(specifications) and all(
        row.get("status") in terminal for row in results
    )
    report["updated_at_utc"] = _utc_now()
    report["execution"].update(
        {
            "finished_at_utc": _utc_now(),
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "trajectory_cache_peak_resident_payloads": caches.peak_resident_payloads,
        }
    )
    _atomic_json(output, report)
    print(f"[W8 pool_grid] complete: {output}", flush=True)
    return 0


def _load_pool_best(path: Path, *, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("task") != "pool_grid" or raw.get("model") != model:
        raise RuntimeError("pool_best_eval input is not the matching W8 pool_grid report")
    if raw.get("confirmatory") is not False or not bool(raw.get("complete")):
        raise RuntimeError("W8 pool_grid report is not a complete exploratory report")
    best = raw.get("selection", {}).get("best")
    if not isinstance(best, Mapping):
        raise RuntimeError("W8 pool_grid report has no selected best point")
    return dict(best), _file_provenance(path)


def _load_eval_references(
    path: Path, *, model: str
) -> tuple[dict[str, dict[str, Mapping[str, Any]]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model") != model or payload.get("split") != "eval":
        raise RuntimeError("frozen eval report model/split mismatch")
    references: dict[str, dict[str, Mapping[str, Any]]] = {}
    for family, label in (("pool", "hybrid_pool"), ("sparse", "hybrid_topk")):
        active = payload.get("active_representatives", {}).get(family)
        if not isinstance(active, Mapping):
            raise RuntimeError(f"frozen eval report has no active {family} representative")
        condition_id = str(active["condition_id"])
        condition = payload.get("conditions", {}).get(condition_id)
        if not isinstance(condition, Mapping) or condition.get("member") != label:
            raise RuntimeError(f"frozen eval {family} condition is inconsistent")
        valid_ids: set[str] | None = None
        attempts = payload.get("family_attempts", {}).get(family, [])
        attempt = next(
            (row for row in attempts if row.get("condition_id") == condition_id), None
        )
        if isinstance(attempt, Mapping):
            trajectories = attempt.get("audit", {}).get("trajectories", [])
            valid_ids = {
                str(row["document_id"])
                for row in trajectories
                if bool(row.get("valid_for_analysis"))
            }
        rows = {
            str(row["document_id"]): row
            for row in condition.get("documents", [])
            if row.get("status") == "ok"
            and (valid_ids is None or str(row["document_id"]) in valid_ids)
        }
        references[label] = rows
    return references, _file_provenance(path)


def paired_eval_values(
    documents: Sequence[Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Preserve per-document values and signed new-minus-reference differences."""

    metrics = (
        "position_pair_kl_median",
        "entropy_normalized_kl_median",
        "topk_jaccard_median",
    )
    output: list[dict[str, Any]] = []
    for document in documents:
        if document.get("status") != "ok":
            continue
        document_id = str(document["document_id"])
        if any(document_id not in references[name] for name in ("hybrid_pool", "hybrid_topk")):
            continue
        best_values = {name: float(document[name]) for name in metrics}
        row: dict[str, Any] = {
            "document_id": document_id,
            "trajectory_index": int(document["trajectory_index"]),
            "best_pool": best_values,
            "references": {},
            "best_minus_reference": {},
        }
        for family in ("hybrid_pool", "hybrid_topk"):
            reference_values = {
                name: float(references[family][document_id][name]) for name in metrics
            }
            row["references"][family] = reference_values
            row["best_minus_reference"][family] = {
                name: best_values[name] - reference_values[name] for name in metrics
            }
        output.append(row)
    return output


def run_pool_best_eval(args: argparse.Namespace) -> int:
    _require_cuda("pool_best_eval")
    started = time.perf_counter()
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/eval_{args.model}_L{SEQUENCE_LENGTH}_D{EVAL_DOCUMENTS}_S{STATES_PER_DOCUMENT}"
    )
    grid_path = args.grid or Path(f"phase0/data/w8_pool_grid_{args.model}.json")
    eval_report_path = args.eval_report or Path(f"phase0/data/eval_{args.model}.json")
    output = args.out or Path(f"phase0/data/w8_pool_best_eval_{args.model}.json")
    best, grid_provenance = _load_pool_best(grid_path, model=args.model)
    references, eval_provenance = _load_eval_references(
        eval_report_path, model=args.model
    )
    index = _load_index(
        cache_dir,
        model=args.model,
        split="eval",
        documents=EVAL_DOCUMENTS,
    )
    caches = _lazy_cache(index, cache_dir, label="W8 pool_best_eval cache digest mismatch")
    profiles = _profiles(caches)
    fresh = _base_report(
        task="pool_best_eval",
        model=args.model,
        arguments={
            "model": args.model,
            "documents": EVAL_DOCUMENTS,
            "states_per_document": STATES_PER_DOCUMENT,
            "sequence_length": SEQUENCE_LENGTH,
            "selected_point": {
                "point_id": str(best["point_id"]),
                "g": int(best["g"]),
                "w": int(best["w"]),
            },
        },
        inputs={
            "trajectory_cache": _cache_provenance(index, cache_dir),
            "pool_grid": grid_provenance,
            "frozen_eval_report": eval_provenance,
        },
        seed={
            "trajectory": "cached W4 eval trajectory_seed",
            "pool_routing": "deterministic; no stochastic routing",
        },
        conventions={
            "split": "eval; this is the only W8 command that accesses the eval cache",
            "scope": "all layers and all query heads, 180 documents x 4 sampled states",
            "metrics": (
                "same W4 representative metrics: position-pair KL median, entropy-normalized "
                "KL median, and top-K Jaccard median"
            ),
            "paired_values": "signed differences are best_pool minus frozen reference",
            "confirmatory_decision": (
                "G0-core non-establishment and scenario S2 are frozen; this exploratory "
                "measurement does not reopen or change that decision"
            ),
        },
    )
    fresh["documents"] = []
    fresh["failures"] = []
    fresh["split"] = "eval"
    fresh["eval_accessed"] = True
    fresh["confirmatory_decision_frozen"] = True
    fresh["g0_core_changed"] = False
    report = _resume_report(output, fresh)
    documents: list[dict[str, Any]] = list(report.setdefault("documents", []))
    measured = {str(row["document_id"]): row for row in documents}

    adapter = _load_real_adapter(args.model)
    shape = _shape(adapter)
    solution = solve_fixed_width_hybrid_pool(
        shape,
        profiles,
        width=int(best["w"]),
        group_size=int(best["g"]),
        rho=RHO,
        cap_multiplier=CAP_MULTIPLIER,
    )
    report["cost_audit"] = _cost_audit(solution)
    report["eval_budget_feasible"] = bool(solution.feasible)
    kwargs = {"group_size": int(best["g"]), "window_width": int(best["w"])}
    hook = W3AccountingHook("hybrid_pool", kwargs, refresh_period=None)
    for cache_position in range(len(caches)):
        index_row = caches.index_row(cache_position)
        document_id = str(index_row.get("document_id", cache_position))
        if document_id in measured:
            continue
        try:
            with caches.open(cache_position) as cache:
                needed_steps = [int(row["official_step"]) for row in cache["samples"]]
                document = _measure_hook_document(
                    adapter, cache, hook=hook, needed_steps=needed_steps
                )
        except Exception as error:
            document = {
                "trajectory_index": int(index_row["trajectory_index"]),
                "document_id": document_id,
                "status": "error",
                "error_type": type(error).__name__,
                "error": str(error)[:2000],
            }
            report.setdefault("failures", []).append(dict(document))
            torch.cuda.empty_cache()
        measured[document_id] = document
        documents = [
            measured[str(value["document_id"])]
            for value in index["trajectories"]
            if str(value["document_id"]) in measured
        ]
        report["documents"] = documents
        report["documents_preserved"] = len(documents)
        report["updated_at_utc"] = _utc_now()
        report["execution"]["last_document_finished_at_utc"] = _utc_now()
        _atomic_json(output, report)
        print(
            f"[W8 pool_best_eval] document {cache_position + 1}/{len(caches)}",
            flush=True,
        )

    report["eval_fidelity"] = _fidelity(documents)
    report["reference_fidelity"] = {
        name: _fidelity(list(rows.values())) for name, rows in references.items()
    }
    report["paired_document_values"] = paired_eval_values(documents, references)
    report["paired_documents"] = len(report["paired_document_values"])
    report["complete"] = len(documents) == EVAL_DOCUMENTS
    report["updated_at_utc"] = _utc_now()
    report["execution"].update(
        {
            "finished_at_utc": _utc_now(),
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "trajectory_cache_peak_resident_payloads": caches.peak_resident_payloads,
        }
    )
    _atomic_json(output, report)
    print(f"[W8 pool_best_eval] complete: {output}", flush=True)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="task", required=True)
    for task in ("subspace", "selection_masked"):
        command = subparsers.add_parser(task)
        command.add_argument("--model", choices=tuple(MODEL_LAYOUTS), required=True)
        command.add_argument("--documents", type=int, default=MECHANISM_DOCUMENTS)
        command.add_argument("--cache-dir", type=Path, default=None)
        command.add_argument("--out", type=Path, default=None)
    grid = subparsers.add_parser("pool_grid")
    grid.add_argument("--model", choices=tuple(MODEL_LAYOUTS), required=True)
    grid.add_argument("--cache-dir", type=Path, default=None)
    grid.add_argument("--out", type=Path, default=None)
    best = subparsers.add_parser("pool_best_eval")
    best.add_argument("--model", choices=tuple(MODEL_LAYOUTS), required=True)
    best.add_argument("--cache-dir", type=Path, default=None)
    best.add_argument("--grid", type=Path, default=None)
    best.add_argument("--eval-report", type=Path, default=None)
    best.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.task in {"subspace", "selection_masked"} and not (
        1 <= int(args.documents) <= MECHANISM_DOCUMENTS
    ):
        parser.error(f"--documents must be in [1,{MECHANISM_DOCUMENTS}]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.task in {"subspace", "selection_masked"}:
        return run_mechanism(args)
    if args.task == "pool_grid":
        return run_pool_grid(args)
    if args.task == "pool_best_eval":
        return run_pool_best_eval(args)
    raise ValueError(args.task)  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
