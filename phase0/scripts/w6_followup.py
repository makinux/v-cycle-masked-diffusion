"""Exploratory W6 follow-up measurements requested by the D2 panel.

This script deliberately imports, rather than edits, the frozen W3/W4
measurement code.  The three commands write independent, resumable reports::

    python phase0/scripts/w6_followup.py nystrom-clamp --model llada
    python phase0/scripts/w6_followup.py pool-frontier --model llada
    python phase0/scripts/w6_followup.py null-sensitivity --model llada

``pool-frontier`` and ``null-sensitivity`` require CUDA/ROCm.  Nyström
diagnostics force the checkpoint onto CPU; ``--synthetic`` is a small
dependency-free verification path used by the unit tests and development
machines that do not contain the real trajectory cache/checkpoint.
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
from typing import Any, Iterator, Mapping, MutableMapping, Sequence

import numpy as np
import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w1_dryrun import model_shape
from phase0.scripts.w3_tuning_grid import (
    _measure_document,
    _profiles,
)
from phase0.scripts.w4_eval import _measure_hook_document
from phase0.src.approximators import (
    APPROXIMATORS,
    _landmark_segments,
    _masked_softmax,
    _prepare,
    _scaled_attention_scores,
    _value_mix,
    dense_attention,
)
from phase0.src.flops import (
    CMatchCostBreakdown,
    CMatchShape,
    CMatchSolution,
    CMatchTrajectory,
    c_match_trajectory_cost,
    dense_c_match_step_flops,
    interaction_count,
)
from phase0.src.hooks import (
    AttentionReplacementHook,
    BatchedHookContext,
    FunctionalAttentionHook,
)
from phase0.src.metrics import null_relative_f, paired_kl_torch
from phase0.src.trajectory_cache import LazyTrajectoryCache, file_sha256


PURPOSE = "exploratory follow-up to the D2 adversarial panel"
RHO = 1.0 / 8.0
CAP_MULTIPLIER = 1.15
T_REF = 128
NYSTROM_SEED = 6_106_041
NULL_SEED_BASE = 6_104_501
NULL_SEED_INDEX = 0
DEFAULT_LANDMARKS = (32, 64, 128)
DEFAULT_POOL_WIDTHS = (251, 228, 197, 64, 32)
REGISTERED_POOL = (16, 128)
POOL_REFERENCES = {
    "llada": {"hybrid_topk": 0.036484, "sliding_window": 0.441915, "registered_pool": 0.678675},
    "dream": {"hybrid_topk": 0.032561, "sliding_window": 0.409125, "registered_pool": 0.313177},
}
NULL_NAMES = ("uniform", "mean_pattern", "random_sparse", "position_shuffle")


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


def _load_index(cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing trajectory cache index: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("trajectories")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"trajectory cache index is incomplete: {path}")
    return payload


def _validate_cache_signature(
    index: Mapping[str, Any],
    *,
    model: str,
    split: str,
    docs: int,
    states_per_doc: int,
    seq_len: int,
) -> None:
    signature = index.get("signature")
    if not isinstance(signature, Mapping):
        raise RuntimeError("trajectory cache index has no signature")
    expected = {
        "model": model,
        "docs": docs,
        "states_per_doc": states_per_doc,
        "sequence_length": seq_len,
        "split": split,
    }
    differences = {
        key: {"expected": value, "actual": signature.get(key)}
        for key, value in expected.items()
        if signature.get(key) != value
    }
    if differences:
        raise RuntimeError(f"trajectory cache signature mismatch: {differences}")
    if len(index.get("trajectories", ())) != docs:
        raise RuntimeError(
            f"trajectory cache contains {len(index.get('trajectories', ()))}, expected {docs}"
        )


def _lazy_cache(index: Mapping[str, Any], cache_dir: Path, *, label: str) -> LazyTrajectoryCache:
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


def _json_provenance(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "arguments": payload.get("arguments"),
    }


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
        "arguments": dict(arguments),
        "inputs": dict(inputs),
        "seed": seed,
        "CONVENTIONS": dict(conventions),
        "reproducibility": _script_provenance(),
        "execution": {},
    }


def _require_cuda(task: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(f"{task} requires CUDA/ROCm; torch.cuda.is_available() is False")


@contextmanager
def _installed(adapter: Any, hook: Any) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_real_adapter(model_name: str, *, cpu: bool = False) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    kwargs: dict[str, Any] = {}
    if cpu:
        kwargs = {"device_map": "cpu", "torch_dtype": torch.bfloat16}
    if model_name == "llada":
        adapter = LLaDAAdapter(**kwargs).load()
    elif model_name == "dream":
        adapter = DreamAdapter(**kwargs).load()
    else:  # pragma: no cover - argparse prevents this
        raise ValueError(model_name)
    if cpu and torch.device(adapter.device).type != "cpu":
        raise RuntimeError("nystrom-clamp failed to place the checkpoint on CPU")
    return adapter


# ---------------------------------------------------------------------------
# Nyström clamp diagnostic


def _nystrom_components(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None,
    token_masked: Tensor | None,
    *,
    num_landmarks: int,
    pinv_rcond: float,
) -> tuple[Any, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build A, pinv(B), C and mapped V without forming the L-by-L product."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    if x.q.shape[1] != x.k.shape[1]:
        raise ValueError("Nyström diagnostics require self-attention lengths")
    hq, length, d = x.q.shape
    if not 0 < num_landmarks < length:
        raise ValueError("num_landmarks must lie in [1, L-1] for clamp diagnostics")
    mapped_valid = x.valid.index_select(0, x.head_map)
    mapped_k = x.k.index_select(0, x.head_map)
    mapped_v = x.v.index_select(0, x.head_map)
    segments, _, landmark_counts, rolled_rank = _landmark_segments(
        mapped_valid, num_landmarks, 0
    )
    positions = torch.arange(length, device=x.q.device)
    order_keys = torch.where(mapped_valid, rolled_rank, length + positions[None, :])
    compact_order = torch.argsort(order_keys, dim=-1, stable=True)
    ordered_segments = segments.gather(1, compact_order)
    ordered_valid = mapped_valid.gather(1, compact_order)
    ordered_q = x.q.gather(1, compact_order.unsqueeze(-1).expand(-1, -1, d))
    ordered_k = mapped_k.gather(1, compact_order.unsqueeze(-1).expand(-1, -1, d))
    scatter_index = ordered_segments.unsqueeze(-1).expand(-1, -1, d)
    valid_values = ordered_valid.unsqueeze(-1).to(x.q.dtype)
    q_sums = x.q.new_zeros((hq, num_landmarks, d))
    k_sums = x.k.new_zeros((hq, num_landmarks, d))
    q_sums.scatter_add_(1, scatter_index, ordered_q * valid_values)
    k_sums.scatter_add_(1, scatter_index, ordered_k * valid_values)
    segment_counts = x.q.new_zeros((hq, num_landmarks))
    segment_counts.scatter_add_(1, ordered_segments, ordered_valid.to(x.q.dtype))
    denominator = segment_counts.clamp_min(1).unsqueeze(-1)
    q_land = q_sums / denominator
    k_land = k_sums / denominator
    landmark_ids = torch.arange(num_landmarks, device=x.q.device)
    landmark_valid = landmark_ids[None, :] < landmark_counts[:, None]

    a_logits = _scaled_attention_scores(x.q, k_land)
    a = _masked_softmax(a_logits, landmark_valid[:, None, :].expand_as(a_logits))
    b_logits = _scaled_attention_scores(q_land, k_land)
    b_keep = landmark_valid[:, :, None] & landmark_valid[:, None, :]
    b = _masked_softmax(b_logits, b_keep)
    c_logits = _scaled_attention_scores(q_land, mapped_k)
    c_keep = landmark_valid[:, :, None] & mapped_valid[:, None, :]
    c = _masked_softmax(c_logits, c_keep)
    pinv_b = torch.linalg.pinv(b, rtol=pinv_rcond)
    bridge = torch.bmm(a, pinv_b)
    return x, a, pinv_b, c, bridge, mapped_v


def _signed_row_normalize(value: Tensor, row_sum: Tensor) -> Tensor:
    tiny = torch.finfo(value.dtype).tiny
    usable = row_sum.abs() > tiny
    return torch.where(usable, value / row_sum, torch.zeros_like(value))


def _unclamped_right_from_components(
    a: Tensor, pinv_b: Tensor, c: Tensor, mapped_v: Tensor
) -> tuple[Tensor, Tensor]:
    """Evaluate A·(pinv(B)·(C·V)) and its row sum without an L² tensor."""

    # The small contractions use fp32, as do A/B/C in the frozen manual-SDPA
    # path.  The final cast preserves the hook contract's V dtype.
    cv = torch.bmm(c, mapped_v.float())
    numerator = torch.bmm(a, torch.bmm(pinv_b, cv))
    c_one = c.sum(dim=-1, keepdim=True)
    row_sum = torch.bmm(a, torch.bmm(pinv_b, c_one))
    normalized = _signed_row_normalize(numerator, row_sum)
    return normalized.to(mapped_v.dtype), row_sum


def nystrom_variant_output(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_landmarks: int,
    variant: str,
    pinv_rcond: float = 1e-6,
) -> Tensor:
    """Return one diagnostic variant; right-associated mode never forms L²."""

    x, a, pinv_b, c, bridge, mapped_v = _nystrom_components(
        q,
        k,
        v,
        key_valid_mask,
        token_masked,
        num_landmarks=num_landmarks,
        pinv_rcond=pinv_rcond,
    )
    if variant == "unclamped_right":
        output, _ = _unclamped_right_from_components(a, pinv_b, c, mapped_v)
    else:
        raw = torch.bmm(bridge, c)
        if variant == "clamped":
            weights = raw.clamp_min(0)
            row_sum = weights.sum(dim=-1, keepdim=True)
            weights = torch.where(
                row_sum > 0,
                weights / row_sum.clamp_min(torch.finfo(weights.dtype).tiny),
                weights,
            )
        elif variant == "unclamped_left":
            weights = _signed_row_normalize(raw, raw.sum(dim=-1, keepdim=True))
        else:
            raise ValueError(f"unknown Nyström variant: {variant}")
        output = _value_mix(weights, mapped_v)
    return output.squeeze(0) if x.squeeze else output


def nystrom_variants(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_landmarks: int,
    pinv_rcond: float = 1e-6,
) -> dict[str, Any]:
    """Materialize raw once for diagnostics and return all three AV outputs."""

    x, a, pinv_b, c, bridge, mapped_v = _nystrom_components(
        q,
        k,
        v,
        key_valid_mask,
        token_masked,
        num_landmarks=num_landmarks,
        pinv_rcond=pinv_rcond,
    )
    raw = torch.bmm(bridge, c)
    raw_row_sum = raw.sum(dim=-1, keepdim=True)
    clamped_weights = raw.clamp_min(0)
    clamped_sum = clamped_weights.sum(dim=-1, keepdim=True)
    clamped_weights = torch.where(
        clamped_sum > 0,
        clamped_weights
        / clamped_sum.clamp_min(torch.finfo(clamped_weights.dtype).tiny),
        clamped_weights,
    )
    left_weights = _signed_row_normalize(raw, raw_row_sum)
    right_output, right_row_sum = _unclamped_right_from_components(
        a, pinv_b, c, mapped_v
    )
    outputs = {
        "clamped": _value_mix(clamped_weights, mapped_v),
        "unclamped_left": _value_mix(left_weights, mapped_v),
        "unclamped_right": right_output,
    }
    if x.squeeze:
        outputs = {name: value.squeeze(0) for name, value in outputs.items()}
    return {
        "outputs": outputs,
        "raw_negative_count": int((raw < 0).sum().item()),
        "raw_element_count": int(raw.numel()),
        "row_nonpositive_count": int((raw_row_sum <= 0).sum().item()),
        "row_count": int(raw_row_sum.numel()),
        "raw_row_sums": raw_row_sum.detach().float().reshape(-1).cpu(),
        "right_row_sums": right_row_sum.detach().float().reshape(-1).cpu(),
    }


class _NystromAccumulator:
    def __init__(self, landmarks: Sequence[int]) -> None:
        self.cells: dict[int, dict[str, Any]] = {
            int(m): {
                "raw_negative_count": 0,
                "raw_element_count": 0,
                "row_nonpositive_count": 0,
                "row_count": 0,
                "raw_row_sums": [],
                "right_row_sums": [],
                "teacher_square_sum": 0.0,
                "error_square_sum": {name: 0.0 for name in ("clamped", "unclamped_left", "unclamped_right")},
            }
            for m in landmarks
        }

    def observe(self, m: int, dense: Tensor, result: Mapping[str, Any]) -> None:
        cell = self.cells[int(m)]
        for name in (
            "raw_negative_count",
            "raw_element_count",
            "row_nonpositive_count",
            "row_count",
        ):
            cell[name] += int(result[name])
        cell["raw_row_sums"].append(result["raw_row_sums"])
        cell["right_row_sums"].append(result["right_row_sums"])
        teacher = dense.detach().float()
        cell["teacher_square_sum"] += float(teacher.square().sum().item())
        for variant, output in result["outputs"].items():
            difference = output.detach().float() - teacher
            cell["error_square_sum"][variant] += float(difference.square().sum().item())

    def merge(self, other: "_NystromAccumulator") -> None:
        if self.cells.keys() != other.cells.keys():
            raise ValueError("Nyström accumulators use different landmark grids")
        for m, source in other.cells.items():
            target = self.cells[m]
            for name in (
                "raw_negative_count",
                "raw_element_count",
                "row_nonpositive_count",
                "row_count",
            ):
                target[name] += int(source[name])
            target["raw_row_sums"].extend(source["raw_row_sums"])
            target["right_row_sums"].extend(source["right_row_sums"])
            target["teacher_square_sum"] += float(source["teacher_square_sum"])
            for variant, value in source["error_square_sum"].items():
                target["error_square_sum"][variant] += float(value)

    def finalize(self) -> dict[str, dict[str, Any]]:
        finalized: dict[str, dict[str, Any]] = {}
        for m, raw_cell in self.cells.items():
            cell = dict(raw_cell)
            raw_sums = torch.cat(cell.pop("raw_row_sums"))
            right_sums = torch.cat(cell.pop("right_row_sums"))
            denominator = float(cell.pop("teacher_square_sum"))
            errors = cell.pop("error_square_sum")
            relative = {
                name: (
                    math.sqrt(float(value) / denominator)
                    if denominator > 0
                    else (0.0 if value == 0 else None)
                )
                for name, value in errors.items()
            }
            quantiles = torch.quantile(raw_sums, torch.tensor([0.05, 0.5]))
            right_quantiles = torch.quantile(right_sums, torch.tensor([0.05, 0.5]))
            finalized[str(m)] = {
                **cell,
                "raw_negative_fraction": cell["raw_negative_count"] / cell["raw_element_count"],
                "raw_row_sum_nonpositive_fraction": cell["row_nonpositive_count"] / cell["row_count"],
                "raw_row_sum_distribution": {
                    "minimum": float(raw_sums.min().item()),
                    "p05": float(quantiles[0].item()),
                    "p50": float(quantiles[1].item()),
                },
                "right_row_sum_distribution": {
                    "minimum": float(right_sums.min().item()),
                    "p05": float(right_quantiles[0].item()),
                    "p50": float(right_quantiles[1].item()),
                },
                "attention_output_relative_l2": relative,
            }
        return finalized


class NystromDiagnosticHook(AttentionReplacementHook):
    """Observe dense attention and leave the model's output unchanged."""

    def __init__(self, landmarks: Sequence[int], *, pinv_rcond: float = 1e-6) -> None:
        super().__init__()
        self.landmarks = tuple(int(value) for value in landmarks)
        self.pinv_rcond = float(pinv_rcond)
        self.accumulator = _NystromAccumulator(self.landmarks)

    def replace(self, dense_output: Tensor, context: Any, **attention_inputs: Any) -> Tensor:
        raise NotImplementedError("NystromDiagnosticHook uses the batched path")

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
            raise ValueError("Nyström diagnostics require Q/K/V")
        for batch_index in range(dense_output.shape[0]):
            valid = AttentionReplacementHook._batch_input(
                key_valid_mask, batch_index, batch=dense_output.shape[0]
            )
            masked = AttentionReplacementHook._batch_input(
                token_masked, batch_index, batch=dense_output.shape[0]
            )
            for m in self.landmarks:
                result = nystrom_variants(
                    q[batch_index],
                    k[batch_index],
                    v[batch_index],
                    valid,
                    masked,
                    num_landmarks=m,
                    pinv_rcond=self.pinv_rcond,
                )
                self.accumulator.observe(m, dense_output[batch_index], result)
        return dense_output


class NystromVariantHook(AttentionReplacementHook):
    def __init__(self, m: int, variant: str, *, pinv_rcond: float = 1e-6) -> None:
        super().__init__()
        self.m = int(m)
        self.variant = variant
        self.pinv_rcond = float(pinv_rcond)

    def replace(self, dense_output: Tensor, context: Any, **attention_inputs: Any) -> Tensor:
        raise NotImplementedError("NystromVariantHook uses the batched path")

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
            raise ValueError("Nyström replacement requires Q/K/V")
        outputs = []
        for batch_index in range(dense_output.shape[0]):
            outputs.append(
                nystrom_variant_output(
                    q[batch_index],
                    k[batch_index],
                    v[batch_index],
                    AttentionReplacementHook._batch_input(
                        key_valid_mask, batch_index, batch=dense_output.shape[0]
                    ),
                    AttentionReplacementHook._batch_input(
                        token_masked, batch_index, batch=dense_output.shape[0]
                    ),
                    num_landmarks=self.m,
                    variant=self.variant,
                    pinv_rcond=self.pinv_rcond,
                )
            )
        return torch.stack(outputs)


def decide_clamp_required(by_landmark: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    row_threshold = 0.01
    l2_multiplier = 1.5
    row_triggers: list[int] = []
    l2_triggers: list[int] = []
    for label, cell in by_landmark.items():
        if float(cell["raw_row_sum_nonpositive_fraction"]) > row_threshold:
            row_triggers.append(int(label))
        relative = cell["attention_output_relative_l2"]
        clamped = relative["clamped"]
        right = relative["unclamped_right"]
        if clamped is not None and right is not None and float(right) > l2_multiplier * float(clamped):
            l2_triggers.append(int(label))
    return {
        "clamp_required": bool(row_triggers or l2_triggers),
        "criterion": {
            "aggregation": "all measured states, layers, heads, and tokens pooled separately for each m; any m triggers",
            "raw_row_sum_nonpositive_fraction_strictly_greater_than": row_threshold,
            "unclamped_right_relative_l2_strictly_greater_than_clamped_times": l2_multiplier,
        },
        "row_sum_trigger_landmarks": row_triggers,
        "relative_l2_trigger_landmarks": l2_triggers,
    }


def nystrom_right_step_flops(shape: CMatchShape, m: int) -> dict[str, float]:
    """Analytic all-layer cost for one right-associated replacement step."""

    l, hq, d, layers = shape.length, shape.query_heads, shape.head_dim, shape.layers
    m = max(1, min(int(m), l))
    if m >= l:
        dense = dense_c_match_step_flops(shape)
        return {
            "qk_and_softmax": dense,
            "right_associated_av": 0.0,
            "right_associated_row_normalization": 0.0,
            "landmarks_bridge_and_pinv": 0.0,
            "total": dense,
            "dense": dense,
            "ratio": 1.0,
        }
    small_edges = hq * (2 * l * m + m * m)
    qk_and_softmax = layers * (2 * d + 5) * small_edges
    right_av = layers * 2 * d * small_edges
    # C@1, pinv(B)@(C@1), A@..., and the final L*d row division.
    row_normalization = layers * hq * (4 * l * m + 2 * m * m + l * d)
    preprocessing = layers * hq * (2 * d * l + 4 * l * m * m + 8 * m**3)
    total = qk_and_softmax + right_av + row_normalization + preprocessing
    dense = dense_c_match_step_flops(shape)
    return {
        "qk_and_softmax": float(qk_and_softmax),
        "right_associated_av": float(right_av),
        "right_associated_row_normalization": float(row_normalization),
        "landmarks_bridge_and_pinv": float(preprocessing),
        "total": float(total),
        "dense": float(dense),
        "ratio": float(total / dense),
    }


def nystrom_right_cost_audit(
    shape: CMatchShape,
    trajectories: Sequence[CMatchTrajectory],
    m: int,
    *,
    rho: float = RHO,
    cap_multiplier: float = CAP_MULTIPLIER,
) -> dict[str, Any]:
    step = nystrom_right_step_flops(shape, m)
    dense_totals = [float(step["dense"] * item.steps) for item in trajectories]
    approximate = [float(step["total"] * item.steps) for item in trajectories]
    total_ratio = sum(approximate) / sum(dense_totals)
    caps = [
        value <= cap_multiplier * rho * dense + max(1.0, dense) * 1e-12
        for value, dense in zip(approximate, dense_totals, strict=True)
    ]
    return {
        "m": int(m),
        "formula": {
            "small_edges": "hq * (2*L*m + m^2)",
            "qk_and_softmax": "layers * (2*d + 5) * small_edges",
            "right_associated_av": "layers * 2*d * small_edges",
            "row_normalization": "layers * hq * (4*L*m + 2*m^2 + L*d)",
            "landmarks_bridge_and_pinv": "layers * hq * (2*d*L + 4*L*m^2 + 8*m^3)",
            "dense_L2_AV_term_present": False,
        },
        "per_step": step,
        "dense_totals": dense_totals,
        "approximate_totals": approximate,
        "total_ratio": float(total_ratio),
        "rho": float(rho),
        "trajectory_cap_multiplier": float(cap_multiplier),
        "average_constraint_met": bool(total_ratio <= rho + 1e-12),
        "trajectory_within_cap": caps,
        "feasible": bool(total_ratio <= rho + 1e-12 and all(caps)),
    }


def _shape_from_mapping(raw: Mapping[str, Any], seq_len: int) -> CMatchShape:
    heads = int(raw["attention_heads"])
    hidden = int(raw["hidden_size"])
    if hidden % heads:
        raise RuntimeError("hidden size is not divisible by query heads")
    return CMatchShape(
        length=seq_len,
        query_heads=heads,
        kv_heads=int(raw.get("kv_heads", heads)),
        head_dim=hidden // heads,
        layers=int(raw["layers"]),
    )


def _shape_from_frozen_report(model: str, seq_len: int) -> CMatchShape:
    path = Path(f"phase0/data/dryrun_report_{model}.json")
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen model-shape report: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _shape_from_mapping(payload["model_shape"], seq_len)


def _synthetic_nystrom(args: argparse.Namespace) -> tuple[dict[str, Any], list[CMatchTrajectory], CMatchShape]:
    if max(args.landmarks) >= args.synthetic_length:
        raise ValueError("synthetic length must exceed every landmark count")
    aggregate = _NystromAccumulator(args.landmarks)
    state_rows: list[dict[str, Any]] = []
    for state_index in range(args.states):
        seed = NYSTROM_SEED + state_index
        generator = torch.Generator().manual_seed(seed)
        shape = (args.synthetic_heads, args.synthetic_length, args.synthetic_head_dim)
        q = torch.randn(shape, generator=generator)
        k = torch.randn(shape, generator=generator)
        v = torch.randn(shape, generator=generator)
        dense = dense_attention(q, k, v).output
        local = _NystromAccumulator(args.landmarks)
        for m in args.landmarks:
            result = nystrom_variants(q, k, v, num_landmarks=m, pinv_rcond=args.pinv_rcond)
            aggregate.observe(m, dense, result)
            local.observe(m, dense, result)
        state_rows.append(
            {
                "synthetic_state_index": state_index,
                "seed": seed,
                "measurements": local.finalize(),
            }
        )
    trajectories = (
        CMatchTrajectory(masked=tuple((False,) * args.synthetic_length for _ in range(4))),
    )
    cshape = CMatchShape(
        length=args.synthetic_length,
        query_heads=args.synthetic_heads,
        kv_heads=args.synthetic_heads,
        head_dim=args.synthetic_head_dim,
        layers=1,
    )
    return {"states": state_rows, "aggregate": aggregate.finalize()}, list(trajectories), cshape


def _measure_nystrom_logits(
    adapter: Any,
    state: Tensor,
    sample: Mapping[str, Any],
    teacher_cpu: Tensor,
    *,
    landmarks: Sequence[int],
    pinv_rcond: float,
) -> dict[str, Any]:
    device = torch.device(adapter.device)
    positions = sample["measurement_positions"].to(device)
    result: dict[str, Any] = {}
    for m in landmarks:
        result[str(m)] = {}
        for variant in ("clamped", "unclamped_left", "unclamped_right"):
            hook = NystromVariantHook(m, variant, pinv_rcond=pinv_rcond)
            with _installed(adapter, hook):
                logits = adapter.forward_logits(state, step=int(sample["state_index"]))
            approximate = logits[0].index_select(0, positions)
            paired_kl = paired_kl_torch(
                teacher_cpu.to(device), approximate, from_logits=True
            )
            result[str(m)][variant] = {
                "position_pair_kl_median": float(paired_kl.median().item()),
                "position_pair_kl": paired_kl.detach().cpu().tolist(),
            }
            del logits, approximate, paired_kl
    return result


def run_nystrom_clamp(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    output = args.out or Path(f"phase0/data/w6_nystrom_clamp_{args.model}.json")
    arguments = {
        "model": args.model,
        "states": args.states,
        "landmarks": list(args.landmarks),
        "pinv_rcond": args.pinv_rcond,
        "seq_len": args.seq_len,
        "docs": args.docs,
        "states_per_doc": args.states_per_doc,
        "synthetic": args.synthetic,
        "logits_kl": args.logits_kl,
    }
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    if args.synthetic:
        measurements, profiles, shape = _synthetic_nystrom(args)
        inputs = {
            "kind": "synthetic",
            "signature": {
                "length": args.synthetic_length,
                "heads": args.synthetic_heads,
                "head_dim": args.synthetic_head_dim,
                "states": args.states,
            },
        }
        selected_states = [
            {"synthetic_state_index": row["synthetic_state_index"], "seed": row["seed"]}
            for row in measurements["states"]
        ]
        logits = {
            "status": "not_measured",
            "reason": "synthetic attention tensors have no model logit head",
        }
    else:
        cache_dir = args.cache_dir or Path(
            f"phase0/data/cache/w3_{args.model}_L{args.seq_len}_D{args.docs}_S{args.states_per_doc}"
        )
        index = _load_index(cache_dir)
        _validate_cache_signature(
            index,
            model=args.model,
            split="tuning",
            docs=args.docs,
            states_per_doc=args.states_per_doc,
            seq_len=args.seq_len,
        )
        caches = _lazy_cache(index, cache_dir, label="W6 tuning cache digest mismatch")
        profiles = list(_profiles(caches))
        selected_payloads = math.ceil(args.states / args.states_per_doc)
        inputs = {
            "trajectory_cache": _cache_provenance(
                index, cache_dir, selected=selected_payloads
            ),
            "frozen_w3_grid": _json_provenance(
                Path(f"phase0/data/w3_grid_{args.model}.json")
            ),
        }
        adapter = _load_real_adapter(args.model, cpu=True)
        shape = _shape_from_mapping(model_shape(adapter, args.seq_len), args.seq_len)
        aggregate = _NystromAccumulator(args.landmarks)
        state_rows = []
        selected_states = []
        logit_rows: list[dict[str, Any]] = []
        remaining = args.states
        for cache_position in range(len(caches)):
            if remaining <= 0:
                break
            with caches.open(cache_position) as cache:
                states: Tensor = cache["trajectory_states"]
                samples = list(cache["samples"])
                teachers = list(cache["teacher_logits"])
                for sample_index, sample in enumerate(samples):
                    if remaining <= 0:
                        break
                    state_index = int(sample["state_index"])
                    state = states[state_index : state_index + 1].to("cpu")
                    hook = NystromDiagnosticHook(args.landmarks, pinv_rcond=args.pinv_rcond)
                    with _installed(adapter, hook):
                        dense_logits = adapter.forward_logits(state, step=state_index)
                    aggregate.merge(hook.accumulator)
                    local_values = hook.accumulator.finalize()
                    state_rows.append(
                        {
                            "trajectory_index": int(cache["trajectory_index"]),
                            "document_id": str(cache["document_id"]),
                            "state_index": state_index,
                            "official_step": int(sample["official_step"]),
                            "measurements": local_values,
                        }
                    )
                    selected_states.append(
                        {
                            "trajectory_index": int(cache["trajectory_index"]),
                            "document_id": str(cache["document_id"]),
                            "state_index": state_index,
                            "official_step": int(sample["official_step"]),
                            "trajectory_seed": int(cache["trajectory_seed"]),
                        }
                    )
                    # Reconstruct sufficient statistics for the across-state
                    # decision from the per-state exact counts and L2 ratios.
                    # The dense denominator differs by state, so a second cheap
                    # diagnostic accumulation cannot be inferred from ratios;
                    # retain weighted state aggregation explicitly below.
                    if args.logits_kl:
                        logit_rows.append(
                            {
                                **selected_states[-1],
                                "measurements": _measure_nystrom_logits(
                                    adapter,
                                    state,
                                    sample,
                                    teachers[sample_index],
                                    landmarks=args.landmarks,
                                    pinv_rcond=args.pinv_rcond,
                                ),
                            }
                        )
                    del dense_logits, state
                    remaining -= 1
        if remaining:
            raise RuntimeError(f"cache exposed only {args.states - remaining} sampled states")
        aggregate_values = aggregate.finalize()
        measurements = {"states": state_rows, "aggregate": aggregate_values}
        if args.logits_kl:
            logit_aggregate: dict[str, dict[str, Any]] = {}
            for m in args.landmarks:
                logit_aggregate[str(m)] = {}
                for variant in ("clamped", "unclamped_left", "unclamped_right"):
                    values = [
                        float(value)
                        for row in logit_rows
                        for value in row["measurements"][str(m)][variant][
                            "position_pair_kl"
                        ]
                    ]
                    logit_aggregate[str(m)][variant] = {
                        "position_pair_kl_median": float(statistics.median(values)),
                        "position_count": len(values),
                    }
            logits = {
                "status": "measured",
                "aggregation": "positions pooled across the four cached states",
                "aggregate": logit_aggregate,
                "states": logit_rows,
            }
        else:
            logits = {
                "status": "not_measured",
                "reason": (
                    "the tuning cache stores token states and teacher logits but not Q/K/V; "
                    "logit-level variants require 36 additional full CPU model forwards; rerun "
                    "with --logits-kl to request them"
                ),
            }

    cost_audits = {
        str(m): nystrom_right_cost_audit(shape, profiles, m) for m in args.landmarks
    }
    report = _base_report(
        task="nystrom-clamp",
        model=args.model,
        arguments=arguments,
        inputs=inputs,
        seed={"base": NYSTROM_SEED, "schedule": "base + synthetic_state_index; real states use cached trajectory seeds"},
        conventions={
            "device": "CPU only; real checkpoints are explicitly loaded with device_map='cpu'",
            "state_selection": "first four sampled tuning states in cache order",
            "raw": "raw = (A @ pinv(B)) @ C before clamp",
            "unclamped_normalization": "signed row normalization; rows with |sum| <= finfo.tiny become zero",
            "relative_l2": "sqrt(sum((approx-dense)^2)/sum(dense^2)) over attention output elements",
            "aggregate_relative_l2": "attention-output elements pooled across all selected states/layers/heads/tokens",
            "right_association": "A @ (pinv(B) @ (C @ V)); row sum A @ (pinv(B) @ (C @ 1)); no L-by-L tensor",
            "decision_scope": "exploratory only; D2 is frozen",
        },
    )
    report["selected_states"] = selected_states
    report["measurements"] = measurements
    report["logits_kl"] = logits
    report["unclamped_right_flops"] = cost_audits
    report["decision"] = decide_clamp_required(measurements["aggregate"])
    report["execution"] = {
        "finished_at_utc": _utc_now(),
        "wall_seconds": time.perf_counter() - started,
        "torch_num_threads": torch.get_num_threads(),
    }
    _atomic_json(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "clamp_required": report["decision"]["clamp_required"],
                "wall_seconds": report["execution"]["wall_seconds"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Pool (g,w) frontier


def solve_fixed_width_hybrid_pool(
    shape: CMatchShape,
    trajectories: Sequence[CMatchTrajectory],
    *,
    width: int,
    group_size: int | None = None,
    rho: float = RHO,
    cap_multiplier: float = CAP_MULTIPLIER,
) -> CMatchSolution:
    """C-match hybrid_pool while holding w fixed.

    When ``group_size`` is omitted, the feasible row with the largest spent
    budget is selected, matching the frozen solver's capacity proxy.  This is
    the maximum-connectivity boundary, not the numerically largest g.
    """

    if not trajectories:
        raise ValueError("at least one trajectory is required")
    if not 1 <= int(width) < shape.length:
        raise ValueError("width must lie in [1,L-1]")
    candidates = (
        (int(group_size),)
        if group_size is not None
        else tuple(range(1, shape.length + 1))
    )
    if any(not 1 <= value <= shape.length for value in candidates):
        raise ValueError("group_size must lie in [1,L]")
    dense_step = dense_c_match_step_flops(shape)
    dense_totals = tuple(dense_step * item.steps for item in trajectories)
    dense_sum = sum(dense_totals)
    evaluated = []
    one_step = CMatchTrajectory(masked=((False,) * shape.length,))
    for g in candidates:
        per_step = c_match_trajectory_cost(
            "hybrid_pool", {"g": g, "w": int(width)}, shape, one_step
        )
        breakdowns = tuple(
            CMatchCostBreakdown(
                application=per_step.application * trajectory.steps,
                every_step=per_step.every_step * trajectory.steps,
                refresh_amortized=0.0,
                trajectory_invariant=0.0,
            )
            for trajectory in trajectories
        )
        totals = tuple(item.total for item in breakdowns)
        ratio = sum(totals) / dense_sum
        caps = tuple(
            approximate <= cap_multiplier * rho * dense + max(1.0, dense) * 1e-12
            for approximate, dense in zip(totals, dense_totals, strict=True)
        )
        evaluated.append((ratio <= rho + 1e-12 and all(caps), sum(totals), g, breakdowns, totals, caps))
    feasible_rows = [row for row in evaluated if row[0]]
    if feasible_rows:
        chosen = max(feasible_rows, key=lambda row: (row[1], row[2]))
        reason = None
    else:
        chosen = min(evaluated, key=lambda row: (row[1], row[2]))
        reason = "no fixed-width group size satisfies both cell-total and trajectory-cap constraints"
    feasible, approximate_sum, g, breakdowns, totals, caps = chosen
    ratio = approximate_sum / dense_sum
    return CMatchSolution(
        method="hybrid_pool",
        rho=float(rho),
        refresh_period=None,
        feasible=bool(feasible),
        parameters={"g": int(g), "w": int(width)},
        dense_totals=dense_totals,
        approximate_totals=totals,
        total_ratio=float(ratio),
        average_constraint_met=bool(ratio <= rho + 1e-12),
        trajectory_within_cap=caps,
        cost_breakdowns=breakdowns,
        target_total=float(rho * dense_sum),
        slack=float(rho * dense_sum - approximate_sum),
        reason=reason,
    )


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


def _resume_report(
    output: Path,
    fresh: Mapping[str, Any],
    *,
    identity_keys: Sequence[str] = ("task", "model", "arguments", "inputs"),
) -> dict[str, Any]:
    if not output.is_file():
        return dict(fresh)
    existing = json.loads(output.read_text(encoding="utf-8"))
    for key in identity_keys:
        if existing.get(key) != fresh.get(key):
            raise RuntimeError(f"existing W6 output differs at {key}; choose another --out")
    return existing


def run_pool_frontier(args: argparse.Namespace) -> int:
    _require_cuda("pool-frontier")
    started = time.perf_counter()
    output = args.out or Path(f"phase0/data/w6_pool_frontier_{args.model}.json")
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/w3_{args.model}_L{args.seq_len}_D{args.docs}_S{args.states_per_doc}"
    )
    index = _load_index(cache_dir)
    _validate_cache_signature(
        index,
        model=args.model,
        split="tuning",
        docs=args.docs,
        states_per_doc=args.states_per_doc,
        seq_len=args.seq_len,
    )
    caches = _lazy_cache(index, cache_dir, label="W6 tuning cache digest mismatch")
    profiles = _profiles(caches)
    arguments = {
        "model": args.model,
        "docs": args.docs,
        "states_per_doc": args.states_per_doc,
        "seq_len": args.seq_len,
        "rho": RHO,
        "widths": list(args.widths),
        "registered": {"g": REGISTERED_POOL[0], "w": REGISTERED_POOL[1]},
    }
    fresh = _base_report(
        task="pool-frontier",
        model=args.model,
        arguments=arguments,
        inputs={
            "trajectory_cache": _cache_provenance(index, cache_dir),
            "frozen_w3_grid": _json_provenance(
                Path(f"phase0/data/w3_grid_{args.model}.json")
            ),
        },
        seed={"state_seed": "cached tuning trajectory_seed; no stochastic pool routing"},
        conventions={
            "metric": "W3 teacher-relative position-pair KL -> within-document median -> across-document median",
            "solver": "for fixed w, choose feasible g that maximizes spent C-match FLOPs (maximum-connectivity boundary)",
            "constraint": "cell total <= rho and every trajectory <= 1.15 * B_rho,i",
            "constraint_violation": "not measured and explicitly recorded",
            "decision_scope": "exploratory only; D2 is frozen",
        },
    )
    fresh["results"] = []
    report = _resume_report(output, fresh)
    results: list[dict[str, Any]] = list(report.setdefault("results", []))
    adapter = _load_real_adapter(args.model)
    shape = _shape_from_mapping(model_shape(adapter, args.seq_len), args.seq_len)
    specifications = [
        {"point_id": f"frontier_w_{w}", "w": int(w), "g": None, "kind": "frontier"}
        for w in args.widths
    ] + [
        {
            "point_id": "registered_g_16_w_128",
            "w": REGISTERED_POOL[1],
            "g": REGISTERED_POOL[0],
            "kind": "registered_remeasurement",
        }
    ]

    for point_index, specification in enumerate(specifications):
        point_id = specification["point_id"]
        existing = next((row for row in results if row.get("point_id") == point_id), None)
        if existing is not None and existing.get("status") in {"completed", "completed_with_failures", "constraint_violation"}:
            print(f"[pool-frontier] cached {point_id}", flush=True)
            continue
        if existing is None:
            solution = solve_fixed_width_hybrid_pool(
                shape,
                profiles,
                width=int(specification["w"]),
                group_size=specification["g"],
            )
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
                "cost_audit": solution.as_dict(),
                "status": "in_progress" if solution.feasible else "constraint_violation",
                "documents": [],
                "failures": [],
            }
            results.append(row)
            report["results"] = results
            _atomic_json(output, report)
        else:
            row = existing
            solution = solve_fixed_width_hybrid_pool(
                shape,
                profiles,
                width=int(specification["w"]),
                group_size=specification["g"],
            )
        if not solution.feasible:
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
                measured[str(trajectory_row["document_id"])]
                for trajectory_row in index["trajectories"]
                if str(trajectory_row["document_id"]) in measured
            ]
            row["documents_preserved"] = len(row["documents"])
            report["execution"]["last_document_finished_at_utc"] = _utc_now()
            _atomic_json(output, report)
            print(
                f"[pool-frontier] {point_index + 1}/{len(specifications)} {point_id} "
                f"document {cache_position + 1}/{len(caches)}",
                flush=True,
            )
        row["tuning_fidelity"] = _fidelity(row["documents"])
        row["status"] = "completed" if not row["failures"] else "completed_with_failures"
        row["finished_at_utc"] = _utc_now()
        _atomic_json(output, report)

    reference = POOL_REFERENCES[args.model]
    completed = [
        row
        for row in results
        if row.get("status") == "completed" and row.get("tuning_fidelity")
    ]
    below = [
        row["point_id"]
        for row in completed
        if float(row["tuning_fidelity"]["position_pair_kl_document_median_then_across_documents_median"])
        < reference["hybrid_topk"]
    ]
    registered = next((row for row in completed if row["point_id"] == "registered_g_16_w_128"), None)
    report["comparison"] = {
        "references": {
            "hybrid_topk_k58_w128_R16_tuning_kl": reference["hybrid_topk"],
            "sliding_window_w264_tuning_kl": reference["sliding_window"],
            "registered_hybrid_pool_tuning_kl": reference["registered_pool"],
        },
        "points_strictly_below_hybrid_topk": below,
        "pool_defeat_reading_reconsideration": bool(below),
        "criterion": "true iff any measured (g,w) KL is strictly below the model's hybrid_topk reference",
        "registered_remeasurement": (
            None
            if registered is None
            else {
                "observed": registered["tuning_fidelity"]["position_pair_kl_document_median_then_across_documents_median"],
                "expected": reference["registered_pool"],
                "absolute_difference": abs(
                    float(registered["tuning_fidelity"]["position_pair_kl_document_median_then_across_documents_median"])
                    - reference["registered_pool"]
                ),
            }
        ),
    }
    report["execution"].update(
        {
            "finished_at_utc": _utc_now(),
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "trajectory_cache_peak_resident_payloads": caches.peak_resident_payloads,
        }
    )
    _atomic_json(output, report)
    return 0


# ---------------------------------------------------------------------------
# Four-null sensitivity


def _document_metric_map(
    documents: Sequence[Mapping[str, Any]], document_ids: Sequence[str]
) -> dict[str, float]:
    requested = set(document_ids)
    return {
        str(row["document_id"]): float(row["position_pair_kl_median"])
        for row in documents
        if str(row.get("document_id")) in requested
        and row.get("status", "ok") == "ok"
        and math.isfinite(float(row.get("position_pair_kl_median", math.nan)))
    }


def _existing_eval_values(
    eval_report: Mapping[str, Any], document_ids: Sequence[str]
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    conditions = eval_report["conditions"]
    arms: dict[str, dict[str, float]] = {}
    for family in ("pool", "sparse"):
        active = eval_report["active_representatives"].get(family)
        if not isinstance(active, Mapping):
            raise RuntimeError(f"eval report has no active {family} representative")
        condition = conditions[str(active["condition_id"])]
        arms[family] = _document_metric_map(condition["documents"], document_ids)
    random_cells = [
        conditions[key]
        for key in sorted(conditions)
        if str(key).startswith("random_sparse_null:seed_")
    ]
    if len(random_cells) != 5:
        raise RuntimeError("eval report must contain all five random-sparse null seeds")
    per_seed = [_document_metric_map(cell["documents"], document_ids) for cell in random_cells]
    random_sparse = {
        document_id: statistics.fmean(cell[document_id] for cell in per_seed)
        for document_id in document_ids
        if all(document_id in cell for cell in per_seed)
    }
    return arms, random_sparse


def _sign(value: float, *, tolerance: float = 0.0) -> str:
    if value > tolerance:
        return "positive"
    if value < -tolerance:
        return "negative"
    return "zero"


def compute_null_sensitivity(
    document_ids: Sequence[str],
    arms: Mapping[str, Mapping[str, float]],
    nulls: Mapping[str, Mapping[str, float]],
    *,
    minimum_null_kl: float = 1e-6,
    model: str = "llada",
) -> dict[str, Any]:
    if set(nulls) != set(NULL_NAMES):
        raise ValueError(f"nulls must contain exactly {list(NULL_NAMES)}")
    common = [
        document_id
        for document_id in document_ids
        if all(document_id in arms[family] for family in ("pool", "sparse"))
        and all(document_id in nulls[name] for name in NULL_NAMES)
    ]
    if not common:
        raise RuntimeError("no document has complete arm and four-null measurements")
    cells: dict[str, dict[str, Any]] = {}
    for family in ("pool", "sparse"):
        approximation = np.asarray([arms[family][key] for key in common], dtype=np.float64)
        denominator = {
            name: np.asarray([nulls[name][key] for key in common], dtype=np.float64)
            for name in NULL_NAMES
        }
        f_result = null_relative_f(
            approximation, denominator, minimum_null_kl=minimum_null_kl
        )
        cells[family] = {}
        for name in NULL_NAMES:
            finite = f_result.values[name][np.isfinite(f_result.values[name])]
            median_f = float(np.median(finite)) if finite.size else None
            cells[family][name] = {
                "F_document_values": {
                    key: (None if not math.isfinite(float(value)) else float(value))
                    for key, value in zip(common, f_result.values[name], strict=True)
                },
                "F_document_median": median_f,
                "sign": "not_reportable" if median_f is None else _sign(median_f),
                "reportable_all_documents": bool(f_result.reportable[name]),
                "small_null_fraction": float(f_result.small_null_fraction[name]),
                "KL_arm_document_median": float(np.median(approximation)),
                "KL_null_document_median": float(np.median(denominator[name])),
            }
    signs = {
        family: {name: cells[family][name]["sign"] for name in NULL_NAMES}
        for family in ("pool", "sparse")
    }
    sign_consistency = {
        family: len(set(signs[family].values())) == 1 for family in ("pool", "sparse")
    }
    arm_ranking: dict[str, list[str]] = {}
    for name in NULL_NAMES:
        arm_ranking[name] = sorted(
            ("pool", "sparse"),
            key=lambda family: (
                -float(cells[family][name]["F_document_median"]), family
            ),
        )
    null_ranking = {
        family: sorted(
            NULL_NAMES,
            key=lambda name: (
                -float(cells[family][name]["F_document_median"]), name
            ),
        )
        for family in ("pool", "sparse")
    }
    pool_wins = [
        name
        for name in NULL_NAMES
        if float(cells["pool"][name]["F_document_median"]) > 0
    ]
    complete = len(common) == len(document_ids)
    return {
        "aggregation_unit": "document",
        "formula": "F = 1 - KL_arm / KL_null, then document median",
        "minimum_null_kl": minimum_null_kl,
        "documents_requested": len(document_ids),
        "documents_complete": len(common),
        "complete_document_ids": common,
        "cells": cells,
        "cross_null_consistency": {
            "signs": signs,
            "sign_consistent_for_each_arm": sign_consistency,
            "arm_ranking_by_null": arm_ranking,
            "arm_ranking_consistent_across_nulls": len({tuple(value) for value in arm_ranking.values()}) == 1,
            "null_ranking_by_arm": null_ranking,
            "null_ranking_consistent_across_arms": null_ranking["pool"] == null_ranking["sparse"],
        },
        "llada_random_sparse_artifact_rule": {
            "applicable": model == "llada",
            "criterion": "complete 24-document result and pool median F > 0 for at least 3 of 4 nulls",
            "pool_nulls_outperformed": pool_wins,
            "count": len(pool_wins),
            "artifact": (bool(len(pool_wins) >= 3) if model == "llada" and complete else None),
        },
    }


def run_null_sensitivity(args: argparse.Namespace) -> int:
    _require_cuda("null-sensitivity")
    started = time.perf_counter()
    output = args.out or Path(f"phase0/data/w6_null_sensitivity_{args.model}.json")
    cache_dir = args.cache_dir or Path(
        f"phase0/data/cache/eval_{args.model}_L{args.seq_len}_D{args.cache_docs}_S{args.states_per_doc}"
    )
    index = _load_index(cache_dir)
    _validate_cache_signature(
        index,
        model=args.model,
        split="eval",
        docs=args.cache_docs,
        states_per_doc=args.states_per_doc,
        seq_len=args.seq_len,
    )
    if not 1 <= args.documents <= args.cache_docs:
        raise ValueError("--documents must lie in [1,--cache-docs]")
    document_ids = [
        str(row["document_id"]) for row in index["trajectories"][: args.documents]
    ]
    eval_path = args.eval_report or Path(f"phase0/data/eval_{args.model}.json")
    if not eval_path.is_file():
        raise FileNotFoundError(f"missing frozen eval report: {eval_path}")
    eval_report = json.loads(eval_path.read_text(encoding="utf-8"))
    if eval_report.get("model") != args.model:
        raise RuntimeError("frozen eval report model differs")
    arms, random_sparse = _existing_eval_values(eval_report, document_ids)
    caches = _lazy_cache(index, cache_dir, label="W6 eval cache digest mismatch")
    arguments = {
        "model": args.model,
        "documents": args.documents,
        "cache_docs": args.cache_docs,
        "states_per_doc": args.states_per_doc,
        "seq_len": args.seq_len,
        "position_shuffle_seed_index": NULL_SEED_INDEX,
    }
    fresh = _base_report(
        task="null-sensitivity",
        model=args.model,
        arguments=arguments,
        inputs={
            "trajectory_cache": _cache_provenance(index, cache_dir, selected=args.documents),
            "frozen_eval_report": {"path": str(eval_path), "sha256": file_sha256(eval_path)},
        },
        seed={
            "position_shuffle": {
                "base": NULL_SEED_BASE,
                "seed_index": NULL_SEED_INDEX,
                "schedule": "base + 1,000,003*seed_index + trajectory_index",
            },
            "uniform": None,
            "mean_pattern": None,
        },
        conventions={
            "metric": "teacher-relative position-pair KL -> within-document median; F is computed per document then across-document median",
            "random_sparse": "per-document mean KL across the five frozen W4 seed cells",
            "dense_null_accounting": "uniform_null, mean_pattern_null, and position_shuffle_null have no free parameter; I-match solving is not applicable",
            "cache_loading": "LazyTrajectoryCache; at most one trajectory payload resident",
            "position_shuffle_seed": "one seed from the frozen random_sparse_null schedule (seed_index=0)",
            "decision_scope": "exploratory only; D2 is frozen",
        },
    )
    fresh["conditions"] = {}
    report = _resume_report(output, fresh)
    conditions: MutableMapping[str, Any] = report.setdefault("conditions", {})
    adapter = _load_real_adapter(args.model)
    new_nulls = {
        "uniform": "uniform_null",
        "mean_pattern": "mean_pattern_null",
        "position_shuffle": "position_shuffle_null",
    }
    for null_name, approximator_name in new_nulls.items():
        condition = conditions.setdefault(
            null_name,
            {
                "null": null_name,
                "approximator": approximator_name,
                "match": "not_applicable_no_free_parameter",
                "documents": [],
                "failures": [],
                "status": "in_progress",
            },
        )
        measured = {str(row["document_id"]): row for row in condition["documents"]}
        for cache_position, document_id in enumerate(document_ids):
            if document_id in measured:
                continue
            seed = NULL_SEED_BASE + 1_000_003 * NULL_SEED_INDEX + cache_position
            kwargs = {"seed": seed} if null_name == "position_shuffle" else {}
            hook = FunctionalAttentionHook(
                APPROXIMATORS[approximator_name], approximator_kwargs=kwargs
            )
            document_started = time.perf_counter()
            try:
                with caches.open(cache_position) as cache:
                    needed = [int(row["official_step"]) for row in cache["samples"]]
                    row = _measure_hook_document(
                        adapter, cache, hook=hook, needed_steps=needed
                    )
                if null_name == "position_shuffle":
                    row["null_seed"] = seed
            except Exception as error:
                row = {
                    "trajectory_index": cache_position,
                    "document_id": document_id,
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error)[:2000],
                }
                condition["failures"].append(dict(row))
                torch.cuda.empty_cache()
            row["elapsed_seconds"] = time.perf_counter() - document_started
            measured[document_id] = row
            condition["documents"] = [
                measured[key] for key in document_ids if key in measured
            ]
            condition["documents_preserved"] = len(condition["documents"])
            report["execution"]["last_document_finished_at_utc"] = _utc_now()
            _atomic_json(output, report)
            print(
                f"[null-sensitivity] {null_name} document {cache_position + 1}/{len(document_ids)}",
                flush=True,
            )
        condition["status"] = (
            "completed" if not condition["failures"] else "completed_with_failures"
        )
        condition["fidelity"] = _fidelity(condition["documents"])
        condition["finished_at_utc"] = _utc_now()
        _atomic_json(output, report)

    nulls = {
        "uniform": _document_metric_map(conditions["uniform"]["documents"], document_ids),
        "mean_pattern": _document_metric_map(conditions["mean_pattern"]["documents"], document_ids),
        "random_sparse": random_sparse,
        "position_shuffle": _document_metric_map(conditions["position_shuffle"]["documents"], document_ids),
    }
    report["existing_arm_KL"] = arms
    report["existing_random_sparse_null_KL"] = random_sparse
    report["sensitivity"] = compute_null_sensitivity(
        document_ids, arms, nulls, model=args.model
    )
    report["execution"].update(
        {
            "finished_at_utc": _utc_now(),
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "trajectory_cache_peak_resident_payloads": caches.peak_resident_payloads,
        }
    )
    _atomic_json(output, report)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="task", required=True)

    nystrom = subparsers.add_parser("nystrom-clamp")
    nystrom.add_argument("--model", choices=("llada", "dream"), required=True)
    nystrom.add_argument("--out", type=Path)
    nystrom.add_argument("--cache-dir", type=Path)
    nystrom.add_argument("--docs", type=int, default=32)
    nystrom.add_argument("--states-per-doc", type=int, default=4)
    nystrom.add_argument("--seq-len", type=int, default=2048)
    nystrom.add_argument("--states", type=int, default=4)
    nystrom.add_argument("--landmarks", type=int, nargs="+", default=list(DEFAULT_LANDMARKS))
    nystrom.add_argument("--pinv-rcond", type=float, default=1e-6)
    nystrom.add_argument("--threads", type=int)
    nystrom.add_argument("--logits-kl", action="store_true")
    nystrom.add_argument("--synthetic", action="store_true")
    nystrom.add_argument("--synthetic-length", type=int, default=160)
    nystrom.add_argument("--synthetic-heads", type=int, default=2)
    nystrom.add_argument("--synthetic-head-dim", type=int, default=16)

    pool = subparsers.add_parser("pool-frontier")
    pool.add_argument("--model", choices=("llada", "dream"), required=True)
    pool.add_argument("--out", type=Path)
    pool.add_argument("--cache-dir", type=Path)
    pool.add_argument("--docs", type=int, default=32)
    pool.add_argument("--states-per-doc", type=int, default=4)
    pool.add_argument("--seq-len", type=int, default=2048)
    pool.add_argument("--widths", type=int, nargs="+", default=list(DEFAULT_POOL_WIDTHS))

    null = subparsers.add_parser("null-sensitivity")
    null.add_argument("--model", choices=("llada", "dream"), required=True)
    null.add_argument("--out", type=Path)
    null.add_argument("--cache-dir", type=Path)
    null.add_argument("--eval-report", type=Path)
    null.add_argument("--documents", type=int, default=24)
    null.add_argument("--cache-docs", type=int, default=180)
    null.add_argument("--states-per-doc", type=int, default=4)
    null.add_argument("--seq-len", type=int, default=2048)
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.task == "nystrom-clamp":
        if args.states <= 0 or any(value <= 0 for value in args.landmarks):
            raise ValueError("states and landmark counts must be positive")
        if args.pinv_rcond <= 0:
            raise ValueError("pinv-rcond must be positive")
        if args.threads is not None and args.threads <= 0:
            raise ValueError("threads must be positive")
    elif args.task == "pool-frontier":
        if any(not 1 <= width < args.seq_len for width in args.widths):
            raise ValueError("all pool widths must lie in [1,L-1]")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    if args.task == "nystrom-clamp":
        return run_nystrom_clamp(args)
    if args.task == "pool-frontier":
        return run_pool_frontier(args)
    if args.task == "null-sensitivity":
        return run_null_sensitivity(args)
    raise AssertionError(args.task)


if __name__ == "__main__":
    raise SystemExit(main())
