"""Protocol-v1.4 W1 representative dry-run and full-grid cost projection.

The command is intentionally a real-model integration script, while the
timing, profiling, metric, and extrapolation functions remain usable with a
small CPU adapter.  The real run uses the already-verified adapter policies;
it does not set any ROCm compatibility environment variables.

Examples (from the repository root on dev187)::

    python phase0/scripts/w1_dryrun.py --model llada
    python phase0/scripts/w1_dryrun.py --model dream --random-ids
    python phase0/scripts/w1_dryrun.py --eval-docs 280 \
        --reproject-from phase0/data/dryrun_report_llada.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.approximators import APPROXIMATORS
from phase0.src.data import verify_manifest
from phase0.src.flops import MatchSolution, solve_i_match
from phase0.src.hooks import (
    AttentionReplacementHook,
    FunctionalAttentionHook,
    HookContext,
    NoOpAttentionHook,
)
from phase0.src.metrics import (
    logits_metric_suite_torch,
    summarize_logits_metric_suite_torch,
)


# ---------------------------------------------------------------------------
# Frozen full-grid plan.  These constants are deliberately visible here so a
# report can be audited without reconstructing multipliers from control flow.

GRID_MODELS = 2  # Protocol v1.4 §1: M-A LLaDA and M-B Dream.
GRID_MASK_RATES = 11  # Protocol v1.4 §2: the preregistered 11-point t grid.
GRID_STATE_TYPES = 2  # Protocol v1.4 §2: S-fwd and S-gen.
GRID_MEMBERS = 9  # Protocol v1.4 §4.1 / task: requested nine-member benchmark.
GRID_BUDGET_POINTS = 4  # Protocol v1.4 §4.2: rho={1/16,1/8,1/4,1/2}.
FULL_LAYER_MODE_WEIGHT = 1.0  # Protocol v1.4 §4.3: all-layer primary mode.
LAYER_BAND_MODE_WEIGHT = 1.3  # Task planning assumption: layer-band overhead.
TUNING_SEQUENCES = 32  # Protocol v1.4 §2: tuning documents per cell.
EVAL_SEQUENCES = 64  # Backward-compatible default; A1/A0R may override by CLI.

PROFILE_SEQUENCES_PER_CELL = 8  # Task / protocol §3 sampled sequences per cell.
MODEL_LAYER_PLAN = {"llada": 32, "dream": 28}  # Protocol-fixed M-A/M-B layer counts.

ROLLOUT_PROMPTS = 128  # Protocol v1.4 §2 holdout rollout prompts.
ROLLOUT_STEPS = 256  # Task full-plan scheduler length.
ROLLOUT_CONDITIONS = 8  # Task full-plan intervention conditions.
PILOT_TRAJECTORIES_PER_MODEL = 32  # Protocol v1.4 §6.1 blinded pilot.
PILOT_STEPS_PER_TRAJECTORY = 128  # Protocol v1.4 §4.2 T_ref.

NOMINAL_GPU_DAYS = (8.0, 14.0)  # Protocol v1.4 §8 nominal execution range.
REESTIMATE_RELATIVE_ERROR = 0.25  # Protocol v1.4 §8 required +/-25% estimate.
OVERAGE_FACTOR = 1.25  # Protocol v1.4 §8 contraction trigger.
DRYRUN_FRACTION = 0.01  # Protocol v1.4 §8 name/target for the representative run.

I_MATCH_RHO = 1.0 / 8.0  # Task: primary I-match point used by this dry-run.
S_FWD_MASK_RATE = 0.75  # Task: representative uniform S-fwd state.
WARMUP_RUNS = 1  # Task: one warmup for every measured item.
MEASURED_RUNS = 3  # Task: three timed repeats for every measured item.
PROFILE_RSVD_RANK = 256  # Protocol §3 structural profiling path.
METRIC_TOP_K = 50  # Timing-only fixed K; capped by the sequence length.

TIER_D_MEMBERS = (
    "mean_pool",
    "mean_pool_mc",
    "nystrom",
    "hybrid_pool",
    "random_projection",
    "sliding_window",
    "topk",
    "ba_att",
    "pulsecol",
)

# A1R phase-separated projection.  The legacy full-grid functions below remain
# callable so frozen A0 JSON can still be reproduced byte-for-formula, while
# new reports use this plan to avoid incorrectly sweeping every member on eval.
ACTIVE_RHOS = (1.0 / 8.0, 1.0 / 4.0)
W3_STATES_PER_DOCUMENT = 4
W3_T_REF = 128
W3_R_GRID = (1, 4, 16)
W3_REFRESH_GRID_MEMBERS = ("ba_att", "hybrid_topk")
W3_DEPLOYABLE_MEMBERS = (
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
EVAL_FROZEN_REPRESENTATIVES = 2  # pool + sparse, never an all-member sweep.
EVAL_RANDOM_SPARSE_SEEDS = 5
EVAL_E7_HEAD_LIMITED_CONDITIONS = 2  # the same two frozen family members.


ASSUMPTIONS = (
    "The measured model's unit prices proxy both models in the standalone per-model report; "
    "run both commands and compare reports before scheduling the final grid.",
    "Teacher logits are produced through a no-op attention hook, cached once per model x "
    "mask-rate x state x sequence cell, and reused across members, budgets, and replacement "
    "modes; both sides therefore use the same materialized-SDPA numerical path.",
    "A layer-band mode adds 1.3 all-layer-forward equivalents to the primary all-layer mode "
    "(combined replacement-mode weight 2.3).",
    "Metrics are evaluated for every hooked-forward equivalent; full-vocabulary reductions "
    "run in fp32 on the logits device and only scalar summaries are transferred to CPU.",
    "Profiling covers 8 sequences for every model x mask-rate x state x layer cell; the "
    "measured one-layer unit price proxies all 60 planned layers.",
    "The rollout plan contains 128 prompts x 256 steps x 8 conditions x 2 models; the pilot "
    "adds 32 trajectories x 128 T_ref steps x 2 models.",
    "The +/-25% interval is applied multiplicatively to serialized elapsed/GPU-occupancy time; "
    "CPU metric work is included because it blocks the single-GPU pipeline.",
    "The 125% contraction trigger is tested against the conservative upper nominal bound "
    "(1.25 x 14 GPU days), not the midpoint of the 8-14 day range.",
    "The task-requested true top-k timing is the removable Tier O/oracle cost in the first "
    "contraction stage; the remaining eight requested members are retained.",
    "Dropping rho endpoints halves grid and rollout condition counts, dropping layer-band mode "
    "changes the mode weight from 2.3 to 1.0, and halving only S-fwd changes two-state work by "
    "a factor of 0.75.",
    "The '1% dry-run' is a representative-cell unit-cost benchmark (rho=1/8, S-fwd t=0.75), "
    "not a claim that --docs divided by every weighted grid count is exactly one percent.",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Runtime knobs; tests may shrink non-CLI dimensions without changing defaults."""

    seq_len: int = 2048
    docs: int = 4
    rollout_steps: int = 8
    rollout_seq_len: int = 256
    warmups: int = WARMUP_RUNS
    repeats: int = MEASURED_RUNS
    profile_rank: int = PROFILE_RSVD_RANK
    metric_top_k: int = METRIC_TOP_K
    members: tuple[str, ...] = TIER_D_MEMBERS

    def validate(self) -> None:
        if self.seq_len <= 0 or self.docs <= 0:
            raise ValueError("seq_len and docs must be positive")
        if self.rollout_steps <= 0 or self.rollout_seq_len < 2:
            raise ValueError("rollout_steps must be positive and rollout_seq_len >= 2")
        if self.warmups < 0 or self.repeats <= 0:
            raise ValueError("warmups must be nonnegative and repeats positive")
        if self.profile_rank <= 0 or self.metric_top_k <= 0:
            raise ValueError("profile_rank and metric_top_k must be positive")
        if not self.members:
            raise ValueError("members must not be empty")
        if len(set(self.members)) != len(self.members):
            raise ValueError("members must not contain duplicates")
        unknown = set(self.members) - set(TIER_D_MEMBERS)
        if unknown:
            raise ValueError(f"unknown dry-run members: {sorted(unknown)}")


@dataclass(frozen=True)
class TimingResult:
    mean_seconds: float
    median_seconds: float
    min_seconds: float
    max_seconds: float
    samples_seconds: tuple[float, ...]
    warmups: int
    repeats: int
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_callable(
    operation: Callable[[], Any],
    *,
    device: torch.device,
    warmups: int = WARMUP_RUNS,
    repeats: int = MEASURED_RUNS,
    divisor: float = 1.0,
    unit: str = "call",
) -> tuple[TimingResult, Any]:
    """Time an operation with explicit synchronization around every run."""

    if warmups < 0 or repeats <= 0 or divisor <= 0:
        raise ValueError("invalid benchmark repetition/divisor")
    last: Any = None
    for _ in range(warmups):
        _synchronize(device)
        last = operation()
        _synchronize(device)
    samples: list[float] = []
    for _ in range(repeats):
        _synchronize(device)
        started = time.perf_counter()
        last = operation()
        _synchronize(device)
        samples.append((time.perf_counter() - started) / divisor)
    values = np.asarray(samples, dtype=np.float64)
    result = TimingResult(
        mean_seconds=float(values.mean()),
        median_seconds=float(np.median(values)),
        min_seconds=float(values.min()),
        max_seconds=float(values.max()),
        samples_seconds=tuple(float(value) for value in values),
        warmups=warmups,
        repeats=repeats,
        unit=unit,
    )
    return result, last


def benchmark_document_rounds(
    operation: Callable[[int], Any],
    *,
    docs: int,
    device: torch.device,
    warmups: int = WARMUP_RUNS,
    repeats: int = MEASURED_RUNS,
) -> tuple[TimingResult, Any]:
    """Time complete document sweeps and report seconds per forward/document."""

    last: Any = None

    def sweep() -> Any:
        nonlocal last
        for index in range(docs):
            last = operation(index)
        return last

    return benchmark_callable(
        sweep,
        device=device,
        warmups=warmups,
        repeats=repeats,
        divisor=float(docs),
        unit="forward",
    )


def _solution_dict(solution: MatchSolution) -> dict[str, Any]:
    return {
        "method": solution.method,
        "parameter": solution.parameter,
        "value": solution.value,
        "parameters": dict(solution.parameters),
        "interactions": solution.interactions,
        "target_interactions": solution.target_interactions,
        "achieved_ratio": solution.achieved_ratio,
        "relative_error": solution.relative_error,
    }


def i_match_configuration(member: str, seq_len: int, rho: float = I_MATCH_RHO) -> tuple[MatchSolution, dict[str, Any]]:
    """Resolve solver output to the concrete approximator keyword names."""

    solution = solve_i_match(member, seq_len, rho)
    value = int(solution.value)
    if member in {"mean_pool", "mean_pool_mc"}:
        kwargs = {"group_size": value}
    elif member == "nystrom":
        kwargs = {"num_landmarks": value}
    elif member == "hybrid_pool":
        kwargs = {
            "group_size": int(solution.parameters["g"]),
            "window_width": int(solution.parameters["w"]),
        }
    elif member == "random_projection":
        kwargs = {"rank": value, "routing": "G-a"}
    elif member == "sliding_window":
        kwargs = {"window_width": value}
    elif member == "topk":
        # ``top_k`` avoids colliding with FunctionalAttentionHook's q/k/v key tensor.
        kwargs = {"top_k": value, "routing": "G-a"}
    elif member == "ba_att":
        kwargs = {
            "block_size": int(solution.parameters["block_size"]),
            "num_blocks": value,
        }
    elif member == "pulsecol":
        # Step one is an official refresh step.  Its dense refresh cost is
        # intentionally visible in the wall-clock price.
        kwargs = {"num_columns": value, "step": 1, "total_steps": 128}
    else:
        raise ValueError(f"unsupported dry-run member: {member}")
    return solution, kwargs


def make_functional_hook(member: str, seq_len: int) -> tuple[FunctionalAttentionHook, MatchSolution, dict[str, Any]]:
    solution, kwargs = i_match_configuration(member, seq_len)
    approximator = APPROXIMATORS[member]
    hook = FunctionalAttentionHook(approximator, approximator_kwargs=kwargs)
    return hook, solution, kwargs


def _as_logits_matrix(logits: Tensor) -> Tensor:
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"metric logits must be [L,V] (or [1,L,V]), got {tuple(logits.shape)}")
    return logits


def metric_suite(
    teacher_logits: Tensor,
    hooked_logits: Tensor,
    *,
    top_k: int = METRIC_TOP_K,
    maximum_chunk_elements: int = 64_000_000,
    null_kls: Mapping[str, Tensor] | None = None,
) -> dict[str, float | int | bool]:
    """Run the complete metric reduction on-device, then copy only scalars.

    The expensive vocabulary-axis log-softmax/KL work is fp32 even for bf16
    model outputs.  Per-position columns, top-K set operations, top-2K tau-b,
    and optional null-relative F remain on the logits device.  The one host
    transfer contains only the final scalar summaries.
    """

    full = _as_logits_matrix(teacher_logits)
    approx = _as_logits_matrix(hooked_logits)
    if full.shape != approx.shape:
        raise ValueError("teacher and hooked logits must have identical shapes")
    length, vocab = full.shape
    k = min(int(top_k), length)
    result = logits_metric_suite_torch(
        full,
        approx,
        top_k=k,
        maximum_chunk_elements=maximum_chunk_elements,
        null_kls=null_kls,
    )
    device_summary = summarize_logits_metric_suite_torch(result)
    names = tuple(device_summary)
    # This is the only metric-data device-to-host transfer: five core scalars,
    # plus twelve scalars when all four optional null cells are supplied.
    host_summary = torch.stack([device_summary[name] for name in names]).detach().cpu()
    host_values = host_summary.tolist()
    summary: dict[str, float | int | bool] = {
        name: (bool(value) if name.endswith("_reportable") else float(value))
        for name, value in zip(names, host_values, strict=True)
    }
    summary.update(
        {
            "top_k": k,
            "positions": length,
            "vocab": vocab,
            "host_transfer_values": host_summary.numel(),
            "host_transfer_bytes": host_summary.numel() * host_summary.element_size(),
        }
    )
    return summary


class _CaptureLayerHook(AttentionReplacementHook):
    """Identity replacement that captures one materialized layer's Q/K/V."""

    def __init__(self, layer: int = 0) -> None:
        super().__init__(layers={layer})
        self.q: list[Tensor] = []
        self.k: list[Tensor] = []
        self.v: list[Tensor] = []

    def replace(self, dense_output: Tensor, context: HookContext, **inputs: Any) -> Tensor:
        del context
        for target, name in ((self.q, "q"), (self.k, "k"), (self.v, "v")):
            value = inputs.get(name)
            if not isinstance(value, Tensor):
                raise RuntimeError("profiling capture did not receive q/k/v tensors")
            target.append(value.detach().clone())
        return dense_output

    def tensors(self, expected_heads: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
        count = len(self.q) if expected_heads is None else expected_heads
        if count <= 0 or min(len(self.q), len(self.k), len(self.v)) < count:
            raise RuntimeError(
                f"captured {len(self.q)} heads, fewer than expected {count}; model may bypass SDPA"
            )
        return tuple(torch.stack(values[:count]) for values in (self.q, self.k, self.v))  # type: ignore[return-value]


def capture_profile_qkv(
    adapter: Any,
    ids: Tensor,
    attention_mask: Tensor | None,
    *,
    expected_heads: int | None,
) -> tuple[Tensor, Tensor, Tensor]:
    capture = _CaptureLayerHook(layer=0)
    handle = adapter.install(adapter.model, capture)
    try:
        adapter.forward_logits(ids, attention_mask=attention_mask)
        _synchronize(torch.device(adapter.device))
    finally:
        adapter.remove(handle)
    return capture.tensors(expected_heads)


def _safe_scalar(value: Tensor) -> float:
    return float(torch.nan_to_num(value.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).cpu())


def profile_attention_layer(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    token_masked: Tensor,
    *,
    rank: int = PROFILE_RSVD_RANK,
    oversampling: int = 10,
) -> dict[str, Any]:
    """Minimal complete-materialization equivalent of protocol §3 statistics."""

    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("profiling q/k/v must share [H,L,D]")
    heads, length, head_dim = q.shape
    masked = torch.as_tensor(token_masked, dtype=torch.bool, device=q.device).reshape(-1)
    if masked.numel() != length:
        raise ValueError("token_masked must have length L")
    clean = ~masked
    q32, k32, v32 = q.float(), k.float(), v.float()
    logits = torch.matmul(q32, k32.transpose(-1, -2)) / math.sqrt(head_dim)
    attention = torch.softmax(logits, dim=-1)

    four_block: dict[str, float] = {}
    for query_name, query_select in (("masked", masked), ("clean", clean)):
        for key_name, key_select in (("masked", masked), ("clean", clean)):
            if bool(query_select.any()) and bool(key_select.any()):
                mass = attention[:, query_select][:, :, key_select].sum(-1).mean()
            else:
                mass = attention.new_zeros(())
            four_block[f"{query_name}_to_{key_name}"] = _safe_scalar(mass)

    positions = torch.arange(length, device=q.device)
    distances = (positions[:, None] - positions[None, :]).abs()
    distance_profile: list[dict[str, float | int]] = []
    lower = 0
    upper = 1
    while lower < length:
        select = (distances >= lower) & (distances <= upper)
        mass = attention.masked_select(select.unsqueeze(0)).sum() / max(1, heads * length)
        distance_profile.append({"lower": lower, "upper": upper, "mean_row_mass": _safe_scalar(mass)})
        lower = upper + 1
        upper = min(length - 1, max(lower, 2 * upper + 1))

    target_rank = min(rank, length)
    sketch_rank = min(length, target_rank + max(0, oversampling))
    if sketch_rank == length:
        singular = torch.linalg.svdvals(attention)[:, :target_rank]
    else:
        omega = torch.randn(
            (heads, length, sketch_rank), dtype=torch.float32, device=q.device
        )
        sketch = torch.matmul(attention, omega)
        basis = torch.linalg.qr(sketch, mode="reduced").Q
        reduced = torch.matmul(basis.transpose(-1, -2), attention)
        singular = torch.linalg.svdvals(reduced)[:, :target_rank]
    singular_sq = singular.square()
    spectral_probability = singular_sq / singular_sq.sum(-1, keepdim=True).clamp_min(1e-30)
    effective_rank = torch.exp(
        -(spectral_probability * spectral_probability.clamp_min(1e-30).log()).sum(-1)
    ).mean()
    participation_rank = (
        singular_sq.sum(-1).square() / singular_sq.square().sum(-1).clamp_min(1e-30)
    ).mean()
    leading_share = (
        singular_sq[:, 0] / attention.square().sum(dim=(-2, -1)).clamp_min(1e-30)
    ).mean()

    low_frequency: dict[str, float] = {}
    for block in (8, 64):
        usable = (length // block) * block
        if usable == 0:
            low_frequency[str(block)] = 1.0
            continue
        trimmed = attention[:, :usable, :usable]
        means = trimmed.reshape(
            heads, usable // block, block, usable // block, block
        ).mean(dim=(2, 4))
        projected_energy = means.square().sum() * (block * block)
        low_frequency[str(block)] = _safe_scalar(
            projected_energy / trimmed.square().sum().clamp_min(1e-30)
        )

    value_norm = torch.linalg.vector_norm(v32, dim=-1)
    attended_value = torch.matmul(attention, v32)
    magnitude_sum = torch.matmul(attention, value_norm.unsqueeze(-1)).squeeze(-1)
    cancellation = (
        torch.linalg.vector_norm(attended_value, dim=-1) / magnitude_sum.clamp_min(1e-30)
    ).mean()
    block = min(64, length)
    usable = (length // block) * block
    value_variance = (
        v32[:, :usable].reshape(heads, usable // block, block, head_dim).var(
            dim=2, correction=0
        ).mean()
        if usable
        else v32.new_zeros(())
    )
    centered_attention = attention - attention.mean(-1, keepdim=True)
    centered_norm = value_norm - value_norm.mean(-1, keepdim=True)
    attention_value_covariance = (
        centered_attention * centered_norm.unsqueeze(-2)
    ).mean(dim=-1).mean()

    return {
        "shape": [heads, length, head_dim],
        "four_block_mass": four_block,
        "distance_profile": distance_profile,
        "rsvd_rank": target_rank,
        "spectral_effective_rank": _safe_scalar(effective_rank),
        "spectral_participation_rank": _safe_scalar(participation_rank),
        "leading_singular_energy_share": _safe_scalar(leading_share),
        "block_low_frequency_energy": low_frequency,
        "first_token_sink_mass": _safe_scalar(attention[..., 0].mean()),
        "masked_key_mass": _safe_scalar(attention[..., masked].sum(-1).mean()),
        "value_block_variance": _safe_scalar(value_variance),
        "value_cancellation_ratio": _safe_scalar(cancellation),
        "attention_value_norm_covariance": _safe_scalar(attention_value_covariance),
    }


def _config_value(config: Any, names: Sequence[str], default: int) -> int:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    return int(default)


def model_shape(adapter: Any, seq_len: int) -> dict[str, int]:
    config = getattr(adapter.model, "config", None)
    if config is None:
        return {"layers": 1, "attention_heads": 1, "hidden_size": 1, "vocab_size": 1, "seq_len": seq_len}
    return {
        "layers": _config_value(config, ("num_hidden_layers", "n_layers"), 1),
        "attention_heads": _config_value(config, ("num_attention_heads", "n_heads"), 1),
        "kv_heads": _config_value(
            config,
            ("num_key_value_heads", "n_kv_heads", "num_attention_heads", "n_heads"),
            1,
        ),
        "hidden_size": _config_value(config, ("hidden_size", "d_model"), 1),
        "vocab_size": _config_value(config, ("vocab_size",), 1),
        "seq_len": seq_len,
    }


def _avoid_mask_token(ids: Tensor, mask_token_id: int) -> Tensor:
    ids = ids.clone()
    ids[ids == mask_token_id] = 0 if mask_token_id != 0 else 1
    return ids


def _random_documents(
    *,
    docs: int,
    seq_len: int,
    vocab_size: int,
    mask_token_id: int,
    device: torch.device,
    seed: int = 1408,
) -> tuple[list[Tensor], list[Tensor], dict[str, Any]]:
    if vocab_size <= 1:
        raise ValueError("vocab_size must exceed one for random IDs")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids_list: list[Tensor] = []
    masks: list[Tensor] = []
    for _ in range(docs):
        ids = torch.randint(0, vocab_size, (1, seq_len), generator=generator)
        ids = _avoid_mask_token(ids, mask_token_id)
        ids_list.append(ids.to(device))
        masks.append(torch.ones((1, seq_len), dtype=torch.long, device=device))
    return ids_list, masks, {"source": "random_ids", "seed": seed, "automatic_fallback": False}


def _corpus_documents(
    adapter: Any,
    *,
    paths: Sequence[Path],
    document_ids: Sequence[str] | None,
    manifest_path: Path,
    docs: int,
    seq_len: int,
    device: torch.device,
) -> tuple[list[Tensor], list[Tensor], dict[str, Any]]:
    tokenizer = adapter.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = tokenizer.bos_token_id
    if pad_id is None:
        pad_id = 0
    ids_list: list[Tensor] = []
    masks: list[Tensor] = []
    selected: list[str] = []
    for path in paths[:docs]:
        text = path.read_text(encoding="utf-8", errors="replace")
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )
        ids = encoded["input_ids"][:, :seq_len]
        attention = encoded.get("attention_mask", torch.ones_like(ids))[:, :seq_len]
        padding = seq_len - ids.shape[-1]
        if padding:
            ids = torch.nn.functional.pad(ids, (0, padding), value=int(pad_id))
            attention = torch.nn.functional.pad(attention, (0, padding), value=0)
        ids_list.append(ids.to(device))
        masks.append(attention.to(device))
        selected.append(str(path))
    if len(ids_list) != docs:
        raise RuntimeError(f"needed {docs} corpus documents, found {len(ids_list)}")
    return ids_list, masks, {
        "source": "corpus",
        "paths": selected,
        "document_ids": list(document_ids or ()),
        "manifest": str(manifest_path),
        "manifest_split": "tuning",
        "automatic_fallback": False,
    }


def load_benchmark_documents(
    adapter: Any,
    config: BenchmarkConfig,
    *,
    random_ids: bool,
    corpus_dir: Path,
) -> tuple[list[Tensor], list[Tensor], dict[str, Any]]:
    shape = model_shape(adapter, config.seq_len)
    manifest_path = corpus_dir.parent / f"manifest_L{config.seq_len}.json"
    document_ids: list[str] = []
    paths: list[Path] = []
    if not random_ids and corpus_dir.is_dir() and manifest_path.is_file():
        manifest = verify_manifest(manifest_path)
        document_ids = [str(value) for value in manifest["splits"].get("tuning", [])[: config.docs]]
        paths = [corpus_dir / f"{document_id.replace(':', '_')}.txt" for document_id in document_ids]
    fallback = not random_ids and (
        len(paths) < config.docs or any(not path.is_file() for path in paths)
    )
    if random_ids or fallback:
        ids, masks, info = _random_documents(
            docs=config.docs,
            seq_len=config.seq_len,
            vocab_size=shape["vocab_size"],
            mask_token_id=int(adapter.mask_token_id),
            device=torch.device(adapter.device),
        )
        info["automatic_fallback"] = fallback
        if fallback:
            info["fallback_reason"] = (
                f"frozen tuning manifest/corpus unavailable for L={config.seq_len} "
                f"under {corpus_dir.parent}"
            )
        return ids, masks, info
    return _corpus_documents(
        adapter,
        paths=paths,
        document_ids=document_ids,
        manifest_path=manifest_path,
        docs=config.docs,
        seq_len=config.seq_len,
        device=torch.device(adapter.device),
    )


def make_s_fwd_states(
    ids_list: Sequence[Tensor],
    attention_masks: Sequence[Tensor],
    *,
    mask_token_id: int,
    mask_rate: float = S_FWD_MASK_RATE,
    seed: int = 750,
) -> tuple[list[Tensor], list[Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    states: list[Tensor] = []
    token_masks: list[Tensor] = []
    for ids, attention in zip(ids_list, attention_masks):
        sampled = torch.rand(ids.shape, generator=generator) < mask_rate
        sampled &= attention.detach().cpu().bool()
        state = ids.clone()
        sampled_device = sampled.to(ids.device)
        state[sampled_device] = int(mask_token_id)
        states.append(state)
        token_masks.append(sampled_device)
    return states, token_masks


def plan_counts(
    *,
    members: int = GRID_MEMBERS,
    budget_points: int = GRID_BUDGET_POINTS,
    layer_mode_weight: float = FULL_LAYER_MODE_WEIGHT + LAYER_BAND_MODE_WEIGHT,
    s_fwd_scale: float = 1.0,
    eval_docs: int = EVAL_SEQUENCES,
) -> dict[str, float]:
    if eval_docs < 0:
        raise ValueError("eval_docs must be non-negative")
    sequences = TUNING_SEQUENCES + eval_docs
    state_weight = 1.0 + s_fwd_scale  # S-gen is protected; only S-fwd may shrink.
    teacher = GRID_MODELS * GRID_MASK_RATES * sequences * state_weight
    per_member_hooked = (
        GRID_MODELS
        * GRID_MASK_RATES
        * sequences
        * state_weight
        * budget_points
        * layer_mode_weight
    )
    profiling = (
        GRID_MASK_RATES
        * sum(MODEL_LAYER_PLAN.values())
        * PROFILE_SEQUENCES_PER_CELL
        * state_weight
    )
    rollout = (
        ROLLOUT_PROMPTS
        * ROLLOUT_STEPS
        * ROLLOUT_CONDITIONS
        * GRID_MODELS
        * (budget_points / GRID_BUDGET_POINTS)
    )
    pilot = PILOT_TRAJECTORIES_PER_MODEL * GRID_MODELS * PILOT_STEPS_PER_TRAJECTORY
    return {
        "teacher_forwards": float(teacher),
        "hooked_forwards_per_member": float(per_member_hooked),
        "hooked_forwards_all_members": float(per_member_hooked * members),
        "metric_pairs": float(per_member_hooked * members),
        "profiling_layers": float(profiling),
        "rollout_steps": float(rollout),
        "pilot_steps": float(pilot),
    }


def extrapolate_gpu_time(
    unit_seconds: Mapping[str, Any],
    *,
    retained_members: Sequence[str] = TIER_D_MEMBERS,
    budget_points: int = GRID_BUDGET_POINTS,
    layer_mode_weight: float = FULL_LAYER_MODE_WEIGHT + LAYER_BAND_MODE_WEIGHT,
    s_fwd_scale: float = 1.0,
    eval_docs: int = EVAL_SEQUENCES,
) -> dict[str, Any]:
    """Multiply serialized unit prices by the frozen plan counts."""

    counts = plan_counts(
        members=len(retained_members),
        budget_points=budget_points,
        layer_mode_weight=layer_mode_weight,
        s_fwd_scale=s_fwd_scale,
        eval_docs=eval_docs,
    )
    hooked_units = unit_seconds["hooked_forward"]
    missing = set(retained_members) - set(hooked_units)
    if missing:
        raise ValueError(f"missing hooked unit prices: {sorted(missing)}")
    seconds = {
        "teacher_forward": float(unit_seconds["teacher_forward"]) * counts["teacher_forwards"],
        "hooked_forward": counts["hooked_forwards_per_member"]
        * sum(float(hooked_units[name]) for name in retained_members),
        "metrics": float(unit_seconds["metrics"]) * counts["metric_pairs"],
        "profiling": float(unit_seconds["profiling_per_layer"]) * counts["profiling_layers"],
        "rollout": float(unit_seconds["rollout_per_step"]) * counts["rollout_steps"],
        "pilot": float(unit_seconds["rollout_per_step"]) * counts["pilot_steps"],
    }
    hours = {name: value / 3600.0 for name, value in seconds.items()}
    total_hours = sum(hours.values())
    total_days = total_hours / 24.0
    return {
        "retained_members": list(retained_members),
        "budget_points": budget_points,
        "layer_mode_weight": layer_mode_weight,
        "s_fwd_scale": s_fwd_scale,
        "eval_docs": eval_docs,
        "plan_counts": counts,
        "component_gpu_hours": hours,
        "total_gpu_hours": total_hours,
        "total_gpu_days": total_days,
        "uncertainty_gpu_days": {
            "minus_25_percent": total_days * (1.0 - REESTIMATE_RELATIVE_ERROR),
            "plus_25_percent": total_days * (1.0 + REESTIMATE_RELATIVE_ERROR),
        },
    }


def build_projection(
    unit_seconds: Mapping[str, Any],
    *,
    retained_members: Sequence[str] = TIER_D_MEMBERS,
    eval_docs: int = EVAL_SEQUENCES,
) -> dict[str, Any]:
    retained_members = tuple(retained_members)
    base = extrapolate_gpu_time(
        unit_seconds,
        retained_members=retained_members,
        eval_docs=eval_docs,
    )
    lower, upper = NOMINAL_GPU_DAYS
    midpoint = (lower + upper) / 2.0
    threshold = OVERAGE_FACTOR * upper
    base["nominal_gpu_days"] = {"lower": lower, "upper": upper, "midpoint": midpoint}
    base["ratio_to_nominal"] = {
        "lower_8_day_bound": base["total_gpu_days"] / lower,
        "midpoint_11_days": base["total_gpu_days"] / midpoint,
        "upper_14_day_bound": base["total_gpu_days"] / upper,
    }
    base["contraction_trigger_gpu_days"] = threshold
    triggered = bool(base["total_gpu_days"] > threshold)
    base["over_125_percent"] = triggered

    stages: list[dict[str, Any]] = []
    if triggered:
        retained = tuple(name for name in retained_members if name != "topk")
        stage_specs = (
            ("drop_tier_o", retained, GRID_BUDGET_POINTS, FULL_LAYER_MODE_WEIGHT + LAYER_BAND_MODE_WEIGHT, 1.0),
            ("drop_rho_endpoints_1_16_and_1_2", retained, 2, FULL_LAYER_MODE_WEIGHT + LAYER_BAND_MODE_WEIGHT, 1.0),
            ("drop_layer_band_mode", retained, 2, FULL_LAYER_MODE_WEIGHT, 1.0),
            ("halve_s_fwd_sequences", retained, 2, FULL_LAYER_MODE_WEIGHT, 0.5),
        )
        previous_days = base["total_gpu_days"]
        for name, members, budgets, mode_weight, s_fwd_scale in stage_specs:
            estimate = extrapolate_gpu_time(
                unit_seconds,
                retained_members=members,
                budget_points=budgets,
                layer_mode_weight=mode_weight,
                s_fwd_scale=s_fwd_scale,
                eval_docs=eval_docs,
            )
            estimate["stage"] = name
            estimate["reduction_from_previous_percent"] = (
                100.0 * (previous_days - estimate["total_gpu_days"]) / previous_days
                if previous_days
                else 0.0
            )
            estimate["under_trigger"] = bool(estimate["total_gpu_days"] <= threshold)
            stages.append(estimate)
            previous_days = estimate["total_gpu_days"]
    return {"base": base, "degradation": {"triggered": triggered, "ordered_stages": stages}}


def phase_plan_counts(
    *,
    eval_docs: int = 280,
    models: int = GRID_MODELS,
    tuning_docs: int = TUNING_SEQUENCES,
    states_per_document: int = W3_STATES_PER_DOCUMENT,
) -> dict[str, Any]:
    """Return the A1R tuning/eval plan without an eval member sweep."""

    if min(eval_docs, models, tuning_docs, states_per_document) < 0:
        raise ValueError("phase plan counts must be non-negative")
    fixed_members = len(W3_DEPLOYABLE_MEMBERS) - len(W3_REFRESH_GRID_MEMBERS)
    configurations_per_model = len(ACTIVE_RHOS) * (
        fixed_members + len(W3_REFRESH_GRID_MEMBERS) * len(W3_R_GRID)
    )
    tuning_states = models * tuning_docs * states_per_document
    eval_cell_states = (
        models
        * GRID_MASK_RATES
        * GRID_STATE_TYPES
        * eval_docs
    )
    representative_conditions = (
        EVAL_FROZEN_REPRESENTATIVES * len(ACTIVE_RHOS)
    )
    eval_conditions = (
        representative_conditions
        + EVAL_RANDOM_SPARSE_SEEDS
        + EVAL_E7_HEAD_LIMITED_CONDITIONS
    )
    return {
        "tuning": {
            "models": models,
            "documents_per_model": tuning_docs,
            "states_per_document": states_per_document,
            "configurations_per_model": configurations_per_model,
            "teacher_forwards": tuning_states,
            "hooked_forwards": tuning_states * configurations_per_model,
            "metric_pairs": tuning_states * configurations_per_model,
            "official_state_generation_forwards": models * tuning_docs * W3_T_REF,
        },
        "eval": {
            "documents": eval_docs,
            "base_cell_states": eval_cell_states,
            "representative_conditions": representative_conditions,
            "random_sparse_null_conditions": EVAL_RANDOM_SPARSE_SEEDS,
            "e7_head_limited_conditions": EVAL_E7_HEAD_LIMITED_CONDITIONS,
            "total_hooked_conditions": eval_conditions,
            "teacher_forwards": eval_cell_states,
            "hooked_forwards": eval_cell_states * eval_conditions,
            "metric_pairs": eval_cell_states * eval_conditions,
        },
    }


def _phase_member_multiplicity() -> dict[str, int]:
    return {
        member: len(ACTIVE_RHOS)
        * (len(W3_R_GRID) if member in W3_REFRESH_GRID_MEMBERS else 1)
        for member in W3_DEPLOYABLE_MEMBERS
    }


def build_phase_projection(
    unit_seconds: Mapping[str, Any],
    *,
    eval_docs: int = 280,
    models: int = GRID_MODELS,
    representative_members: Sequence[str] = ("mean_pool_mc", "ba_att"),
) -> dict[str, Any]:
    """Project tuning and eval as distinct phases under the post-A0 plan."""

    if len(representative_members) != EVAL_FROZEN_REPRESENTATIVES:
        raise ValueError("exactly one pool and one sparse representative are required")
    counts = phase_plan_counts(eval_docs=eval_docs, models=models)
    hooked = unit_seconds["hooked_forward"]

    def member_unit(name: str) -> float:
        proxy = "topk" if name == "hybrid_topk" and name not in hooked else name
        if proxy not in hooked:
            raise ValueError(f"missing hooked unit price for phase member: {name}")
        return float(hooked[proxy])

    tuning_states = float(counts["tuning"]["teacher_forwards"])
    tuning_hook_seconds = tuning_states * sum(
        member_unit(member) * multiplicity
        for member, multiplicity in _phase_member_multiplicity().items()
    )
    tuning_seconds = {
        "official_state_generation": float(unit_seconds["rollout_per_step"])
        * counts["tuning"]["official_state_generation_forwards"],
        "teacher_cache": float(unit_seconds["teacher_forward"])
        * counts["tuning"]["teacher_forwards"],
        "hooked_grid": tuning_hook_seconds,
        "metrics": float(unit_seconds["metrics"]) * counts["tuning"]["metric_pairs"],
        "profiling": float(unit_seconds["profiling_per_layer"])
        * GRID_MASK_RATES
        * sum(MODEL_LAYER_PLAN.values())
        * PROFILE_SEQUENCES_PER_CELL
        * GRID_STATE_TYPES,
    }

    eval_base = float(counts["eval"]["base_cell_states"])
    representative_unit_sum = sum(member_unit(name) for name in representative_members)
    eval_seconds = {
        "teacher_cache": float(unit_seconds["teacher_forward"])
        * counts["eval"]["teacher_forwards"],
        "frozen_representatives": eval_base
        * len(ACTIVE_RHOS)
        * representative_unit_sum,
        "random_sparse_null_5_seed": eval_base
        * EVAL_RANDOM_SPARSE_SEEDS
        * member_unit("sliding_window"),
        "e7_head_limited": eval_base * representative_unit_sum,
        "metrics": float(unit_seconds["metrics"]) * counts["eval"]["metric_pairs"],
        "rollout": float(unit_seconds["rollout_per_step"])
        * ROLLOUT_PROMPTS
        * ROLLOUT_STEPS
        * (
            EVAL_FROZEN_REPRESENTATIVES
            + EVAL_RANDOM_SPARSE_SEEDS
            + EVAL_E7_HEAD_LIMITED_CONDITIONS
        )
        * models,
    }

    def phase_row(seconds: Mapping[str, float]) -> dict[str, Any]:
        component_hours = {name: value / 3600.0 for name, value in seconds.items()}
        total_hours = sum(component_hours.values())
        return {
            "component_gpu_hours": component_hours,
            "total_gpu_hours": total_hours,
            "total_gpu_days": total_hours / 24.0,
        }

    tuning = phase_row(tuning_seconds)
    evaluation = phase_row(eval_seconds)
    total_days = tuning["total_gpu_days"] + evaluation["total_gpu_days"]
    threshold = OVERAGE_FACTOR * NOMINAL_GPU_DAYS[1]
    return {
        "schema_version": 1,
        "plan": (
            "tuning sweeps all deployable members x active rhos x applicable R grid; "
            "eval runs only two frozen family representatives, five random-sparse "
            "null seeds, and the two E7 head-limited representative conditions"
        ),
        "counts": counts,
        "representative_member_price_proxies": list(representative_members),
        "tuning_phase": tuning,
        "eval_phase": evaluation,
        "combined_gpu_days": total_days,
        "uncertainty_gpu_days": {
            "minus_25_percent": total_days * (1 - REESTIMATE_RELATIVE_ERROR),
            "plus_25_percent": total_days * (1 + REESTIMATE_RELATIVE_ERROR),
        },
        "contraction_reassessment": {
            "trigger_gpu_days": threshold,
            "already_applied": ["drop_tier_o", "drop_rho_endpoints_1_16_and_1_2"],
            "additional_contraction_needed": total_days > threshold,
            "next_frozen_order_if_needed": ["drop_layer_band_mode", "halve_s_fwd_sequences"],
        },
    }


def _rollout_once(adapter: Any, model_name: str, config: BenchmarkConfig, prompt: Tensor) -> Any:
    scheduler = adapter.scheduler()
    prompt_length = prompt.shape[-1]
    generation_length = config.rollout_seq_len - prompt_length
    if model_name == "llada":
        return scheduler.generate(
            prompt,
            steps=config.rollout_steps,
            gen_length=generation_length,
            block_length=generation_length,
            temperature=0.0,
            cfg_scale=0.0,
            remasking="low_confidence",
        )
    if model_name == "dream":
        return scheduler.generate(
            prompt,
            max_new_tokens=generation_length,
            steps=config.rollout_steps,
            temperature=0.0,
            alg="entropy",
            alg_temp=0.0,
        )
    raise ValueError(f"unsupported scheduler model: {model_name}")


def run_dryrun(
    adapter: Any,
    *,
    model_name: str,
    config: BenchmarkConfig,
    eval_docs: int = EVAL_SEQUENCES,
    random_ids: bool = False,
    corpus_dir: str | Path = "phase0/data/corpus",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all five benchmark components and return a JSON-safe report."""

    config.validate()
    if eval_docs < 0:
        raise ValueError("eval_docs must be non-negative")
    device = torch.device(adapter.device)
    shape = model_shape(adapter, config.seq_len)
    source_ids, attention_masks, input_info = load_benchmark_documents(
        adapter,
        config,
        random_ids=random_ids,
        corpus_dir=Path(corpus_dir),
    )
    states, token_masks = make_s_fwd_states(
        source_ids,
        attention_masks,
        mask_token_id=int(adapter.mask_token_id),
    )
    # Avoid repeating BaseModelAdapter's defensive all-ones normalization in
    # every timed forward.  Nontrivial padding masks are kept unchanged.
    forward_attention_masks = [
        None if bool(mask.all()) else mask for mask in attention_masks
    ]

    emit = progress or (lambda _message: None)
    emit("no-op teacher forward")
    teacher_handle = adapter.install(adapter.model, NoOpAttentionHook())
    try:
        teacher_timing, teacher_logits = benchmark_document_rounds(
            lambda index: adapter.forward_logits(
                states[index], attention_mask=forward_attention_masks[index]
            ),
            docs=config.docs,
            device=device,
            warmups=config.warmups,
            repeats=config.repeats,
        )
    finally:
        adapter.remove(teacher_handle)

    hooked_timings: dict[str, TimingResult] = {}
    i_match: dict[str, Any] = {}
    hooked_logits: Tensor | None = None
    for member in config.members:
        emit(f"hooked forward: {member}")
        hook, solution, kwargs = make_functional_hook(member, config.seq_len)
        handle = adapter.install(adapter.model, hook)
        try:
            timing, output = benchmark_document_rounds(
                lambda index: adapter.forward_logits(
                    states[index], attention_mask=forward_attention_masks[index]
                ),
                docs=config.docs,
                device=device,
                warmups=config.warmups,
                repeats=config.repeats,
            )
        finally:
            adapter.remove(handle)
        hooked_timings[member] = timing
        hooked_logits = output
        i_match[member] = {**_solution_dict(solution), "approximator_kwargs": kwargs}
    if hooked_logits is None:
        raise RuntimeError("no hooked logits were produced")

    emit("metric suite (on-device fp32 reduction + scalar GPU-to-CPU transfer)")
    metric_timing, metric_values = benchmark_callable(
        lambda: metric_suite(
            teacher_logits,
            hooked_logits,
            top_k=config.metric_top_k,
        ),
        device=device,
        warmups=config.warmups,
        repeats=config.repeats,
        unit="logits_pair",
    )

    emit("capture layer-0 Q/K/V for profiling")
    q, k, v = capture_profile_qkv(
        adapter,
        states[0],
        forward_attention_masks[0],
        expected_heads=shape["attention_heads"],
    )
    emit(f"complete-materialization profile + rSVD(rank={config.profile_rank})")
    profile_timing, profile_values = benchmark_callable(
        lambda: profile_attention_layer(
            q,
            k,
            v,
            token_masks[0][0],
            rank=config.profile_rank,
        ),
        device=device,
        warmups=config.warmups,
        repeats=config.repeats,
        unit="layer",
    )

    prompt_length = config.rollout_seq_len // 2
    prompt = torch.randint(
        0,
        shape["vocab_size"],
        (1, prompt_length),
        device=device,
    )
    prompt = _avoid_mask_token(prompt, int(adapter.mask_token_id))
    emit(f"official scheduler rollout: {config.rollout_steps} steps at L={config.rollout_seq_len}")
    rollout_timing, _ = benchmark_callable(
        lambda: _rollout_once(adapter, model_name, config, prompt),
        device=device,
        warmups=config.warmups,
        repeats=config.repeats,
        divisor=float(config.rollout_steps),
        unit="scheduler_step",
    )

    unit_seconds = {
        "teacher_forward": teacher_timing.mean_seconds,
        "hooked_forward": {
            name: timing.mean_seconds for name, timing in hooked_timings.items()
        },
        "metrics": metric_timing.mean_seconds,
        "profiling_per_layer": profile_timing.mean_seconds,
        "rollout_per_step": rollout_timing.mean_seconds,
    }
    projection = build_projection(
        unit_seconds,
        retained_members=config.members,
        eval_docs=eval_docs,
    )
    try:
        phase_projection: dict[str, Any] = build_phase_projection(
            unit_seconds, eval_docs=eval_docs
        )
    except ValueError as error:
        phase_projection = {
            "unavailable": True,
            "reason": str(error),
            "required_action": "measure all deployable-member unit-price proxies",
        }
    overhead_multipliers = {
        name: timing.mean_seconds / teacher_timing.mean_seconds
        for name, timing in hooked_timings.items()
    }
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "MDLM phase0 v1.4 §8 W1 1% dry-run",
        "model": model_name,
        "arguments": {**asdict(config), "eval_docs": eval_docs},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
            "dtype": str(getattr(adapter, "torch_dtype", next(adapter.model.parameters()).dtype)),
            "cuda_runtime": torch.version.cuda,
            "hip_runtime": getattr(torch.version, "hip", None),
        },
        "input": {
            **input_info,
            "mask_state": "S-fwd",
            "mask_rate": S_FWD_MASK_RATE,
            "documents": config.docs,
        },
        "model_shape": shape,
        "benchmark_method": {
            "dryrun_fraction_target": DRYRUN_FRACTION,
            "warmups": config.warmups,
            "measured_repeats": config.repeats,
            "document_sweep_per_repeat": config.docs,
            "synchronization": "torch.cuda.synchronize before/after each warmup and timed repeat",
        },
        "i_match": i_match,
        "unit_costs_seconds": {
            "teacher_forward": teacher_timing.to_dict(),
            "hooked_forward": {
                name: {
                    **timing.to_dict(),
                    "overhead_multiplier_vs_teacher": overhead_multipliers[name],
                }
                for name, timing in hooked_timings.items()
            },
            "hooked_overhead_multipliers_vs_teacher": overhead_multipliers,
            "metrics_logits_pair": metric_timing.to_dict(),
            "profiling_per_layer": profile_timing.to_dict(),
            "rollout_per_step": rollout_timing.to_dict(),
        },
        "metric_sample": metric_values,
        "profiling_sample": profile_values,
        "full_grid_constants": {
            "models": GRID_MODELS,
            "mask_rates": GRID_MASK_RATES,
            "state_types": GRID_STATE_TYPES,
            "members": GRID_MEMBERS,
            "budget_points": GRID_BUDGET_POINTS,
            "replacement_mode_weights": {
                "all_layers": FULL_LAYER_MODE_WEIGHT,
                "layer_band_addition": LAYER_BAND_MODE_WEIGHT,
            },
            "sequences": {"tuning": TUNING_SEQUENCES, "eval_assumed": eval_docs},
            "profiling": {
                "model_layers": MODEL_LAYER_PLAN,
                "sampled_sequences_per_cell": PROFILE_SEQUENCES_PER_CELL,
            },
            "rollout": {
                "prompts": ROLLOUT_PROMPTS,
                "steps": ROLLOUT_STEPS,
                "conditions": ROLLOUT_CONDITIONS,
                "models": GRID_MODELS,
            },
            "pilot": {
                "trajectories_per_model": PILOT_TRAJECTORIES_PER_MODEL,
                "models": GRID_MODELS,
                "steps_per_trajectory": PILOT_STEPS_PER_TRAJECTORY,
            },
        },
        "ASSUMPTIONS": list(ASSUMPTIONS),
        "projection": projection,
        "phase_projection": phase_projection,
    }


def unit_prices_from_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract serialized mean unit prices without running any measurements."""

    if "unit_prices_seconds" in report:
        prices = report["unit_prices_seconds"]
        return {
            "teacher_forward": float(prices["teacher_forward"]),
            "hooked_forward": {
                str(name): float(value)
                for name, value in prices["hooked_forward"].items()
            },
            "metrics": float(prices["metrics"]),
            "profiling_per_layer": float(prices["profiling_per_layer"]),
            "rollout_per_step": float(prices["rollout_per_step"]),
        }

    costs = report.get("unit_costs_seconds")
    if not isinstance(costs, Mapping):
        raise ValueError("source report has no serialized unit costs")

    def mean_seconds(name: str, value: Any) -> float:
        if not isinstance(value, Mapping) or "mean_seconds" not in value:
            raise ValueError(f"source report unit cost is malformed: {name}")
        result = float(value["mean_seconds"])
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"source report unit cost is invalid: {name}={result}")
        return result

    hooked = costs.get("hooked_forward")
    if not isinstance(hooked, Mapping):
        raise ValueError("source report hooked-forward unit costs are malformed")
    return {
        "teacher_forward": mean_seconds("teacher_forward", costs.get("teacher_forward")),
        "hooked_forward": {
            str(name): mean_seconds(f"hooked_forward.{name}", value)
            for name, value in hooked.items()
        },
        "metrics": mean_seconds("metrics_logits_pair", costs.get("metrics_logits_pair")),
        "profiling_per_layer": mean_seconds(
            "profiling_per_layer", costs.get("profiling_per_layer")
        ),
        "rollout_per_step": mean_seconds(
            "rollout_per_step", costs.get("rollout_per_step")
        ),
    }


def reproject_from_report(
    source_path: str | Path,
    *,
    eval_docs: int = EVAL_SEQUENCES,
) -> dict[str, Any]:
    """Rebuild only the cost projection from an existing measurement JSON."""

    if eval_docs < 0:
        raise ValueError("eval_docs must be non-negative")
    path = Path(source_path)
    source_bytes = path.read_bytes()
    source = json.loads(source_bytes.decode("utf-8"))
    unit_prices = unit_prices_from_report(source)
    source_members = source.get("arguments", {}).get("members")
    if source_members is None:
        source_members = [
            name for name in TIER_D_MEMBERS if name in unit_prices["hooked_forward"]
        ]
    members = tuple(str(name) for name in source_members)
    if not members:
        raise ValueError("source report contains no measured hooked members")

    constants = dict(source.get("full_grid_constants", {}))
    sequences = dict(constants.get("sequences", {}))
    sequences.update({"tuning": TUNING_SEQUENCES, "eval_assumed": eval_docs})
    constants["sequences"] = sequences
    projection = build_projection(
        unit_prices,
        retained_members=members,
        eval_docs=eval_docs,
    )
    try:
        phase_projection: dict[str, Any] = build_phase_projection(
            unit_prices, eval_docs=eval_docs
        )
    except ValueError as error:
        phase_projection = {"unavailable": True, "reason": str(error)}
    stages = {
        stage["stage"]: stage
        for stage in projection["degradation"]["ordered_stages"]
    }
    contracted = stages.get("drop_rho_endpoints_1_16_and_1_2")
    stage_three = stages.get("drop_layer_band_mode")
    stage_four = stages.get("halve_s_fwd_sequences")
    budget_reconfirmation = {
        "trigger_gpu_days": OVERAGE_FACTOR * NOMINAL_GPU_DAYS[1],
        "after_tier_o_and_rho_endpoints_gpu_days": (
            None if contracted is None else contracted["total_gpu_days"]
        ),
        "tier_o_and_rho_endpoints_exceed_trigger": (
            None if contracted is None else not contracted["under_trigger"]
        ),
        "after_drop_layer_band_mode_gpu_days": (
            None if stage_three is None else stage_three["total_gpu_days"]
        ),
        "layer_band_mode_removal_exceeds_trigger": (
            None if stage_three is None else not stage_three["under_trigger"]
        ),
        "after_halving_s_fwd_gpu_days": (
            None if stage_four is None else stage_four["total_gpu_days"]
        ),
    }
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "MDLM phase0 A0R W1 unit-cost reprojection",
        "mode": "reprojection_without_measurement",
        "model": source.get("model"),
        "arguments": {
            "eval_docs": eval_docs,
            "retained_measured_members": list(members),
        },
        "source_report": {
            "path": str(path),
            "file_sha256": sha256(source_bytes).hexdigest(),
            "created_at_utc": source.get("created_at_utc"),
            "schema_version": source.get("schema_version"),
        },
        "unit_prices_seconds": unit_prices,
        "full_grid_constants": constants,
        "ASSUMPTIONS": list(source.get("ASSUMPTIONS", []))
        + [
            "No benchmark was rerun: this report reuses the source JSON mean unit prices "
            "and changes only the eval document count in the frozen extrapolation."
        ],
        "budget_reconfirmation": budget_reconfirmation,
        "phase_contraction_reassessment": phase_projection.get(
            "contraction_reassessment"
        ),
        "projection": projection,
        "phase_projection": phase_projection,
    }


def reproject_phases_from_w3(
    source_path: str | Path,
    w3_path: str | Path,
    *,
    eval_docs: int = 280,
) -> dict[str, Any]:
    """Use observed W3 prices for tuning and the frozen-representative eval."""

    from phase0.src.w3_selection import rank_grid

    source_file = Path(source_path)
    w3_file = Path(w3_path)
    source_bytes = source_file.read_bytes()
    w3_bytes = w3_file.read_bytes()
    source = json.loads(source_bytes.decode("utf-8"))
    grid = json.loads(w3_bytes.decode("utf-8"))
    if grid.get("model") != source.get("model"):
        raise ValueError("W1 source and W3 grid model labels differ")
    ranked = rank_grid(grid)
    primary_rows = [
        ranked["families"][family]["primary"] for family in ("pool", "sparse")
    ]
    result_by_id = {
        str(row["configuration_id"]): row for row in grid.get("results", [])
    }
    selected_results = [result_by_id[row["configuration_id"]] for row in primary_rows]
    unit_prices = unit_prices_from_report(source)

    cache_index: Mapping[str, Any] = {}
    cache_index_path = Path(str(grid.get("state_cache", {}).get("index", "")))
    if cache_index_path.is_file():
        cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
    trajectory_rows = list(cache_index.get("trajectories", []))
    state_elapsed = sum(float(row.get("elapsed_seconds", 0.0)) for row in trajectory_rows)
    teacher_observed = sum(
        float(row.get("teacher_forward_seconds", 0.0)) for row in trajectory_rows
    )
    sampled_states = int(grid.get("execution", {}).get("sampled_state_count", 0))
    if not state_elapsed:
        state_elapsed = float(
            grid.get("execution", {}).get("states_stage_wall_seconds_this_invocation", 0.0)
        )
    if not teacher_observed:
        teacher_observed = float(
            grid.get("execution", {}).get("teacher_forward_seconds_cached", 0.0)
        )
    teacher_unit = (
        teacher_observed / sampled_states
        if teacher_observed > 0 and sampled_states > 0
        else float(unit_prices["teacher_forward"])
    )

    completed_results = [
        row
        for row in grid.get("results", [])
        if row.get("status") in {"completed", "infeasible"}
    ]
    config_elapsed = sum(float(row.get("elapsed_seconds", 0.0)) for row in completed_results)
    observed_tuning_seconds = state_elapsed + config_elapsed
    tuning_components = {
        "official_states_plus_teacher_cache_observed": state_elapsed,
        "configuration_grid_observed": config_elapsed,
    }

    selected_forward_units = []
    selected_metric_units = []
    for row in selected_results:
        timing = row.get("timing", {})
        forward = timing.get("seconds_per_hooked_forward")
        metric = timing.get("seconds_per_metric_pair")
        if forward is None:
            forward = unit_prices["hooked_forward"].get(row["member"])
        if forward is None:
            raise ValueError(f"W3 representative has no forward price: {row['member']}")
        selected_forward_units.append(float(forward))
        if metric is not None:
            selected_metric_units.append(float(metric))
    metric_unit = (
        statistics.fmean(selected_metric_units)
        if selected_metric_units
        else float(unit_prices["metrics"])
    )
    counts = phase_plan_counts(eval_docs=eval_docs, models=1)
    eval_base = float(counts["eval"]["base_cell_states"])
    representative_sum = sum(selected_forward_units)
    null_unit = float(
        unit_prices["hooked_forward"].get(
            "sliding_window", max(selected_forward_units)
        )
    )
    eval_seconds = {
        "teacher_cache": teacher_unit * counts["eval"]["teacher_forwards"],
        "frozen_representatives": eval_base * len(ACTIVE_RHOS) * representative_sum,
        "random_sparse_null_5_seed": eval_base * EVAL_RANDOM_SPARSE_SEEDS * null_unit,
        "e7_head_limited": eval_base * representative_sum,
        "metrics": metric_unit * counts["eval"]["metric_pairs"],
        "rollout": float(unit_prices["rollout_per_step"])
        * ROLLOUT_PROMPTS
        * ROLLOUT_STEPS
        * (
            EVAL_FROZEN_REPRESENTATIVES
            + EVAL_RANDOM_SPARSE_SEEDS
            + EVAL_E7_HEAD_LIMITED_CONDITIONS
        ),
    }
    eval_hours = {name: value / 3600.0 for name, value in eval_seconds.items()}
    eval_total_hours = sum(eval_hours.values())
    tuning_hours = observed_tuning_seconds / 3600.0
    combined_days = (tuning_hours + eval_total_hours) / 24.0
    threshold = OVERAGE_FACTOR * NOMINAL_GPU_DAYS[1]
    phase_projection = {
        "schema_version": 1,
        "pricing": "W3 observed tuning elapsed/unit prices plus W1 fallback units",
        "counts": counts,
        "representatives": [
            {
                "family": family,
                "configuration_id": primary["configuration_id"],
                "member": primary["member"],
                "R": primary["R"],
            }
            for family, primary in zip(("pool", "sparse"), primary_rows, strict=True)
        ],
        "tuning_phase": {
            "component_gpu_hours": {
                name: value / 3600.0 for name, value in tuning_components.items()
            },
            "total_gpu_hours": tuning_hours,
            "total_gpu_days": tuning_hours / 24.0,
            "observed": True,
        },
        "eval_phase": {
            "component_gpu_hours": eval_hours,
            "total_gpu_hours": eval_total_hours,
            "total_gpu_days": eval_total_hours / 24.0,
            "eval_docs": eval_docs,
        },
        "combined_gpu_days": combined_days,
        "uncertainty_gpu_days": {
            "minus_25_percent": combined_days * (1 - REESTIMATE_RELATIVE_ERROR),
            "plus_25_percent": combined_days * (1 + REESTIMATE_RELATIVE_ERROR),
        },
        "contraction_reassessment": {
            "trigger_gpu_days": threshold,
            "already_applied": ["drop_tier_o", "drop_rho_endpoints_1_16_and_1_2"],
            "additional_contraction_needed": combined_days > threshold,
            "next_frozen_order_if_needed": ["drop_layer_band_mode", "halve_s_fwd_sequences"],
        },
    }
    return {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "MDLM phase0 A1R tuning/eval phase-separated reprojection",
        "mode": "phase_reprojection_from_w3",
        "model": grid.get("model"),
        "arguments": {"eval_docs": eval_docs},
        "source_report": {
            "path": str(source_file),
            "sha256": sha256(source_bytes).hexdigest(),
        },
        "w3_grid": {
            "path": str(w3_file),
            "sha256": sha256(w3_bytes).hexdigest(),
        },
        "unit_prices_seconds": unit_prices,
        "phase_projection": phase_projection,
    }


def print_summary(report: Mapping[str, Any]) -> None:
    print(f"\nW1 dry-run: {report['model']} | device={report['environment']['device_name']}")
    print(f"S-fwd t={report['input']['mask_rate']:.2f}, L={report['arguments']['seq_len']}, docs={report['arguments']['docs']}")
    warmups = report["benchmark_method"]["warmups"]
    repeats = report["benchmark_method"]["measured_repeats"]
    print(f"\nUnit prices (warmup {warmups} + measured {repeats})")
    print(f"{'component':<28} {'seconds/unit':>14} {'vs teacher':>12}")
    print("-" * 58)
    costs = report["unit_costs_seconds"]
    print(
        f"{'teacher forward':<28} "
        f"{costs['teacher_forward']['mean_seconds']:>14.6f} {'1.000x':>12}"
    )
    for name, timing in costs["hooked_forward"].items():
        value = timing["mean_seconds"]
        overhead = timing["overhead_multiplier_vs_teacher"]
        print(f"{('hooked ' + name):<28} {value:>14.6f} {f'{overhead:.3f}x':>12}")
    print(f"{'metrics logits pair':<28} {costs['metrics_logits_pair']['mean_seconds']:>14.6f}")
    print(f"{'profiling / layer':<28} {costs['profiling_per_layer']['mean_seconds']:>14.6f}")
    print(f"{'rollout / step':<28} {costs['rollout_per_step']['mean_seconds']:>14.6f}")

    base = report["projection"]["base"]
    print("\nFull-grid projection")
    print(f"{'component':<28} {'GPU hours':>14}")
    print("-" * 44)
    for name, hours in base["component_gpu_hours"].items():
        print(f"{name:<28} {hours:>14.2f}")
    interval = base["uncertainty_gpu_days"]
    print("-" * 44)
    print(f"total: {base['total_gpu_hours']:.2f} GPU h = {base['total_gpu_days']:.2f} GPU days")
    print(
        f"+/-25% interval: {interval['minus_25_percent']:.2f}--"
        f"{interval['plus_25_percent']:.2f} GPU days"
    )
    ratios = base["ratio_to_nominal"]
    print(
        "nominal ratios (8d / 11d / 14d): "
        f"{ratios['lower_8_day_bound']:.2f}x / {ratios['midpoint_11_days']:.2f}x / "
        f"{ratios['upper_14_day_bound']:.2f}x"
    )
    print(
        f"125% trigger (> {base['contraction_trigger_gpu_days']:.2f}d): "
        f"{'YES' if base['over_125_percent'] else 'NO'}"
    )
    stages = report["projection"]["degradation"]["ordered_stages"]
    if stages:
        print("\nProtocol §8 contraction sequence")
        print(f"{'stage':<38} {'GPU days':>10} {'under cap':>10}")
        print("-" * 62)
        for stage in stages:
            print(
                f"{stage['stage']:<38} {stage['total_gpu_days']:>10.2f} "
                f"{str(stage['under_trigger']):>10}"
            )


def print_reprojection_summary(report: Mapping[str, Any]) -> None:
    print(
        f"\nW1 cost reprojection: {report.get('model')} | "
        f"eval_docs={report['arguments']['eval_docs']} | no measurement"
    )
    phase = report.get("phase_projection", {})
    if isinstance(phase, Mapping) and not phase.get("unavailable"):
        print(
            "phase-separated A1R projection: "
            f"tuning={phase['tuning_phase']['total_gpu_days']:.3f}d, "
            f"eval={phase['eval_phase']['total_gpu_days']:.3f}d, "
            f"combined={phase['combined_gpu_days']:.3f}d"
        )
        print(
            "additional contraction needed: "
            f"{phase['contraction_reassessment']['additional_contraction_needed']}"
        )
    base = report["projection"]["base"]
    print(f"legacy all-member-grid comparator: {base['total_gpu_days']:.3f} GPU days")
    stages = report["projection"]["degradation"]["ordered_stages"]
    if stages:
        print(f"{'stage':<38} {'GPU days':>10} {'under 17.5d':>13}")
        print("-" * 65)
        for stage in stages:
            print(
                f"{stage['stage']:<38} {stage['total_gpu_days']:>10.3f} "
                f"{str(stage['under_trigger']):>13}"
            )


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _parse_members(value: str) -> tuple[str, ...]:
    members = tuple(name.strip() for name in value.split(",") if name.strip())
    if not members:
        raise argparse.ArgumentTypeError("--members requires at least one member")
    if len(set(members)) != len(members):
        raise argparse.ArgumentTypeError("--members must not contain duplicates")
    unknown = set(members) - set(TIER_D_MEMBERS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown members {sorted(unknown)}; choose from {list(TIER_D_MEMBERS)}"
        )
    return members


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("llada", "dream"),
        required=False,
        help="required for measurement; optional consistency check for reprojection",
    )
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--docs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument(
        "--members",
        type=_parse_members,
        default=TIER_D_MEMBERS,
        help="comma-separated hooked members to measure (default: all nine)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=MEASURED_RUNS,
        help="number of measured repeats (default: 3)",
    )
    parser.add_argument(
        "--random-ids",
        action="store_true",
        help="ignore corpus files and use deterministic random token IDs",
    )
    parser.add_argument(
        "--eval-docs",
        type=int,
        default=280,
        help="eval documents used only by extrapolation (A0R default: 280)",
    )
    parser.add_argument(
        "--reproject-from",
        type=Path,
        default=None,
        help="reuse unit prices from an existing JSON and skip all measurement/model loading",
    )
    parser.add_argument(
        "--from-w3",
        type=Path,
        default=None,
        help=(
            "use a completed W3 grid for observed tuning prices and frozen-representative "
            "eval extrapolation; --reproject-from defaults to the matching dryrun report"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "measurement default: phase0/data/dryrun_report_{model}.json; "
            "reprojection default: phase0/data/dryrun_reprojection_{model}_eval{N}.json"
        ),
    )
    args = parser.parse_args(argv)
    if args.eval_docs < 0:
        parser.error("--eval-docs must be non-negative")
    if args.reproject_from is None and args.from_w3 is None and args.model is None:
        parser.error("--model is required unless --reproject-from or --from-w3 is used")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.from_w3 is not None:
        w3 = json.loads(args.from_w3.read_text(encoding="utf-8"))
        model_label = str(w3.get("model") or args.model or "unknown")
        source = args.reproject_from or Path(
            f"phase0/data/dryrun_report_{model_label}.json"
        )
        report = reproject_phases_from_w3(
            source,
            args.from_w3,
            eval_docs=args.eval_docs,
        )
        if args.model is not None and args.model != report.get("model"):
            raise ValueError(
                f"--model {args.model!r} does not match W3 model {report.get('model')!r}"
            )
        output = args.out or Path(
            f"phase0/data/dryrun_phase_reprojection_{model_label}_eval{args.eval_docs}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        phase = report["phase_projection"]
        print(
            f"\nW1 phase reprojection from W3: {model_label} | eval_docs={args.eval_docs}"
        )
        print(
            f"tuning={phase['tuning_phase']['total_gpu_days']:.3f} GPU d, "
            f"eval={phase['eval_phase']['total_gpu_days']:.3f} GPU d, "
            f"combined={phase['combined_gpu_days']:.3f} GPU d"
        )
        print(
            "additional contraction needed: "
            f"{phase['contraction_reassessment']['additional_contraction_needed']}"
        )
        print(f"\nJSON report: {output}")
        return 0
    if args.reproject_from is not None:
        report = reproject_from_report(
            args.reproject_from,
            eval_docs=args.eval_docs,
        )
        if args.model is not None and args.model != report.get("model"):
            raise ValueError(
                f"--model {args.model!r} does not match source report model "
                f"{report.get('model')!r}"
            )
        model_label = report.get("model") or "unknown"
        output = args.out or Path(
            f"phase0/data/dryrun_reprojection_{model_label}_eval{args.eval_docs}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print_reprojection_summary(report)
        print(f"\nJSON report: {output}")
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError(
            "the real-model CLI requires CUDA/ROCm; use run_dryrun with a toy adapter for CPU tests"
        )
    config = BenchmarkConfig(
        seq_len=args.seq_len,
        docs=args.docs,
        rollout_steps=args.rollout_steps,
        repeats=args.repeats,
        members=args.members,
    )
    config.validate()
    adapter = _load_real_adapter(args.model)
    report = run_dryrun(
        adapter,
        model_name=args.model,
        config=config,
        eval_docs=args.eval_docs,
        random_ids=args.random_ids,
        progress=lambda message: print(f"[dry-run] {message}", flush=True),
    )
    output = args.out or Path(f"phase0/data/dryrun_report_{args.model}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_summary(report)
    print(f"\nJSON report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
