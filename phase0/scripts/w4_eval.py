"""Run the post-A1R confirmatory eval cell on dev187.

``states`` is the sole phase-0 entry point that reads the eval split and builds
teacher/state caches. ``measure`` resumes document-by-document, audits every
frozen representative against the trajectory cap, and automatically runs the
pre-frozen runner-up once when the primary's total missing rate exceeds 5%.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Callable, Iterator, Mapping, MutableMapping, Sequence

import numpy as np
import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w1_dryrun import model_shape
from phase0.scripts.w2_pilot import _document_path
from phase0.scripts.w3_tuning_grid import (
    GEN_LENGTH,
    HIGH_BAND,
    T_REF,
    _input_states,
    _official_trace,
)
from phase0.src.approximators import APPROXIMATORS
from phase0.src.data import verify_manifest
from phase0.src.flops import (
    CMatchShape,
    CMatchTrajectory,
    audit_eval_budgets,
    c_match_trajectory_cost,
    dense_c_match_step_flops,
    solve_i_match,
)
from phase0.src.hooks import FunctionalAttentionHook, NoOpAttentionHook
from phase0.src.measurement import equally_spaced_indices
from phase0.src.metrics import logits_metric_suite_torch, spearman_rho
from phase0.src.trajectory_cache import LazyTrajectoryCache, file_sha256
from phase0.src.w3 import (
    PULSECOL_REFRESH_BUDGET,
    W3AccountingHook,
    approximator_kwargs,
    required_forward_steps,
)


EVAL_RHO = 1.0 / 8.0
STATE_SEED = 6_104_041
NULL_SEED_BASE = 6_104_501
NULL_SEEDS = tuple(range(5))
CACHE_FORMAT = 1
DISQUALIFICATION_THRESHOLD = 0.05
CAP_MULTIPLIER = 1.15
REGISTERED_COMPLETION_FLOOR = 256
ESTIMANDS = ("E1-P", "E2", "E3", "E4", "E5", "E6", "E7")

CONVENTIONS = {
    "split": (
        "eval only; this file is the sole eval-split loader in the phase-0 "
        "execution scripts; holdout H is never loaded"
    ),
    "a1r_gate": "fail closed unless a1r_report.json has eval_authorized=true",
    "main_cell": "L=2048 for both models; LLaDA L=4096 is exploratory only",
    "state": "official S-gen trajectory, high generated-suffix mask band [0.75,0.95]",
    "replacement": "frozen representative, C-match rho=1/8, all layers, G-a",
    "teacher": "NoOpAttentionHook-equipped materialized manual-SDPA forward",
    "random_sparse_null": (
        "I-match rho=1/8, five fixed seed indices; per-document seed schedule "
        "NULL_SEED_BASE + 1,000,003*seed_index + trajectory_index"
    ),
    "budget": (
        "frozen parameters are audited per eval trajectory; a trajectory above "
        "1.15*B is missing; total missing rate >5% disqualifies the representative"
    ),
    "fallback": (
        "on primary disqualification run the B-frozen runner-up once; runner-up "
        "disqualification leaves that family unavailable and G0-core unready"
    ),
    "E5": (
        "only high-band states are available in this execution; compute a high-band "
        "descriptive Spearman where possible, but report the registered 11-point "
        "range decision as indeterminate when its range gates are unmet"
    ),
    "E6": "not measured here; band-specific rollout is deferred to a later script",
    "E7": "replace only the frozen top-20% (layer,query-head) set from kappa_{model}.json",
}


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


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


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _a1r_gate(path: Path, *, docs: int, seq_len: int) -> dict[str, Any]:
    raw = path.read_bytes()
    report = json.loads(raw.decode("utf-8"))
    if not bool(report.get("eval_authorized", False)):
        raise RuntimeError("A1R has not authorized eval; refusing eval-split access")
    if int(report.get("main_sequence_length", -1)) != 2048 or seq_len != 2048:
        raise RuntimeError("confirmatory eval requires the A1R L=2048 main cell")
    n_eval = report.get("n_eval", {}).get("n_eval")
    if n_eval is None or docs < int(n_eval):
        raise RuntimeError(f"requested --docs={docs} is below A1R n_eval={n_eval}")
    return {"path": str(path), "sha256": sha256(raw).hexdigest(), "n_eval": int(n_eval)}


def load_eval_prompts(
    adapter: Any,
    *,
    docs: int,
    seq_len: int,
    data_dir: Path = Path("phase0/data"),
) -> tuple[list[tuple[str, Tensor]], dict[str, Any]]:
    """Load verified eval IDs only; never accepts tuning or holdout selectors."""

    prompt_length = seq_len - GEN_LENGTH
    if prompt_length <= 0:
        raise ValueError("sequence length must exceed generated suffix length")
    manifest_path = data_dir / f"manifest_L{seq_len}.json"
    manifest = verify_manifest(manifest_path)
    eval_ids = [str(value) for value in manifest["splits"].get("eval", [])]
    if len(eval_ids) < docs:
        raise RuntimeError(f"frozen eval split has {len(eval_ids)} documents, need {docs}")
    selected = eval_ids[:docs]
    prompts: list[tuple[str, Tensor]] = []
    paths: list[str] = []
    for document_id in selected:
        path = _document_path(data_dir / "corpus", document_id)
        raw = path.read_bytes()
        expected = manifest.get("document_sha256", {}).get(document_id)
        if not isinstance(expected, str) or sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"frozen eval corpus digest mismatch: {document_id}")
        encoded = adapter.tokenizer(
            raw.decode("utf-8", errors="replace"),
            add_special_tokens=True,
            truncation=True,
            max_length=prompt_length,
            return_tensors="pt",
        )
        ids = encoded["input_ids"][:, :prompt_length]
        if ids.numel() == 0:
            raise RuntimeError(f"tokenizer produced an empty prompt: {document_id}")
        prompts.append((document_id, ids.to(adapter.device)))
        paths.append(str(path))
    return prompts, {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_split": "eval",
        "document_ids": selected,
        "paths": paths,
        "holdout_ids_read": False,
    }


def _cache_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "format_version": CACHE_FORMAT,
        "model": args.model,
        "docs": args.docs,
        "states_per_doc": args.states_per_doc,
        "sequence_length": args.seq_len,
        "gen_length": GEN_LENGTH,
        "T_ref": T_REF,
        "mask_ratio_band": list(HIGH_BAND),
        "split": "eval",
        "state_seed_base": STATE_SEED,
    }


def _cache_dir(args: argparse.Namespace) -> Path:
    return Path(
        f"phase0/data/cache/eval_{args.model}_L{args.seq_len}_D{args.docs}_S{args.states_per_doc}"
    )


def _cache_path(cache_dir: Path, index: int) -> Path:
    return cache_dir / f"trajectory_{index:03d}.pt"


def _load_cache_index(args: argparse.Namespace, cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"run --stage states first; missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("signature") != _cache_signature(args):
        raise RuntimeError("eval cache signature differs from requested arguments")
    if len(payload.get("trajectories", [])) != args.docs:
        raise RuntimeError("eval state cache is incomplete")
    return payload


def _build_state_cache(
    adapter: Any,
    prompt: Tensor,
    *,
    model: str,
    document_id: str,
    trajectory_index: int,
    states_per_doc: int,
) -> dict[str, Any]:
    trajectory_seed = STATE_SEED + trajectory_index
    trace = _official_trace(adapter, prompt, model_name=model, seed=trajectory_seed)
    states = _input_states(prompt, trace, int(adapter.mask_token_id))
    ratios = [
        float(
            state[prompt.shape[-1] :]
            .eq(int(adapter.mask_token_id))
            .to(torch.float32)
            .mean()
            .item()
        )
        for state in states
    ]
    replacement = [index for index, ratio in enumerate(ratios) if HIGH_BAND[0] <= ratio <= HIGH_BAND[1]]
    sampled = [replacement[i] for i in equally_spaced_indices(len(replacement), states_per_doc)]
    teachers: list[Tensor] = []
    samples: list[dict[str, Any]] = []
    teacher_seconds = 0.0
    device = torch.device(adapter.device)
    with _installed(adapter, NoOpAttentionHook()):
        for state_index in sampled:
            state = states[state_index : state_index + 1].to(device)
            measurement = state[0].eq(int(adapter.mask_token_id))
            measurement[: prompt.shape[-1]] = False
            positions = torch.nonzero(measurement, as_tuple=False).flatten()
            if positions.numel() == 0:
                raise RuntimeError("sampled eval state has no masked generated positions")
            _sync(device)
            started = time.perf_counter()
            logits = adapter.forward_logits(state, step=state_index)
            _sync(device)
            teacher_seconds += time.perf_counter() - started
            teachers.append(logits[0].index_select(0, positions).to(torch.bfloat16).cpu())
            transferred = trace.trace[state_index].transfer_indices[0]
            samples.append(
                {
                    "state_index": state_index,
                    "official_step": state_index + 1,
                    "mask_ratio": ratios[state_index],
                    "measurement_positions": positions.cpu(),
                    "top_k": max(1, min(len(transferred), int(positions.numel()))),
                }
            )
            del state, logits
    return {
        "format_version": CACHE_FORMAT,
        "model": model,
        "document_id": document_id,
        "trajectory_index": trajectory_index,
        "trajectory_seed": trajectory_seed,
        "prompt_length": int(prompt.shape[-1]),
        "mask_token_id": int(adapter.mask_token_id),
        "trajectory_states": states,
        "mask_ratios": ratios,
        "replacement_indices": replacement,
        "samples": samples,
        "teacher_logits": teachers,
        "teacher_forward_seconds": teacher_seconds,
    }


def _arguments(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "docs": args.docs,
        "states_per_doc": args.states_per_doc,
        "seq_len": args.seq_len,
        "rho": EVAL_RHO,
        "T_ref": T_REF,
        "gen_length": GEN_LENGTH,
    }


def _load_or_initialize_report(
    args: argparse.Namespace,
    output: Path,
    *,
    a1r: Mapping[str, Any],
    cache_dir: Path,
    cache_index: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report.get("arguments") != _arguments(args):
            raise RuntimeError("existing eval report arguments differ; choose another --out")
        return report
    return {
        "schema_version": 1,
        "protocol": "MDLM phase0 W4 post-A1R confirmatory eval",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "split": "eval",
        "eval_accessed": True,
        "holdout_accessed": False,
        "CONVENTIONS": CONVENTIONS,
        "arguments": _arguments(args),
        "a1r_gate": dict(a1r),
        "state_cache": {
            "directory": str(cache_dir),
            "index": str(cache_dir / "index.json"),
            "input": None if cache_index is None else cache_index.get("input"),
        },
        "conditions": {},
        "family_attempts": {"pool": [], "sparse": []},
        "active_representatives": {},
        "estimands": {},
        "execution": {
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "workload_estimate": {
            "official_state_generation_forwards": args.docs * T_REF,
            "teacher_cache_forwards": args.docs * args.states_per_doc,
            "minimum_primary_metric_forwards": 2 * args.docs * args.states_per_doc,
            "random_sparse_null_metric_forwards": 5 * args.docs * args.states_per_doc,
            "minimum_E7_metric_forwards": 2 * args.docs * args.states_per_doc,
            "minimum_total_hooked_metric_forwards": 9 * args.docs * args.states_per_doc,
            "fallback_extra_per_disqualified_family": args.docs * args.states_per_doc,
            "note": "hybrid_topk refresh priming adds support forwards",
        },
    }


def run_states_stage(args: argparse.Namespace, output: Path, cache_dir: Path, a1r: Mapping[str, Any]) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("eval states stage requires CUDA/ROCm on dev187")
    adapter = _load_real_adapter(args.model)
    prompts, input_info = load_eval_prompts(adapter, docs=args.docs, seq_len=args.seq_len)
    signature = _cache_signature(args)
    index_path = cache_dir / "index.json"
    if index_path.is_file():
        old = json.loads(index_path.read_text(encoding="utf-8"))
        if old.get("signature") != signature:
            raise RuntimeError("refusing to mix incompatible eval state caches")
        rows = list(old.get("trajectories", []))
    else:
        rows = []
    completed = {int(row["trajectory_index"]): row for row in rows}
    started_all = time.perf_counter()
    elapsed_history: list[float] = []
    for index, (document_id, prompt) in enumerate(prompts):
        path = _cache_path(cache_dir, index)
        if index in completed and path.is_file():
            print(f"[eval states] {index + 1:03d}/{args.docs:03d} cached {document_id}", flush=True)
            continue
        started = time.perf_counter()
        payload = _build_state_cache(
            adapter,
            prompt,
            model=args.model,
            document_id=document_id,
            trajectory_index=index,
            states_per_doc=args.states_per_doc,
        )
        _torch_save(path, payload)
        elapsed = time.perf_counter() - started
        elapsed_history.append(elapsed)
        completed[index] = {
            "trajectory_index": index,
            "document_id": document_id,
            "trajectory_seed": STATE_SEED + index,
            "cache_path": str(path),
            "cache_sha256": file_sha256(path),
            "replacement_steps": len(payload["replacement_indices"]),
            "sampled_states": len(payload["samples"]),
            "teacher_forward_seconds": payload["teacher_forward_seconds"],
            "elapsed_seconds": elapsed,
        }
        _atomic_json(
            index_path,
            {
                "signature": signature,
                "input": input_info,
                "trajectories": [completed[key] for key in sorted(completed)],
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        eta = statistics.fmean(elapsed_history) * (args.docs - index - 1)
        print(
            f"[eval states] {index + 1:03d}/{args.docs:03d} document={document_id} "
            f"seconds={elapsed:.1f} ETA={eta / 3600:.2f}h",
            flush=True,
        )
    index = _load_cache_index(args, cache_dir)
    report = _load_or_initialize_report(
        args, output, a1r=a1r, cache_dir=cache_dir, cache_index=index
    )
    report["state_cache"]["input"] = index.get("input")
    report["execution"]["states_stage_finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["execution"]["states_stage_wall_seconds_this_invocation"] = time.perf_counter() - started_all
    _atomic_json(output, report)
    return 0


def _load_caches(
    index: Mapping[str, Any], cache_dir: Path
) -> LazyTrajectoryCache:
    """Validate the index now; defer every trajectory payload read to ``open``."""

    return LazyTrajectoryCache(
        index,
        cache_dir,
        default_path=_cache_path,
        load_payload=_torch_load,
        digest_error_label="eval cache digest mismatch",
    )


def _profile(cache: Mapping[str, Any]) -> CMatchTrajectory:
    states: Tensor = cache["trajectory_states"]
    indices = [int(value) for value in cache["replacement_indices"]]
    mask_id = int(cache["mask_token_id"])
    return CMatchTrajectory(
        masked=tuple(
            tuple(bool(value) for value in states[index].eq(mask_id).tolist())
            for index in indices
        ),
        step_numbers=tuple(index + 1 for index in indices),
    )


def _model_shape(adapter: Any, seq_len: int) -> CMatchShape:
    raw = model_shape(adapter, seq_len)
    heads = int(raw["attention_heads"])
    hidden = int(raw["hidden_size"])
    if hidden % heads:
        raise RuntimeError("hidden size is not divisible by attention heads")
    return CMatchShape(
        length=seq_len,
        query_heads=heads,
        kv_heads=int(raw.get("kv_heads", heads)),
        head_dim=hidden // heads,
        layers=int(raw["layers"]),
    )


def _finite_median(values: Tensor) -> float:
    finite = values[torch.isfinite(values)]
    return float("nan") if not finite.numel() else float(finite.median().item())


def _measure_hook_document(
    adapter: Any,
    cache: Mapping[str, Any],
    *,
    hook: Any,
    needed_steps: Sequence[int],
) -> dict[str, Any]:
    if hasattr(hook, "reset_trajectory"):
        hook.reset_trajectory()
    document_id = str(cache["document_id"])
    trajectory_index = int(cache["trajectory_index"])
    if isinstance(cache, MutableMapping):
        states: Tensor = cache.pop("trajectory_states")
        raw_teachers = cache.pop("teacher_logits")
    else:
        states = cache["trajectory_states"]
        raw_teachers = cache["teacher_logits"]
    samples = list(cache["samples"])
    teachers: list[Tensor | None] = (
        raw_teachers if isinstance(raw_teachers, list) else list(raw_teachers)
    )
    del raw_teachers
    sample_by_step = {
        int(row["official_step"]): (row, teacher_index)
        for teacher_index, row in enumerate(samples)
    }
    if len(samples) != len(teachers):
        raise RuntimeError("sample and teacher cache lengths differ")
    replacement_steps = [int(value) + 1 for value in cache["replacement_indices"]]
    ordinal = {step: index for index, step in enumerate(replacement_steps)}
    kl_parts: list[Tensor] = []
    nkl_parts: list[Tensor] = []
    jaccards: list[float] = []
    state_values: list[dict[str, Any]] = []
    device = torch.device(adapter.device)
    forward_seconds = 0.0
    with _installed(adapter, hook):
        for official_step in needed_steps:
            state_index = int(official_step) - 1
            state = states[state_index : state_index + 1].to(device)
            if hasattr(hook, "begin_forward"):
                hook.begin_forward(
                    replacement_ordinal=ordinal.get(int(official_step), 0),
                    official_step=int(official_step),
                )
            _sync(device)
            started = time.perf_counter()
            logits = adapter.forward_logits(state, step=state_index)
            _sync(device)
            forward_seconds += time.perf_counter() - started
            if official_step not in sample_by_step:
                del logits, state
                continue
            sample, teacher_index = sample_by_step.pop(int(official_step))
            positions: Tensor = sample["measurement_positions"].to(device)
            approximate = logits[0].index_select(0, positions)
            teacher_cpu = teachers[teacher_index]
            if teacher_cpu is None:
                raise RuntimeError("teacher cache entry was consumed more than once")
            teacher = teacher_cpu.to(device)
            teachers[teacher_index] = None
            del teacher_cpu
            metric = logits_metric_suite_torch(
                teacher,
                approximate,
                top_k=min(int(sample["top_k"]), int(positions.numel())),
            )
            kl = metric.columns.paired_kl
            nkl = metric.columns.entropy_normalized_kl
            kl_parts.append(kl)
            nkl_parts.append(nkl)
            jaccard = float(metric.topk_jaccard.item())
            jaccards.append(jaccard)
            state_values.append(
                {
                    "official_step": int(official_step),
                    "mask_ratio": float(sample["mask_ratio"]),
                    "position_count": int(kl.numel()),
                    "paired_kl_median": float(kl.median().item()),
                    "entropy_normalized_kl_median": _finite_median(nkl),
                    "entropy_floor_exclusion_rate": float(metric.columns.exclusion_rate.item()),
                    "topk_jaccard": jaccard,
                }
            )
            del logits, state, positions, approximate, teacher
    if not kl_parts:
        raise RuntimeError("condition produced no sampled metric forwards")
    all_kl = torch.cat(kl_parts)
    all_nkl = torch.cat(nkl_parts)
    del states, teachers
    return {
        "document_id": document_id,
        "trajectory_index": trajectory_index,
        "status": "ok",
        "states_measured": len(state_values),
        "position_count": int(all_kl.numel()),
        "position_pair_kl_median": float(all_kl.median().item()),
        "entropy_normalized_kl_median": _finite_median(all_nkl),
        "topk_jaccard_median": float(statistics.median(jaccards)),
        "state_values": state_values,
        "forward_count": len(needed_steps),
        "forward_seconds": forward_seconds,
    }


def resume_document_condition(
    condition: MutableMapping[str, Any],
    document_ids: Sequence[str],
    measure: Callable[[int, str], Mapping[str, Any]],
    persist: Callable[[], None],
) -> MutableMapping[str, Any]:
    """Resume one condition without repeating either successes or failures."""

    existing = {str(row["document_id"]): row for row in condition.setdefault("documents", [])}
    for index, document_id in enumerate(document_ids):
        if document_id in existing:
            continue
        try:
            row = dict(measure(index, document_id))
            row.setdefault("status", "ok")
        except Exception as error:
            row = {
                "document_id": document_id,
                "trajectory_index": index,
                "status": "failed",
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error)[:2000],
                },
            }
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        existing[document_id] = row
        condition["documents"] = [existing[value] for value in document_ids if value in existing]
        condition["documents_preserved"] = len(condition["documents"])
        condition["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        persist()
    return condition


def audit_family_attempt(
    documents: Sequence[Mapping[str, Any]],
    dense_totals: Sequence[float],
    approximate_totals: Sequence[float],
    *,
    rho: float = EVAL_RHO,
) -> dict[str, Any]:
    """Union budget violations and forward/nonfinite failures into missingness."""

    if len(documents) != len(dense_totals):
        raise ValueError("documents and cost vectors must align")
    budget = audit_eval_budgets(dense_totals, approximate_totals, rho)
    valid: list[bool] = []
    rows: list[dict[str, Any]] = []
    for index, (document, budget_valid) in enumerate(zip(documents, budget.valid, strict=True)):
        metrics_valid = document.get("status") == "ok" and all(
            math.isfinite(float(document.get(name, math.nan)))
            for name in (
                "position_pair_kl_median",
                "entropy_normalized_kl_median",
                "topk_jaccard_median",
            )
        )
        keep = bool(budget_valid and metrics_valid)
        valid.append(keep)
        rows.append(
            {
                "document_id": str(document.get("document_id", index)),
                "dense_total_flops": float(dense_totals[index]),
                "budget_B": float(budget.budgets[index]),
                "trajectory_cap": CAP_MULTIPLIER * float(budget.budgets[index]),
                "approximate_total_flops": float(approximate_totals[index]),
                "budget_valid": bool(budget_valid),
                "measurement_valid": bool(metrics_valid),
                "valid_for_analysis": keep,
            }
        )
    missing = valid.count(False)
    rate = missing / len(valid) if valid else 1.0
    return {
        "documents_total": len(valid),
        "documents_valid": valid.count(True),
        "documents_missing": missing,
        "missing_rate": rate,
        "budget_violation_count": budget.valid.count(False),
        "cell_total_flops_ratio": (
            sum(float(value) for value in approximate_totals)
            / sum(float(value) for value in dense_totals)
        ),
        "cell_average_constraint_met": (
            sum(float(value) for value in approximate_totals)
            / sum(float(value) for value in dense_totals)
            <= rho
        ),
        "measurement_failure_or_nonfinite_count": sum(not row["measurement_valid"] for row in rows),
        "disqualification_threshold": DISQUALIFICATION_THRESHOLD,
        "threshold_is_strict": True,
        "disqualified": rate > DISQUALIFICATION_THRESHOLD,
        "trajectory_cap_multiplier": CAP_MULTIPLIER,
        "trajectories": rows,
    }


def select_active_attempt(attempts: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Select primary unless disqualified, otherwise the one permitted runner-up."""

    for attempt in attempts[:2]:
        audit = attempt.get("audit")
        if audit is not None and not bool(audit.get("disqualified", True)):
            return attempt
    return None


def _representatives(model: str, path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("split") != "tuning" or payload.get("eval_accessed") is not False:
        raise RuntimeError("invalid B representative manifest")
    result: dict[str, list[dict[str, Any]]] = {}
    for family in ("pool", "sparse"):
        frozen = payload["models"][model]["families"][family]
        result[family] = [dict(frozen["primary"]), dict(frozen["runner_up"])]
        if any(not math.isclose(float(row["rho"]), EVAL_RHO, abs_tol=1e-12) for row in result[family]):
            raise RuntimeError("B representative is not frozen at rho=1/8")
    return result, {"path": str(path), "sha256": sha256(raw).hexdigest()}


def _top_heads(model: str, path: Path) -> tuple[frozenset[tuple[int, int]], dict[str, Any]]:
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("model") != model:
        raise RuntimeError("kappa artifact model mismatch")
    labels = payload["head_importance"]["top_head_ids"]
    heads = frozenset(
        (int(label.split(":")[0][1:]), int(label.split(":")[1][1:]))
        for label in labels
    )
    expected = math.ceil(
        float(payload["frozen_constants"]["top_head_fraction"])
        * len(payload["head_importance"]["all_heads"])
    )
    if len(heads) != expected:
        raise RuntimeError("kappa top-head set count/deduplication mismatch")
    return heads, {"path": str(path), "sha256": sha256(raw).hexdigest(), "head_count": len(heads)}


def _condition(report: MutableMapping[str, Any], condition_id: str, metadata: Mapping[str, Any]) -> MutableMapping[str, Any]:
    conditions = report.setdefault("conditions", {})
    if condition_id not in conditions:
        conditions[condition_id] = {"condition_id": condition_id, **dict(metadata), "documents": []}
    else:
        volatile = {
            "documents",
            "documents_preserved",
            "updated_at_utc",
            "finalized_at_utc",
            "audit",
        }
        existing = {
            key: value
            for key, value in conditions[condition_id].items()
            if key not in volatile
        }
        expected = {"condition_id": condition_id, **dict(metadata)}
        if existing != expected:
            raise RuntimeError(f"condition metadata changed for {condition_id}")
    return conditions[condition_id]


def _cost_vectors(
    representative: Mapping[str, Any],
    shape: CMatchShape,
    profiles: Sequence[CMatchTrajectory],
    *,
    model: str,
) -> tuple[list[float], list[float], list[dict[str, float]]]:
    dense_step = dense_c_match_step_flops(shape)
    dense = [dense_step * profile.steps for profile in profiles]
    costs = [
        c_match_trajectory_cost(
            str(representative["member"]),
            representative["parameters"],
            shape,
            profile,
            refresh_period=representative.get("R"),
            pulsecol_refresh_budget=PULSECOL_REFRESH_BUDGET[model],
            pulsecol_total_steps=T_REF,
        )
        for profile in profiles
    ]
    return dense, [cost.total for cost in costs], [cost.as_dict() for cost in costs]


def _valid_document_map(attempt: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    by_id = {str(row["document_id"]): row for row in attempt["documents"]}
    valid_ids = {
        str(row["document_id"])
        for row in attempt["audit"]["trajectories"]
        if row["valid_for_analysis"]
    }
    return {document_id: by_id[document_id] for document_id in valid_ids}


def _condition_success_map(condition: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["document_id"]): row
        for row in condition.get("documents", [])
        if row.get("status") == "ok"
    }


def _median_or_none(values: Sequence[float]) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(statistics.median(finite)) if finite else None


def compute_eval_estimands(
    *,
    document_ids: Sequence[str],
    pool_documents: Mapping[str, Mapping[str, Any]],
    sparse_documents: Mapping[str, Mapping[str, Any]],
    null_documents: Sequence[Mapping[str, Mapping[str, Any]]],
    e7_pool_documents: Mapping[str, Mapping[str, Any]],
    e7_sparse_documents: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Calculate all estimands available from the high-band W4 execution."""

    values: dict[str, dict[str, float]] = {name: {} for name in ("E1-P", "E2", "E3", "E4", "E7")}
    e5_descriptive: dict[str, float] = {}
    for document_id in document_ids:
        pool = pool_documents.get(document_id)
        sparse = sparse_documents.get(document_id)
        if pool is not None:
            null_rows = [cell.get(document_id) for cell in null_documents]
            if all(row is not None for row in null_rows):
                null_mean = statistics.fmean(float(row["position_pair_kl_median"]) for row in null_rows if row is not None)
                values["E1-P"][document_id] = null_mean - float(pool["position_pair_kl_median"])
        if pool is not None and sparse is not None:
            values["E2"][document_id] = float(sparse["position_pair_kl_median"]) - float(pool["position_pair_kl_median"])
            values["E3"][document_id] = float(sparse["entropy_normalized_kl_median"]) - float(pool["entropy_normalized_kl_median"])
            values["E4"][document_id] = float(pool["topk_jaccard_median"]) - float(sparse["topk_jaccard_median"])
            pool_states = {int(row["official_step"]): row for row in pool.get("state_values", [])}
            sparse_states = {int(row["official_step"]): row for row in sparse.get("state_values", [])}
            common = sorted(set(pool_states) & set(sparse_states))
            rates = [float(pool_states[step]["mask_ratio"]) for step in common]
            advantages = [
                float(sparse_states[step]["entropy_normalized_kl_median"])
                - float(pool_states[step]["entropy_normalized_kl_median"])
                for step in common
            ]
            rho = spearman_rho(rates, advantages)
            if math.isfinite(rho):
                e5_descriptive[document_id] = rho
        e7_pool = e7_pool_documents.get(document_id)
        e7_sparse = e7_sparse_documents.get(document_id)
        if e7_pool is not None and e7_sparse is not None:
            values["E7"][document_id] = float(e7_sparse["position_pair_kl_median"]) - float(e7_pool["position_pair_kl_median"])

    output: dict[str, Any] = {}
    total = len(document_ids)
    for name in ("E1-P", "E2", "E3", "E4", "E7"):
        output[name] = {
            "status": "measured" if values[name] else "unavailable",
            "sign_convention": "positive is pool benefit",
            "aggregation_unit": "document",
            "document_values": values[name],
            "estimate_document_median": _median_or_none(list(values[name].values())),
            "documents_valid": len(values[name]),
            "documents_missing": total - len(values[name]),
            "missing_rate": (total - len(values[name])) / total if total else 1.0,
        }
    output["E5"] = {
        "status": "indeterminate_range_requirements",
        "confirmatory": False,
        "required_mask_grid": [0.95, 0.90, 0.85, 0.75, 0.60, 0.50, 0.40, 0.25, 0.15, 0.10, 0.05],
        "available_range": list(HIGH_BAND),
        "range_requirements_met": False,
        "reasons": ["fewer_than_8_of_11_points", "missing_at_least_2_low_band_points"],
        "high_band_descriptive_rho_by_document": e5_descriptive,
        "high_band_descriptive_median": _median_or_none(list(e5_descriptive.values())),
    }
    output["E6"] = {
        "status": "not_measured_deferred_band_rollout",
        "confirmatory": False,
        "estimate": None,
    }
    return output


def run_measure_stage(args: argparse.Namespace, output: Path, cache_dir: Path, a1r: Mapping[str, Any]) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("eval measure stage requires CUDA/ROCm on dev187")
    cache_index = _load_cache_index(args, cache_dir)
    caches = _load_caches(cache_index, cache_dir)
    document_ids: list[str] = []
    profiles: list[CMatchTrajectory] = []
    for cache_position in range(len(caches)):
        with caches.open(cache_position) as cache:
            document_ids.append(str(cache["document_id"]))
            profiles.append(_profile(cache))
    adapter = _load_real_adapter(args.model)
    shape = _model_shape(adapter, args.seq_len)
    frozen, representative_input = _representatives(args.model, args.representatives)
    top_heads, kappa_input = _top_heads(args.model, args.kappa)
    report = _load_or_initialize_report(args, output, a1r=a1r, cache_dir=cache_dir, cache_index=cache_index)
    report["inputs"] = {"representatives": representative_input, "kappa": kappa_input}

    def persist() -> None:
        _atomic_json(output, report)

    started_all = time.perf_counter()
    active_attempts: dict[str, Mapping[str, Any]] = {}
    for family in ("pool", "sparse"):
        attempt_records: list[dict[str, Any]] = []
        for rank_index, representative in enumerate(frozen[family]):
            rank = "primary" if rank_index == 0 else "runner_up"
            condition_id = f"representative:{family}:{rank}:{representative['configuration_id']}"
            condition = _condition(
                report,
                condition_id,
                {
                    "kind": "representative",
                    "family": family,
                    "rank": rank,
                    "member": representative["member"],
                    "R": representative.get("R"),
                    "parameters": representative["parameters"],
                    "scope": "all_layers_all_query_heads",
                },
            )

            def measure(index: int, _document_id: str, rep: Mapping[str, Any] = representative) -> Mapping[str, Any]:
                with caches.open(index) as cache:
                    replacement_steps = [
                        int(value) + 1 for value in cache["replacement_indices"]
                    ]
                    sampled_steps = [
                        int(row["official_step"]) for row in cache["samples"]
                    ]
                    needed = required_forward_steps(
                        str(rep["member"]),
                        replacement_steps,
                        sampled_steps,
                        refresh_period=rep.get("R"),
                        model_name=args.model,
                    )
                    hook = W3AccountingHook(
                        str(rep["member"]),
                        approximator_kwargs(
                            str(rep["member"]),
                            rep["parameters"],
                            model_name=args.model,
                        ),
                        refresh_period=rep.get("R"),
                    )
                    return _measure_hook_document(
                        adapter, cache, hook=hook, needed_steps=needed
                    )

            resume_document_condition(condition, document_ids, measure, persist)
            dense, approximate, breakdowns = _cost_vectors(representative, shape, profiles, model=args.model)
            condition["audit"] = audit_family_attempt(condition["documents"], dense, approximate)
            for row, breakdown in zip(condition["audit"]["trajectories"], breakdowns, strict=True):
                row["cost_breakdown"] = breakdown
            condition["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
            attempt_record = {
                "condition_id": condition_id,
                "rank": rank,
                "member": representative["member"],
                "configuration_id": representative["configuration_id"],
                "documents": condition["documents"],
                "audit": condition["audit"],
            }
            attempt_records.append(attempt_record)
            report["family_attempts"][family] = attempt_records
            persist()
            if not condition["audit"]["disqualified"]:
                break
            if rank == "primary":
                print(f"[eval measure] {family} primary disqualified; running frozen runner-up", flush=True)
        active = select_active_attempt(attempt_records)
        if active is not None:
            active_attempts[family] = active
            report["active_representatives"][family] = {
                key: active[key] for key in ("condition_id", "rank", "member", "configuration_id")
            }
        else:
            report["active_representatives"][family] = None
        persist()

    # Five I-match random-sparse null cells.
    null_solution = solve_i_match("random_sparse_null", args.seq_len, EVAL_RHO)
    null_conditions: list[Mapping[str, Any]] = []
    for null_index in NULL_SEEDS:
        condition_id = f"random_sparse_null:seed_{null_index}"
        condition = _condition(
            report,
            condition_id,
            {
                "kind": "random_sparse_null",
                "seed_index": null_index,
                "match": "I-match",
                "retained_keys": int(null_solution.value),
                "rho": EVAL_RHO,
            },
        )

        def measure_null(index: int, _document_id: str, seed_index: int = null_index) -> Mapping[str, Any]:
            seed = NULL_SEED_BASE + 1_000_003 * seed_index + index
            hook = FunctionalAttentionHook(
                APPROXIMATORS["random_sparse_null"],
                approximator_kwargs={"retained_keys": int(null_solution.value), "seed": seed, "routing": "G-a"},
            )
            with caches.open(index) as cache:
                needed = [int(row["official_step"]) for row in cache["samples"]]
                row = _measure_hook_document(
                    adapter, cache, hook=hook, needed_steps=needed
                )
            row["null_seed"] = seed
            return row

        resume_document_condition(condition, document_ids, measure_null, persist)
        condition["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
        null_conditions.append(condition)
        persist()

    # E7 uses whichever representative survived, but only on frozen top heads.
    e7_conditions: dict[str, Mapping[str, Any]] = {}
    for family in ("pool", "sparse"):
        active = active_attempts.get(family)
        if active is None:
            continue
        representative = next(
            row for row in frozen[family] if row["configuration_id"] == active["configuration_id"]
        )
        condition_id = f"E7:{family}:{representative['configuration_id']}"
        condition = _condition(
            report,
            condition_id,
            {
                "kind": "E7_top_heads",
                "family": family,
                "member": representative["member"],
                "R": representative.get("R"),
                "parameters": representative["parameters"],
                "head_count": len(top_heads),
                "scope": "frozen_top_20_percent_query_heads_only",
            },
        )

        def measure_e7(index: int, _document_id: str, rep: Mapping[str, Any] = representative) -> Mapping[str, Any]:
            with caches.open(index) as cache:
                replacement_steps = [
                    int(value) + 1 for value in cache["replacement_indices"]
                ]
                sampled_steps = [
                    int(row["official_step"]) for row in cache["samples"]
                ]
                needed = required_forward_steps(
                    str(rep["member"]),
                    replacement_steps,
                    sampled_steps,
                    refresh_period=rep.get("R"),
                    model_name=args.model,
                )
                hook = W3AccountingHook(
                    str(rep["member"]),
                    approximator_kwargs(
                        str(rep["member"]),
                        rep["parameters"],
                        model_name=args.model,
                    ),
                    refresh_period=rep.get("R"),
                    head_ids=top_heads,
                )
                return _measure_hook_document(
                    adapter, cache, hook=hook, needed_steps=needed
                )

        resume_document_condition(condition, document_ids, measure_e7, persist)
        condition["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
        e7_conditions[family] = condition
        persist()

    pool_docs = _valid_document_map(active_attempts["pool"]) if "pool" in active_attempts else {}
    sparse_docs = _valid_document_map(active_attempts["sparse"]) if "sparse" in active_attempts else {}
    null_docs = [_condition_success_map(condition) for condition in null_conditions]
    report["estimands"] = compute_eval_estimands(
        document_ids=document_ids,
        pool_documents=pool_docs,
        sparse_documents=sparse_docs,
        null_documents=null_docs,
        e7_pool_documents=_condition_success_map(e7_conditions["pool"]) if "pool" in e7_conditions else {},
        e7_sparse_documents=_condition_success_map(e7_conditions["sparse"]) if "sparse" in e7_conditions else {},
    )
    completion_floor = REGISTERED_COMPLETION_FLOOR if args.docs >= REGISTERED_COMPLETION_FLOOR else args.docs
    core_counts = {name: int(report["estimands"][name]["documents_valid"]) for name in ("E1-P", "E2", "E3", "E4")}
    report["completion_floor"] = {
        "registered_full_eval_floor": REGISTERED_COMPLETION_FLOOR,
        "required_for_this_invocation": completion_floor,
        "small_invocation_is_nonconfirmatory": args.docs < REGISTERED_COMPLETION_FLOOR,
        "core_document_counts": core_counts,
        "met": all(value >= completion_floor for value in core_counts.values()),
    }
    report["analysis_ready"] = bool(
        report["completion_floor"]["met"]
        and all(report["active_representatives"].get(family) is not None for family in ("pool", "sparse"))
    )
    report["execution"]["measure_stage_finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["execution"]["measure_stage_wall_seconds_this_invocation"] = time.perf_counter() - started_all
    report["execution"]["trajectory_cache_peak_resident_payloads"] = (
        caches.peak_resident_payloads
    )
    persist()
    print(f"[eval measure] complete analysis_ready={report['analysis_ready']} out={output}", flush=True)
    return 0 if report["analysis_ready"] else 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--docs", type=int, default=280)
    parser.add_argument("--states-per-doc", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--stage", choices=("states", "measure"), required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--a1r-report", type=Path, default=Path("phase0/data/a1r_report.json"))
    parser.add_argument("--representatives", type=Path, default=Path("phase0/data/representatives.json"))
    parser.add_argument("--kappa", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.docs <= 0 or args.states_per_doc <= 0:
        parser.error("--docs and --states-per-doc must be positive")
    if args.seq_len != 2048:
        parser.error("confirmatory W4 permits only --seq-len 2048")
    if args.kappa is None:
        args.kappa = Path(f"phase0/data/kappa_{args.model}.json")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Deliberately evaluate this before load_eval_prompts or any manifest access.
    a1r = _a1r_gate(args.a1r_report, docs=args.docs, seq_len=args.seq_len)
    output = args.out or Path(f"phase0/data/eval_{args.model}.json")
    cache_dir = _cache_dir(args)
    if args.stage == "states":
        return run_states_stage(args, output, cache_dir, a1r)
    return run_measure_stage(args, output, cache_dir, a1r)


if __name__ == "__main__":
    raise SystemExit(main())
