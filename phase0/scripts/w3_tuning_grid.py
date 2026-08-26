"""Run the W3 tuning-only trajectory C-match grid on dev187.

The three stages are intentionally separate.  ``states`` generates official
S-gen traces and caches sampled teacher logits through ``NoOpAttentionHook``;
``measure`` resumes one configuration at a time and atomically preserves each
result; ``select`` is CPU-only and freezes the B-tag representative manifest.

Examples (repository root)::

    python phase0/scripts/w3_tuning_grid.py --model dream --stage states --rho 0.125 0.25
    python phase0/scripts/w3_tuning_grid.py --model dream --stage measure --rho 0.125 0.25
    python phase0/scripts/w3_tuning_grid.py --model dream --stage select --rho 0.125 0.25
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
from typing import Any, Iterator, Mapping, MutableMapping, Sequence

import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w1_dryrun import model_shape, unit_prices_from_report
from phase0.scripts.w2_pilot import load_tuning_prompts
from phase0.src.flops import (
    CMatchShape,
    CMatchTrajectory,
    solve_c_match,
)
from phase0.src.hooks import NoOpAttentionHook
from phase0.src.measurement import equally_spaced_indices
from phase0.src.metrics import logits_metric_suite_torch
from phase0.src.schedulers import SchedulerOutput
from phase0.src.trajectory_cache import LazyTrajectoryCache, file_sha256
from phase0.src.w3 import (
    DEFAULT_MEMBERS,
    PULSECOL_REFRESH_BUDGET,
    W3AccountingHook,
    approximator_kwargs,
    expand_configurations,
    required_forward_steps,
)
from phase0.src.w3_selection import load_and_build


T_REF = 128
GEN_LENGTH = 256
HIGH_BAND = (0.75, 0.95)
STATE_SEED = 6_103_041
CACHE_FORMAT = 1

CONVENTIONS = {
    "split": "tuning only; eval is neither loaded nor inspected",
    "state": "S-gen, official scheduler, high generated-suffix mask band [0.75,0.95]",
    "teacher": "NoOpAttentionHook-equipped materialized manual-SDPA forward",
    "dtype": "checkpoint bf16 for forwards; metric reductions fp32 on GPU",
    "replacement": "all layers/all query heads, G-a where routing exists",
    "budget": (
        "trajectory C-match over all T_ref=128 high-band replacement steps; "
        "cell constraint is ratio of total FLOPs <= rho and every trajectory <= 1.15*B_rho,i"
    ),
    "metadata": (
        "every-step / refresh-amortized / trajectory-invariant categories are "
        "recorded separately; PulseCol uses its official model-specific refresh budget"
    ),
    "fidelity": (
        "teacher-relative position-pair KL: positions across sampled states -> "
        "within-document median -> across-document median"
    ),
}


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _installed(adapter: Any, hook: Any) -> Iterator[None]:
    handle = adapter.install(adapter.model, hook)
    try:
        yield
    finally:
        adapter.remove(handle)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _trajectory_seed(index: int) -> int:
    return STATE_SEED + int(index)


def _seed_everything(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _official_trace(
    adapter: Any,
    prompt: Tensor,
    *,
    model_name: str,
    seed: int,
) -> SchedulerOutput:
    _seed_everything(seed)
    scheduler = adapter.scheduler()
    if model_name == "llada":
        raw = scheduler.generate(
            prompt,
            steps=T_REF,
            gen_length=GEN_LENGTH,
            block_length=GEN_LENGTH,
            temperature=0.0,
            cfg_scale=0.0,
            remasking="low_confidence",
            return_trace=True,
            # 高帯域下限を割ったら打ち切る(測定対象は HIGH_BAND のみ。温度 0 なので
            # 既出状態は完全に同一で、C-match 予算は T_ref=128 の解析式で不変)。
            stop_when_suffix_mask_below=HIGH_BAND[0] - 1.0 / T_REF,
        )
    else:
        raw = scheduler.generate(
            prompt,
            max_new_tokens=GEN_LENGTH,
            steps=T_REF,
            temperature=0.0,
            alg="entropy",
            alg_temp=0.0,
            return_trace=True,
            # LLaDA と同じ早期停止(公式 token hook で状態を記録して打ち切る。
            # 温度 0 / alg_temp 0 で決定的なので既出状態は公式と同一)。
            stop_when_suffix_mask_below=HIGH_BAND[0] - 1.0 / T_REF,
        )
    if not isinstance(raw, SchedulerOutput):
        raise TypeError("official scheduler did not return a trace")
    if not raw.trace or len(raw.trace) != len(raw.history):
        raise RuntimeError("official scheduler trace/history are empty or misaligned")
    return raw


def _input_states(
    prompt: Tensor, output: SchedulerOutput, mask_token_id: int
) -> Tensor:
    initial = torch.full(
        (1, prompt.shape[-1] + GEN_LENGTH),
        int(mask_token_id),
        dtype=torch.long,
        device=prompt.device,
    )
    initial[:, : prompt.shape[-1]] = prompt
    prior = (initial,) + tuple(output.history[:-1])
    if len(prior) != len(output.trace):
        raise RuntimeError("could not reconstruct one input state per scheduler forward")
    return torch.cat([state.detach().cpu() for state in prior], dim=0)


def _mask_ratio(state: Tensor, prompt_length: int, mask_token_id: int) -> float:
    suffix = state[prompt_length:]
    return float(suffix.eq(mask_token_id).to(torch.float32).mean().item())


def _state_cache_path(cache_dir: Path, index: int) -> Path:
    return cache_dir / f"trajectory_{index:03d}.pt"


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
        "split": "tuning",
        "state_seed_base": STATE_SEED,
    }


def _default_cache_dir(args: argparse.Namespace) -> Path:
    return Path(
        f"phase0/data/cache/w3_{args.model}_L{args.seq_len}_D{args.docs}_S{args.states_per_doc}"
    )


def _load_cache_index(args: argparse.Namespace, cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"run --stage states first; missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("signature") != _cache_signature(args):
        raise RuntimeError("W3 cache signature differs from the requested arguments")
    if len(payload.get("trajectories", [])) != args.docs:
        raise RuntimeError("W3 state cache is incomplete")
    return payload


def run_states_stage(args: argparse.Namespace, output_path: Path, cache_dir: Path) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("W3 states stage requires CUDA/ROCm on dev187")
    adapter = _load_real_adapter(args.model)
    prompts, input_info = load_tuning_prompts(
        adapter,
        model_name=args.model,
        trajectories=args.docs,
        gen_length=GEN_LENGTH,
        seq_len=args.seq_len,
    )
    signature = _cache_signature(args)
    index_path = cache_dir / "index.json"
    if index_path.is_file():
        old = json.loads(index_path.read_text(encoding="utf-8"))
        if old.get("signature") != signature:
            raise RuntimeError(f"refusing to mix incompatible state cache: {cache_dir}")
        rows = list(old.get("trajectories", []))
    else:
        rows = []
    completed = {int(row["trajectory_index"]): row for row in rows}
    started_all = time.perf_counter()
    new_times: list[float] = []
    for index, (document_id, prompt) in enumerate(prompts):
        cache_path = _state_cache_path(cache_dir, index)
        if index in completed and cache_path.is_file():
            print(f"[states] {index + 1:03d}/{args.docs:03d} cached document={document_id}", flush=True)
            continue
        started = time.perf_counter()
        seed = _trajectory_seed(index)
        trace = _official_trace(adapter, prompt, model_name=args.model, seed=seed)
        states = _input_states(prompt, trace, int(adapter.mask_token_id))
        if states.shape != (len(trace.trace), args.seq_len):
            raise RuntimeError(
                f"document {document_id} produced states {tuple(states.shape)}, expected "
                f"[{len(trace.trace)},{args.seq_len}]"
            )
        ratios = [
            _mask_ratio(state, prompt.shape[-1], int(adapter.mask_token_id))
            for state in states
        ]
        replacement_indices = [
            idx for idx, ratio in enumerate(ratios) if HIGH_BAND[0] <= ratio <= HIGH_BAND[1]
        ]
        selected_local = equally_spaced_indices(
            len(replacement_indices), args.states_per_doc
        )
        sampled_indices = [replacement_indices[value] for value in selected_local]

        teachers: list[Tensor] = []
        sample_rows: list[dict[str, Any]] = []
        teacher_seconds = 0.0
        with _installed(adapter, NoOpAttentionHook()):
            for state_index in sampled_indices:
                state = states[state_index : state_index + 1].to(adapter.device)
                measurement = state[0].eq(int(adapter.mask_token_id))
                measurement[: prompt.shape[-1]] = False
                positions = torch.nonzero(measurement, as_tuple=False).flatten()
                if positions.numel() == 0:
                    raise RuntimeError("sampled high-band state has no masked generated positions")
                _sync(torch.device(adapter.device))
                forward_started = time.perf_counter()
                logits = adapter.forward_logits(state, step=state_index)
                _sync(torch.device(adapter.device))
                teacher_seconds += time.perf_counter() - forward_started
                teachers.append(
                    logits[0].index_select(0, positions).to(torch.bfloat16).cpu()
                )
                transferred = trace.trace[state_index].transfer_indices[0]
                sample_rows.append(
                    {
                        "state_index": state_index,
                        "official_step": state_index + 1,
                        "mask_ratio": ratios[state_index],
                        "measurement_positions": positions.cpu(),
                        "top_k": max(1, min(len(transferred), int(positions.numel()))),
                    }
                )
                del logits, state

        cache_payload = {
            "format_version": CACHE_FORMAT,
            "model": args.model,
            "document_id": str(document_id),
            "trajectory_index": index,
            "trajectory_seed": seed,
            "prompt_length": int(prompt.shape[-1]),
            "mask_token_id": int(adapter.mask_token_id),
            "trajectory_states": states,
            "mask_ratios": ratios,
            "replacement_indices": replacement_indices,
            "samples": sample_rows,
            "teacher_logits": teachers,
            "teacher_forward_seconds": teacher_seconds,
        }
        _atomic_torch_save(cache_path, cache_payload)
        elapsed = time.perf_counter() - started
        new_times.append(elapsed)
        row = {
            "trajectory_index": index,
            "document_id": str(document_id),
            "trajectory_seed": seed,
            "cache_path": str(cache_path),
            "cache_sha256": file_sha256(cache_path),
            "replacement_steps": len(replacement_indices),
            "sampled_states": len(sample_rows),
            "teacher_forward_seconds": teacher_seconds,
            "elapsed_seconds": elapsed,
        }
        completed[index] = row
        index_payload = {
            "signature": signature,
            "input": input_info,
            "trajectories": [completed[key] for key in sorted(completed)],
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_json(index_path, index_payload)
        remaining = args.docs - index - 1
        eta = statistics.fmean(new_times) * remaining if new_times else math.nan
        print(
            f"[states] {index + 1:03d}/{args.docs:03d} document={document_id} "
            f"repl={len(replacement_indices)} sampled={len(sample_rows)} "
            f"seconds={elapsed:.1f} ETA={eta / 60:.1f}m",
            flush=True,
        )

    index_payload = _load_cache_index(args, cache_dir)
    plan = expand_configurations(
        args.members, args.rho, args.r_grid, model_name=args.model
    )
    report = _load_or_initialize_report(
        args, output_path, cache_dir, index_payload, plan
    )
    report.setdefault("execution", {})["states_stage_finished_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()
    report["execution"]["states_stage_wall_seconds_this_invocation"] = (
        time.perf_counter() - started_all
    )
    report["execution"]["teacher_forward_seconds_cached"] = sum(
        float(row["teacher_forward_seconds"])
        for row in index_payload["trajectories"]
    )
    _atomic_json(output_path, report)
    print(f"[states] cache complete: {cache_dir}", flush=True)
    return 0


def _load_or_initialize_report(
    args: argparse.Namespace,
    output_path: Path,
    cache_dir: Path,
    cache_index: Mapping[str, Any],
    plan: Sequence[Any],
) -> dict[str, Any]:
    arguments = {
        "model": args.model,
        "docs": args.docs,
        "states_per_doc": args.states_per_doc,
        "seq_len": args.seq_len,
        "rho": [float(value) for value in args.rho],
        "members": list(args.members),
        "r_grid": list(args.r_grid),
        "T_ref": T_REF,
        "gen_length": GEN_LENGTH,
    }
    if output_path.is_file():
        report = json.loads(output_path.read_text(encoding="utf-8"))
        if report.get("arguments") != arguments:
            raise RuntimeError("existing W3 grid arguments differ; choose another --out")
        return report
    index_bytes = (cache_dir / "index.json").read_bytes()
    sampled_state_count = args.docs * args.states_per_doc
    workload: dict[str, Any] = {
        "formula": "configuration_count * docs * sampled_states_per_document * hooked-forward unit price",
        "configuration_count": len(plan),
        "sampled_state_count": sampled_state_count,
        "potential_hooked_forwards_before_C_match_infeasibility": (
            len(plan) * sampled_state_count
        ),
        "teacher_cache_forwards": sampled_state_count,
        "official_state_generation_forwards": args.docs * T_REF,
    }
    dryrun_path = Path(f"phase0/data/dryrun_report_{args.model}.json")
    if dryrun_path.is_file():
        prices = unit_prices_from_report(
            json.loads(dryrun_path.read_text(encoding="utf-8"))
        )
        hooked_prices = prices["hooked_forward"]
        per_config_units = []
        for config in plan:
            proxy = (
                "topk"
                if config.member == "hybrid_topk"
                and "hybrid_topk" not in hooked_prices
                else config.member
            )
            if proxy in hooked_prices:
                per_config_units.append(float(hooked_prices[proxy]))
        if len(per_config_units) == len(plan):
            potential_seconds = sampled_state_count * sum(per_config_units)
            workload["w1_unit_prices_seconds"] = {
                "teacher_forward": float(prices["teacher_forward"]),
                "hooked_forward_min": min(per_config_units),
                "hooked_forward_max": max(per_config_units),
                "hybrid_topk_proxy": "topk",
            }
            workload["potential_hooked_gpu_hours"] = potential_seconds / 3600.0
            workload["official_state_generation_gpu_hours"] = (
                args.docs * T_REF * float(prices["teacher_forward"]) / 3600.0
            )
            workload["teacher_cache_gpu_hours"] = (
                sampled_state_count * float(prices["teacher_forward"]) / 3600.0
            )
            workload["conservative_total_forward_gpu_hours"] = (
                workload["potential_hooked_gpu_hours"]
                + workload["official_state_generation_gpu_hours"]
                + workload["teacher_cache_gpu_hours"]
            )
    return {
        "schema_version": 1,
        "protocol": "MDLM phase0-prereg-A1 W3 tuning grid for phase0-prereg-B",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "split": "tuning",
        "eval_accessed": False,
        "CONVENTIONS": CONVENTIONS,
        "arguments": arguments,
        "state_cache": {
            "directory": str(cache_dir),
            "index": str(cache_dir / "index.json"),
            "index_sha256_at_initialization": sha256(index_bytes).hexdigest(),
            "input": cache_index.get("input"),
        },
        "configuration_plan": [item.as_dict() for item in plan],
        "workload_estimate": workload,
        "results": [],
        "execution": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "configuration_count": len(plan),
            "sampled_state_count": sampled_state_count,
        },
    }


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch before weights_only
        return torch.load(path, map_location="cpu")


def _load_cached_trajectories(
    cache_index: Mapping[str, Any], cache_dir: Path
) -> LazyTrajectoryCache:
    """Validate the index now; defer every trajectory payload read to ``open``."""

    return LazyTrajectoryCache(
        cache_index,
        cache_dir,
        default_path=_state_cache_path,
        load_payload=_torch_load,
        digest_error_label="cached trajectory digest mismatch",
    )


def _profiles(caches: LazyTrajectoryCache) -> tuple[CMatchTrajectory, ...]:
    rows: list[CMatchTrajectory] = []
    for cache_position in range(len(caches)):
        with caches.open(cache_position) as cache:
            states: Tensor = cache["trajectory_states"]
            indices = [int(value) for value in cache["replacement_indices"]]
            mask_id = int(cache["mask_token_id"])
            masks = tuple(
                tuple(bool(value) for value in states[index].eq(mask_id).tolist())
                for index in indices
            )
            rows.append(
                CMatchTrajectory(
                    masked=masks,
                    step_numbers=tuple(index + 1 for index in indices),
                )
            )
            del states
    return tuple(rows)


def _finite_median(values: Tensor) -> float:
    finite = values[torch.isfinite(values)]
    return float("nan") if not finite.numel() else float(finite.median().item())


def _measure_document(
    adapter: Any,
    cache: Mapping[str, Any],
    *,
    member: str,
    kwargs: Mapping[str, Any],
    refresh_period: int | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    hook = W3AccountingHook(member, kwargs, refresh_period=refresh_period)
    hook.reset_trajectory()
    trajectory_index = int(cache["trajectory_index"])
    document_id = str(cache["document_id"])
    trajectory_seed = int(cache["trajectory_seed"])
    model_name = str(cache["model"])
    if isinstance(cache, MutableMapping):
        states: Tensor = cache.pop("trajectory_states")
        raw_teachers = cache.pop("teacher_logits")
    else:
        states = cache["trajectory_states"]
        raw_teachers = cache["teacher_logits"]
    replacement_steps = [int(value) + 1 for value in cache["replacement_indices"]]
    samples = list(cache["samples"])
    teachers: list[Tensor | None] = (
        raw_teachers if isinstance(raw_teachers, list) else list(raw_teachers)
    )
    del raw_teachers
    sampled_steps = [int(row["official_step"]) for row in samples]
    if len(samples) != len(teachers):
        raise RuntimeError("sample and teacher cache lengths differ")
    needed = required_forward_steps(
        member,
        replacement_steps,
        sampled_steps,
        refresh_period=refresh_period,
        model_name=model_name,
    )
    sample_by_step = {
        int(row["official_step"]): (row, teacher_index)
        for teacher_index, row in enumerate(samples)
    }
    ordinal = {step: index for index, step in enumerate(replacement_steps)}
    kl_parts: list[Tensor] = []
    nkl_parts: list[Tensor] = []
    jaccards: list[float] = []
    measured_flops = 0
    forward_seconds = metric_seconds = 0.0
    support_forwards = 0
    device = torch.device(adapter.device)
    with _installed(adapter, hook):
        for official_step in needed:
            state_index = official_step - 1
            state = states[state_index : state_index + 1].to(device)
            hook.begin_forward(
                replacement_ordinal=ordinal.get(official_step, 0),
                official_step=official_step,
            )
            _sync(device)
            started = time.perf_counter()
            logits = adapter.forward_logits(state, step=state_index)
            _sync(device)
            forward_seconds += time.perf_counter() - started
            measured_flops += hook.last_forward_flops.total
            if official_step not in sample_by_step:
                support_forwards += 1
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
            _sync(device)
            metric_started = time.perf_counter()
            metric = logits_metric_suite_torch(
                teacher,
                approximate,
                top_k=min(int(sample["top_k"]), int(positions.numel())),
            )
            _sync(device)
            metric_seconds += time.perf_counter() - metric_started
            kl_parts.append(metric.columns.paired_kl)
            nkl_parts.append(metric.columns.entropy_normalized_kl)
            jaccards.append(float(metric.topk_jaccard.item()))
            del logits, state, positions, approximate, teacher
    kl = torch.cat(kl_parts)
    nkl = torch.cat(nkl_parts)
    del states, teachers
    result = {
        "trajectory_index": trajectory_index,
        "document_id": document_id,
        "trajectory_seed": trajectory_seed,
        "replacement_steps": len(replacement_steps),
        "states_measured": len(samples),
        "support_refresh_forwards": support_forwards,
        "position_count": int(kl.numel()),
        "position_pair_kl_median": float(kl.median().item()),
        "entropy_normalized_kl_median": _finite_median(nkl),
        "topk_jaccard_median": float(statistics.median(jaccards)),
        "measured_sample_and_refresh_flops": int(measured_flops),
    }
    timing = {
        "hooked_forward_seconds": forward_seconds,
        "metric_seconds": metric_seconds,
        "forward_count": float(len(needed)),
        "metric_pair_count": float(len(samples)),
    }
    return result, timing


def _cost_audit(solution: Any) -> dict[str, Any]:
    payload = solution.as_dict()
    return {
        **payload,
        "dense_total_flops": float(sum(solution.dense_totals)),
        "approximate_total_flops": float(sum(solution.approximate_totals)),
        "mean_constraint": "ratio of total approximate FLOPs to total dense FLOPs <= rho",
        "trajectory_cap_multiplier": 1.15,
    }


def run_measure_stage(args: argparse.Namespace, output_path: Path, cache_dir: Path) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("W3 measure stage requires CUDA/ROCm on dev187")
    cache_index = _load_cache_index(args, cache_dir)
    caches = _load_cached_trajectories(cache_index, cache_dir)
    profiles = _profiles(caches)
    adapter = _load_real_adapter(args.model)
    raw_shape = model_shape(adapter, args.seq_len)
    heads = int(raw_shape["attention_heads"])
    hidden = int(raw_shape["hidden_size"])
    if hidden % heads:
        raise RuntimeError("hidden size is not divisible by attention heads")
    shape = CMatchShape(
        length=args.seq_len,
        query_heads=heads,
        kv_heads=int(raw_shape.get("kv_heads", heads)),
        head_dim=hidden // heads,
        layers=int(raw_shape["layers"]),
    )
    plan = expand_configurations(
        args.members, args.rho, args.r_grid, model_name=args.model
    )
    report = _load_or_initialize_report(
        args, output_path, cache_dir, cache_index, plan
    )
    results = list(report.get("results", []))
    complete_ids = {
        str(row["configuration_id"])
        for row in results
        if row.get("status") in {"completed", "infeasible"}
    }
    elapsed_history = [
        float(row.get("elapsed_seconds", 0.0))
        for row in results
        if row.get("status") == "completed"
    ]
    started_stage = time.perf_counter()
    for plan_index, config in enumerate(plan):
        if config.configuration_id in complete_ids:
            print(
                f"[measure] {plan_index + 1:03d}/{len(plan):03d} cached {config.configuration_id}",
                flush=True,
            )
            continue
        # Remove an earlier failed row before retrying this configuration.
        results = [
            row for row in results if row.get("configuration_id") != config.configuration_id
        ]
        started = time.perf_counter()
        solver_refresh = (
            config.refresh_period if config.refresh_policy == "grid" else None
        )
        solution = solve_c_match(
            config.member,
            shape,
            profiles,
            config.rho,
            refresh_period=solver_refresh,
            pulsecol_refresh_budget=PULSECOL_REFRESH_BUDGET[args.model],
            pulsecol_total_steps=T_REF,
        )
        base = {
            **config.as_dict(),
            "solved_parameters": dict(solution.parameters),
            "cost_audit": _cost_audit(solution),
        }
        print(
            f"[measure] {plan_index + 1:03d}/{len(plan):03d} start "
            f"{config.configuration_id} solved={solution.parameters} "
            f"ratio={solution.total_ratio:.6f}",
            flush=True,
        )
        if not solution.feasible:
            row = {
                **base,
                "status": "infeasible",
                "tuning_fidelity": {},
                "documents": [],
                "elapsed_seconds": time.perf_counter() - started,
            }
        else:
            documents: list[dict[str, Any]] = []
            failures: list[dict[str, Any]] = []
            totals = {
                "hooked_forward_seconds": 0.0,
                "metric_seconds": 0.0,
                "forward_count": 0.0,
                "metric_pair_count": 0.0,
            }
            kwargs = approximator_kwargs(
                config.member, solution.parameters, model_name=args.model
            )
            for cache_position in range(len(caches)):
                index_row = caches.index_row(cache_position)
                trajectory_index = int(index_row["trajectory_index"])
                document_id = str(index_row.get("document_id", ""))
                try:
                    with caches.open(cache_position) as cache:
                        trajectory_index = int(cache["trajectory_index"])
                        document_id = str(cache["document_id"])
                        document, timing = _measure_document(
                            adapter,
                            cache,
                            member=config.member,
                            kwargs=kwargs,
                            refresh_period=config.refresh_period,
                        )
                    documents.append(document)
                    for name, value in timing.items():
                        totals[name] += float(value)
                except Exception as error:
                    failures.append(
                        {
                            "trajectory_index": trajectory_index,
                            "document_id": document_id,
                            "type": type(error).__name__,
                            "message": str(error)[:2000],
                        }
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if documents:
                finite_nkl = [
                    row["entropy_normalized_kl_median"]
                    for row in documents
                    if math.isfinite(row["entropy_normalized_kl_median"])
                ]
                fidelity = {
                    "aggregation_unit": "document",
                    "position_pair_kl_document_median_then_across_documents_median": float(
                        statistics.median(
                            row["position_pair_kl_median"] for row in documents
                        )
                    ),
                    "entropy_normalized_kl_document_median_then_across_documents_median": (
                        float(statistics.median(finite_nkl)) if finite_nkl else None
                    ),
                    "topk_jaccard_document_median": float(
                        statistics.median(row["topk_jaccard_median"] for row in documents)
                    ),
                    "documents_successful": len(documents),
                    "documents_failed": len(failures),
                }
            else:
                fidelity = {}
            forward_count = totals["forward_count"]
            metric_count = totals["metric_pair_count"]
            row = {
                **base,
                "status": "completed" if not failures else "completed_with_failures",
                "approximator_kwargs": kwargs,
                "tuning_fidelity": fidelity,
                "documents": documents,
                "failures": failures,
                "timing": {
                    **totals,
                    "seconds_per_hooked_forward": (
                        totals["hooked_forward_seconds"] / forward_count
                        if forward_count
                        else None
                    ),
                    "seconds_per_metric_pair": (
                        totals["metric_seconds"] / metric_count if metric_count else None
                    ),
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
        results.append(row)
        report["results"] = results
        report.setdefault("execution", {})["last_configuration_finished_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )
        report["execution"]["configurations_preserved"] = len(results)
        _atomic_json(output_path, report)
        elapsed = float(row["elapsed_seconds"])
        if row["status"] == "completed":
            elapsed_history.append(elapsed)
        remaining = sum(
            item.configuration_id not in {
                str(value["configuration_id"])
                for value in results
                if value.get("status") in {"completed", "infeasible"}
            }
            for item in plan
        )
        eta = statistics.fmean(elapsed_history) * remaining if elapsed_history else math.nan
        print(
            f"[measure] done {config.configuration_id} status={row['status']} "
            f"seconds={elapsed:.1f} ETA={eta / 3600:.2f}h output={output_path}",
            flush=True,
        )
    report["execution"]["measure_stage_wall_seconds_this_invocation"] = (
        time.perf_counter() - started_stage
    )
    report["execution"]["measure_stage_finished_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()
    report["execution"]["trajectory_cache_peak_resident_payloads"] = (
        caches.peak_resident_payloads
    )
    _atomic_json(output_path, report)
    return 0


def run_select_stage(args: argparse.Namespace, output_path: Path) -> int:
    paths = []
    for model in ("llada", "dream"):
        candidate = Path(f"phase0/data/w3_grid_{model}.json")
        if candidate.is_file():
            paths.append(candidate)
    if output_path.is_file() and output_path not in paths:
        paths.append(output_path)
    # Preserve order while removing duplicates.
    unique = list(dict.fromkeys(path.resolve() for path in paths))
    if not unique:
        raise FileNotFoundError("no completed W3 grid JSON found")
    payload = load_and_build(unique)
    destination = Path("phase0/data/representatives.json")
    _atomic_json(destination, payload)
    print(f"[select] representatives frozen: {destination}", flush=True)
    return 0


def _parse_members(value: str) -> tuple[str, ...]:
    if value.strip().lower() in {"all", "all_deployable"}:
        return DEFAULT_MEMBERS
    members = tuple(item.strip() for item in value.split(",") if item.strip())
    if not members or len(set(members)) != len(members):
        raise argparse.ArgumentTypeError("--members needs unique comma-separated names")
    unknown = set(members) - set(DEFAULT_MEMBERS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown/non-deployable members: {sorted(unknown)}")
    return members


def _parse_r_grid(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("--r-grid must be comma-separated integers") from error
    if not values or any(item <= 0 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("--r-grid needs unique positive periods")
    return values


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--docs", type=int, default=32)
    parser.add_argument("--states-per-doc", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--rho", type=float, nargs="+", default=(0.125,))
    parser.add_argument("--members", type=_parse_members, default=DEFAULT_MEMBERS)
    parser.add_argument("--r-grid", type=_parse_r_grid, default=(1, 4, 16))
    parser.add_argument("--stage", choices=("states", "measure", "select"), required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.docs <= 0 or args.states_per_doc <= 0 or args.seq_len <= GEN_LENGTH:
        parser.error("docs/states must be positive and seq-len must exceed 256")
    if len(set(args.rho)) != len(args.rho) or any(not 0 < value <= 1 for value in args.rho):
        parser.error("--rho values must be unique and in (0,1]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = args.out or Path(f"phase0/data/w3_grid_{args.model}.json")
    cache_dir = _default_cache_dir(args)
    if args.stage == "states":
        return run_states_stage(args, output_path, cache_dir)
    if args.stage == "measure":
        return run_measure_stage(args, output_path, cache_dir)
    return run_select_stage(args, output_path)


if __name__ == "__main__":
    raise SystemExit(main())
