"""Run the frozen A1 M5 head-importance and E7 kappa eligibility check.

Examples (repository root, dev187)::

    python phase0/scripts/a1_kappa_check.py --model llada
    python phase0/scripts/a1_kappa_check.py --model dream

The CLI deliberately has no eval-split input: states and mean vectors are
derived exclusively from the frozen tuning split.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w2_pilot import load_tuning_prompts
from phase0.src.head_importance import (
    KAPPA_NAT,
    KAPPA_SENSITIVITY_NAT,
    TOP_HEAD_FRACTION,
    HeadId,
    HeadMeasurementState,
    collect_head_means,
    kappa_decisions,
    load_head_means,
    measure_batched_head_importance,
    measure_simultaneous_ablation,
    save_head_means,
    select_top_heads,
)
from phase0.src.measurement import HIGH_MASK_BAND, generate_sgen_states


A1_SEED = 6_102_201
GEN_LENGTH = 256
SCHEDULER_STEPS = 64

CONVENTIONS = {
    "protocol": "phase0-prereg-A0R; M5 and E7 plus Appendix A",
    "split": "tuning only; no eval document or eval output is read",
    "state_type": "official-scheduler S-gen snapshots",
    "mask_ratio_band": list(HIGH_MASK_BAND),
    "teacher": (
        "NoOpAttentionHook-equipped forward using the same materialized manual-SDPA "
        "path as every ablated forward"
    ),
    "head_unit": "query head (G-a/GQA aligned), identified by layer and query-head index",
    "mean_ablation": (
        "replace the post-AV attention output at every query position by that query "
        "head's tuning mean vector, averaged across all positions and sampled states"
    ),
    "importance": (
        "per-token KL(p_full||p_single-head-ablated), masked generated-suffix "
        "positions across states -> conventional within-document median -> "
        "conventional between-document median"
    ),
    "eligibility": (
        "the frozen top-20% query-head set is ablated simultaneously; per-token "
        "KL -> within-document median -> between-document median >= 0.1 nat"
    ),
    "median": "average of the two central order statistics for even sample sizes",
    "top_20_percent_rounding": "ceil(0.20 * total query heads)",
    "top_head_ties": "descending importance, then ascending (layer, query head)",
}

ASSUMPTIONS = [
    "The requested sequence length includes a fixed 256-token generated suffix; the remaining prefix is taken from each frozen tuning document.",
    "The attention-output mean uses every sequence position, as required by the unqualified position-direction mean in M5; KL aggregation uses only currently masked generated-suffix positions, matching the main measurement condition.",
    "A top-20% count that is not integral is rounded upward. This makes the selected set contain at least 20% of query heads and is frozen deterministically in the JSON.",
    "One trajectory is generated per tuning document with a distinct recorded seed; states within that trajectory are deterministic equally spaced high-band snapshots.",
]


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _sha256_file(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return {"git_commit": commit, "git_dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unavailable", "git_dirty": None}


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_measurement_states(
    adapter: Any,
    prompts: Sequence[tuple[str, torch.Tensor]],
    *,
    model_name: str,
    states_per_doc: int,
    seed: int = A1_SEED,
    progress: Any = None,
) -> tuple[list[HeadMeasurementState], list[dict[str, Any]]]:
    """Generate and retain the frozen high-band states for every tuning doc."""

    if states_per_doc <= 0:
        raise ValueError("states_per_doc must be positive")
    emit = progress or (lambda _message: None)
    states: list[HeadMeasurementState] = []
    state_rows: list[dict[str, Any]] = []
    for document_index, (document_id, prompt_ids) in enumerate(prompts):
        trajectory_seed = int(seed + document_index)
        sampled = generate_sgen_states(
            adapter,
            prompt_ids,
            model_name=model_name,
            trajectory_seed=trajectory_seed,
            gen_length=GEN_LENGTH,
            steps=SCHEDULER_STEPS,
            states_per_traj=states_per_doc,
        )
        for state_index, item in enumerate(sampled):
            mask = item.state[0].eq(int(adapter.mask_token_id))
            mask[: prompt_ids.shape[-1]] = False
            states.append(
                HeadMeasurementState(
                    document_id=str(document_id),
                    state=item.state.detach(),
                    measurement_mask=mask.detach(),
                    step=item.scheduler_step,
                )
            )
            state_rows.append(
                {
                    "document_id": str(document_id),
                    "trajectory_seed": trajectory_seed,
                    "state_index_within_document": state_index,
                    "history_index": item.history_index,
                    "scheduler_step": item.scheduler_step,
                    "generated_suffix_mask_ratio": item.mask_ratio,
                    "measurement_position_count": int(mask.sum().item()),
                }
            )
        emit(
            f"[states] document={document_index + 1}/{len(prompts)} "
            f"id={document_id} seed={trajectory_seed} states={len(sampled)}"
        )
    return states, state_rows


def _head_rows(result: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for head_id in sorted(result.importance):
        rows.append(
            {
                "id": head_id.canonical,
                "layer": head_id.layer,
                "query_head": head_id.head,
                "importance_kl_nat": float(result.importance[head_id]),
                "per_document_kl_nat": {
                    document_id: float(value)
                    for document_id, value in result.per_document[head_id].items()
                },
            }
        )
    return rows


def _shape_summary(head_ids: Sequence[HeadId]) -> dict[str, Any]:
    layer_heads: dict[int, int] = {}
    for head_id in head_ids:
        layer_heads[head_id.layer] = max(layer_heads.get(head_id.layer, 0), head_id.head + 1)
    return {
        "layers": len(layer_heads),
        "query_heads_total": len(head_ids),
        "query_heads_per_layer": {
            str(layer): heads for layer, heads in sorted(layer_heads.items())
        },
    }


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--docs", type=int, default=8)
    parser.add_argument("--states-per-doc", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-heads", type=int, default=8)
    parser.add_argument(
        "--importance-states",
        type=int,
        default=0,
        help="head ランキングに使う状態数(0=全状態)。平均収集と kappa 同時 ablation は"
        " 常に全状態を使う。ランキングだけ状態数に比例して重いための分離",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="default: phase0/data/kappa_{model}.json",
    )
    parser.add_argument(
        "--means-out", type=Path, default=None,
        help="default: phase0/data/head_means_{model}.pt",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.docs <= 0 or args.states_per_doc <= 0 or args.batch_heads <= 0:
        raise ValueError("--docs, --states-per-doc, and --batch-heads must be positive")
    if args.seq_len <= GEN_LENGTH:
        raise ValueError(f"--seq-len must exceed the fixed gen length {GEN_LENGTH}")
    if not torch.cuda.is_available():
        raise RuntimeError("A1 real-model kappa measurement requires CUDA/ROCm")

    destination = args.out or Path(f"phase0/data/kappa_{args.model}.json")
    means_path = args.means_out or Path(f"phase0/data/head_means_{args.model}.pt")
    started_at = datetime.now(timezone.utc)
    total_started = time.perf_counter()
    timings: dict[str, float] = {}
    emit = lambda message: print(message, flush=True)

    phase_started = time.perf_counter()
    adapter = _load_real_adapter(args.model)
    if getattr(adapter, "torch_dtype", None) != torch.bfloat16:
        raise RuntimeError("the frozen A1 condition requires a bf16 model adapter")
    prompts, input_info = load_tuning_prompts(
        adapter,
        model_name=args.model,
        trajectories=args.docs,
        gen_length=GEN_LENGTH,
        seq_len=args.seq_len,
    )
    expected_prompt_length = args.seq_len - GEN_LENGTH
    if any(prompt.shape != (1, expected_prompt_length) for _, prompt in prompts):
        raise RuntimeError(
            "a frozen tuning document tokenized shorter than the requested exact "
            f"sequence length {args.seq_len}"
        )
    states, state_rows = build_measurement_states(
        adapter,
        prompts,
        model_name=args.model,
        states_per_doc=args.states_per_doc,
        progress=emit,
    )
    if any(item.state.shape[1] != args.seq_len for item in states):
        raise RuntimeError("official scheduler returned a state of unexpected length")
    _synchronize()
    timings["load_and_state_generation"] = time.perf_counter() - phase_started

    phase_started = time.perf_counter()
    collected = collect_head_means(adapter, states, progress=emit)
    save_head_means(
        means_path,
        collected,
        model=args.model,
        metadata={
            "split": "tuning",
            "manifest_sha256": input_info["manifest_sha256"],
            "document_ids": input_info["document_ids"],
            "sequence_length": args.seq_len,
            "states_per_document": args.states_per_doc,
            "seed": A1_SEED,
            "mean_axes": "sampled tuning states and all sequence positions",
        },
    )
    means_sha256 = _sha256_file(means_path)
    # Subsequent measurements use the serialized-and-reloaded artifact, not the
    # mutable collector, so the SHA-addressed object is exactly what is frozen.
    frozen = load_head_means(means_path)
    _synchronize()
    timings["mean_collection_and_freeze"] = time.perf_counter() - phase_started
    emit(
        f"[means] frozen heads={len(frozen.means)} states={frozen.states} "
        f"sha256={means_sha256} path={means_path}"
    )

    phase_started = time.perf_counter()
    if args.importance_states and args.importance_states < len(states):
        importance_states = list(states[: args.importance_states])
        emit(
            f"[importance] ranking uses {len(importance_states)}/{len(states)} states "
            "(means and kappa ablation still use all states)"
        )
    else:
        importance_states = list(states)
    importance = measure_batched_head_importance(
        adapter,
        importance_states,
        frozen.means,
        batch_heads=args.batch_heads,
        progress=emit,
    )
    _synchronize()
    timings["batched_head_importance"] = time.perf_counter() - phase_started
    top_heads = select_top_heads(importance.importance, fraction=TOP_HEAD_FRACTION)
    emit(
        f"[importance] frozen top={len(top_heads)}/{len(importance.importance)} "
        f"fraction={len(top_heads) / len(importance.importance):.6f}"
    )

    phase_started = time.perf_counter()
    simultaneous = measure_simultaneous_ablation(
        adapter,
        states,
        frozen.means,
        top_heads,
        progress=emit,
    )
    _synchronize()
    timings["simultaneous_ablation"] = time.perf_counter() - phase_started
    decisions = kappa_decisions(simultaneous.median)
    elapsed = time.perf_counter() - total_started

    shape = _shape_summary(sorted(frozen.means))
    max_heads_per_layer = max(shape["query_heads_per_layer"].values())
    transient_attention_bytes = (
        args.batch_heads * max_heads_per_layer * args.seq_len * args.seq_len * 4
    )
    head_batches_per_state = math.ceil(len(frozen.means) / args.batch_heads)
    report = {
        "schema_version": 1,
        "protocol": "phase0-prereg-A0R A1 M5/E7 eligibility",
        "model": args.model,
        "CONVENTIONS": CONVENTIONS,
        "ASSUMPTIONS": ASSUMPTIONS,
        "arguments": {
            "model": args.model,
            "docs": args.docs,
            "states_per_doc": args.states_per_doc,
            "importance_states": len(importance_states),
            "seq_len": args.seq_len,
            "batch_heads": args.batch_heads,
            "gen_length": GEN_LENGTH,
            "scheduler_steps": SCHEDULER_STEPS,
        },
        "input": input_info | {"sampled_states": state_rows},
        "model_shape_from_hook": shape,
        "head_means": {
            "path": str(means_path),
            "sha256": means_sha256,
            "storage_dtype": "torch.float32",
            "states": frozen.states,
            "vectors": len(frozen.means),
            "counts_per_vector": sorted(set(frozen.counts.values())),
        },
        "head_importance": {
            "all_heads": _head_rows(importance),
            "top_fraction_requested": TOP_HEAD_FRACTION,
            "top_count": len(top_heads),
            "top_fraction_realized": len(top_heads) / len(frozen.means),
            "top_head_ids": [head_id.canonical for head_id in top_heads],
            "top_heads": [
                {
                    "id": head_id.canonical,
                    "layer": head_id.layer,
                    "query_head": head_id.head,
                    "importance_kl_nat": float(importance.importance[head_id]),
                }
                for head_id in top_heads
            ],
            "document_position_counts": dict(importance.document_position_counts),
        },
        "simultaneous_ablation": {
            "head_ids": [head_id.canonical for head_id in top_heads],
            "per_document_kl_nat": dict(simultaneous.per_document),
            "document_position_counts": dict(simultaneous.document_position_counts),
            "between_document_median_kl_nat": simultaneous.median,
            "kappa": decisions["primary"],
            "kappa_sensitivity": decisions["sensitivity"],
        },
        "performance": {
            "heads_per_expanded_forward": args.batch_heads,
            "head_batches_per_state": head_batches_per_state,
            "states": len(states),
            "importance_ablated_forwards": importance.ablated_forward_count,
            "importance_full_teacher_forwards": importance.full_forward_count,
            "simultaneous_ablated_forwards": simultaneous.ablated_forward_count,
            "simultaneous_full_teacher_forwards": simultaneous.full_forward_count,
            "mean_collection_forwards": len(states),
            "measurement_forwards_total": (
                len(states)
                + importance.ablated_forward_count
                + importance.full_forward_count
                + simultaneous.ablated_forward_count
                + simultaneous.full_forward_count
            ),
            "naive_single_head_ablated_forwards": len(states) * len(frozen.means),
            "single_head_forward_count_reduction": (
                len(states) * len(frozen.means) / importance.ablated_forward_count
            ),
            "estimated_materialized_attention_transient_bytes_per_layer": transient_attention_bytes,
            "estimated_materialized_attention_transient_gib_per_layer": (
                transient_attention_bytes / 2**30
            ),
            "note": (
                "The fp32 B*H*L*L attention matrix is transient per layer; model "
                "activations, logits, Q/K/V, allocator workspace, and parameters are additional."
            ),
        },
        "execution": {
            "seed": A1_SEED,
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "phase_seconds": timings,
            "batch_heads": args.batch_heads,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(adapter.device),
            "device_name": torch.cuda.get_device_name(adapter.device),
            "dtype": str(adapter.torch_dtype),
            "hip_runtime": getattr(torch.version, "hip", None),
            "sha256": {
                "head_means": means_sha256,
                "script": _sha256_file(Path(__file__)),
                "head_importance_module": _sha256_file(
                    Path(__file__).resolve().parents[1] / "src" / "head_importance.py"
                ),
                "input_manifest": input_info["manifest_sha256"],
            },
        }
        | _git_state(),
        "frozen_constants": {
            "kappa_nat": KAPPA_NAT,
            "kappa_sensitivity_nat": list(KAPPA_SENSITIVITY_NAT),
            "top_head_fraction": TOP_HEAD_FRACTION,
            "eligibility_comparison": ">=",
            "split": "tuning",
            "dtype": "bfloat16",
        },
    }
    _write_report(destination, report)
    print(
        f"[kappa] {decisions['primary']['decision']} "
        f"median={simultaneous.median:.9g} threshold={KAPPA_NAT:g} "
        f"out={destination}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
