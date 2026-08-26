"""Measure the post-B, direction-blind C-match variance bridge on dev187.

Only arm-reversal-invariant aggregate statistics are serialized.  In
particular, signed document values and signed location summaries exist only in
memory long enough to calculate document SDs.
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
from typing import Any, Iterator, Mapping, Sequence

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
    _measure_document,
    _official_trace,
)
from phase0.src.data import verify_manifest
from phase0.src.flops import CMatchShape, CMatchTrajectory
from phase0.src.hooks import NoOpAttentionHook
from phase0.src.measurement import equally_spaced_indices
from phase0.src.w3 import approximator_kwargs


BRIDGE_RHO = 1.0 / 8.0
BRIDGE_SEED = 6_103_541
BOOTSTRAP_SEED = 6_103_571
SD_BOOTSTRAP_RESAMPLES = 2_000
ESTIMANDS = ("E2", "E3", "E4")

CONVENTIONS = {
    "split": "tuning only; eval and holdout H are neither loaded nor inspected",
    "document_selection": (
        "lexicographically sort the 32 frozen tuning document IDs and take the "
        "first requested documents (12 by default)"
    ),
    "tuning_overlap": (
        "all 32 tuning documents were used by W3, so a disjoint bridge sample is "
        "impossible; overlap is allowed because the bridge estimates variance, "
        "not a location effect"
    ),
    "condition": (
        "phase0-prereg-B primary pool and sparse representatives, their frozen "
        "C-match rho=1/8 parameters, all layers/query heads, G-a, S-gen high band"
    ),
    "sequence_length": (
        "L=2048 is the confirmatory bridge cell for both models; LLaDA L=4096 "
        "is exploratory only"
    ),
    "teacher": "NoOpAttentionHook-equipped materialized manual-SDPA forward",
    "aggregation_unit": "document; positions across sampled states -> document median",
    "estimands": {
        "E2": "sparse KL error minus pool KL error",
        "E3": "sparse H-floor NKL error minus pool H-floor NKL error",
        "E4": "pool top-K Jaccard minus sparse top-K Jaccard",
    },
    "direction_blinding": (
        "serialize only arm-reversal-invariant SD, SD interval, absolute arm "
        "correlation, and missingness; never serialize signed locations or document values"
    ),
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


def load_bridge_prompts(
    adapter: Any,
    *,
    docs: int,
    seq_len: int,
    data_dir: Path = Path("phase0/data"),
) -> tuple[list[tuple[str, Tensor]], dict[str, Any]]:
    """Load the frozen tuning split using the A1R lexicographic rule."""

    prompt_length = seq_len - GEN_LENGTH
    if prompt_length <= 0:
        raise ValueError("sequence length must exceed the generated suffix length")
    manifest_path = data_dir / f"manifest_L{seq_len}.json"
    manifest = verify_manifest(manifest_path)
    tuning_ids = sorted(str(value) for value in manifest["splits"].get("tuning", []))
    if len(tuning_ids) < docs:
        raise RuntimeError(f"frozen tuning split has {len(tuning_ids)} documents, need {docs}")
    selected = tuning_ids[:docs]
    prompts: list[tuple[str, Tensor]] = []
    paths: list[str] = []
    for document_id in selected:
        path = _document_path(data_dir / "corpus", document_id)
        raw = path.read_bytes()
        expected = manifest.get("document_sha256", {}).get(document_id)
        if not isinstance(expected, str) or sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"frozen corpus digest mismatch: {document_id}")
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
        "manifest_split": "tuning",
        "selection_rule": "sorted(tuning_document_ids)[:docs]",
        "document_ids": selected,
        "paths": paths,
    }


def load_frozen_representatives(
    model: str,
    path: Path = Path("phase0/data/representatives.json"),
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("split") != "tuning" or payload.get("eval_accessed") is not False:
        raise RuntimeError("representative manifest is not the frozen tuning-only B artifact")
    try:
        selected = {
            family: dict(payload["models"][model]["families"][family]["primary"])
            for family in ("pool", "sparse")
        }
    except KeyError as error:
        raise RuntimeError(f"representative manifest lacks model={model}") from error
    for family, row in selected.items():
        if not math.isclose(float(row["rho"]), BRIDGE_RHO, abs_tol=1e-12):
            raise RuntimeError(f"{model}/{family} primary is not frozen at rho=1/8")
        if not bool(row.get("eligible", False)):
            raise RuntimeError(f"{model}/{family} primary is not eligible")
    return selected, {"path": str(path), "sha256": sha256(raw).hexdigest()}


def _finite_sd(values: Sequence[float]) -> float | None:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    return float(np.std(finite, ddof=1)) if finite.size >= 2 else None


def _sd_interval(
    values: Sequence[float], *, resamples: int, seed: int
) -> dict[str, Any]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if finite.size < 2:
        return {"lower_95": None, "upper_95": None, "valid_resamples": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, finite.size, size=(resamples, finite.size))
    sampled = np.std(finite[draws], axis=1, ddof=1)
    usable = sampled[np.isfinite(sampled)]
    lower, upper = np.percentile(usable, (2.5, 97.5))
    return {
        "lower_95": float(lower),
        "upper_95": float(upper),
        "valid_resamples": int(usable.size),
    }


def _absolute_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    pairs = np.asarray(
        [(a, b) for a, b in zip(left, right, strict=True) if math.isfinite(a) and math.isfinite(b)],
        dtype=float,
    )
    if pairs.shape[0] < 2 or np.std(pairs[:, 0]) == 0 or np.std(pairs[:, 1]) == 0:
        return None
    return abs(float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]))


def summarize_bridge_documents(
    documents: Sequence[Mapping[str, Mapping[str, float]]],
    *,
    requested_docs: int | None = None,
    bootstrap_resamples: int = SD_BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return only arm-reversal-invariant document-scale bridge statistics."""

    if bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    total = len(documents) if requested_docs is None else int(requested_docs)
    if total < len(documents) or total <= 0:
        raise ValueError("requested_docs must be positive and cover supplied documents")
    result: dict[str, Any] = {}
    for index, name in enumerate(ESTIMANDS):
        pool = [float(row["pool"].get(name, math.nan)) for row in documents]
        sparse = [float(row["sparse"].get(name, math.nan)) for row in documents]
        if name in {"E2", "E3"}:
            paired = [b - a for a, b in zip(pool, sparse, strict=True)]
        else:
            paired = [a - b for a, b in zip(pool, sparse, strict=True)]
        finite_count = sum(math.isfinite(value) for value in paired)
        result[name] = {
            "sd_bridge": _finite_sd(paired),
            "sd_ddof": 1,
            "sd_bootstrap_95": _sd_interval(
                paired,
                resamples=bootstrap_resamples,
                seed=seed + 10_007 * index,
            ),
            "absolute_arm_correlation": _absolute_correlation(pool, sparse),
            "documents_valid": finite_count,
            "documents_missing": total - finite_count,
            "missing_rate": (total - finite_count) / total,
        }
    return result


def _shape(adapter: Any, seq_len: int) -> CMatchShape:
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


def _build_document_cache(
    adapter: Any,
    prompt: Tensor,
    *,
    model: str,
    document_id: str,
    trajectory_index: int,
    states_per_doc: int,
) -> dict[str, Any]:
    trajectory_seed = BRIDGE_SEED + trajectory_index
    trace = _official_trace(adapter, prompt, model_name=model, seed=trajectory_seed)
    states = _input_states(prompt, trace, int(adapter.mask_token_id))
    ratios = []
    for state in states:
        suffix = state[prompt.shape[-1] :]
        ratios.append(float(suffix.eq(int(adapter.mask_token_id)).float().mean().item()))
    replacement = [i for i, ratio in enumerate(ratios) if HIGH_BAND[0] <= ratio <= HIGH_BAND[1]]
    local = equally_spaced_indices(len(replacement), states_per_doc)
    sampled = [replacement[i] for i in local]
    teachers: list[Tensor] = []
    sample_rows: list[dict[str, Any]] = []
    device = torch.device(adapter.device)
    with _installed(adapter, NoOpAttentionHook()):
        for state_index in sampled:
            state = states[state_index : state_index + 1].to(device)
            measurement = state[0].eq(int(adapter.mask_token_id))
            measurement[: prompt.shape[-1]] = False
            positions = torch.nonzero(measurement, as_tuple=False).flatten()
            if positions.numel() == 0:
                raise RuntimeError("sampled bridge state has no masked suffix positions")
            _sync(device)
            logits = adapter.forward_logits(state, step=state_index)
            _sync(device)
            teachers.append(logits[0].index_select(0, positions).to(torch.bfloat16).cpu())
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
            del state, logits
    return {
        "model": model,
        "document_id": document_id,
        "trajectory_index": trajectory_index,
        "trajectory_seed": trajectory_seed,
        "prompt_length": int(prompt.shape[-1]),
        "mask_token_id": int(adapter.mask_token_id),
        "trajectory_states": states,
        "mask_ratios": ratios,
        "replacement_indices": replacement,
        "samples": sample_rows,
        "teacher_logits": teachers,
    }


def _arm_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    return {
        "E2": float(row["position_pair_kl_median"]),
        "E3": float(row["entropy_normalized_kl_median"]),
        "E4": float(row["topk_jaccard_median"]),
    }


def run_bridge(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("the real-model bridge requires CUDA/ROCm on dev187")
    if args.seq_len != 2048:
        raise ValueError("A1R confirmatory bridge requires --seq-len 2048")
    representatives, representative_input = load_frozen_representatives(args.model)
    adapter = _load_real_adapter(args.model)
    prompts, input_info = load_bridge_prompts(
        adapter, docs=args.docs, seq_len=args.seq_len
    )
    shape = _shape(adapter, args.seq_len)
    internal_documents: list[dict[str, dict[str, float]]] = []
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, (document_id, prompt) in enumerate(prompts):
        doc_started = time.perf_counter()
        try:
            cache = _build_document_cache(
                adapter,
                prompt,
                model=args.model,
                document_id=document_id,
                trajectory_index=index,
                states_per_doc=args.states_per_doc,
            )
            arms: dict[str, dict[str, float]] = {}
            for family in ("pool", "sparse"):
                frozen = representatives[family]
                measured, _timing = _measure_document(
                    adapter,
                    cache,
                    member=str(frozen["member"]),
                    kwargs=approximator_kwargs(
                        str(frozen["member"]),
                        frozen["parameters"],
                        model_name=args.model,
                    ),
                    refresh_period=frozen.get("R"),
                )
                arms[family] = _arm_metrics(measured)
            internal_documents.append(arms)
            status = "ok"
        except Exception as error:
            failures.append(
                {
                    "trajectory_index": index,
                    "document_id": document_id,
                    "type": type(error).__name__,
                    "message": str(error)[:2000],
                }
            )
            status = f"failed:{type(error).__name__}"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(
            f"[bridge] {index + 1:02d}/{args.docs:02d} document={document_id} "
            f"status={status} seconds={time.perf_counter() - doc_started:.1f}",
            flush=True,
        )
    statistics_payload = summarize_bridge_documents(
        internal_documents,
        requested_docs=args.docs,
        bootstrap_resamples=SD_BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "schema_version": 1,
        "protocol": "phase0-prereg-A1R C-match variance bridge",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "split": "tuning",
        "eval_accessed": False,
        "holdout_accessed": False,
        "CONVENTIONS": CONVENTIONS,
        "arguments": {
            "model": args.model,
            "docs": args.docs,
            "states_per_doc": args.states_per_doc,
            "seq_len": args.seq_len,
            "rho": BRIDGE_RHO,
            "T_ref": T_REF,
            "gen_length": GEN_LENGTH,
        },
        "input": input_info,
        "representatives": {
            "manifest": representative_input,
            "frozen_primary": {
                family: {
                    "configuration_id": row["configuration_id"],
                    "member": row["member"],
                    "R": row.get("R"),
                    "parameters": row["parameters"],
                }
                for family, row in representatives.items()
            },
        },
        "statistics": statistics_payload,
        "missingness": {
            "documents_requested": args.docs,
            "documents_paired_successful": len(internal_documents),
            "documents_failed": len(failures),
            "failure_rate": len(failures) / args.docs,
            "failures": failures,
        },
        "publication_blinding": {
            "arm_reversal_invariant": True,
            "signed_locations_published": False,
            "signed_document_values_published": False,
            "signed_correlations_published": False,
            "released_statistics": [
                "document SD (ddof=1)",
                "two-sided 95% percentile document-bootstrap SD interval",
                "absolute within-estimand arm correlation",
                "missing rate",
            ],
        },
        "workload": {
            "official_state_generation_forwards": args.docs * T_REF,
            "teacher_cache_forwards": args.docs * args.states_per_doc,
            "minimum_representative_metric_forwards": 2 * args.docs * args.states_per_doc,
            "note": "stateful representatives may add refresh-priming forwards",
        },
        "execution": {
            "elapsed_seconds": time.perf_counter() - started,
            "device": str(adapter.device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": SD_BOOTSTRAP_RESAMPLES,
            "trajectory_seed_base": BRIDGE_SEED,
            "model_shape": {
                "length": shape.length,
                "query_heads": shape.query_heads,
                "kv_heads": shape.kv_heads,
                "head_dim": shape.head_dim,
                "layers": shape.layers,
            },
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--docs", type=int, default=12)
    parser.add_argument("--states-per-doc", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.docs <= 1 or args.states_per_doc <= 0:
        parser.error("--docs must exceed one and --states-per-doc must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_bridge(args)
    destination = args.out or Path(f"phase0/data/bridge_{args.model}.json")
    _atomic_json(destination, report)
    print(f"[bridge] complete model={args.model} out={destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

