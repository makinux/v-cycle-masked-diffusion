"""Run the protocol-v1.4/A0 W2 blinded variance pilot on one real model.

Examples (repository root, dev187)::

    python phase0/scripts/w2_pilot.py --model llada
    python phase0/scripts/w2_pilot.py --model dream
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import platform
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.data import verify_manifest
from phase0.src.measurement import (
    HIGH_MASK_BAND,
    PILOT_MEMBERS,
    PILOT_RHO,
    generate_sgen_states,
    make_blind_assignment,
    measure_sampled_states,
    seal_blind_map,
)


PILOT_SEED = 6_102_041
BLIND_SEED = 6_102_099
PRIMARY_SEQUENCE_LENGTH = {"llada": 4096, "dream": 2048}
BLIND_MAP_PATH = Path("phase0/data/pilot_blind_map.json")

CONVENTIONS = {
    "protocol": "phase0-prereg-A0, protocol v1.4 sections 6.0--6.2 plus Appendix A",
    "state_type": "S-gen from the checkpoint's official scheduler with trace/history enabled",
    "primary_condition": {
        "rho": PILOT_RHO,
        "replacement_scope": "all layers and all query heads",
        "routing": "G-a (query-head routing; neither provisional member has a separate G-b knob)",
        "mask_ratio_band": list(HIGH_MASK_BAND),
    },
    "teacher": "NoOpAttentionHook-equipped forward (same materialized manual-SDPA path as hooked forwards)",
    "mask_ratio_denominator": "generated suffix only; prompt prefix tokens are excluded",
    "state_sampling": (
        "post-transition trace states in the closed generated-suffix mask-rate band "
        "[0.75,0.95], sampled at deterministic equal chronological intervals including endpoints"
    ),
    "measurement_positions": "currently masked positions in the generated suffix",
    "document_unit": "one tuning document prefix x one fixed trajectory seed",
    "aggregation": (
        "position pairs across sampled states -> document median; Jaccard components "
        "-> median across sampled states"
    ),
    "jaccard_k": (
        "the next official scheduler transition's transfer count, capped by the "
        "number of measured masked positions"
    ),
    "pilot_family_members": {
        "pool_candidate": PILOT_MEMBERS["pool"],
        "sparse_candidate": PILOT_MEMBERS["sparse"],
        "status": "provisional pilot-only representatives; W3 selects frozen C-match representatives",
    },
    "blind_labels": ["arm_A", "arm_B"],
    "blind_map": (
        "arm correspondence and its fixed random seed are stored only in "
        "phase0/data/pilot_blind_map.json; analysis code does not read that file"
    ),
    "budget": (
        "both pilot members use rho=1/8 I-match parameters. This pilot estimates "
        "variance at I-match unit cost; C-match representative selection is deferred to W3"
    ),
}

ASSUMPTIONS = [
    "The primary per-model sequence length is 4096 for LLaDA and 2048 for Dream; each prompt is the frozen tuning document prefix of primary_length - gen_length tokens.",
    "Mask rate t for an S-gen snapshot is the fraction of still-masked generated-suffix tokens. Replacement is enforced by selecting only high-band states rather than by the hook's whole-sequence mask_ratio selector.",
    "Temperature and algorithm temperature are zero; trajectory seeds are nevertheless fixed and recorded so any checkpoint-side stochastic operation is paired reproducibly.",
    "The W2 pilot measures only the two provisional family members requested by the task. It does not measure the five-seed random-sparse null, C-match, low-band rollout damage, or important-head ablation.",
    "State-level scalar components are retained inside each document row solely to estimate ICC/correlation; the inferential sampling unit remains the document (prompt x seed).",
    "A failed trajectory is missing as a whole and is retained as a failed document row; no retry or replacement document is used.",
]


def _load_real_adapter(model_name: str) -> Any:
    from phase0.src.adapters import DreamAdapter, LLaDAAdapter

    if model_name == "llada":
        return LLaDAAdapter().load()
    if model_name == "dream":
        return DreamAdapter().load()
    raise ValueError(model_name)


def _document_path(corpus_dir: Path, document_id: str) -> Path:
    return corpus_dir / f"{document_id.replace(':', '_')}.txt"


def load_tuning_prompts(
    adapter: Any,
    *,
    model_name: str,
    trajectories: int,
    gen_length: int,
    data_dir: Path = Path("phase0/data"),
    seq_len: int | None = None,
) -> tuple[list[tuple[str, Tensor]], dict[str, Any]]:
    """Load verified tuning documents and tokenize deterministic prefixes."""

    target_length = seq_len or PRIMARY_SEQUENCE_LENGTH[model_name]
    prompt_length = target_length - gen_length
    if prompt_length <= 0:
        raise ValueError(
            f"gen_length={gen_length} leaves no prompt at primary length {target_length}"
        )
    manifest_path = data_dir / f"manifest_L{target_length}.json"
    corpus_dir = data_dir / "corpus"
    manifest = verify_manifest(manifest_path)
    document_ids = [str(value) for value in manifest["splits"].get("tuning", [])]
    if len(document_ids) < trajectories:
        raise RuntimeError(
            f"frozen tuning split has {len(document_ids)} documents, need {trajectories}"
        )
    selected = document_ids[:trajectories]
    tokenizer = adapter.tokenizer
    prompts: list[tuple[str, Tensor]] = []
    paths: list[str] = []
    for document_id in selected:
        path = _document_path(corpus_dir, document_id)
        raw = path.read_bytes()
        expected = manifest.get("document_sha256", {}).get(document_id)
        if not isinstance(expected, str) or sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"frozen corpus digest mismatch: {document_id}")
        encoded = tokenizer(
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
        "document_ids": selected,
        "paths": paths,
        "primary_sequence_length": target_length,
        "maximum_prompt_length": prompt_length,
    }


def run_pilot(
    adapter: Any,
    prompts: Sequence[tuple[str, Tensor]],
    *,
    model_name: str,
    states_per_traj: int,
    gen_length: int,
    steps: int,
    blind_assignment: Mapping[str, Mapping[str, str]],
    seed: int = PILOT_SEED,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run all trajectories, retaining one failure row per caught exception."""

    emit = progress or (lambda _message: None)
    rows: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    total = len(prompts)
    for index, (document_id, prompt_ids) in enumerate(prompts):
        trajectory_seed = int(seed + index)
        started = time.perf_counter()
        try:
            sampled = generate_sgen_states(
                adapter,
                prompt_ids,
                model_name=model_name,
                trajectory_seed=trajectory_seed,
                gen_length=gen_length,
                steps=steps,
                states_per_traj=states_per_traj,
            )
            measured = measure_sampled_states(
                adapter,
                sampled,
                prompt_length=prompt_ids.shape[-1],
                blind_assignment=blind_assignment,
            )
            row = {
                "trajectory_index": index,
                "document_id": str(document_id),
                "trajectory_seed": trajectory_seed,
                **measured,
            }
            status = "ok"
        except Exception as error:  # one trajectory must not abort the pilot
            row = {
                "trajectory_index": index,
                "document_id": str(document_id),
                "trajectory_seed": trajectory_seed,
                "failed": True,
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error)[:2000],
                },
            }
            status = f"failed:{type(error).__name__}"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elapsed = time.perf_counter() - started
        row["elapsed_seconds"] = elapsed
        rows.append(row)
        emit(
            f"[pilot] {index + 1:03d}/{total:03d} "
            f"document={document_id} seed={trajectory_seed} "
            f"status={status} seconds={elapsed:.3f}"
        )
    return rows, time.perf_counter() - total_started


def build_report(
    *,
    model_name: str,
    arguments: Mapping[str, Any],
    input_info: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    started_at: datetime,
    elapsed_seconds: float,
    adapter: Any,
) -> dict[str, Any]:
    failures = sum(bool(row.get("failed")) for row in rows)
    return {
        "schema_version": 1,
        "protocol": "MDLM phase0 v1.4/A0 W2 blinded variance pilot",
        "model": model_name,
        "CONVENTIONS": CONVENTIONS,
        "ASSUMPTIONS": ASSUMPTIONS,
        "arguments": dict(arguments),
        "input": dict(input_info),
        "rows": list(rows),
        "execution": {
            "trajectory_seed_base": PILOT_SEED,
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": float(elapsed_seconds),
            "trajectories_requested": len(rows),
            "trajectories_failed": failures,
            "failure_rate": failures / len(rows) if rows else 0.0,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(adapter.device),
            "device_name": (
                torch.cuda.get_device_name(adapter.device)
                if torch.device(adapter.device).type == "cuda"
                else platform.processor() or "cpu"
            ),
            "dtype": str(getattr(adapter, "torch_dtype", "unknown")),
            "hip_runtime": getattr(torch.version, "hip", None),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "dream"), required=True)
    parser.add_argument("--trajectories", type=int, default=32)
    parser.add_argument("--states-per-traj", type=int, default=8)
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="総長の上書き(既定: LLaDA 4096 / Dream 2048)。パイロットの分散推定では"
        " 実行コスト削減のため 2048 への短縮を許容(DEVIATIONS 記録対象)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: phase0/data/pilot_{model}.json",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.trajectories <= 0 or args.states_per_traj <= 0:
        raise ValueError("--trajectories and --states-per-traj must be positive")
    if args.gen_length <= 0 or args.steps <= 0:
        raise ValueError("--gen-length and --steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "the real-model pilot CLI requires CUDA/ROCm; CPU tests call run_pilot directly"
        )

    assignment = make_blind_assignment(BLIND_SEED)
    seal_blind_map(BLIND_MAP_PATH, assignment, seed=BLIND_SEED)
    adapter = _load_real_adapter(args.model)
    prompts, input_info = load_tuning_prompts(
        adapter,
        model_name=args.model,
        trajectories=args.trajectories,
        gen_length=args.gen_length,
        seq_len=args.seq_len,
    )
    started_at = datetime.now(timezone.utc)
    rows, elapsed = run_pilot(
        adapter,
        prompts,
        model_name=args.model,
        states_per_traj=args.states_per_traj,
        gen_length=args.gen_length,
        steps=args.steps,
        blind_assignment=assignment,
        progress=lambda message: print(message, flush=True),
    )
    arguments = {
        "model": args.model,
        "trajectories": args.trajectories,
        "states_per_traj": args.states_per_traj,
        "gen_length": args.gen_length,
        "steps": args.steps,
        "seq_len": args.seq_len,
    }
    report = build_report(
        model_name=args.model,
        arguments=arguments,
        input_info=input_info,
        rows=rows,
        started_at=started_at,
        elapsed_seconds=elapsed,
        adapter=adapter,
    )
    destination = args.out or Path(f"phase0/data/pilot_{args.model}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[pilot] complete model={args.model} rows={len(rows)} "
        f"failures={report['execution']['trajectories_failed']} out={destination}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
