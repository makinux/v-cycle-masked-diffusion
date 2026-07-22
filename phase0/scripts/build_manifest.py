"""W1: corpus acquisition -> per-cell splits -> frozen SHA-256 manifests.

Protocol v1.4 (2, 8):
- cells: sequence length L in {2048, 4096, 8192}; per cell tuning=32,
  eval pool=256 (superset; n_eval fixed at A1), holdout H=128
- plus 128 rollout prompt documents (H side), disjoint from all cells
- documents qualify for a cell if min(len_llada, len_dream) >= L
- corpus: FineWeb-Edu sampled stream (no official validation split exists;
  provenance recorded) + PG19 validation
- texts cached under phase0/data/corpus/ (gitignored); manifests committed
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# data.py は標準ライブラリのみに依存する。phase0.src パッケージの __init__ は
# torch を連鎖 import するため、venv(torch なし)でも動くようファイル直接ロードする。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase0_data", REPO / "phase0" / "src" / "data.py")
_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_data)
create_manifest = _data.create_manifest
split_document_ids = _data.split_document_ids

CELLS = (8192, 4096, 2048)  # longest-first assignment
QUOTA = {"tuning": 32, "eval": 256, "holdout": 128}
PROMPT_QUOTA = 128
PROMPT_MIN_TOKENS = 1024
CHARS_PER_TOKEN_LOWER_BOUND = 2.0  # cheap prefilter before tokenizing


def load_tokenizers(cache_dir: Path):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    specs = {
        "llada": "GSAI-ML/LLaDA-8B-Base",
        "dream": "Dream-org/Dream-v0-Base-7B",
    }
    out, meta = {}, {}
    for name, repo in specs.items():
        path = hf_hub_download(repo, "tokenizer.json", cache_dir=str(cache_dir))
        out[name] = Tokenizer.from_file(path)
        meta[name] = {"repo": repo, "file_sha256": sha256(Path(path).read_bytes()).hexdigest()}
    return out, meta


def min_token_len(text: str, tokenizers: dict) -> int:
    return min(len(tok.encode(text, add_special_tokens=False).ids) for tok in tokenizers.values())


def iter_pg19():
    from datasets import load_dataset

    stream = load_dataset("deepmind/pg19", split="validation", streaming=True)
    for i, row in enumerate(stream):
        text = row.get("text") or row.get("book_text") or ""
        yield f"pg19:validation:{i}", text


def iter_fineweb(limit: int):
    from datasets import load_dataset

    stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for i, row in enumerate(stream):
        if i >= limit:
            return
        yield f"fineweb_edu:sample-10BT:train:{i}", row.get("text") or ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "phase0" / "data"))
    ap.add_argument("--stream-limit", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=20260722)
    args = ap.parse_args()

    out_dir = Path(args.out)
    corpus_dir = out_dir / "corpus"
    cache_dir = out_dir / "cache"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    tokenizers, tok_meta = load_tokenizers(cache_dir)

    need_per_cell = sum(QUOTA.values())
    pool: dict[int, list[str]] = {c: [] for c in CELLS}
    prompt_pool: list[str] = []
    documents: dict[str, Path] = {}
    pg19_error = None

    def cells_full() -> bool:
        return all(len(pool[c]) >= need_per_cell + 24 for c in CELLS) and len(prompt_pool) >= PROMPT_QUOTA + 12

    def consider(doc_id: str, text: str) -> None:
        if not text or len(text) < CELLS[-1] * CHARS_PER_TOKEN_LOWER_BOUND:
            return
        # cheap char prefilter: skip exact tokenization for texts that cannot
        # plausibly reach the smallest cell
        n = min_token_len(text, tokenizers)
        target = None
        for c in CELLS:  # longest-first
            if n >= c and len(pool[c]) < need_per_cell + 24:
                target = c
                break
        if target is None:
            if n >= PROMPT_MIN_TOKENS and len(prompt_pool) < PROMPT_QUOTA + 12:
                prompt_pool.append(doc_id)
            else:
                return
        else:
            pool[target].append(doc_id)
        path = corpus_dir / (doc_id.replace(":", "_") + ".txt")
        path.write_text(text, encoding="utf-8")
        documents[doc_id] = path

    try:
        for doc_id, text in iter_pg19():
            consider(doc_id, text)
    except Exception as exc:  # PG19 loading can fail; recorded as deviation
        pg19_error = f"{type(exc).__name__}: {exc}"

    for doc_id, text in iter_fineweb(args.stream_limit):
        if cells_full():
            break
        consider(doc_id, text)

    summary: dict = {
        "seed": args.seed,
        "stream_limit": args.stream_limit,
        "tokenizers": tok_meta,
        "pg19_error": pg19_error,
        "corpus_provenance": {
            "fineweb_edu": "HuggingFaceFW/fineweb-edu, config=sample-10BT, split=train, streaming order, offset 0..stream_limit",
            "pg19": "deepmind/pg19, split=validation, streaming order",
            "note": "FineWeb-Edu has no official validation split; the sampled stream range above is the frozen provenance. Phase-1 training data must exclude this range.",
        },
        "cells": {},
    }

    for cell in CELLS:
        ids = pool[cell]
        quota = dict(QUOTA)
        shortfall = {}
        if len(ids) < sum(quota.values()):
            # keep tuning and holdout if possible; shrink the eval pool first
            deficit = sum(quota.values()) - len(ids)
            take = min(deficit, quota["eval"])
            quota["eval"] -= take
            deficit -= take
            if deficit > 0:
                take = min(deficit, quota["holdout"])
                quota["holdout"] -= take
                deficit -= take
            if deficit > 0:
                quota["tuning"] -= deficit
            shortfall = {"requested": dict(QUOTA), "granted": dict(quota)}
        splits = split_document_ids(
            ids[: sum(quota.values())],
            tuning_size=quota["tuning"],
            eval_size=quota["eval"],
            holdout_size=quota["holdout"],
            seed=args.seed + cell,
        )
        manifest_path = out_dir / f"manifest_L{cell}.json"
        create_manifest(splits, manifest_path, documents={k: documents[k] for k in
                        splits.tuning + splits.eval + splits.holdout})
        summary["cells"][f"L{cell}"] = {
            "available": len(ids),
            "tuning": len(splits.tuning),
            "eval_pool": len(splits.eval),
            "holdout": len(splits.holdout),
            "shortfall": shortfall or None,
            "manifest": manifest_path.name,
        }

    prompt_ids = prompt_pool[:PROMPT_QUOTA]
    prompt_manifest = out_dir / "manifest_prompts.json"
    create_manifest({"tuning": [], "eval": [], "holdout": prompt_ids}, prompt_manifest,
                    documents={k: documents[k] for k in prompt_ids})
    summary["prompts"] = {"holdout": len(prompt_ids), "manifest": prompt_manifest.name,
                          "prefix_rule": "first 256 tokens under each model tokenizer"}

    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary["cells"], indent=2))
    print("prompts:", len(prompt_ids), "| pg19_error:", pg19_error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
