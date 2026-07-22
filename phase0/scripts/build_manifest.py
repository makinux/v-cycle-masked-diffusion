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

try:
    # 社内プロキシの TLS 検査環境では certifi ではなく OS 証明書ストアが必要
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# data.py は標準ライブラリのみに依存する。phase0.src パッケージの __init__ は
# torch を連鎖 import するため、venv(torch なし)でも動くようファイル直接ロードする。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase0_data", REPO / "phase0" / "src" / "data.py")
_data = importlib.util.module_from_spec(_spec)
sys.modules["phase0_data"] = _data  # dataclass はモジュールが sys.modules に居ることを要求する
_spec.loader.exec_module(_data)
create_manifest = _data.create_manifest
split_document_ids = _data.split_document_ids

CELLS = (8192, 4096, 2048)  # longest-first assignment
QUOTA = {"tuning": 32, "eval": 256, "holdout": 128}
PROMPT_QUOTA = 128
PROMPT_MIN_TOKENS = 1024
CHARS_PER_TOKEN_LOWER_BOUND = 2.0  # cheap prefilter before tokenizing


def load_tokenizers(cache_dir: Path):
    # huggingface_hub 1.x の共有 httpx クライアントが閉じられる問題を避けるため、
    # 公開ファイルは標準ライブラリで直接取得する(URL と SHA-256 を meta に凍結)。
    from urllib.request import urlopen
    from tokenizers import Tokenizer

    # Dream-org/Dream-v0-Base-7B は tokenizer.json を持たず、Qwen2.5 の BPE
    # (vocab.json + merges.txt)を継承する。plain text のトークン数は
    # Qwen/Qwen2.5-7B の tokenizer.json と同一なので、それを代理に使う。
    # 代理と実トークナイザの残余差は ELIGIBILITY_MARGIN(§main)で吸収する。
    specs = {
        "llada": ("GSAI-ML/LLaDA-8B-Base", "tokenizer.json", None),
        "dream": ("Qwen/Qwen2.5-7B", "tokenizer.json",
                  "proxy for Dream-org/Dream-v0-Base-7B (inherits Qwen2.5 BPE; no tokenizer.json in Dream repo)"),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, meta = {}, {}
    for name, (repo, fname, note) in specs.items():
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        path = cache_dir / f"tokenizer_{name}.json"
        if not path.exists():
            with urlopen(url, timeout=120) as resp:
                path.write_bytes(resp.read())
        out[name] = Tokenizer.from_file(str(path))
        meta[name] = {"repo": repo, "url": url, "file_sha256": sha256(path.read_bytes()).hexdigest()}
        if note:
            meta[name]["note"] = note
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
        for c in CELLS:  # longest-first。2% は代理トークナイザ差の安全マージン
            if n >= int(c * 1.02) and len(pool[c]) < need_per_cell + 24:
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
