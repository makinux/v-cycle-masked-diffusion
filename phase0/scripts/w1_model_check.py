"""W1 チェックリスト: 実アーキ仕様の config 確認 + bf16 実モデル forward 検証。

プロトコル v1.4 §1 の項目 1(層数 / Q・KV head 数 / d_model / 訓練コンテキスト長)を
実モデルで確認し、L=2048 の bf16 forward 時間(dry-run 用の実測データ点)を記録する。
実行例: HSA_OVERRIDE_GFX_VERSION=11.0.0 python phase0/scripts/w1_model_check.py --model llada
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.adapters import _math_sdpa, use_manual_sdpa

SPECS = {
    "llada": "GSAI-ML/LLaDA-8B-Base",
    "dream": "Dream-org/Dream-v0-Base-7B",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(SPECS), required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--sdpa", choices=["math", "manual"], default=None,
                    help="既定: llada=manual / dream=math(dev187 実測に基づく)")
    args = ap.parse_args()
    repo = SPECS[args.model]
    sdpa_mode = args.sdpa or ("manual" if args.model == "llada" else "math")
    print("sdpa mode:", sdpa_mode, flush=True)

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    sdpa_context = use_manual_sdpa if sdpa_mode == "manual" else _math_sdpa

    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    d = cfg.to_dict()
    keys = [
        "num_hidden_layers", "n_layers", "num_attention_heads", "n_heads",
        "num_key_value_heads", "n_kv_heads", "hidden_size", "d_model",
        "max_position_embeddings", "max_sequence_length", "vocab_size",
        "mask_token_id", "rope_theta",
    ]
    print(f"== {repo} config ==", flush=True)
    for k in keys:
        if k in d:
            print(f"  {k}: {d[k]}", flush=True)

    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    print("  tokenizer vocab:", len(tok), "| mask token:", tok.mask_token if hasattr(tok, "mask_token") else None, flush=True)

    print("loading model (bf16, device_map=cuda, low RAM streaming)...", flush=True)
    t0 = time.time()
    with sdpa_context():
        model = AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"  loaded in {time.time() - t0:.0f}s", flush=True)
    vram_used = torch.cuda.memory_allocated() / 2**30
    print(f"  torch VRAM allocated: {vram_used:.1f} GiB", flush=True)

    L = args.seq_len
    ids = torch.randint(0, int(d.get("vocab_size", 32000)) - 1, (1, L), device="cuda")
    with sdpa_context(), torch.no_grad():
        out = model(ids)  # warmup
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            out = model(ids)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 3
    logits = out.logits if hasattr(out, "logits") else out.last_hidden_state
    print(f"  forward L={L}: {dt:.2f} s/forward | output shape {tuple(logits.shape)} "
          f"| finite: {bool(torch.isfinite(logits).all())}", flush=True)
    print("W1 MODEL CHECK OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
