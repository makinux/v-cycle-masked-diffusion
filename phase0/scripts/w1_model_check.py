"""W1 チェックリスト: 実アーキ仕様の config 確認 + bf16 実モデル forward 検証。

プロトコル v1.4 §1 の項目 1(層数 / Q・KV head 数 / d_model / 訓練コンテキスト長)を
実モデルで確認し、L=2048 の bf16 forward 時間(dry-run 用の実測データ点)を記録する。
実行例: HSA_OVERRIDE_GFX_VERSION=11.0.0 python phase0/scripts/w1_model_check.py --model llada
"""

from __future__ import annotations

import argparse
import time

import torch

# gfx1100 互換モード(HSA_OVERRIDE_GFX_VERSION=11.0.0)では aotriton の fused
# SDPA カーネルが gfx1151 上で GPU hang を起こす(2026-08-18 実測)。math 経路に
# 固定する。フェーズ0 の解析は attention 材料化前提のため影響は速度のみ。
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

_ORIG_SDPA = torch.nn.functional.scaled_dot_product_attention


def _manual_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    """素朴な合成演算による SDPA。LLaDA は math backend でも gfx1100 互換モードで
    Memory access fault を起こすため(2026-08-18 実測、Dream は math で動作)、
    attention を明示的に材料化する。フェーズ0 の解析経路と同型。"""
    if scale is None:
        scale = query.shape[-1] ** -0.5
    if key.shape[1] != query.shape[1]:  # GQA: KV head を repeat
        rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
    att = (query.float() @ key.float().transpose(-2, -1)) * scale
    if is_causal:
        L, S = att.shape[-2], att.shape[-1]
        causal = torch.ones(L, S, dtype=torch.bool, device=att.device).tril()
        att = att.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        att = att.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else att + attn_mask.float()
    probs = att.softmax(dim=-1).to(value.dtype)
    return probs @ value


def use_manual_sdpa() -> None:
    torch.nn.functional.scaled_dot_product_attention = _manual_sdpa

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
    if sdpa_mode == "manual":
        use_manual_sdpa()
    print("sdpa mode:", sdpa_mode, flush=True)

    from transformers import AutoConfig, AutoModel, AutoTokenizer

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
    model = AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"  loaded in {time.time() - t0:.0f}s", flush=True)
    vram_used = torch.cuda.memory_allocated() / 2**30
    print(f"  torch VRAM allocated: {vram_used:.1f} GiB", flush=True)

    L = args.seq_len
    ids = torch.randint(0, int(d.get("vocab_size", 32000)) - 1, (1, L), device="cuda")
    with torch.no_grad():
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
