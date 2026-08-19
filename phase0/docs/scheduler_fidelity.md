# W1 公式スケジューラ忠実度凍結物 (A0)

確認日: 2026-08-19
対象: `phase0/src/schedulers.py`, `phase0/src/adapters.py`,
`phase0/scripts/w1_scheduler_check.py`

## 1. 固定した一次ソース

| 対象 | 固定ソース |
|---|---|
| Dream | [`generation_utils.py`, HF revision `ebb8da7fc21b8dccf8d53de7579d20410604208e`](https://huggingface.co/Dream-org/Dream-v0-Base-7B/blob/ebb8da7fc21b8dccf8d53de7579d20410604208e/generation_utils.py) |
| LLaDA | [`generate.py`, commit `f2683fd9cd10721f2853bafa52f8572ae8155d0c`](https://github.com/ML-GSAI/LLaDA/blob/f2683fd9cd10721f2853bafa52f8572ae8155d0c/generate.py) |
| SMDM | [`ML-GSAI/SMDM`, commit `583aa4716d17728dbb825aec6c24a121164d616a`](https://github.com/ML-GSAI/SMDM/tree/583aa4716d17728dbb825aec6c24a121164d616a), 特に `lit_gpt/config.py`, `lit_gpt/diffmodel.py`, `evaluate_diff.py` |

Dream のモデルリポジトリではファイルの表示 revision (`ebb8da7…`) と当該ファイルの
最終変更 (`d9afec4…`) が別表示になる。再現時はモデル全体を前者で pin する。

## 2. Dream: 公式実装を参照系・実行系の双方で呼ぶ

Dream は再実装していない。`DreamAdapter.official_generate()` と
`DreamOfficialScheduler` は、`trust_remote_code=True` でロードされたモデル自身の
`model.diffusion_generate()` に委譲する。

公式コードから確認した呼び出し規約:

```python
model.diffusion_generate(
    inputs=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=128,
    steps=64,
    temperature=0.0,
    alg="entropy",
    alg_temp=0.0,
    mask_token_id=151666,
    return_dict_in_generate=True,
    output_history=True,
)
```

- `max_new_tokens` が prompt 長に加算されて最終 `max_length` になる。
- 初期状態は右側を mask token で pad する。
- 時刻は `linspace(1, eps, steps + 1)`、既定 `eps=1e-3`。
- forward logits は `cat([logits[:, :1], logits[:, :-1]])` と 1 token shift してから
  masked 位置だけを使う。
- `alg='entropy'` の confidence は `sum(p * log(p + 1e-10))`、すなわち負の entropy。
- 各 step の確定数は最終 step 以外
  `int(current_masks * (1 - s/t))`、最終 step は残り全部。
- `temperature=0` は token argmax、`alg_temp in {None, 0}` は confidence top-k。
  この組合せでは categorical/multinomial RNG を使わない。

`w1_scheduler_check.py` の (a) は `model.diffusion_generate()` を直接呼び、(b) は
`run_scheduler_rollout -> DreamOfficialScheduler -> DreamAdapter.official_generate` を通す。
両方とも公式メソッドだが、入口とトレース正規化経路が異なる。`output_history` から
各 step の mask→token 位置を復元し、確定順序、各中間 token、最終 token を比較する。

## 3. LLaDA: 公式 `generate.py` と移植コードの行対応

下表は上記 commit の `generate.py` と、A0 時点の
`phase0/src/schedulers.py` の対応である。ローカル側の行番号はこの凍結物と同時に固定する。

| 公式行 | 内容 | ローカル行 |
|---:|---|---:|
| 6--17 | 温度 0 の直通経路、float64 Gumbel max | 59--72 |
| 19--36 | linear noise の step 別確定数 (商 + 余りを先頭へ) | 75--91 |
| 84--103 | `generate` の引数・意味 | 176--211 |
| 108--119 | future を mask で初期化、prompt 固定、block/step 分割 | 215--240 |
| 125--134 | block 順序、現在 block の candidate 範囲 | 247--261 |
| 135--145 | optional unsupervised CFG | 264--285 |
| 146--160 | optional end-think/eos、Gumbel、argmax | 287--299 |
| 164--171 | low-confidence または random remasking score | 307--315 |
| 173--181 | future block 除外、confidence top-k、mask→token 確定 | 319--327 |

忠実度上重要な点:

1. `steps` は全 block 合計の forward 数で、公式通り `steps // num_blocks` に変換する。
2. block の確定数は future block を含めずに前計算する。
3. `temperature == 0` では乱数を生成せず logits 自身を返す。
4. low-confidence score は sampled/argmax token の **元 logits softmax 確率**。
5. 既確定 token の confidence は `-inf`、future block も `-inf`。
6. `torch.topk` の高 confidence 側だけを確定し、確定 token は後続 step で変更しない。
7. 公式の optional `logits_eos_inf`, `confidence_eos_eot_inf`, end-think bias も引数と
   適用順を保持した。W1 はすべて既定の無効値で実行する。

移植に加えたものは、`model.forward_logits()` を許す adapter 接続、入力値の明示的な
`ValueError`、および `return_trace=True` の観測だけである。sampling 演算は変えていない。
LLaDA の (a) はこの関数を直接、(b) は
`run_scheduler_rollout -> LLaDAScheduler -> llada_generate` で呼ぶ。したがって独立実装同士の
比較ではなく、上表の行対応レビューと CPU 不変量テストを公式一致の根拠とする。

## 4. adapter と SDPA 接続

- `transformers` は `load()` 内だけで import し、version が厳密に `4.46.2` であることを
  検査する。
- LLaDA は load/forward/generate の scoped context 内だけ
  `F.scaled_dot_product_attention` を `_manual_sdpa` に差し替え、終了時に必ず元へ戻す。
  load 中に remote module が関数を直接 import しても manual 関数へ固定される。
- Dream は fused backend を使わず scoped math SDPA に固定する。
- attention replacement hook が有効な場合は両モデルとも materialized SDPA を通し、
  query head ごとに `HookContext(layer, query_head, kv_head, mask_ratio, step)` を渡す。
  Dream GQA は 28 query / 4 KV のため 7 query heads を同じ KV head に map する。
- remote 実装が transformer layer ごとに SDPA を 1 回呼ぶことを接続上の仮定とし、
  各 model forward の pre-hook で layer call counter と現在の mask 状態を reset する。
  凍結 revision の実機 hook identity check でこの仮定を最終確認する。

## 5. SMDM 予備 adapter

公式コードから確認できた構成:

- `Config.from_name('Diff_LLaMA_1028M')`: block 2048, vocab 32000,
  20 layers, 14 heads / 14 query groups (MHA), `d_model=1792`, head dim 128,
  SwiGLU intermediate 7168, RMSNorm epsilon `1e-5`, non-causal full attention。
- embedding は `padded_vocab_size + 1 = 32001` 行で mask ID は 32000、lm head は
  32000 classes。
- tokenizer は公式 `evaluate_diff.py` と同じ
  `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`。
- checkpoint は `nieshen/SMDM/mdm-1028M-3300e18-rsl-0.01-bs-1024.safetensors`。

`SMDMAdapter` は LitGPT、flash-attn、xformers、safetensors package を依存に加えず、
RMSNorm、interleaved RoPE、full MHA、SwiGLU、20 blocks を素の PyTorch で構築する。
safetensors は 8-byte header length + JSON descriptor + mmap data という公開形式を直接読み、
meta device 上の model に `assign=True` で割り当てる。

未検証/TODO (dev187 で確認する):

1. ローカルには 1B checkpoint がないため、strict 相当の key/shape 一致は未実行。
   loader は missing/unexpected key が 1 件でもあれば停止する。
2. xformers `SwiGLU(_pack_weights=False)` の `w1/w2/w3` 配置と
   flash-attn RoPE の `interleaved=True` を公式呼び出しから再現したが、公式 LitGPT と
   同一入力の fp32/bf16 logits 数値比較が必要。
3. 数値一致後に SMDM 固有 scheduler を追加する。W1 の公式 scheduler 一致対象は
   LLaDA/Dream のみであり、今回の SMDM は load/forward 予備経路まで。

## 6. CPU 受け入れ基準

`phase0/tests/test_schedulers.py` の 15 tests で、温度 0 の決定性と RNG 非消費、linear
確定数、mask 数の単調減少、既確定 token の不変性、block 左→右順、confidence top-k、
trace の確定位置、および rollout interface 接続を検査する。既存 79 tests と合わせて
94 tests が green であることを A0 受け入れ条件とする。
