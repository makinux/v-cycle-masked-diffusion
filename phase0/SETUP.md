# phase0 W1 セットアップ記録

プロトコル v1.4 §1 チェックリストおよび W1 項目の実施記録。

## 新規性再スイープ(2026-07-22 実施)

**目的**: 「mask/noise 率で attention 解像度・計算グラフを切替える MDLM」の先行が 1 本でも実在すれば Q2 の新規性は消滅し、計画を Q1 単独の解析論文に縮小する(研究計画 v2 の縮退規則)。

**方法**: Web 検索 5 系統(①MDLM × 階層/多重解像度 attention、②拡散 LM × coarse-to-fine / attention resolution × ノイズ準位、③拡散 LLM × pooling/低ランク近似 × マスク率、④multigrid/V-cycle × transformer LM、⑤NDGC の後続・引用)+ 隣接ヒットの抄録精読。

**結論**: **直接競合なし。Q2 スロットは空いたまま**(検索でカバーできる範囲での判定。arXiv 全文検索・Semantic Scholar 引用グラフでの再確認を A0 直前にもう一度行うこと)。

**新たに発見した関連研究(引用リストに追加)**:
- **CLAD: Cluster-Level Attention-Guided Parallel Decoding**(arXiv:2605.29607)— 確定単位をトークンからスパン(信頼度誘起クラスタ)へ拡張する decoding 手法。attention 計算グラフは不変。**NDGC と同じ「生成粒度」側の系列**であり、本研究の「attention 計算粒度」との対比軸を補強する
- **Multipole Attention**(arXiv:2506.13059)— AR-LLM 長文脈推論向けの階層遠方場近似。**hybrid-pool(局所厳密 + 遠方プール)の機構的先行例**として引用必須。ただし AR・非拡散・マスク状態条件なし
- **Attention Sinks in Diffusion Language Models**(arXiv:2510.15731)— DLM の sink 現象の分析。フェーズ0 §3 の broadcast/sink 診断(σ₁ 支配の解釈禁止則)の設計を支持する先行知見として引用
- **Attention Mechanisms Through the Lens of Numerical Methods**(arXiv:2604.01757)— attention の数値解析的整理。H3'(multigrid を名乗る条件 = 残差・粗作用素の定式化)の理論的枠組みの参照先候補

## GPU Docker ベースタグの実在確認(2026-07-22 実施)

Docker Hub `pytorch/pytorch` の 2.12 系タグを確認(§1 チェックリスト・docker/Dockerfile.gpu の要求事項):

- 当初の推測既定値 `2.12.1-cuda12.8-cudnn9-runtime` は**実在しない**
- 実在する 2.12.1 runtime タグ: `2.12.1-cuda12.6-cudnn9-runtime` / `2.12.1-cuda13.0-cudnn9-runtime` / `2.12.1-cuda13.2-cudnn9-runtime`(それぞれ -devel もあり)
- **採用: `2.12.1-cuda12.6-cudnn9-runtime`**(理由: A100/H100 のドライバ互換範囲が最も広い。CUDA 13 系は実験機のドライバ版を W1 で確認してから検討)
- torch のバージョンは CPU 環境(2.12.1)と一致

## M-C(タイブレーク用モデル)の事前固定(2026-07-22)

- **主候補として固定: SMDM 1.1B**(ML-GSAI、スクラッチ学習の masked diffusion。1B 級というプロトコル §1 のサイズ要件に合致)。正確な HF リポジトリ ID は実験機でのダウンロード時に確認し本欄に追記する
- **条件付き副候補(事前登録)**: DiffuGPT-355M(GPT-2 からの AR 適応)。**M-A(スクラッチ系)と M-B(AR 適応系)の分割が「スクラッチ vs 適応」の軸に沿った場合のみ**、SMDM に加えて DiffuGPT でも再判定する(SMDM はスクラッチ系で M-A と系譜が近いため、この分割軸では単独で判定力を持たないという理由。いま事前に規則化しておく)
- 検討した代替: kuleshov-group/mdlm-owt(~110M、独立実装だが小さすぎる)、DiffuLLaMA-7B(タイブレークには大きすぎる)

## コーパス取得と manifest 凍結(2026-07-22 実施)

- **FineWeb-Edu に公式 validation split が存在しない**ため、`sample-10BT` config の train split をストリーミング順で先頭から走査した範囲を凍結 provenance とする(範囲は manifest_summary.json に記録)。**フェーズ1 の学習データはこの範囲を除外すること**(研究計画側への申し送り)
- PG19 は validation split を使用。ロード失敗時は fineweb のみで充足し deviation として記録
- セル構成: L ∈ {2048, 4096, 8192} × (tuning 32 / eval プール 256 / holdout H 128) + rollout プロンプト 128(全セルと非交差)。適格性 = min(LLaDA tokenizer 長, Dream tokenizer 長) ≥ L、割当は長い順
- 8192 セルは充足不能の場合 eval プール → holdout → tuning の順で縮小し shortfall を記録(8192 は探索扱いのため)
- manifest は `phase0/src/data.py` の SHA-256 署名付き形式(manifest_L{2048,4096,8192}.json + manifest_prompts.json)。**コーパス本文はコミットしない**(.gitignore 済み、内容ハッシュのみ manifest に凍結)

**実行結果(2026-07-22 凍結)**:
- 全セル充足: L2048 / L4096 / L8192 とも tuning 32 + eval プール 256 + holdout 128(shortfall なし)、rollout プロンプト 128。計 1,376 文書を内容 SHA-256 込みで凍結し、`verify_manifest` の自己検証を全 manifest で通過
- **deviation 1(PG19 不使用)**: datasets 5 系がスクリプト型データセットを廃止したため `deepmind/pg19` をロードできず(summary に記録)、全セルを FineWeb-Edu で充足した。8192 セルの文書多様性(書籍長文)が欲しければ、A0 前に PG19 の parquet 変換ミラーからの追加を検討(追加する場合は manifest 再生成 = 凍結やり直しになる点に注意)
- **deviation 2(Dream tokenizer 代理)**: Dream リポジトリに tokenizer.json が無いため、継承元 Qwen/Qwen2.5-7B の tokenizer.json を長さ判定の代理に使用(plain text のトークン数は同一。URL と SHA-256 を manifest summary に凍結)。残余差は適格性マージン 2% で吸収
- 環境メモ: 社内プロキシの TLS 検査下では `truststore` の注入が必須(certifi ベースだと SSLError)。datasets 5 系 + pyarrow 25.0.0 + tokenizers 0.23.1 / Python 3.14(datasets 3 系は旧 dill が Python 3.14 と非互換で使用不可)

## 実験機 dev187(GMKtec EVO-X2)のセットアップ(2026-08-18)

- **ハード**: Ryzen AI Max+ 395 / Radeon 8060S(gfx1151)、128GB 中 VRAM 96GiB を BIOS 割当(GTT 15.5GiB、OS 30GB)。Ubuntu 24.04.3、kernel 6.8.0-137 + DKMS amdgpu 6.12.12、ROCm 6.4.4
- **動作確定構成**: `~/vcycle-masked-diffusion/.venv-rocm64` = **torch 2.9.1+rocm6.4(公式 wheel)+ `HSA_OVERRIDE_GFX_VERSION=11.0.0`**(gfx1100 互換モード)。スモークテスト全通過、**bf16 4096² matmul 実測 15.3 TFLOPS**、テストスイート 79 件通過
- **不通経路(記録)**: TheRock nightly gfx1151 wheel(torch 2.10 + ROCm 7.13、`.venv`)はカーネルロード時に `HSA_STATUS_ERROR_OUT_OF_RESOURCES` → SEGV。kernel 6.8/DKMS 6.12 世代との不整合が有力(ROCm/ROCm#5853 では新しいカーネル環境で TheRock 版が動作と報告)。`HSA_USE_SVM=0`・memlock unlimited 化では解消せず
- **実施した OS 設定**: memlock を unlimited 化(limits.d + user@.service drop-in、sudo にて。ROCm 要件)
- **注意事項**: (i) gfx1100 互換モードは非公式 — bf16 実モデルの恒等性テスト(W1 残項目)で数値検証を必ず行う。(ii) 一部カーネルの gfx1151 例外(TheRock#5259: multinomial/gather 系)の既知報告あり — dry-run で監視。(iii) **恒久策はカーネル HWE 更新(6.14+)+ TheRock 正規 gfx1151 wheel への移行**(sudo + 再起動が必要。本番サービス同居のため要調整)。(iv) VRAM は llama 系サービスが最大 ~70GiB 保持することがある(空き ~26GiB でも 8B 解析は可能だが、dry-run 前に要確認)。(v) torch 版数がローカル/Docker(2.12.1)と dev187(2.9.1)で乖離 — 判定はすべて dev187 側で行い、版数を D2 に記録する

## 実モデル config 確認と bf16 forward 検証(2026-08-19 実施、dev187)

**config 実確認(プロトコル §1 チェックリスト項目 1 — 完了)**:

| 項目 | LLaDA-8B-Base(M-A) | Dream-v0-Base-7B(M-B) |
|---|---|---|
| 層数 | 32 | 28 |
| Q / KV head | 32 / 32(**MHA — 想定どおり**) | 28 / 4(**GQA — 想定どおり**) |
| d_model | 4096 | 3584 |
| コンテキスト | max_sequence_length 4096(想定どおり) | config max_position_embeddings は **131072**(Qwen2.5 継承値)。実訓練長は別途論文で確認要 — 主解析は保守的に L=2048 のまま |
| vocab / mask id | 126464 / 126336 | 152064 / 151666(`<|mask|>`) |
| transformers | **4.46.2 に固定**(最新 5.x 系は両モデルの trust_remote_code と非互換: `all_tied_weights_keys` 欠如で load 失敗) | 同左 |

**bf16 forward 検証(gfx1100 互換モード)**:
- **SDPA 運用ポリシー(重要)**: fused SDPA(aotriton)は **GPU hang**(実測)。math backend は Dream では動作、**LLaDA では Memory access fault**(実測)。→ **LLaDA = 手動 SDPA(matmul+softmax の明示材料化、`w1_model_check.py` の `use_manual_sdpa`)/ Dream = math SDPA** に固定。手動経路はフェーズ0 の解析実装と同型のため、解析本番への影響は速度のみ
- 実測 forward(L=2048、batch 1): **LLaDA 4.34 s / Dream 2.33 s**。VRAM 14.9 / 14.2 GiB。数値 finite ✓
- dry-run 事前推計への含意: teacher-forced グリッド(間引き後 ~10⁵ forward)≈ 5–6 GPU 日、事前見積りと整合

**運用記録(2026-08-18〜19)**:
- 初回検証中の GPU hang でコンテナ版 llama.cpp(gpt-oss-120b、VRAM ~78GiB を mlock 常駐)の Vulkan コンテキストが固着し、docker restart 不能(D-state)→ **再起動で回復**(ユーザー実施)。qwen3vl llama-server は復元情報(`~/llama_restore_20260818.txt`)から再開済み
- **実験ウィンドウ運用ルール**: GPU 実験(モデルロードを伴うもの)の間は gpt-oss コンテナを `docker stop`(VRAM 解放 + hang 巻き添え防止)、完了後に `docker start`。qwen3vl(VRAM ~3.5GiB)は共存可

## Dream 訓練コンテキスト長の一次情報確認(2026-08-19 実施)

- Dream 7B 論文(arXiv:2508.15487)は「580B トークン、Qwen2.5-7B と同一構成」とのみ記載し、**事前学習シーケンス長を明示していない**(config の 131072 は Qwen2.5 継承のアーキテクチャ上限)
- **決定**: 主解析は保守設定(M-B 主解析 L=2048)を維持して確定。L=4096 の M-B セルは探索扱いに含め、OOD 可能性を図表に注記する。以後この項は「確認済み(非明示・保守設定で確定)」とする

## M-C(SMDM 1.1B)のリポジトリ確定(2026-08-19)

- HF リポジトリ: **`nieshen/SMDM`**、採用チェックポイント: **`mdm-1028M-3300e18-rsl-0.01-bs-1024.safetensors`**(1028M non-embedding、最大計算量版)
- **形式は litgpt(TinyLlama 系)ベースの独自 safetensors で AutoModel 不可** → 専用アダプタが必要(実装は adapters タスクで対応)。tokenizer は TinyLlama 系(実装時に確認)

## スタック刷新: カーネル 7.0 + TheRock 正規 gfx1151 wheel(2026-08-21 完了)

**背景**: 旧構成(kernel 6.8.0-137 + DKMS amdgpu 6.12.12 + rocm6.4 wheel + gfx1100 互換モード)は、fused SDPA → attention_mask 経路 → gather 系と GPU hang が連鎖し(4 段プローブで attention_mask 経路が引き金と特定)、hang のたびに同居 Vulkan サービスが固着して再起動を要した。回避策の積み増しを止め、構造的解決に切替えた。

**実施内容**(ユーザーの sudo 操作 + 再検証):
1. HWE カーネル導入(`linux-generic-hwe-24.04` → **7.0.0-30-generic**)。旧 amdgpu-dkms は新カーネルでビルド不能のため削除(内蔵 amdgpu に移行。Vulkan/RADV サービスへの影響なし)
2. GRUB の saved_entry が 6.8.0-137 に**ピン留めされていた**ため(ROCm 6.4.4 世代の設定)、`grub-set-default` でエントリ名明示により 7.0.0-30 へ変更
3. 検証結果: **TheRock nightly wheel(torch 2.10.0+rocm7.13、`.venv`)が互換モードなしで全スモーク通過**。bf16 matmul **21.5 TFLOPS**(旧構成 15.3 の 1.4 倍)。テスト 94 件通過。**スケジューラ一致テスト LLaDA ×3 / Dream ×3 全 PASS**(HSA_OVERRIDE なし・VCYCLE_DECISION_DEVICE なし)

**現行の運用ポリシー(v2)**:
- **主環境 = `.venv`(TheRock gfx1151 wheel)、環境変数の追加指定は不要**。`.venv-rocm64` + `HSA_OVERRIDE_GFX_VERSION=11.0.0` は旧カーネル用フォールバックとして残置(使用非推奨)
- `VCYCLE_DECISION_DEVICE` は新スタックでは不要(コードは残置 — 他環境での保険)
- LLaDA の手動 SDPA(材料化)は**引き続き既定**(公式挙動と数値等価、フェーズ0 解析と同型)。fused SDPA の再評価は速度最適化の課題として dry-run 後に実施可
- 実験ウィンドウ運用(gpt-oss 停止/復帰)は継続。ウィンドウ内の各ジョブに `timeout` を必ず付け、後始末が hang に巻き込まれないようにする(2026-08-19〜21 の教訓)

## 1% dry-run と予算再積算(2026-08-21 完了)

**経過**: dry-run は実装ボトルネックを 3 つ検出し、いずれも本実行前に修正した(これ自体が §8 の狙いどおりの成果):
1. フック適用が層×head の Python ループ(1024 呼び出し/forward)→ **層単位バッチ化で 32 呼び出しに**(hooked/teacher 比 1.4〜2.0× へ)
2. nystrom / hybrid_pool 等の approximator 内部に系列・ブロック比例の Python ループ → **全 9 メンバーをベクトル化**(AST 監査でループ 0、等価性テスト付き)。合成ベンチ(`bench_approximators.py`)を常設し、以後モデル不要で性能退行を検出可能に
3. **metrics が支配項**(11 秒/ペア、logits 1GB×2 の CPU 転送 + 直列計算)→ **GPU 常駐縮約で 121ms/ペア(91 倍)**、転送は数十バイトに

**最終見積り**(9 メンバー実測単価、docs 4 × repeats 2、gfx1151 実測):
| 代理単価 | 総計 | ±25% 区間 | 主要項 |
|---|---|---|---|
| LLaDA 基準 | 32.2 GPU 日 | 24.2–40.3 | hooked 718 GPU h |
| Dream 基準 | 22.4 GPU 日 | 16.8–28.0 | hooked 496 GPU h |

**125% トリガー(>17.5 GPU 日)発動 → §8 縮退の適用決定**:
- **第 1 段: Tier O(oracle 診断層)を削除** + **第 2 段: ρ 端点 {1/16, 1/2} を削除**(予算点は主判定の 1/8 と感度用の 1/4 の 2 点に)
- 適用後: **15.1 / 10.6 GPU 日(代理単価別)→ 平均 ~13 GPU 日で枠内**。**主判定(E1-P〜E7、ρ=1/8、全層置換、C-match)は無傷**、層帯モード(診断)と S-fwd 系列数も温存
- 第 3 段(層帯モード削除)・第 4 段(S-fwd 半減)は**発動不要**
- 任意の追加余地: nystrom の擬似逆を Nyströmformer 公式の Newton–Schulz 反復(行列積のみ)へ置換すれば hooked をさらに削減可能(927ms/層 → 目標 <200ms)。パイロット前の任意最適化として記録

## W2/A1: 盲検パイロットと κ 適格性(2026-08-24 完了)

**盲検パイロット**: 両モデル 32/32 軌道、失敗 0(総長 2048・steps 48・states 6、DEVIATIONS #11)。分散構造から A0R の SD アンカー設計へ移行(絶対値 SESOI が実分散に対し 2 桁小さいことが判明したため。Codex 敵対的レビューを経て `phase0-prereg-A0R` で凍結)。

**n_eval = 280**(最小適格 224 × 安全係数 1.25、両 arm 向きの悪い方採用)。eval プールを 256→280 に拡張(tuning/holdout の SHA 不変を機械検証)。フロア規則: 完了 ≥256 で解析続行(n=256 の実測 power 0.879)。

**margin 数値表**(`phase0/data/a1_margins.json`、arm 反転不変統計のみ):
| モデル | E2 margin / SESOI | E3 margin / SESOI | E4 非劣性幅 |
|---|---|---|---|
| LLaDA | 0.0359 / 0.1196 nat | 0.00637 / 0.0212 | 0.0685 |
| Dream | 0.1728 / 0.5759 nat | 0.0287 / 0.0958 | 0.0082 |

**κ 適格性判定(E7 二次、凍結)**: 両モデル **PASS**、感度 {0.05, 0.2} でも PASS。
| モデル | 上位20% head 数 | 文書間中央値 KL | 文書別レンジ | 単一 head 最大重要度 |
|---|---|---|---|---|
| LLaDA | 205 / 1024 | **0.330 nat** | 0.200–0.991 | 0.0514(L31:H13) |
| Dream | 157 / 784 | **3.410 nat** | 2.768–5.148 | 0.1196(L0:H15) |

観察(D1/D2 の材料): (i) 単一 head の重要度は小さい(≤0.12 nat)のに上位 20% 同時 ablation は 1–2 桁大きく、**強い超加法性**を示す。(ii) Dream は LLaDA より一桁敏感(パイロットの SD 比 1.15 vs 0.24 nat と整合)。(iii) LLaDA の重要 head は層方向に分散、Dream は**第 0 層に集中**という構造差。

実行実績: LLaDA 3.6h / Dream 1.7h(head ランキングは 4 状態、平均収集と κ は全 16 状態 — DEVIATIONS #12)。

## 残り W1 項目(未実施)

- [x] 公式スケジューラの再現一致確認 — 完了(2026-08-21、両モデル全 PASS)
- [x] SMDM チェックポイントのロード検証 — 完了(2026-08-19)
- [x] 1% dry-run と予算再積算 — **完了(2026-08-21、縮退 1–2 段適用で ~13 GPU 日)**
- [x] bf16 実モデル恒等性テスト — **完了(2026-08-21、両モデル × 全 6 構成で max|Δ|=0・top-1 一致 100%)**。前提として teacher を no-op フック経由(同一手動 SDPA 経路)に統一し、approximator の AV 積 dtype を dense 経路と整列(経緯: 初回 FAIL はバックエンド差・dtype 順序差の層方向増幅が原因と特定 → 数値経路統一で厳密一致化。プロトコル附則 A に反映)
- [x] A0 直前の新規性最終スイープ — **完了(2026-08-21)**。「mask/noise 状態条件付きの attention 計算粒度制御を持つ MDLM」の先行は依然なし(Q2 スロット空き)。新規に記録した隣接研究: PreDiff-LM(arXiv:2607.25157、プロンプト causal + ターゲット双方向の混成注意 — 構造軸は別)、D³ToM(2511.12280、拡散 MLLM の視覚トークン動的マージ — ステップ依存トークン削減の隣接例)、DyLLM(2603.08026、saliency 選択 + 部分注意 — 疎族系列)、Attention-Discounted Adaptive Sampler(2606.10829、決定順序側)
- [ ] `phase0-prereg-A0` タグ(bf16 恒等性テスト通過後。縮退 1–2 段の適用を附則としてプロトコルに反映してからタグ)
- [ ] BA-Att / PulseCol 忠実実装の受け入れテスト(実装は 2026-07-22 に着手済み)
- [ ] 1% dry-run と予算再積算(GPU 機種別)
- [ ] holdout H の manifest 凍結(実コーパス取得後)
- [ ] 恒等性テストの bf16 実モデル版(アダプタ接続後)
- [ ] → 全完了後に `phase0-prereg-A0` タグ
