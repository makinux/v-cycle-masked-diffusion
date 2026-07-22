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

## 残り W1 項目(未実施)

- [ ] 実験機での実アーキ仕様 config 確認(LLaDA-8B / Dream-7B の層数・Q/KV head・訓練コンテキスト長)
- [ ] 公式スケジューラの再現一致確認
- [ ] M-C(タイブレーク用 1B 級 MDLM)の事前固定
- [ ] BA-Att / PulseCol 忠実実装の受け入れテスト(実装は 2026-07-22 に着手済み)
- [ ] 1% dry-run と予算再積算(GPU 機種別)
- [ ] holdout H の manifest 凍結(実コーパス取得後)
- [ ] 恒等性テストの bf16 実モデル版(アダプタ接続後)
- [ ] → 全完了後に `phase0-prereg-A0` タグ
