# V-Cycle Masked Diffusion

MDLM(Masked Diffusion Language Model)において、デノイジング進行(マスク状態)に条件付けて attention の計算粒度を多重解像度で制御する研究。

- [研究計画_v2.md](研究計画_v2.md) — 現行の研究計画(2026-07-22 敵対的パネルレビュー反映版、2026-12-07 の v2.1 改訂で PHOTON を反映、2026-12-08 の v2.2 訂正で近接文献を反映し新規性の範囲を狭めた)
- [フェーズ0_実験プロトコル.md](フェーズ0_実験プロトコル.md) — フェーズ0(近似族比較 + 因果介入)の詳細プロトコル。判定ゲート G0 の事前登録基準を含む

## 概要

- **Q1(経験的)**: 高マスク率ステップの attention は、疎近似(top-k/block/column)ではなくプーリング/低ランク近似で忠実に代替できるか(SparseD / PulseCol の疎族証拠と正面決着)
- **Q2(設計的)**: マスク状態条件付きの attention 計算粒度制御(V-cycle 型多重解像度 + 学習型 policy)は、iso-FLOPs 比較で既存効率化手法を上回るか

ポジショニング: NDGC(arXiv:2606.21802)が生成粒度をノイズ準位で制御したのに対し、本研究は attention の計算粒度を制御する。静的な attention 階層(Hourglass、Block Transformer、PHOTON)は既にある。計算を復号ステップやマスク状態で切り替える手法も、疎化(SparseD、Step-dLLM)、位置の間引き(DPad、Elastic-dLLM)、視覚トークンの統合(D3ToM)では既にある。本研究に残る未解決部分は、テキストトークンの統合(粗視化)をマスク状態で切り替える点に限られる。
