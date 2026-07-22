# BA-Att / PulseCol 忠実ベースライン — A0 凍結仕様

**凍結日:** 2026-07-22  
**対象:** `phase0/src/faithful.py`  
**受け入れテスト:** `phase0/tests/test_faithful.py`

この文書は `フェーズ0_実験プロトコル.md` v1.4 §4.1 の A0 凍結物である。
`approximators.py` の `block_sparse` / `column_sparse` は診断用の簡略プロキシの
ままとし、族代表候補には本書の `ba_att` / `pulsecol` を用いる。

## 1. 参照資料と取得範囲

一次資料は次の arXiv v1 を 2026-07-22 に HTML と PDF の双方で確認した。

- BA-Att: [arXiv:2605.19726v1 HTML](https://arxiv.org/html/2605.19726),
  [PDF](https://arxiv.org/pdf/2605.19726)。§3.1--3.4、式 (1)--(14)、
  Algorithm 1、§4 の実装・ablation 記述まで取得した。
- PulseCol: [arXiv:2605.20813v1 HTML](https://arxiv.org/html/2605.20813),
  [PDF](https://arxiv.org/pdf/2605.20813)。§3.1--3.4、式 (1)--(8)、
  Appendix B の column-sparse kernel 擬似コード、Appendix D の refresh
  schedule ablation まで取得した。

BA-Att の[著者公式リポジトリ](https://github.com/JIA-Lab-research/Block-Approximate-Sparse-Attention)
は確認時点で README のみで、コードは “coming soon” と記載されていた。PulseCol は
arXiv 本文に公式コード URL がなく、論文名による検索でも公式実装を確認できなかった。
したがって、いずれも **論文の全文数式・擬似コードからの再現実装**であり、公式 kernel
との出力一致を主張しない。

## 2. 共通インタフェースと不変条件

```python
result = method(
    q, k, v,                    # [L,d] または [H,L,d]
    key_valid_mask=None,        # [L] または [H_kv,L], bool
    token_masked=None,          # 同上（両論文の選択規則では不使用）
    **method_parameters,
)
```

`AttentionResult` は `output`, `weights`, `flops`, `metadata` を返す。GQA の場合は
既存 `_prepare` の head map に従い query head を KV head に写像し、プロトコル主判定
G-a と同じく選択は query head ごとに行う。全 sparse attention は

\[
  \widetilde A=\operatorname{softmax}(QK^\top/\sqrt d+M),\qquad
  M_{ij}=\begin{cases}0&(i,j)\text{ を保持}\\-\infty&\text{その他}
  \end{cases}
\]

で再正規化する。有効 key が 0 個の行は NaN ではなく 0 とする。返す `weights` は
元の token 順であり、padding 列は常に 0 である。

## 3. BA-Att (`ba_att`)

### 3.1 凍結数式

query/key token のスコアを L2 norm とし、論文式 (9)--(10) と同じく**昇順**に
安定 sort する。

\[
 s_i^Q=\lVert Q_i\rVert_2,\quad s_j^K=\lVert K_j\rVert_2,
 \qquad s_{\pi(1)}\le\cdots\le s_{\pi(L)}.
\]

並べ替え後の `Q'`, `K'`, `V'` を大きさ `B` の連続 block に分ける。block
`g_q`, `g_k` の population mean と対角 population variance を

\[
 \bar Q_{g_q}=|I|^{-1}\sum_{i\in I}Q'_i,\quad
 \operatorname{Var}[Q_t]_{g_q}=|I|^{-1}\sum_{i\in I}(Q'_{i,t}-\bar Q_{g_q,t})^2
\]

（`K` も同様）とする。baseline block logit は論文式 (2)、補正は実装可能な形で
明記された式 (14) に固定する。

\[
 \ell_{g_q,g_k}=\frac{\bar Q_{g_q}\cdot\bar K_{g_k}}{\sqrt d},
\]

\[
 \widehat\Delta_{g_q,g_k}=\frac1d\sum_{t=1}^d\left(
   \operatorname{Var}[Q_t]_{g_q}\bar K_{g_k,t}^{,2}
  +\operatorname{Var}[K_t]_{g_k}\bar Q_{g_q,t}^{,2}
  +\operatorname{Var}[Q_t]_{g_q}\operatorname{Var}[K_t]_{g_k}
 \right),
\]

\[
 \ell'_{g_q,g_k}=\ell_{g_q,g_k}+\beta\widehat\Delta_{g_q,g_k}.
\]

各 query block について `softmax(ell')` の上位 `kappa` key blocks を選ぶ。
順位は logits の順位と等価なので実装は `ell'` を直接 sort する。選択 block 内では
pool 値を出力に使わず、元の token-level `Q/K/V` に対して正確な sparse attention を
計算する。

### 3.2 擬似コード

```text
pi_q <- stable_argsort_ascending(||Q_i||_2)
pi_k <- stable_argsort_ascending(||K_j||_2)
Q' <- Q[pi_q]; K' <- K[pi_k]; V' <- V[pi_k]
partition Q', K' into size-B blocks
compute block means and population diagonal variances
for every (query block gq, key block gk):
    ell  <- dot(mean_Q[gq], mean_K[gk]) / sqrt(d)
    delta <- Eq. (14)
    score[gq,gk] <- ell + beta * delta
for every query block gq:
    selected <- stable_topk(score[gq], kappa)
    retain every token pair inside (gq, selected key block)
A <- softmax(token_logits masked by retained pairs)
O <- A V
return O in original query order
```

### 3.3 A0 候補グリッド

| 項目 | 凍結値/候補 |
|---|---|
| block size `B` | `{64, 128}`（論文は kernel 実験で 128、一般値として 64/128 を記載） |
| per-query-block budget `kappa` | `rho in {1/16,1/8,1/4,1/2}` ごとに `solve_i_match("ba_att", ..., block_size=B)` で離散的に解く |
| norm sort | Q+K、global ascending（`sort_window=None`） |
| `beta` | `1.0`（論文既定） |
| covariance 適用層 | 報告設定に合わせ first/last layer。その他の層は呼出側で `beta=0`; all-layer は診断のみ |

`sort_window` は Algorithm 1 の “(windowed) sort” を検証できるよう API に残すが、
論文に window 幅・境界規則がないため族代表グリッドには入れない。

## 4. PulseCol (`pulsecol`)

### 4.1 凍結数式

refresh step `tau_r` では、まず full attention probability
`P^(tau_r)` を計算する。連続 query group `G_u` ごとの列質量は論文式 (5)、選択は
式 (6)--(7) である。

\[
 s^{(\tau_r)}_{u,j}=\frac1{|G_u|}\sum_{i\in G_u}P^{(\tau_r)}_{ij},
 \qquad C_u^{(r)}=\operatorname{TopK}(s^{(\tau_r)}_u,k).
\]

同じ group の全 query は `C_u^(r)` を共有する。refresh 間および refresh window
終了後はこの列集合を再利用する。

総 step 数 `T`、refresh-window ratio `eta`、refresh budget `R` から、論文式 (8) を
**1-origin** でそのまま用いる。

\[
 T_{\rm win}=\lfloor\eta T\rfloor,\qquad
 \tau_1=1\;(R=1),
\]

\[
 \tau_r=1+\left\lfloor\frac{(r-1)(T_{\rm win}-1)}{R-1}\right\rfloor,
 \quad r=1,\ldots,R\quad(R\ge2).
\]

refresh step 自体は論文本文と Figure 3 の `Full Attention` に従い full output を返し、
同じ full probability から次の state を構築する。非 refresh step は state の列だけで
sparse attention を行う。

### 4.2 state と擬似コード

`PulseColState` は `selected_indices[H_q,U,k]`, `last_refresh_step`,
`refresh_steps`, `T_win`, `T`, group/key/head shape を保持する。異なる schedule、幅、
shape の state は再利用を拒否する。

```text
T_win <- floor(eta*T)
T_ref <- Eq. (8)
if step in T_ref:
    P, O <- full_attention(Q,K,V)
    split query positions into consecutive groups of size G
    for each head h and group u:
        score[j] <- mean_{i in G_u} P[h,i,j]
        state.columns[h,u] <- stable_topk(score, k)
    state.last_refresh_step <- step
    return O, state                 # full output at refresh
else:
    require compatible state
    retain (i,j) iff j is in state.columns[h,group(i)]
    return softmax(masked_logits) V, unchanged state
```

### 4.3 A0 候補グリッド

| 項目 | 凍結値/候補 |
|---|---|
| columns `k` | `rho in {1/16,1/8,1/4,1/2}` ごとに `solve_i_match("pulsecol", ...)` で解く |
| query group size `G` | `{8,16,32,64,128}`（論文 Figure 6(a) の全点; fidelity 既定は 32） |
| `eta` | `0.30` 固定（論文の全 benchmark 設定） |
| `R` | LLaDA 系 `16`, Dream `8`（論文のモデル別固定値。一般の `{1,4,16}` refresh grid は適用しない） |
| `T` | 主解析 `128`（プロトコル固定） |

`T=128, eta=0.30` では `T_win=38` であり、凍結 refresh 列は次の通り。

- LLaDA (`R=16`): `{1,3,5,8,10,13,15,18,20,23,25,28,30,33,35,38}`
- Dream (`R=8`): `{1,6,11,16,22,27,32,38}`

論文 ablation の `eta={0.1,0.2,0.3,0.5,1.0}`、`R={4,8,16,32,64}` と
random/power schedule は診断情報であり、族代表 tuning grid には含めない。

## 5. FLOPs 会計

両手法とも実際に保持した token interaction 数を `E` として、既存 `flops.py` の規約

\[
 F_{QK}=2dE,\quad F_{softmax}=5E,\quad F_{AV}=2dE
\]

を用いる。非 dense sparse 適用には gather/scatter を 1 FLOP/interaction 計上する。

- BA-Att: norm、stable sort、block mean/variance は `preprocessing`。全 block-pair の
  mean dot、式 (14)、block softmax、top-k は `selection`。論文が定数を規定しないため、
  実装内コメントの演算別定数を A0 会計値として凍結する。
- PulseCol refresh: full `QK+softmax+AV` と、group 列質量集約/top-k の
  `selection` をその step に全額計上する。reuse step の `selection=0`。
  state により実軌道の refresh step だけが高コストになるため、呼出側は各 step の
  `FlopCount` を `trajectory_flops` / C-match へ直接渡せる。
- I-match はメタデータ費用を含めない診断なので、BA-Att は
  `L * min(L, kappa*B)`、PulseCol は `L * min(L,k)` を使う。

CPU 参照実装は監査可能性のため dense tensor を一旦 materialize してから mask する場合が
ある。`FlopCount` は論文 kernel が実行する論理 interaction を数え、Python/PyTorch の
wall-clock 演算数を表すものではない。

## 6. 論文確認済み仕様と補完仮定

### 論文から確認できた仕様

- BA-Att: Q/K の L2 norm **非減少** sort、K と V の同一 permutation、size-B block、
  block mean logits、式 (14) の 3 項対角 variance 補正、既定 `beta=1`、query block
  ごとの top-`kappa` key block、最後に正確な block-sparse attention と query inverse
  permutation。
- BA-Att: 実験 block size 128、典型値 64/128、covariance compensation は速度/品質設定で
  first/last layer に限定。
- PulseCol: full attention probability の query-group 平均列質量、group ごとの top-k、
  group 内 index 共有、refresh 間の reuse、前半 window の一様 refresh 式 (8)、window 後の
  persistent reuse。
- PulseCol: `eta=30%`、LLaDA `R=16`、Dream `R=8`、group-size ablation
  `{8,16,32,64,128}`、品質 peak 32、kernel latency 例の `B_M=128`。
- 両論文: sparse logit 以外を `-inf` として softmax する定義。

### 論文に未記載のため A0 で補完した仮定

1. **variance divisor:** BA-Att の `Var` は期待値表記に合わせ population `1/n` とする。
2. **global/windowed sort:** 式 (10) の global sort を主仕様とする。任意
   `sort_window` は各連続 window 内で独立 sort と解釈するが候補には含めない。
3. **padding:** invalid key を norm/statistics/top-k から除き、permutation 末尾へ置く。
4. **query groups:** PulseCol の「local query groups」は元の位置順の連続非重複 chunk とする。
5. **ties:** norm と top-k の同値は元 index が小さい方を優先する stable rule とする。
6. **GQA:** 論文は通常の per-head 記法のみ。共有 K/V の統計は KV head ごと、block/column
   選択は query head ごと（G-a）とする。
7. **masked/clean flag:** 両論文の選択式に現れないため使用しない。padding mask とは分離する。
8. **refresh output:** refresh step は Figure 3 と「computes full attention to collect」の記述から
   full output を採用する。専用 fused score-collection kernel の丸め順は再現しない。
9. **small schedules:** `R <= floor(eta*T)` を要求して重複 refresh を禁止する。論文の報告設定は
   この条件を満たす。
10. **FLOPs constants:** 論文は漸近量/kernel latency のみなので、selection/preprocessing の
    定数は §5 の phase-0 演算台帳として補完した。

## 7. W1 受け入れ条件

`python -m pytest phase0/tests -q` により、少なくとも次を固定する。

1. full budget の BA-Att と、refresh/reuse 双方の PulseCol が fp32 dense と
   `atol=rtol=1e-5` で一致する。
2. BA-Att の norm permutation と式 (14) block score/top-block が手計算に一致する。
3. PulseCol の選択列が dense attention の group 平均列質量 top-k に一致する。
4. 式 (8) の refresh set、state reuse/update、window 後の persistent reuse が一致する。
5. FLOPs 各欄が `2d / 5 / 2d` 規約に一致し、`ba_att` / `pulsecol` を I-match solver と
   trajectory ledger に渡せる。

