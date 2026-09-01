# D2 判定メモ: G0-core 確証的判定

- protocol: phase0-prereg-A0R/A1R confirmatory G0-core decision (D2)
- created (UTC): 2026-09-01T02:05:52.540593+00:00
- alpha=0.05, cluster bootstrap B=10000, seed=6102151
- claim scope: training-free retrofit (no fine-tuning, frozen checkpoints), C-match, rho = 1/8 (the only budget point executed; rho = 1/4 is registered but was not run), high band only (mask ratio 0.95-0.75), L=2048, T_ref = 128 in-band steps

## llada (n=180)

| estimand | estimate | margin | one-sided 95% CI lower | p | Holm alpha | verdict |
|---|---:|---:|---:|---:|---:|---|
| E1-P | -0.397111 | 0.000000 | -0.417973 | 1.0000 | 0.0167 | fail |
| E2 | -0.685265 | 0.027695 | -0.725328 | 1.0000 | 0.0250 | fail |
| E3 | -0.101261 | 0.004259 | -0.110263 | 1.0000 | 0.0500 | fail |
| E4 | 0.000000 | -0.101876 | 0.000000 | 0.0001 | 0.0125 | pass |

- G0-core (llada): **fail**
- Holm order (ascending p): E4, E1-P, E2, E3

### E4 の集約仕様(登録 vs 実装)

- 登録(deab61b protocol section 6.2): 点推定=-0.166667, 片側95%下限=-0.166667, **判定=fail**
- 実装(w4_eval.py:598,840 (not registered)): 点推定=0.000000
- 測定分解能: K=2(GEN_LENGTH 256 / T_ref 128)、state 別 Jaccard の値域 [0.0, 0.3333333432674408, 1.0]
- (文書,state) 対差: 平均=-0.118056, 中央値=0.000000, 負の割合=0.268

### 感度分析 (margin 係数)

| coefficients | per-test | G0-core |
|---|---|---|
| E2=0.1/E3=0.1/E4=0.25 | E1-P=fail, E2=fail, E3=fail, E4=pass | fail |
| E2=0.2/E3=0.2/E4=0.35 | E1-P=fail, E2=fail, E3=fail, E4=pass | fail |

### 二次推定量

- E5: status=indeterminate_range_requirements, descriptive median=0.000000
- E6: status=not_measured_deferred_band_rollout
- E7: estimate=-0.086035, one-sided 95% CI lower=-0.091884, threshold=0.010000, unadjusted=fail
  - kappa eligibility: observed=0.330074, threshold=0.100000, eligible=pass

### S2' futility (IUT, rho=1/8)

- E1-P: estimate=-0.397111, one-sided 95% CI upper=-0.366735, equivalence=pass
- E1-S: estimate=0.289002, one-sided 95% CI upper=0.299462, equivalence=fail
- stage collapse declared: fail

### 予算監査: violations=0, completion floor={"core_document_counts": {"E1-P": 180, "E2": 180, "E3": 180, "E4": 180}, "met": true, "registered_full_eval_floor": 256, "required_for_this_invocation": 180, "small_invocation_is_nonconfirmatory": true}

## dream (n=180)

| estimand | estimate | margin | one-sided 95% CI lower | p | Holm alpha | verdict |
|---|---:|---:|---:|---:|---:|---|
| E1-P | 1.905873 | 0.000000 | 1.869855 | 0.0001 | 0.0125 | pass |
| E2 | -0.275041 | 0.018392 | -0.289091 | 1.0000 | 0.0167 | fail |
| E3 | -0.041414 | 0.002537 | -0.042763 | 1.0000 | 0.0250 | fail |
| E4 | -0.333333 | -0.075252 | -0.333333 | 1.0000 | 0.0500 | fail |

- G0-core (dream): **fail**
- Holm order (ascending p): E1-P, E2, E3, E4

### E4 の集約仕様(登録 vs 実装)

- 登録(deab61b protocol section 6.2): 点推定=-0.166667, 片側95%下限=-0.250000, **判定=fail**
- 実装(w4_eval.py:598,840 (not registered)): 点推定=-0.333333
- 測定分解能: K=2(GEN_LENGTH 256 / T_ref 128)、state 別 Jaccard の値域 [0.0, 0.3333333432674408, 1.0]
- (文書,state) 対差: 平均=-0.215741, 中央値=0.000000, 負の割合=0.390

### 感度分析 (margin 係数)

| coefficients | per-test | G0-core |
|---|---|---|
| E2=0.1/E3=0.1/E4=0.25 | E1-P=pass, E2=fail, E3=fail, E4=fail | fail |
| E2=0.2/E3=0.2/E4=0.35 | E1-P=pass, E2=fail, E3=fail, E4=fail | fail |

### 二次推定量

- E5: status=indeterminate_range_requirements, descriptive median=-0.200000
- E6: status=not_measured_deferred_band_rollout
- E7: estimate=-0.170311, one-sided 95% CI lower=-0.178591, threshold=0.010000, unadjusted=fail
  - kappa eligibility: observed=3.409888, threshold=0.100000, eligible=pass

### S2' futility (IUT, rho=1/8)

- E1-P: estimate=1.905873, one-sided 95% CI upper=1.968429, equivalence=fail
- E1-S: estimate=2.210039, one-sided 95% CI upper=2.246459, equivalence=fail
- stage collapse declared: fail

### 予算監査: violations=0, completion floor={"core_document_counts": {"E1-P": 180, "E2": 180, "E3": 180, "E4": 180}, "met": true, "registered_full_eval_floor": 256, "required_for_this_invocation": 180, "small_invocation_is_nonconfirmatory": true}

## 完了フロアと検出力の突合

- A1R registered n_eval: 180 (branch: out_of_band_margins_reanchored_and_n_eval_resimulated)
- A0R literal floor: 256 (frozen alongside n_eval = 280; its stated justification is the A0R simulated power 0.879 at n = 256)

| model | achieved n | >= A1R n_eval | >= A0R 256 | eval flag `small_invocation_is_nonconfirmatory` | A1R が登録した power(欠陥あり・下記参照) |
|---|---:|---|---|---|---|
| llada | 180 | pass | fail | True | n=176: 0.9370 -> n=192: 0.9610 |
| dream | 180 | pass | fail | True | n=176: 0.9370 -> n=192: 0.9610 |

### A1R 検出力再シミュレーションの欠陥

| n=180 の worst-case conjunction power | 値 |
|---|---:|
| as_registered_pilot_variance | 0.935 |
| variance_rescaled_to_bridge_sd | 0.627 |
| noise_at_observed_eval_sd | 0.678 |
| fully_self_consistent_eval_sd | 0.573 |

- 修正後に 0.80 へ到達する最小 n = 224 → n_eval = 280
- 280 is exactly what A1 registered BEFORE the bridge (neval_report.json: minimum_candidate_n 224, n_eval 280), so the net effect of the A1R branch was to cut the required sample by 36% by moving margins alone. No internally consistent accounting puts n = 180 at the 0.80 power target, so the A0R floor of 256 is the coherent constraint and the executed n = 180 does not meet it

- 確証性の性格づけ: the S2 verdict does not depend on n: E2 and E3 are negative in 180/180 documents in both models and the observed effects are 1.57-2.21 eval SD OPPOSITE to the +0.5 SD design alternative, so a power shortfall (a false-negative risk) cannot manufacture it. What the defect removes is the claim that this was an adequately powered confirmatory test

- note: the A0R floor constant and the A1R re-registered n_eval disagree; both are reported, and the A1R side is now known to rest on a defective simulation

## 総合判定

- conjunction G0-core: **fail**
- scenario: **S2**
- rationale: G0-core failed in both models and the one-sided 95% upper bound of E2 and E3 lies below zero in both models (pool <= sparse established)
- S2' stage collapse (all models): fail
- S2' note: rho = 1/8 is the only measured stage. The section 8 budget contraction removed the rho endpoints {1/16, 1/2}; rho = 1/4 REMAINS registered as a sensitivity point and was not executed. Because collapse was not declared at rho = 1/8, the fixed sequence stops there and rho = 1/4 is correctly not run -- but S2' therefore cannot establish phase-0 withdrawal on its own
- S3 evaluable: fail (S3 requires E6 (band rollout), which is not measured)

### 規則の来歴

事前登録:
- G0-core = E1-P and E2 and E3 and E4 (A0R-6.0-1)
- Holm step-down over the four core tests within each model, alpha = 0.05 (A0R-6.0-1)
- two-model conjunction of all eight core decisions (A0R-6.0-1)
- margins from the A1R bridge re-anchoring (A0R-6.2-4, A1R)
- S2 = the E2/E3 failure rule (protocol appendix, v1.3 lineage)
- S2' = intersection-union of the E1-P and E1-S equivalence tests (protocol 6.3)
- E2/E3 margin coefficient sensitivity {0.10, 0.15, 0.20} (A0R-6.0-4)

**本スクリプトが事後に加えたもの(事前登録ではない):**
- the `ci_one_sided_95_upper < 0` criterion used to describe the S2 direction: this is NOT a pre-registered reverse-direction test and carries no multiplicity control
- the `S2_weak` label and the scenario precedence list
- the E4 non-inferiority coefficient sensitivity {0.25, 0.35}: A0R-6.0-4 froze the E4 0.30 coefficient and the true difference 0 for that table, so this sweep is exploratory disclosure, not a registered sensitivity

### 会計の開示(保持相互作用 / query、L=2048, rho=1/8)

- random_sparse_null: 256
- hybrid_pool_g16_w128: 248
- hybrid_topk_k58_w128: 186

- the pool representative retains 96.9% of the null's interactions (near I-match) and 33% MORE than the sparse representative at essentially equal total FLOPs, so the accounting does not disadvantage pooling; the one accounting asymmetry that does run against the pool family is the exclusion of nystrom, recorded in DEVIATIONS

