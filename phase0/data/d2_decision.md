# D2 判定メモ: G0-core 確証的判定

- protocol: phase0-prereg-A0R/A1R confirmatory G0-core decision (D2)
- created (UTC): 2026-09-01T00:09:31.714041+00:00
- alpha=0.05, cluster bootstrap B=10000, seed=6102151
- claim scope: training-free retrofit (no fine-tuning, frozen checkpoints), C-match, rho = 1/8, high band only (mask ratio 0.95-0.75), L=2048, T_ref = 128 in-band steps

## llada (n=180)

| estimand | estimate | margin | one-sided 95% CI lower | p | Holm alpha | verdict |
|---|---:|---:|---:|---:|---:|---|
| E1-P | -0.397111 | 0.000000 | -0.417973 | 1.0000 | 0.0167 | fail |
| E2 | -0.685265 | 0.027695 | -0.725328 | 1.0000 | 0.0250 | fail |
| E3 | -0.101261 | 0.004259 | -0.110263 | 1.0000 | 0.0500 | fail |
| E4 | 0.000000 | -0.101876 | 0.000000 | 0.0001 | 0.0125 | pass |

- G0-core (llada): **fail**
- Holm order (ascending p): E4, E1-P, E2, E3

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
- A0R literal floor: 256 (frozen alongside n_eval = 280 under A0R pilot-SD margins)

| model | achieved n | >= A1R n_eval | >= A0R 256 | eval flag `small_invocation_is_nonconfirmatory` | A1R power bracket |
|---|---:|---|---|---|---|
| llada | 180 | pass | fail | True | n=176: 0.9370 -> n=192: 0.9610 |
| dream | 180 | pass | fail | True | n=176: 0.9370 -> n=192: 0.9610 |

- note: the A0R floor constant and the A1R re-registered n_eval disagree; both are reported so the confirmatory status is decided from the record, not from this script

## 総合判定

- conjunction G0-core: **fail**
- scenario: **S2**
- rationale: G0-core failed in both models and the one-sided 95% upper bound of E2 and E3 lies below zero in both models (pool <= sparse established)
- S2' stage collapse (all models): fail
- S2' note: rho = 1/8 is the only measured stage; the fixed-sequence 1/4 and 1/2 stages were removed by the section 8 budget contraction, so S2' cannot establish phase-0 withdrawal on its own
- S3 evaluable: fail (S3 requires E6 (band rollout), which is not measured)

