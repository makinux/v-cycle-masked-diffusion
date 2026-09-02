# DEVIATIONS

## W2 blinded pilot / n_eval implementation (post-A0, superseded by A0R)

Original reference freeze: `phase0-prereg-A0` (`97e00df1be5a444751991cf1a00eb78e27034d55`).
The 2026-08-24 `phase0-prereg-A0R` design explicitly supersedes the old fixed
SESOI/margin statements: E1-P/E2/E3 design alternatives and E2/E3/E4 decision
boundaries are now model-specific SD anchors. These entries document the
remaining implementation conventions and variance-transfer approximations;
pilot location estimates are not used as design alternatives.

1. **S-gen mask-rate denominator.** A traced state's `t` is the still-masked
   fraction of the generated suffix; the tuning-document prompt prefix is not
   included. High-band replacement is enforced by measuring only selected
   `[0.75, 0.95]` states, while the functional hook itself is installed for all
   whole-sequence mask ratios.
2. **Registered primary prompt lengths.** Eval and the A1R C-match bridge use a
   prefix of `primary_sequence_length - gen_length`: **4096 total tokens for
   LLaDA and 2048 for Dream**. A naturally shorter document remains shorter and
   is not padded. Item 9 below overrides only the reduced W2 variance pilot.
3. **State sampling and Jaccard K.** Eligible post-transition scheduler states
   are sampled at deterministic equal chronological intervals including both
   endpoints. Each state's top-K Jaccard uses the next transition's official
   transfer count, capped by the currently masked measured positions.
4. **Pilot-only budget/representatives.** Per the W2 task, `mean_pool_mc` and
   `ba_att` are provisional members and use rho=1/8 I-match parameters. The
   result estimates variance at I-match unit cost; it is not evidence for the
   final C-match comparison or W3 representative selection.
5. **Unobserved E1-P null.** W2 performs only teacher plus two blinded member
   forwards, so it does not measure the five-seed random-sparse null. The
   n_eval simulator proxies E1-P variance with the document-wise mean of the
   two arm KL errors.
6. **E5/E6/E7 secondary variance transfer.** E5 expands high-band pilot information to a
   synthetic eleven-point Gaussian-copula advantage curve and applies the
   frozen missing/range/adoption/Spearman rules. E6 uses the negative
   high-band endpoint change in arm-difference NKL because external-AR rollout
   NLL is absent. E7 uses E2 all-head variance and retains the kappa eligibility
   check. Under A0R all three are CI-reported secondary estimands and cannot
   block G0-core; these approximations provide reference power only.
7. **Parametric dependence and missingness.** Document proxy vectors use a
   nearest-PSD multivariate normal covariance. Whole-trajectory failures are
   MCAR; E5 t-point validity is beta-binomial from pilot validity and ICC. The
   two model draws are independent because the pilot has no paired cross-model
   sampling unit.
8. **Bootstrap implementation.** The frozen B=10,000 cluster-bootstrap index
   draws are compressed to counts of their two central order-statistic indices.
   As a *marginal* bootstrap this is exact, not an approximation: the plan takes
   the central order statistics of the index draws and applies them to the
   sorted values, and in sorted order the value rank equals the index rank, so
   the compressed support expanded by its counts is multiset-identical to
   materializing every resampled median.
   **Corrected 2026-09-01 (adversarial panel).** The original wording -
   "numerically equivalent to materializing every resampled document median" -
   overclaimed in two ways. (a) It is equivalent to applying the draws to the
   *sorted* values, not to applying the same seed's draws in original document
   order; those differ realization by realization (LLaDA E4 endpoint tail:
   0.0022 compressed and sorted-applied, 0.0014 in original document order).
   (b) Reusing one plan across estimands does **not** jointly resample the same
   document clusters across estimands, so the procedure is not a joint cluster
   bootstrap. Neither point changes any decision: Holm consumes only marginal
   p-values, and every core verdict is unchanged under both realizations.

The machine-readable forms of these entries are emitted in the pilot JSON
`ASSUMPTIONS`/`CONVENTIONS` and in `neval_report.json`.
9. **Pilot cost reduction and sequence lengths (2026-08-24).** The first pilot launch measured
    ~919 s per LLaDA trajectory (total LLaDA length 4096 × 64 steps, dominated by materialized
    SDPA), projecting a >13 h service outage. For the variance-estimation
    purpose of W2 only, the pilot runs at total length 2048 for both LLaDA and
    Dream with `--seq-len 2048 --steps 48 --states-per-traj 6`. The eval and
    C-match bridge primary lengths remain **LLaDA 4096 / Dream 2048**. A0R
    changes the old frozen SESOI/margins as registered in the protocol; n_eval
    uses variance from these reduced pilot settings subject to the A1R bridge.
10. **Primary eval-pool extension, 256 to 280 (2026-08-24).** The A0R
    resimulation selected minimum qualifying grid size 224 (worst-case core
    conjunction power 0.829); the frozen 1.25 safety factor therefore gives
    `n_eval=280`, exceeding the original 256-document eval pools. We selected
    option (a), expanding only the primary M-A/L4096 and M-B/L2048 eval splits,
    rather than changing any margin coefficient, power procedure, or the 1.25
    safety factor. The 48 additions come from the 84 documents cached during
    W1 but absent from every manifest, all within the same frozen FineWeb-Edu
    stream provenance (offset 0..60000) and collected before, and independently
    of, pilot/results inspection. Assignment is deterministic and
    longest-cell-first as recorded by `phase0/scripts/extend_eval_pool.py` and
    `phase0/data/eval_extension_log.json`; tuning and holdout IDs/content
    digests remain unchanged. Runtime failures use the preregistered floor:
    continue at completed `n>=256` (measured simulation power 0.879 at n=256)
    and report every failure; stop below 256.
11. *(Numbering gap, not a removed entry: the file jumped from 10 to 12 when it
    was first written. No item 11 has ever existed in any commit; verifiable with
    `git log -p -- DEVIATIONS.md`.)*
12. **A1 head-importance sampling split (2026-08-24).** The dev187 probe measured
    22.7 s per B=8 head batch for LLaDA at L=2048, i.e. 48 min per state for the
    full 1024-head ranking (13 h for 16 states). Because the ranking stage cost
    scales with the number of states while the frozen mean collection and the
    top-20% simultaneous ablation cost only one forward per state, the CLI gains
    `--importance-states`: the per-head ranking is computed on the first 4
    sampled tuning states, while head means and the kappa eligibility median use
    all 16 (8 documents x 2 states). The protocol's ablation semantics, the
    top-20% rule, the aggregation (per-document median -> across-document
    median), and kappa = 0.1 nat are unchanged; only the ranking sample size is
    reduced. Rank stability is reported via the ranking's own per-state spread.
13. **W3 trajectory early stop and selection budget point (2026-08-24).**
    (a) The W3 S-gen stage truncates the LLaDA reference trajectory once the
    generated-suffix mask ratio falls below the high-band lower bound. At
    temperature 0 the trajectory is deterministic and each step depends only on
    the state at its own iteration, so every measured state is bit-identical to
    the full T_ref=128 run; only out-of-band steps are skipped. The C-match
    denominator still uses the analytic T_ref=128 in-band step set, which does
    not depend on running the tail. Dream's official generate is untruncated.
    (b) Representative selection runs at the main budget point rho=1/8 only.
    The same selected members are re-solved at rho=1/4 for the sensitivity
    point; the family membership is not re-selected per budget point. ~~This is
    recorded in representatives.json.~~
    **Corrected 2026-09-01 (adversarial panel): the final sentence was false.**
    `representatives.json` contains no rho=0.25 entry at all (`primary_rho` is
    0.125 and the string "0.25"/"0p25" does not occur), and both W3 grids ran
    with `arguments.rho = [0.125]`. The rho=1/4 sensitivity point was never
    re-solved and never measured. It remains registered and unexecuted; see
    item 22.
14. **Dream early stop is inert on the frozen revision (2026-08-25).** The
    frozen Dream revision `ebb8da7fc21b8dccf8d53de7579d20410604208e` predates
    `generation_tokens_hook_func`; the kwarg is silently ignored (measured: 0
    hook calls while 8 official history states were produced). The scheduler
    therefore falls back to the untruncated official trajectory whenever the
    hook records nothing, so Dream S-gen states are the full T_ref=128 run. The
    frozen revision is NOT changed to gain the hook, because scheduler fidelity
    was verified against ebb8da7. Only LLaDA benefits from early stop.
15. **C-match cost-model audit and fix (2026-08-25).** The first W3 LLaDA run
    exposed an over-charge in `_hybrid_pool_geometry`: far-field pooling
    preprocessing was accumulated per query row (O(L^2)) although the
    implementation pools K/V once per head per step (O(L*d)). At L=2048, w=128
    the old term was ~1,922x the correct one, which made `hybrid_pool` — the
    pool family's structural analogue of the winning `hybrid_topk` — infeasible
    at rho=1/8 and therefore biased the family comparison against the pool
    family under test. A full audit of every member and null against its
    implementation was performed; the fix also removes a redundant dense AV and
    a GQA permutation over-charge in the null family, and expands the BA-Att
    block-size search over the A0-frozen candidate set {64,128} so that a member
    is not disqualified by discrete granularity alone. Frozen algorithm
    semantics are unchanged. Legitimately charged dense-scale costs are kept:
    top-k style selection must compute all QK scores (hybrid_topk R=1 ~0.53,
    R=16 ~0.125), PulseCol's official refresh runs dense attention on 11 of 26
    in-band steps (~0.42 floor), and ~~Nystrom's L x L AV is inherent (~0.50)~~.
    Those three remain infeasible at rho=1/8 and that is reported as a finding.
    The LLaDA measure stage is re-run in full for clean provenance.
    **Examined 2026-09-01 (adversarial panel) and measured; the wording is
    imprecise but the substance holds.** The panel argued that "inherent" is
    wrong: the charge is faithful to *this implementation* - `approximators.py`
    materializes `approx = bmm(bridge, c).clamp_min(0)`, an L x L matrix,
    row-normalizes it and then runs a dense L x L * L x d mix, and `flops.py`
    charges the matching `2*d*hq*l*l` term, which does not depend on `m` and so
    floors the ratio near 0.496 for every landmark count - whereas textbook
    Nystrom associates to the right, `A @ (pinv(B) @ (C @ V))` with row sums from
    `A @ (pinv(B) @ (C @ 1))`, and has no L^2 term at all. So the question was
    whether the `clamp_min(0)` stabilization is actually necessary.
    **It is.** `w6_followup.py nystrom-clamp` measured this on real cached tuning
    states for both models at m in {32, 64, 128}
    (`phase0/data/w6_nystrom_clamp_{llada,dream}.json`). Raw row sums are never
    non-positive (non-positive fraction 0.000000 everywhere), so degeneracy is
    not the failure mode - but 19-29% of the raw entries are negative, and
    dropping the clamp inflates the attention-output relative L2 by **39-57x
    (LLaDA)** and **4-97x (Dream)** relative to the clamped variant. The
    right-associated and left-associated unclamped variants agree to ~1e-5, so
    this is the clamp's effect, not an association artifact. Clamping requires
    the elementwise L x L matrix, so the L^2 cost is unavoidable for a usable
    Nystrom in this setting. The original wording should have said "inherent to
    a usable Nystrom here" rather than "inherent" to the method; the exclusion
    itself was not an avoidable implementation artifact.
    A further measured fact belongs in the record: even the clamped variant has
    attention-output relative L2 of 0.79-1.35 at these landmark counts, i.e.
    error comparable to the signal. Nystrom was a poor approximator here
    regardless of budget feasibility. This is measured at the attention-output
    level, not at the logit-KL level, and it remains true that Nystrom is the
    pool-family member that most directly embodies the low-rank hypothesis and
    was never measured in the registered comparison.
16. **A1R bridge/eval sequence-length reconciliation (2026-08-26).** Items 2
    and 9 retained the earlier plan in which LLaDA's confirmatory bridge/eval
    cell was L=4096.  The measurements that actually anchor the A0R margins —
    W2 pilot and the W3 representative grid — were both run at **L=2048 for
    both models** (item 11 / W3 execution record).  To avoid transferring an
    L=2048 pilot SD margin across sequence length, the A1R C-match variance
    bridge and W4 eval therefore also use **L=2048 as the main decision cell
    for both LLaDA and Dream**.  Any LLaDA L=4096 run is exploratory and cannot
    enter the confirmatory decision.  This entry supersedes only the primary
    length statements in items 2 and 9; all frozen estimands, C-match budget,
    representatives, margins, bridge band, and split rules are unchanged.
17. **A1R bridge tuning-document overlap (2026-08-26).** The tuning split has
    exactly 32 documents and W3 used all 32, so selecting 12 bridge documents
    disjoint from W3 is impossible.  The bridge deterministically takes the
    lexicographically first 12 tuning IDs.  The overlap is accepted because
    this direction-blind bridge estimates document-scale variance rather than
    a signed location effect.  Only arm-reversal-invariant SDs, SD bootstrap
    intervals, absolute arm correlations, and missing rates are published.
18. **Null family missing from the approximator registry (2026-08-27).** The W4
    eval measured all 5 random-sparse-null seeds as instant failures
    (`KeyError: 'random_sparse_null'`) because the null callables existed and
    were known to the FLOPs model but were never added to `APPROXIMATORS`, which
    `w4_eval` uses for name resolution. E2/E3/E4/E7 were unaffected; only E1-P
    became unavailable. The registry now exposes all four nulls, a regression
    test asserts every name `w4_eval` resolves is present, and the null
    conditions are re-measured for both models. No frozen definition changed.
19. **Completion floor constant versus the A1R re-registered `n_eval`
    (2026-09-01).** `w4_eval.REGISTERED_COMPLETION_FLOOR = 256` was frozen with
    the A0R sample size `n_eval = 280`, whose justification was the A0R power
    simulation at `n = 256` (`0.879`). A1R took the
    `out_of_band_margins_reanchored_and_n_eval_resimulated` branch, re-anchored
    the E2/E3/E4 margins on the bridge SD and re-simulated, registering
    `n_eval = 180` (`minimum_candidate_n = 144`, safety factor 1.25). The eval
    ran at exactly 180 documents with zero failures in every core cell, so the
    A1R registration is met, but `w4_eval` still stamps
    `small_invocation_is_nonconfirmatory: true` because 180 < 256. The stale
    constant was never updated at A1R. `w5_decide.py` reports both readings and
    the A1R worst-case conjunction power bracketing the achieved `n`
    (`n=176: 0.937`, `n=192: 0.961`) rather than silently resolving the
    conflict. No margin, estimand or decision rule changed.
20. **`phase0-prereg-A1R` タグの遡及付与(2026-09-01)。** A1R は margin の
    再アンカーと `n_eval` 再登録という仮説変更を含む事前登録改訂であるが、
    当時タグが作成されず、git 履歴上は A0R → A1 → B の次が判定コミットに
    なっていた。A1R の凍結自体は成果物側に証拠が残っている:
    `a1r_report.json` は dev187 で 2026-08-26T01:36:33Z に生成され、
    eval は 2026-08-27T02:31Z 以降に開始、両モデルの eval JSON が
    `a1r_gate.sha256 = 9afee9d9…` を記録しており、これは 22ee0fa で版管理に
    入った `a1r_report.json` の SHA-256 と一致する。したがって「A1R 凍結 →
    eval 実行」の順序は SHA 鎖で検証可能である。タグは A1R 手続きコードの
    凍結点であり eval 開始前である `bece69e` に対して、**遡及付与である旨を
    注釈本文に明記した上で**付与した。タグの作成日時(2026-09-01)は凍結日時
    ではない。凍結された margin・n_eval・判定規則は一切変更していない。
21. **Estimand aggregation deviates from the registered wording (2026-09-01,
    adversarial panel).** Two separate order-of-aggregation mismatches were
    found between the protocol text and `w4_eval.py`.
    (a) **E1-P/E2/E3.** The protocol defines the chain as "位置ペア ΔKL → 文書内
    中央値 → 文書間中央値" (per-position-pair delta first), and A0R-6.2-1 defines
    E2/E3 as the `sparse − pool` *error*. The implementation instead reduces each
    arm's per-position KL to a within-document median (`position_pair_kl_median`)
    and differences those medians (`w4_eval.py:838-840`); in general
    `median(A) − median(B) != median(A − B)`. The per-position KL vectors are not
    persisted, so the registered estimand **cannot be recomputed from the
    artifacts** — only a re-run (~10 GPU hours) would recover it. The coarsest
    reconstructible substitute, differencing at the state level first, was
    computed: LLaDA E2 −0.69896 (upper 95% −0.64072), E3 −0.10260 (−0.09607);
    Dream E2 −0.27351 (−0.25077), E3 −0.04084 (−0.03664). All 720 document values
    are negative under both constructions, so the direction and the S2 verdict
    are unchanged. Per the owner's decision of 2026-09-01 the re-run is not
    performed.
    (b) **E4.** The last protocol revision that states the E4 within-document
    aggregation is `deab61b` section 6.2: `J_pool − J_sparse (文書内平均 → 文書間
    中央値)`, a within-document **mean**. No later revision withdraws it. The
    implementation takes each arm's within-document **median** over the four
    states and differences those. Because the mean is linear the registered form
    is unambiguous, and under it **LLaDA E4 becomes −0.166667 (one-sided 95%
    lower −0.166667) and FAILS**; Dream also fails. The single core pass in the
    original D2 memo was therefore produced by an unregistered aggregation
    change. Under the registered aggregation **seven of the eight core decisions
    fail**; Dream E1-P passes regardless of aggregation (corrected 2026-09-02).
    `w5_decide.py` now reports both constructions.
22. **Registered but unexecuted measurements (2026-09-01, adversarial panel).**
    The phase-0 deliverables are incomplete against the registration, and some
    omissions had no deviation record until now.
    - **rho=1/4 sensitivity point.** Registered in section 4.2 and the annex-A
      contraction (which removed only the endpoints {1/16, 1/2}). Never solved,
      never measured; see the correction to item 13(b).
    - **M3.5 (arm-P/S/T) and M4 (band rollout, cumulative KL, reverse-band
      control = E6).** Section 9 schedules both for W4. Neither was implemented;
      `w4_eval` returns E6 as a literal `not_measured_deferred_band_rollout`. No
      prior deviation entry recorded this.
    - **4-null sensitivity for F (section 5, M2).** Only `random_sparse_null` was
      measured. `uniform_null`, `mean_pattern_null` and `position_shuffle_null`
      exist in `approximators.py` but not in `flops.py`; being dense-family
      baselines they need no I-match solve, so the omission was not forced.
    - **E5.** `w4_eval.compute_eval_estimands` returns
      `range_requirements_met: False` and its reasons as *literals*, not from the
      data: E5 was guaranteed indeterminate before the run. A1R nevertheless
      re-registered the `> 0.30` secondary threshold, which is operationally
      vacuous.
    A follow-up exploratory measurement (`w6_followup.py`, explicitly
    non-confirmatory) covers three of these: whether the Nystrom `clamp_min(0)`
    is necessary (item 15), the pool `(g, w)` frontier at rho=1/8, and a reduced
    4-null sensitivity. G0-core is frozen and is not reopened by any of it.
23. **A1R power re-simulation does not reflect the variance bridge (2026-09-01,
    adversarial panel; independently reproduced).** `a1r_decide.py` passes the
    bridge SDs to `simulate_power` as `margin_sd_overrides`, and
    `w2_neval.model_gate_parameters` documents that this changes the decision
    margin *only* — the pilot covariance and the pilot-anchored design
    alternatives are left untouched. The A1R re-simulation therefore drew data
    with pilot variance while testing against bridge-anchored margins. All six
    overrides moved power upward (E2/E3 have `SD_bridge/SD_pilot < 1`, so their
    margins shrank against unchanged noise; E4 has the ratio > 1, so its
    non-inferiority width widened — Dream E4's ratio is 9.18). Rescaling the
    covariance diagonal to the bridge SDs with correlations preserved gives
    worst-case conjunction power at n=180 of **0.627** (vs the registered 0.935);
    with noise at the observed eval SDs it is 0.678, and fully self-consistent
    0.573. The minimum n reaching 0.80 returns to **224**, hence
    `n_eval = 280` — exactly what A1 had registered *before* the bridge
    (`neval_report.json`: `minimum_candidate_n` 224, `n_eval` 280). The net
    effect of the A1R branch was therefore to cut the required sample by 36% by
    moving margins alone. Consequence: the A0R completion floor of 256 is the
    coherent constraint, the executed n=180 does not meet it, and the study
    cannot be described as an adequately powered confirmatory test. This does
    **not** touch the S2 verdict: a power shortfall is a false-negative risk,
    while E2/E3 are negative in 180/180 documents in both models at 1.57–2.21
    eval SD opposite to the design alternative. Supersedes the "both readings"
    framing of item 19, which is retained as history.
24. **Post-hoc rules introduced by the D2 decision script (2026-09-01).** The
    `ci_one_sided_95_upper < 0` criterion used to describe the S2 direction, the
    `S2_weak` label, and the scenario precedence list first appear in
    `w5_decide.py`; none is a pre-registered reverse-direction test and none
    carries multiplicity control. The S2 label itself is unaffected — it follows
    from the registered E2/E3 failure rule. Likewise the E4 non-inferiority
    coefficient sweep {0.25, 0.35} is exploratory: A0R-6.0-4 fixed the E4 0.30
    coefficient and the true difference 0 for that table. `w5_decide.py` now
    carries a `RULE_PROVENANCE` block separating registered from post-hoc rules,
    and the D2 memo prints it.
25. **Both models were evaluated on the identical document set (2026-09-01,
    adversarial panel).** A0R-6.1-2 states that "M-A/M-B は cross-model 対応単位が
    ないため独立生成し" - the power simulation generates the two models
    independently because the design assumed no paired cross-model sampling unit
    (see also item 7). In execution the two eval cells share the same 180
    documents in the same order: after item 16 moved the LLaDA primary cell from
    L4096 to L2048, both models draw the head of the `manifest_L2048` eval split,
    and the document-ID sets are identical (180/180 common, order-identical).
    Measured cross-model document-level Pearson correlations are weak - E1-P
    -0.132, E2 +0.233, E3 +0.200, E4 -0.075 - so the two-model conjunction is not
    materially anti-conservative, and no verdict changes. What is degraded is the
    independence of the phrase "replicated in both models": the replication
    shares its sampling units, so it is a within-document replication across
    architectures rather than an independent one. The conjunction power figures
    inherit the same mismatch, which is a second reason (alongside item 23) not
    to treat them as exact design guarantees.
26. **W6 exploratory follow-up measurements (2026-09-01).** Three measurements
    requested after the D2 adversarial panel, all `confirmatory: false`; G0-core
    is frozen and none of this reopens it. Scripts and outputs:
    `phase0/scripts/w6_followup.py`, `phase0/data/w6_*.json`.
    (a) **Nystrom clamp necessity** - see the addendum to item 15. Row sums are
    never non-positive, but removing `clamp_min(0)` inflates the attention-output
    relative L2 by 39-57x (LLaDA) and 4-97x (Dream), so the L x L
    materialization that the FLOPs model charges is unavoidable for a usable
    Nystrom here. Even the clamped variant has relative L2 0.79-1.35.
    (b) **Pool (g, w) frontier at rho=1/8**, tuning split, 32 documents x 4
    states, six points spanning w in {32, 64, 128, 197, 228, 251} with g solved
    for the C-match budget at each w, plus a re-measurement of the registered
    point. The registered point reproduced to 2.9e-7. **No point reaches the
    sparse representative**: the best pool geometry is w=32 for LLaDA (KL
    0.52890, 14.5x the hybrid_topk reference 0.036484) and w=64 for Dream (KL
    0.27477, 8.4x the reference 0.032561). Plane variation is 0.529-0.679 (LLaDA)
    and 0.275-0.362 (Dream), far too small to close an 8-19x gap. Note also that
    the registered point (g=16, w=128) is the *worst* of the seven for LLaDA:
    `flops.py::_c_match_candidates` solves g for budget feasibility, not for
    fidelity, so the frozen representative is not the pool family's best
    available geometry. This narrows - it does not remove - the claim-scope
    caveat of item 22; rho=1/4, trained pooling and Nystrom remain unmeasured.
    (c) **4-null sensitivity for F**, eval cache, first 24 documents x 4 states,
    the three previously unmeasured nulls. `F = 1 - KL_arm/KL_null`, document
    median:

    | model | arm | uniform | mean_pattern | position_shuffle | random_sparse |
    |---|---|---:|---:|---:|---:|
    | LLaDA | pool | +0.769 | +0.333 | +0.637 | **-1.239** |
    | LLaDA | sparse | +0.985 | +0.967 | +0.982 | +0.887 |
    | Dream | pool | +0.923 | +0.896 | +0.797 | +0.852 |
    | Dream | sparse | +0.991 | +0.989 | +0.978 | +0.985 |

    The arm ranking is sparse > pool under **all four nulls in both models**, so
    the family comparison does not depend on the choice of null.
    **The mechanical artifact rule pre-specified for this run was itself
    mis-specified and its verdict must not be used.** It declared that if the
    LLaDA pool arm beat 3 of 4 nulls then "pool is worse than the null" would be
    a random-sparse-specific artifact; the arm did beat 3, so the script emitted
    `artifact: true`. But the three added nulls are **not budget-matched**:
    `uniform_null` attends uniformly over every valid key, `mean_pattern_null`
    uses a query-independent dense mean pattern, and `position_shuffle_null`
    permutes dense weights. They are structure-destroying dense references, not
    iso-information references, so a budget-constrained arm beating them is
    expected and is no evidence about the I-matched comparison. The defensible
    statement is narrower: **LLaDA's pool representative is worse than the null
    only against the budget-matched random-sparse null** (I-match 256 keys versus
    the pool's 248 retained interactions; F = -1.239, i.e. 2.24x the null's KL).
    Claims of the form "pooling loses even to random selection" must therefore be
    stated in the iso-budget context and not generalized to any null.
27. **The report's own mechanism hypothesis was refuted by our own measurement
    (2026-09-01).** The first draft of the analysis report explained the result by
    asserting that high-mask-rate attention is "diffuse but not low-rank". A direct
    measurement of the teacher attention matrices (`w7_mechanism.py`, exploratory,
    `confirmatory: false`; 8 tuning documents x 4 states x 4 layers x 4 heads = 512
    samples per model) contradicts that assertion. The median number of singular
    values capturing 90% of spectral energy is **43.6 (LLaDA) and 32.5 (Dream)** -
    far below the 248 interactions per query the pooling representative can afford.
    The attention **is** low-rank at that criterion. The hypothesis as written was
    wrong and has been replaced in section 7.1 rather than quietly softened.
    The replacement explanation is supported by the same measurement: low-rank does
    not imply poolable, because pooling fixes the subspace in advance to
    position-block indicators. Each query's top-58 keys scatter over ~36 (LLaDA) /
    ~27 (Dream) of the 128 far-field blocks, only 26% / 44% of them fall inside a
    +/-64 window, and the per-query selections are nearly disjoint (median pairwise
    Jaccard 0.073 / 0.027 over 256 sampled query pairs). Two further structures
    surfaced: (a) `rank99` is 254 / 260, i.e. the last 9% of energy needs about the
    whole budget, and (b) a minority of layers are not low-rank at all (LLaDA layer
    31: `rank90` 254.8, `rank99` 714.5; Dream layer 0: `rank90` 1003.2, stable rank
    391), so the all-layer replacement used throughout this study may be rate-limited
    by those layers. Layer-selective replacement is now recorded as the most
    promising untested design. Nothing here touches G0-core or the S2 verdict.
28. **Peer-review round: measurement re-scoping and a second refuted mechanism
    claim (2026-09-02).** A second adversarial panel (reviewer stance + numeric
    audit) found that the mechanism measurement `w7_mechanism.py` was mis-scoped
    in two ways: it aggregated over all 2048 query rows although the decision KL
    is measured only on the 192-243 masked-suffix positions, and its "top-58"
    was the global top-58 rather than the far-field top-58 outside the +/-64
    window that `hybrid_topk(k=58, w=128)` actually uses. `w8_review_response.py`
    re-measured on masked-suffix rows with the method's real far-field selection
    (`w8_selection_masked_*`) and added a same-dimension subspace comparison
    (`w8_subspace_*`), a 29-configuration pooling grid (`w8_pool_grid_*`), and an
    eval-split check of the best pooling point (`w8_pool_best_eval_*`). All are
    exploratory (`confirmatory: false`); G0-core and S2 are untouched.
    Consequences for the report: (a) the second-draft claim that per-query
    far-field selections are "nearly disjoint" (pairwise Jaccard 0.073 / 0.027)
    is **withdrawn** - correctly scoped, the Jaccard is 0.433 / 0.201 and 128
    queries' far-58 sets union to only 247 / 502 keys; (b) the same-dimension
    comparison directly supports "low-rank but not poolable": at r=248 the
    position-block subspace captures 0.336 / 0.192 of spectral energy versus
    ~1.000 optimal and 0.122 random; (c) block capture is anti-correlated with
    low-rankness across the 4 sampled layers per model (Dream layer 0: rank90
    1003, block capture 0.975; Dream layer 9: rank90 1.0, block capture 0.073,
    below random); (d) the 29-point grid brackets the pooling optimum inside the
    grid (LLaDA w=24, Dream w=48) and fidelity is monotone in retained
    interactions only at fixed w (r = -0.83..-0.997), not across w; (e) the best
    pooling geometry loses to `hybrid_topk` in **0/180** eval documents in both
    models (KL 0.50404 vs 0.03972; 0.30007 vs 0.03728). Section 7.1 was rewritten
    a third time from these measurements; `w7_*.json` are retained as artifacts
    but no longer cited for claims. Also corrected in this round: "8/8 core
    failures under the registered aggregation" (it is 7/8; Dream E1-P passes),
    "33% fewer interactions" (25% fewer), "L^2 is unavoidable" (the right-
    associated Nystrom is budget-feasible at m=32/64; it is excluded by accuracy),
    Dream's mask ratios, and the title, whose "high mask rate" is the suffix mask
    fraction (9.4-11.9% of the whole sequence).
29. **Third review round: the third mechanism explanation is withdrawn and section
    7.1 is demoted to a descriptive account (2026-09-02).** A third adversarial panel
    (reviewer stance + numeric audit, different model families, asymmetric briefs)
    reproduced every number in the W8-based sections and found the third-draft
    mechanism claims unsupported: (a) "diffuse layers pool" rested on all-row
    `rank90` (w7) as a proxy for diffuseness, but on the evaluated masked-suffix
    rows `rank90` is *anti*-correlated with the per-row effective key count
    (Spearman -0.80 LLaDA / -0.90 Dream; the Dream value was a tie-handling
    error and is corrected to -0.63 in #30); the flagship Dream layer 0 has the
    smallest effective key count (40), the largest local-window mass (0.577), and
    its block capture barely moves when the window shrinks 128 -> 32 (0.9746 ->
    0.9721) - it is local, not diffuse; (b) the `ba_att` explanation counted
    absolute-position blocks, but `ba_att` sorts queries and keys by L2 norm before
    blocking and selects per 64-query block (`faithful.py`), so the coordinate
    system and the granularity do not correspond; (c) `captured_optimal` at r=248
    is tautological in 512/512 samples (rank used equals the row count) and the
    random control equals the analytic r/n within 0.002, so neither carries
    information; (d) the observed far-field block counts (35.3/29.1 and 20.8/16.3)
    are *more* concentrated than the uniform expectation (46.1 and 25.8), so "not
    positionally structured" is withdrawn; (e) the 128-query union sizes are
    medians of a decade-wide distribution (99-1505 / 101-1706; Dream layer 0 =
    1293) and are lower bounds from a 128-row sample. Also established: the
    tuning-split best pooling point is not statistically separated from its
    neighbours (paired bootstrap CIs cross zero; Dream is a plateau over w in
    {16..48}), and the same (g,w) re-measured in W6 and W8 differs in every
    document for g in {10,11,66,256} with median drift up to 1.33% while g in
    {16,32} is bit-identical - a reproducibility caveat whose cause is unknown;
    the run-time git state was dirty and imported-module SHAs were not recorded.
    In LLaDA the best pooling point is not separable from `sliding_window` (12/32,
    CI [-0.018,+0.087]); in Dream it beats it (24/32). Section 7.1 now lists what
    the measurements support and what they do not; all three causal explanations
    are recorded as withdrawn. Corrections applied in the same pass: Dream
    r=158 capture is 0.999977 (not ">99.999%"), the grid solver picks the
    budget-maximising (smallest feasible) g, row counts are 192-243 (218/219 are
    medians), the feasible-configuration range is 8.3-23.2x, "8/8 core failures"
    in item 21 is 7/8, and the stale "six-point sweep / same league / 26 items /
    single passing test" phrases were removed. G0-core and S2 are untouched.

30. **Fourth review round: regression check and sentence-level claim ledger;
    arithmetic and aggregation errors corrected, section 7.1 split into
    description and judgement (2026-09-02).** A fourth adversarial panel
    (reviewer stance + a claim ledger that maps every declarative sentence of
    the abstract, summary, 5.5, 5.10, 7.1, 8, 9 and the figure captions to an
    artifact; different model families) re-audited commit 9ddd491. Ledger:
    298 items - 207 matched recomputation, 61 derivable, 16 interpretive,
    14 mismatched, 0 unsourced. Corrections: (a) "1.2-2.8x what dimension
    alone predicts" was an arithmetic error (the r=158 Dream block capture
    0.149 divided by the r=248 random baseline 0.121); the same-cell ratios
    are 2.77 / 2.60 (LLaDA) and 1.58 / 1.94 (Dream), i.e. 1.6-2.8x - corrected
    in the abstract, summary, 5.10, 7.1, 9 and CLAIMS; (b) the Dream
    layer-level Spearman between all-row rank90 and effective key count
    (-0.90 in #29) was a facilitator tie-handling error (minimum ranks); with
    average ranks it is -0.63 over the 4 layer medians (two layers tie at
    rank90 = 1.0) and -0.21 over 512 matched samples, while LLaDA -0.80
    reproduces at both levels; the coefficient is replaced by the direct
    table observation and both values are reported with their n; (c) the
    position-block subspace has fewer than 248 dimensions in the majority of
    evaluated rows (row-wise median 242 / 243, mean 231, min 188 over 4,608
    rows per cell), so "the setting favours position blocks (+1 dimension)"
    is withdrawn: row-specificity favours blocks, dimension count does not,
    and the optimal subspace is a post-hoc oracle; (d) "29 configurations
    measured" is corrected to 29 candidates / 23 measured everywhere,
    including the "safe statement" in 8-9 and CLAIMS; (e) 5.10 called Dream
    layer 0 the layer with the largest far-field mass - it has the smallest
    (0.109) and the largest local-window mass (0.577); (f) table (a) Dream
    random 0.122 -> 0.121; the 5% point of Dream r=158 optimal capture
    0.756 -> 0.755; (g) "99-1706 across layers" was a per-sample range pooled
    over both models (99-1505 / 101-1706; layer medians 134-709 / 169-1293);
    (h) the Nystrom row in 8 justified "m <= 128 is too few" with all-row
    rank99 from w7 (quoted as 254-714; the layer/overall values actually span
    6-1437) despite 6.2(d) - the justification is removed; (i) the bootstrap
    statistic in 5.5 is now stated (median of paired document differences);
    with the mean instead, LLaDA w=48 separates from the best point
    (CI [-0.047, -0.004]) while w=32 and the three Dream neighbours do not -
    both are reported; (j) figure 2 plotted the ba_att R=1 point while the
    5.7 table lists R=16 (all three R are budget-feasible: LLaDA 1.086 /
    1.066 / 1.048, Dream 2.862 / 2.827 / 2.914); the figure now plots R=16
    and the caption's "at the top of the band" is withdrawn (ba_att sits
    inside the band, above hybrid_pool in both models); (k) 7.1 is
    restructured: the descriptive block is kept and its cells are named
    (r=248 / r=158), and the former "design implications" and "remaining
    tension" are moved under an explicit "judgements outside the
    measurements" heading; "fixed content-selected sets work over time" is
    replaced by the statement that R=1 / R=4 were budget-infeasible and
    unmeasured, so the effect of reuse is not isolated; the layer-wise
    replacement candidate and the Nystrom expectation are labelled as author
    judgement; (l) 7.2 no longer reads a granularity trend from ba_att, and
    9 / the abstract no longer state the content-adaptivity dividing line as
    a law; (m) CLAIMS.md's summary paragraph and several rows still carried
    withdrawn claims (same dimension, not positionally structured, bracketed
    optimum, same league, 8-19x, most promising) and were synchronised;
    (n) editorial: figure 4/5 order, a missing blank line before 7.2, the
    abstract shortened. During facilitation the facilitator "corrected" B's
    within-cell entropy correlation for Dream layer 0 (-0.96) to -0.78 and
    then found its own value to be the same tie-handling error; the paper
    keeps -0.96 and the panel record documents the episode. (o) "per-state E2
    is nearly flat within the band" (8) held for LLaDA only (-0.700 / -0.671 /
    -0.696 / -0.678); in Dream |E2| falls monotonically from 0.322 to 0.251
    (22%) towards the low-mask end of the band - both are now reported, with
    the caveat that four states cannot establish monotonicity. Panel
    recommendation on the pre-fix commit:
    borderline for a reproducibility / negative-results venue, weak reject
    for a general ML venue. G0-core and S2 are untouched.
