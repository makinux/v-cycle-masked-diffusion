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
   Endpoint and centered-tail decisions are numerically equivalent to
   materializing every resampled document median; this is an optimization, not
   a statistical approximation.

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
    point; the family membership is not re-selected per budget point. This is
    recorded in representatives.json.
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
    in-band steps (~0.42 floor), and Nystrom's L x L AV is inherent (~0.50).
    Those three remain infeasible at rho=1/8 and that is reported as a finding.
    The LLaDA measure stage is re-run in full for clean provenance.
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
