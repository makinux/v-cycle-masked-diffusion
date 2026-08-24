# DEVIATIONS

## W2 blinded pilot / n_eval implementation (post-A0)

Reference freeze: `phase0-prereg-A0` (`97e00df1be5a444751991cf1a00eb78e27034d55`).
These entries document implementation conventions or variance-transfer
approximations introduced after A0. They do not change the frozen SESOI values
or use pilot location estimates.

1. **S-gen mask-rate denominator.** A traced state's `t` is the still-masked
   fraction of the generated suffix; the tuning-document prompt prefix is not
   included. High-band replacement is enforced by measuring only selected
   `[0.75, 0.95]` states, while the functional hook itself is installed for all
   whole-sequence mask ratios.
2. **Primary prompt lengths.** W2 tokenizes each frozen tuning document to a
   prefix of `primary_sequence_length - gen_length`: 4096 total tokens for
   LLaDA and 2048 for Dream. A naturally shorter document remains shorter and
   is not padded.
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
6. **E5/E6/E7 variance transfer.** E5 expands high-band pilot information to a
   synthetic eleven-point Gaussian-copula advantage curve and applies the
   frozen missing/range/adoption/Spearman rules. E6 uses the negative
   high-band endpoint change in arm-difference NKL because external-AR rollout
   NLL is absent. E7 uses E2 all-head variance and is conditional on the A1
   kappa eligibility check. These approximations are for power design only.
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
11. **Pilot cost reduction (2026-08-24).** The first pilot launch measured
    ~919 s per LLaDA trajectory (L=4096 x 64 steps dominated by materialized
    SDPA), projecting a >13 h service outage. For the variance-estimation
    purpose of W2 only, the pilot runs with `--seq-len 2048` (both models),
    `--steps 48`, `--states-per-traj 6`. Frozen SESOI values, estimand
    definitions, and the eval-phase primary lengths (LLaDA 4096) are unchanged;
    the A1-recorded n_eval derives from variance at these pilot settings.
