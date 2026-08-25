# Phase 0 implementation

`phase0/src` implements the model-independent portion of the MDLM phase-0
experiment protocol v1.4.  It is intentionally usable with synthetic CPU
tensors and does not install or import `transformers`.

## Layout and protocol mapping

| File | Protocol coverage |
|---|---|
| `src/faithful.py` | §4.1 paper-faithful BA-Att / PulseCol and PulseCol trajectory state |
| `src/approximators.py` | §4.1 approximation families, logit masking, boundary offsets, GQA G-a/G-b, four nulls |
| `src/flops.py` | §4.2 I-match/C-match, trajectory accounting, eval violation rule; §7 FLOPs |
| `src/metrics.py` | §5 M2/M3 and §6.2 E5/E6 aggregation rules |
| `src/hooks.py` | §4.3 replacement scope and §8 no-op identity; real-model adapter contracts |
| `src/data.py` | §2 tuning/eval/H splits, SHA-256 manifest, G0b-only H gate |
| `src/rollout.py` | §5 M4 band replacement, cumulative KL, inverse-band step matching |
| `tests/test_identity.py` | §8 fp32 identity, boundary, normalization, finite-value, GQA and rollout tests |
| `tests/test_flops.py` | §4.2/§7 counter, solver, trajectory-cap and 5% disqualification tests |
| `tests/test_metrics.py` | §5/§6 KL, H floor, F-null, Jaccard, tau-b, aggregation, E5/E6 tests |
| `tests/test_holdout.py` | §2/§8 H lock and manifest-tamper tests |
| `tests/test_faithful.py` | W1 faithful-selection, refresh-state, identity, and FLOPs acceptance tests |
| `scripts/w3_tuning_grid.py` | W3 tuning S-gen cache, trajectory C-match grid, resumable GPU measurement |
| `scripts/w3_select_representatives.py` | CPU-only B-tag primary/runner-up family freeze |
| `tests/test_w3.py` | C-match solving, R accounting, family separation, tie/runner-up selection |

The A0-frozen equations, pseudocode, grids, and explicitly reconstructed
assumptions for BA-Att/PulseCol are recorded in `docs/faithful_baselines.md`.

## Run

From the repository root on Python 3.14 / CPU PyTorch:

```powershell
python -m pip install -r phase0/requirements.txt
python -m pytest phase0/tests -q -p no:cacheprovider
```

W3 is run in three restartable stages on dev187.  Pass both active budget
points explicitly (the CLI's single-point default is the primary decision
point):

```powershell
python phase0/scripts/w3_tuning_grid.py --model dream --stage states --rho 0.125 0.25
python phase0/scripts/w3_tuning_grid.py --model dream --stage measure --rho 0.125 0.25
python phase0/scripts/w3_select_representatives.py --grid phase0/data/w3_grid_llada.json --grid phase0/data/w3_grid_dream.json
python phase0/scripts/w1_dryrun.py --from-w3 phase0/data/w3_grid_dream.json --eval-docs 280
```

The unit-level synthetic attention checks use fp32 `atol=rtol=1e-5`.  The
protocol's looser `1e-2` threshold is reserved for the later bf16 real-model
final-logit identity test.

## Deferred integration

`LLaDAAdapter` and `DreamAdapter` are explicit stubs.  Their module names,
official scheduler behavior, cache contract, and frozen upstream commit must
be filled after A0 without adding heavyweight model dependencies here.
