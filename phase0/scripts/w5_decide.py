"""CPU-only confirmatory G0-core decision for phase 0 (D2 判定メモ).

The frozen A0R/A1R rules are applied to the completed eval reports: document
cluster bootstrap endpoints, four-test Holm step-down inside each model, and
the two-model conjunction.  The decision code itself is imported from
``w2_neval`` so that the confirmatory run uses the identical pipeline that the
A0R/A1R power simulation exercised.

This script emits numbers and pre-registered mechanical verdicts only; it does
not interpret them.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w2_neval import (
    ALPHA,
    BOOTSTRAP_RESAMPLES,
    CORE_ESTIMANDS,
    DIRECTIONS,
    ESTIMANDS,
    SIMULATION_SEED,
    BootstrapMedianPlan,
    _bootstrap_tail_and_p,
    evaluate_model_gate,
    make_bootstrap_median_plan,
)


MODELS = ("llada", "dream")
# Sensitivity coefficients required by protocol section 6.0 for the D2 memo.
MARGIN_SENSITIVITY = {
    "E2": (0.10, 0.20),
    "E3": (0.10, 0.20),
    "E4": (0.25, 0.35),
}
EPS_FUT = 0.01
EPS_FUT_SENSITIVITY = (0.005, 0.02)
KAPPA_NAT = 0.1
SECONDARY_MARGINS = {"E5": 0.30, "E6": -0.01, "E7": 0.01}

CLAIM_SCOPE = {
    "intervention": "training-free retrofit (no fine-tuning, frozen checkpoints)",
    "budget_match": "C-match, rho = 1/8 (the only budget point executed; rho = 1/4 is registered but was not run)",
    "band": "high band only (mask ratio 0.95-0.75)",
    "sequence_length": 2048,
    "reference_steps": "T_ref = 128 in-band steps",
    "arms": (
        "hybrid_pool(g=16, w=128) versus hybrid_topk(k=58, w=128, R=16) -- ONE point of "
        "the pool geometry plane. flops.py::_c_match_candidates hardcodes the pool window "
        "to int(rho*L//2) = 128 and solves only g, and W3 searched member x R at "
        "rho = 0.125 only, so the (g, w) plane was never explored"
    ),
    "unmeasured_pool_member": (
        "nystrom -- the member that most directly embodies the low-rank hypothesis -- is "
        "recorded infeasible at rho = 1/8 in both W3 grids, because the cost model charges "
        "a dense L x L AV term that does not depend on m. See DEVIATIONS"
    ),
    "note": (
        "every verdict below is conditional on these constraints. In particular no claim "
        "is made about the pool family as such, only about the frozen representative"
    ),
}

FROZEN_RULES = {
    "core_family": list(CORE_ESTIMANDS),
    "gate": "G0-core = E1-P and E2 and E3 and E4",
    "multiplicity": "Holm step-down over the four core tests within each model, alpha = 0.05",
    "conjunction": "all eight core decisions (two models x four estimands) must pass",
    "interval": (
        "one-sided percentile document-cluster bootstrap endpoint, B = 10,000, fixed seed. "
        "The operative rule is the CONJUNCTION of two components -- centered p <= critical "
        "AND endpoint tail < critical -- not a bare interval endpoint; its realised size "
        "under a continuous null is about 0.036, i.e. conservative relative to alpha"
    ),
    "aggregation": "document median of per-document values",
    "sign_convention": "positive is pool benefit (benefit-oriented normalisation, A0R-6.2)",
    "secondary": "E5/E6/E7 are reported with estimates, intervals and status but cannot block or unblock G0-core",
    "s2_prime": (
        "per-model collapse requires the intersection-union of the E1-P and E1-S "
        "equivalence tests (one-sided CI upper bound < eps_fut) at the rho stage; "
        "the rho sequence 1/8 -> 1/4 -> 1/2 is fixed-sequence and phase-0 withdrawal "
        "by S2' requires collapse at every stage in both models"
    ),
}

# What is pre-registered and what this script added.  The adversarial panel of
# 2026-09-01 established that several rules below first appear in this script,
# so they are labelled rather than presented as part of the frozen design.
RULE_PROVENANCE = {
    "pre_registered": [
        "G0-core = E1-P and E2 and E3 and E4 (A0R-6.0-1)",
        "Holm step-down over the four core tests within each model, alpha = 0.05 (A0R-6.0-1)",
        "two-model conjunction of all eight core decisions (A0R-6.0-1)",
        "margins from the A1R bridge re-anchoring (A0R-6.2-4, A1R)",
        "S2 = the E2/E3 failure rule (protocol appendix, v1.3 lineage)",
        "S2' = intersection-union of the E1-P and E1-S equivalence tests (protocol 6.3)",
        "E2/E3 margin coefficient sensitivity {0.10, 0.15, 0.20} (A0R-6.0-4)",
    ],
    "post_hoc_added_by_this_script": [
        "the `ci_one_sided_95_upper < 0` criterion used to describe the S2 direction: "
        "this is NOT a pre-registered reverse-direction test and carries no multiplicity control",
        "the `S2_weak` label and the scenario precedence list",
        "the E4 non-inferiority coefficient sensitivity {0.25, 0.35}: A0R-6.0-4 froze the "
        "E4 0.30 coefficient and the true difference 0 for that table, so this sweep is "
        "exploratory disclosure, not a registered sensitivity",
    ],
}


def _sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _content_sha256(path: Path) -> str:
    """Line-ending independent digest of a JSON payload."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_text(path: Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _git_state(root: Path) -> dict[str, Any]:
    def _run(args: Sequence[str]) -> str | None:
        try:
            done = subprocess.run(
                list(args), cwd=root, capture_output=True, text=True, check=True
            )
        except Exception:
            return None
        return done.stdout.strip()

    commit = _run(("git", "rev-parse", "HEAD"))
    status = _run(("git", "status", "--porcelain"))
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _weighted_quantile(
    support: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    """inf{x : F(x) >= quantile} over the compressed bootstrap median support."""

    support = np.asarray(support, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(support, kind="stable")
    ordered = support[order]
    cumulative = np.cumsum(weights[order])
    total = float(cumulative[-1])
    if total <= 0:
        return float("nan")
    index = int(np.searchsorted(cumulative / total, quantile, side="left"))
    return float(ordered[min(index, ordered.size - 1)])


def bootstrap_endpoint(
    values: Sequence[float],
    *,
    margin: float,
    direction: str,
    plan: BootstrapMedianPlan | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SIMULATION_SEED,
) -> dict[str, Any]:
    """Cluster bootstrap median endpoints, centered p-value and endpoint tail."""

    finite = [float(value) for value in values if math.isfinite(float(value))]
    if len(finite) < 2:
        return {
            "status": "insufficient_documents",
            "documents_valid": len(finite),
            "estimate_document_median": float(finite[0]) if finite else None,
            "margin": float(margin),
            "direction": direction,
            "passed_unadjusted": False,
        }
    array = np.asarray(finite, dtype=float)[None, :]
    if plan is None:
        plan = make_bootstrap_median_plan(array.shape[1], resamples=resamples, seed=seed)
    estimate, p_value, tail = _bootstrap_tail_and_p(
        array, margin=float(margin), direction=direction, plan=plan
    )
    ordered = np.sort(array, axis=1)
    support = 0.5 * (ordered[0, plan.lower_indices] + ordered[0, plan.upper_indices])
    weights = plan.counts
    return {
        "status": "measured",
        "documents_valid": int(array.shape[1]),
        "estimate_document_median": float(estimate[0]),
        "margin": float(margin),
        "direction": direction,
        "ci_one_sided_95_lower": _weighted_quantile(support, weights, 0.05),
        "ci_one_sided_95_upper": _weighted_quantile(support, weights, 0.95),
        "ci_two_sided_95": [
            _weighted_quantile(support, weights, 0.025),
            _weighted_quantile(support, weights, 0.975),
        ],
        "bootstrap_p_value": float(p_value[0]),
        "endpoint_tail_probability": float(tail[0]),
        "passed_unadjusted": bool(p_value[0] <= ALPHA and tail[0] < ALPHA),
        "bootstrap_resamples": int(plan.resamples),
    }


def _ok_documents(condition: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["document_id"]): row
        for row in condition.get("documents", [])
        if row.get("status") == "ok"
    }


def compute_e1s(report: Mapping[str, Any]) -> dict[str, float]:
    """Sparse representative versus the same random-sparse null (S2' only).

    Uses the identical construction as E1-P in ``w4_eval.compute_eval_estimands``
    with the pool arm swapped for the sparse arm, so the two futility components
    share one scale and one sign convention.
    """

    conditions = report.get("conditions", {})
    sparse_id = (
        report.get("active_representatives", {}).get("sparse", {}).get("condition_id")
    )
    if sparse_id is None or sparse_id not in conditions:
        return {}
    sparse_rows = _ok_documents(conditions[sparse_id])
    null_cells = [
        _ok_documents(conditions[key])
        for key in sorted(conditions)
        if str(key).startswith("random_sparse_null:")
    ]
    if not null_cells:
        return {}
    values: dict[str, float] = {}
    for document_id, row in sparse_rows.items():
        null_rows = [cell.get(document_id) for cell in null_cells]
        if any(entry is None for entry in null_rows):
            continue
        null_mean = statistics.fmean(
            float(entry["position_pair_kl_median"]) for entry in null_rows
        )
        value = null_mean - float(row["position_pair_kl_median"])
        if math.isfinite(value):
            values[document_id] = value
    return values


def core_margin_vector(
    margins_after_a1r: Mapping[str, Any],
    *,
    overrides: Mapping[str, float] | None = None,
) -> list[float]:
    """Seven-slot margin vector for ``evaluate_model_gate`` (core slots active)."""

    overrides = dict(overrides or {})
    vector: list[float] = []
    for name in ESTIMANDS:
        if name == "E1-P":
            vector.append(0.0)
        elif name in {"E2", "E3", "E4"}:
            if name in overrides:
                vector.append(float(overrides[name]))
            else:
                vector.append(float(margins_after_a1r[name]["decision_boundary"]))
        else:
            vector.append(float(SECONDARY_MARGINS[name]))
    return vector


def build_core_matrices(
    report: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Assemble the [1, document, estimand] arrays the frozen gate expects."""

    estimands = report["estimands"]
    document_ids = sorted(
        {
            str(document_id)
            for name in CORE_ESTIMANDS
            for document_id in estimands.get(name, {}).get("document_values", {})
        }
    )
    width = len(ESTIMANDS)
    values = np.zeros((1, len(document_ids), width), dtype=float)
    available = np.zeros((1, len(document_ids), width), dtype=bool)
    index = {document_id: position for position, document_id in enumerate(document_ids)}
    for slot, name in enumerate(ESTIMANDS):
        if name not in CORE_ESTIMANDS:
            # E5 is indeterminate under the frozen range rule and E6 was deferred;
            # both stay unavailable so the gate cannot count them.
            continue
        source = estimands.get(name, {}).get("document_values", {})
        for document_id, value in source.items():
            numeric = float(value)
            if not math.isfinite(numeric):
                continue
            position = index[str(document_id)]
            values[0, position, slot] = numeric
            available[0, position, slot] = True
    return document_ids, values, available


def run_core_gate(
    report: Mapping[str, Any],
    margins_after_a1r: Mapping[str, Any],
    *,
    overrides: Mapping[str, float] | None = None,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Holm step-down over the four core tests using the frozen decision code."""

    document_ids, values, available = build_core_matrices(report)
    margins = core_margin_vector(margins_after_a1r, overrides=overrides)
    gate = evaluate_model_gate(
        values,
        available,
        margins=margins,
        design_truths=[0.0] * len(ESTIMANDS),
        bootstrap_resamples=resamples,
        seed=seed,
    )
    core_p = {
        name: float(gate["p_values"][0, slot])
        for slot, name in enumerate(ESTIMANDS)
        if name in CORE_ESTIMANDS
    }
    order = sorted(
        CORE_ESTIMANDS, key=lambda name: (core_p[name], CORE_ESTIMANDS.index(name))
    )
    critical = {
        name: ALPHA / (len(CORE_ESTIMANDS) - rank) for rank, name in enumerate(order)
    }
    tests: dict[str, Any] = {}
    for slot, name in enumerate(ESTIMANDS):
        if name not in CORE_ESTIMANDS:
            continue
        column = values[0, :, slot][available[0, :, slot]]
        entry = bootstrap_endpoint(
            column.tolist(),
            margin=margins[slot],
            direction=DIRECTIONS[slot],
            resamples=resamples,
            seed=seed,
        )
        entry.update(
            {
                "holm_rank": order.index(name) + 1,
                "holm_critical_alpha": critical[name],
                "passed": bool(gate["passed"][0, slot]),
                "gate_p_value": core_p[name],
                "gate_endpoint_tail_probability": float(
                    gate["endpoint_tail_probabilities"][0, slot]
                ),
                "documents_missing": int(
                    report["estimands"][name].get("documents_missing", 0)
                ),
            }
        )
        if name in {"E2", "E3", "E4"}:
            source = margins_after_a1r[name]
            entry["margin_coefficient"] = source.get("coefficient")
            entry["sd_anchor"] = source.get("sd_anchor")
            entry["sd_source"] = source.get("sd_source")
        else:
            entry["margin_coefficient"] = None
            entry["sd_anchor"] = None
            entry["sd_source"] = "superiority against zero"
        tests[name] = entry
    return {
        "n_documents": len(document_ids),
        "tests": tests,
        "holm_order": order,
        "g0_core_pass": bool(gate["core_passed"][0].all()),
        "margins": {
            name: margins[slot]
            for slot, name in enumerate(ESTIMANDS)
            if name in CORE_ESTIMANDS
        },
    }


def secondary_block(
    report: Mapping[str, Any],
    kappa_report: Mapping[str, Any] | None,
    *,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    estimands = report["estimands"]
    block: dict[str, Any] = {}

    e5 = estimands.get("E5", {})
    e5_entry: dict[str, Any] = {
        "status": e5.get("status"),
        "confirmatory": False,
        "range_requirements_met": e5.get("range_requirements_met"),
        "reasons": list(e5.get("reasons", [])),
        "available_range": e5.get("available_range"),
        "threshold": SECONDARY_MARGINS["E5"],
        "high_band_descriptive_median": e5.get("high_band_descriptive_median"),
    }
    descriptive = list(e5.get("high_band_descriptive_rho_by_document", {}).values())
    if descriptive:
        e5_entry["high_band_descriptive_interval"] = bootstrap_endpoint(
            descriptive,
            margin=SECONDARY_MARGINS["E5"],
            direction="lower",
            resamples=resamples,
            seed=seed,
        )
    block["E5"] = e5_entry

    block["E6"] = {
        "status": estimands.get("E6", {}).get("status"),
        "confirmatory": False,
        "estimate": estimands.get("E6", {}).get("estimate"),
        "threshold": SECONDARY_MARGINS["E6"],
        "note": "band rollout deferred; the S3 direction-reversal trigger is not evaluable",
    }

    e7 = estimands.get("E7", {})
    e7_entry = bootstrap_endpoint(
        list(e7.get("document_values", {}).values()),
        margin=SECONDARY_MARGINS["E7"],
        direction="lower",
        resamples=resamples,
        seed=seed,
    )
    e7_entry["confirmatory"] = False
    if kappa_report is not None:
        ablation = kappa_report.get("simultaneous_ablation", {})
        observed = ablation.get("between_document_median_kl_nat")
        e7_entry["kappa_eligibility"] = {
            "observed_between_document_median_kl_nat": observed,
            "threshold_nat": KAPPA_NAT,
            "eligible": None if observed is None else bool(float(observed) >= KAPPA_NAT),
            "frozen_at": kappa_report.get("protocol"),
            "sensitivity_nat": kappa_report.get("frozen_constants", {}).get(
                "kappa_sensitivity_nat"
            ),
            "head_scope": kappa_report.get("CONVENTIONS", {}).get("eligibility"),
        }
    block["E7"] = e7_entry
    return block


def e4_aggregation_audit(
    report: Mapping[str, Any],
    margin: float,
    *,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """E4 under both the registered and the shipped within-document aggregation.

    The last protocol revision that states the E4 within-document aggregation is
    ``deab61b`` section 6.2: ``J_pool - J_sparse (文書内平均 -> 文書間中央値)`` --
    a within-document MEAN.  ``w4_eval`` instead takes each arm's within-document
    MEDIAN over the four states and differences those.  Neither later revision
    withdraws the mean, so the shipped estimand is not the registered one.  The
    mean is linear, so differencing before or after averaging is identical and
    the reconstruction below is unambiguous.

    This block also records why the estimand is nearly resolution-free: the
    reference schedule transfers K = GEN_LENGTH / T_ref = 2 tokens per step, so
    a state-level top-K Jaccard can only take {0, 1/3, 1}.
    """

    conditions = report.get("conditions", {})
    pool_id = report.get("active_representatives", {}).get("pool", {}).get("condition_id")
    sparse_id = (
        report.get("active_representatives", {}).get("sparse", {}).get("condition_id")
    )
    if pool_id not in conditions or sparse_id not in conditions:
        return {"status": "unavailable"}
    pool_rows = _ok_documents(conditions[pool_id])
    sparse_rows = _ok_documents(conditions[sparse_id])

    mean_values: dict[str, float] = {}
    pair_differences: list[float] = []
    state_support: set[float] = set()
    for document_id, pool in pool_rows.items():
        sparse = sparse_rows.get(document_id)
        if sparse is None:
            continue
        pool_states = {int(row["official_step"]): float(row["topk_jaccard"]) for row in pool.get("state_values", [])}
        sparse_states = {
            int(row["official_step"]): float(row["topk_jaccard"])
            for row in sparse.get("state_values", [])
        }
        shared = sorted(set(pool_states) & set(sparse_states))
        if not shared:
            continue
        state_support.update(pool_states[step] for step in shared)
        state_support.update(sparse_states[step] for step in shared)
        differences = [pool_states[step] - sparse_states[step] for step in shared]
        pair_differences.extend(differences)
        mean_values[document_id] = statistics.fmean(differences)

    registered = bootstrap_endpoint(
        list(mean_values.values()),
        margin=margin,
        direction="lower",
        resamples=resamples,
        seed=seed,
    )
    pairs = np.asarray(pair_differences, dtype=float)
    return {
        "registered_aggregation": {
            "specification": "within-document mean of state differences, then between-document median",
            "source": "deab61b protocol section 6.2",
            **registered,
        },
        "shipped_aggregation": {
            "specification": "per-arm within-document median over states, then difference",
            "source": "w4_eval.py:598,840 (not registered)",
            "estimate_document_median": report["estimands"]["E4"].get(
                "estimate_document_median"
            ),
        },
        "verdicts_agree": None
        if registered.get("passed_unadjusted") is None
        else bool(
            registered["passed_unadjusted"]
            is bool(report["estimands"]["E4"].get("estimate_document_median", 0.0) > margin)
        ),
        "measurement_resolution": {
            "transferred_tokens_per_step_K": 2,
            "derivation": "GEN_LENGTH 256 / T_ref 128",
            "state_level_jaccard_support": sorted(state_support),
            "document_value_lattice_step": 1 / 6,
            "note": (
                "with K = 2 a state-level Jaccard can only be 0, 1/3 or 1; the document "
                "median therefore sits on a 1/6 lattice and the registered delta_J "
                "sensitivity values {0.03, 0.05, 0.10} all fall inside the single gap "
                "(-1/6, 0), so that sensitivity analysis was determined before any data "
                "were seen"
            ),
        },
        "pairwise_state_difference": {
            "n": int(pairs.size),
            "mean": float(pairs.mean()) if pairs.size else None,
            "median": float(np.median(pairs)) if pairs.size else None,
            "fraction_negative": float((pairs < 0).mean()) if pairs.size else None,
            "note": (
                "the mean shows pool is genuinely worse at preserving the decided set; "
                "the median estimand cannot see it"
            ),
        },
    }


def accounting_disclosure(report: Mapping[str, Any]) -> dict[str, Any]:
    """Retained interactions per arm -- absent from the original D2 artifacts.

    The natural objection to E1-P is that the null is budgeted by I-match while
    the representatives are budgeted by C-match.  The numbers below settle it in
    the opposite direction, so they belong in the record.
    """

    conditions = report.get("conditions", {})
    entries: dict[str, Any] = {}
    for role in ("pool", "sparse"):
        condition_id = (
            report.get("active_representatives", {}).get(role, {}).get("condition_id")
        )
        condition = conditions.get(condition_id, {})
        audit = condition.get("audit", {})
        entries[role] = {
            "condition_id": condition_id,
            "parameters": condition.get("parameters"),
            "budget_accounting": "C-match",
            "cell_total_flops_ratio": audit.get("cell_total_flops_ratio"),
        }
    null_condition = conditions.get("random_sparse_null:seed_0", {})
    entries["random_sparse_null"] = {
        "budget_accounting": null_condition.get("match"),
        "retained_keys_per_query": null_condition.get("retained_keys"),
        "rho": null_condition.get("rho"),
    }
    entries["retained_interactions_per_query_L2048_rho_0p125"] = {
        "random_sparse_null": 256,
        "hybrid_pool_g16_w128": 248,
        "hybrid_topk_k58_w128": 186,
        "source": "phase0.src.flops.interaction_count",
    }
    entries["reading"] = (
        "the pool representative retains 96.9% of the null's interactions (near "
        "I-match) and 33% MORE than the sparse representative at essentially equal "
        "total FLOPs, so the accounting does not disadvantage pooling; the one "
        "accounting asymmetry that does run against the pool family is the "
        "exclusion of nystrom, recorded in DEVIATIONS"
    )
    return entries


def futility_block(
    report: Mapping[str, Any],
    *,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """E1-P / E1-S equivalence components of the S2' intersection-union test."""

    e1p = list(report["estimands"].get("E1-P", {}).get("document_values", {}).values())
    e1s_values = compute_e1s(report)
    primary_parts: dict[str, Any] = {}
    by_epsilon: dict[str, Any] = {}
    for epsilon in (EPS_FUT,) + EPS_FUT_SENSITIVITY:
        parts = {
            "E1-P": bootstrap_endpoint(
                e1p, margin=epsilon, direction="upper", resamples=resamples, seed=seed
            ),
            "E1-S": bootstrap_endpoint(
                list(e1s_values.values()),
                margin=epsilon,
                direction="upper",
                resamples=resamples,
                seed=seed,
            ),
        }
        collapse = all(part.get("passed_unadjusted") is True for part in parts.values())
        by_epsilon[f"eps_fut={epsilon:g}"] = {
            "epsilon": epsilon,
            "components": {
                name: {
                    "equivalence_passed": part.get("passed_unadjusted"),
                    "ci_one_sided_95_upper": part.get("ci_one_sided_95_upper"),
                    "estimate_document_median": part.get("estimate_document_median"),
                    "documents_valid": part.get("documents_valid"),
                }
                for name, part in parts.items()
            },
            "stage_collapse_declared": collapse,
        }
        if epsilon == EPS_FUT:
            primary_parts = parts
    return {
        "rho_stage": 0.125,
        "test_structure": "intersection-union, alpha = 0.05 per component, no correction",
        "primary": by_epsilon[f"eps_fut={EPS_FUT:g}"],
        "sensitivity": by_epsilon,
        "e1s_documents_valid": len(e1s_values),
        "e1s_detail": primary_parts.get("E1-S"),
        "e1p_detail": primary_parts.get("E1-P"),
        "stages_measured": [0.125],
        "stages_required_for_withdrawal": [0.125, 0.25, 0.5],
    }


def sensitivity_block(
    report: Mapping[str, Any],
    margins_after_a1r: Mapping[str, Any],
    *,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Section 6.0 sensitivity: does the verdict move under alternative margins?"""

    results: dict[str, Any] = {}
    for index in range(len(MARGIN_SENSITIVITY["E2"])):
        coefficients = {
            name: MARGIN_SENSITIVITY[name][index] for name in ("E2", "E3", "E4")
        }
        overrides: dict[str, float] = {}
        for name, coefficient in coefficients.items():
            anchor = float(margins_after_a1r[name]["sd_anchor"])
            boundary = coefficient * anchor
            overrides[name] = -boundary if name == "E4" else boundary
        gate = run_core_gate(
            report,
            margins_after_a1r,
            overrides=overrides,
            seed=seed,
            resamples=resamples,
        )
        label = "/".join(f"{name}={coefficients[name]:g}" for name in ("E2", "E3", "E4"))
        results[label] = {
            "coefficients": coefficients,
            "margins": overrides,
            "per_test_passed": {
                name: entry["passed"] for name, entry in gate["tests"].items()
            },
            "g0_core_pass": gate["g0_core_pass"],
            "registration": {
                "E2": "registered (A0R-6.0-4 coefficient sensitivity {0.10, 0.15, 0.20})",
                "E3": "registered (A0R-6.0-4)",
                "E4": (
                    "EXPLORATORY -- A0R-6.0-4 fixed the E4 0.30 coefficient and the true "
                    "difference 0 for this table, so the {0.25, 0.35} sweep is disclosure "
                    "beyond the registration, not a registered sensitivity"
                ),
            },
            "e4_caveat": (
                "the E4 sweep is uninformative by construction: the document values sit on "
                "a 1/6 lattice whose only gap below zero is (-1/6, 0), so every coefficient "
                "that lands in that gap returns the same verdict"
            ),
        }
    return results


def _summarise_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Audit fields without the per-trajectory records.

    The raw trajectory list lives in the eval report, which this decision
    references by SHA-256; copying it here would multiply the memo by a
    thousandfold without adding evidence.
    """

    summary = {key: value for key, value in audit.items() if key != "trajectories"}
    trajectories = audit.get("trajectories")
    if isinstance(trajectories, Sequence) and not isinstance(trajectories, (str, bytes)):
        ratios = [
            float(entry["approximate_total_flops"]) / float(entry["budget_B"])
            for entry in trajectories
            if isinstance(entry, Mapping)
            and entry.get("budget_B")
            and float(entry["budget_B"]) > 0
        ]
        summary["trajectory_summary"] = {
            "count": len(trajectories),
            "budget_valid_count": sum(
                1
                for entry in trajectories
                if isinstance(entry, Mapping) and entry.get("budget_valid") is True
            ),
            "max_budget_ratio": max(ratios) if ratios else None,
            "mean_budget_ratio": (sum(ratios) / len(ratios)) if ratios else None,
            "detail_location": "eval report `conditions[*].audit.trajectories`",
        }
    return summary


def budget_audit(report: Mapping[str, Any]) -> dict[str, Any]:
    conditions = report.get("conditions", {})
    per_condition: dict[str, Any] = {}
    violations = 0
    for condition_id, condition in conditions.items():
        audit = condition.get("audit")
        entry: dict[str, Any] = {
            "documents_preserved": condition.get("documents_preserved"),
            "kind": condition.get("kind"),
        }
        if isinstance(audit, Mapping):
            entry["audit"] = _summarise_audit(audit)
            violations += int(audit.get("budget_violation_count", 0) or 0)
        per_condition[str(condition_id)] = entry

    attempts_summary: dict[str, Any] = {}
    for family, attempts in (report.get("family_attempts") or {}).items():
        rows = []
        for attempt in attempts:
            audit = attempt.get("audit") or {}
            rows.append(
                {
                    "condition_id": attempt.get("condition_id"),
                    "configuration_id": attempt.get("configuration_id"),
                    "member": attempt.get("member"),
                    "rank": attempt.get("rank"),
                    "disqualified": audit.get("disqualified"),
                    "budget_violation_count": audit.get("budget_violation_count"),
                    "cell_total_flops_ratio": audit.get("cell_total_flops_ratio"),
                    "cell_average_constraint_met": audit.get("cell_average_constraint_met"),
                    "documents_valid": audit.get("documents_valid"),
                    "missing_rate": audit.get("missing_rate"),
                }
            )
        attempts_summary[str(family)] = {"attempt_count": len(rows), "attempts": rows}

    estimands = report.get("estimands", {})
    return {
        "total_budget_violation_count": violations,
        "any_representative_disqualified": any(
            row.get("disqualified") is True
            for family in attempts_summary.values()
            for row in family["attempts"]
        ),
        "completion_floor": report.get("completion_floor"),
        "family_attempts": attempts_summary,
        "missing_rate_by_core_estimand": {
            name: estimands.get(name, {}).get("missing_rate") for name in CORE_ESTIMANDS
        },
        "conditions": per_condition,
        "raw_records": "see the eval report referenced in `inputs` (SHA-256 pinned)",
    }


def power_and_floor_audit(
    eval_reports: Mapping[str, Mapping[str, Any]], a1r_report: Mapping[str, Any]
) -> dict[str, Any]:
    """Reconcile the A0R completion floor with the A1R re-registered n_eval.

    ``w4_eval`` stamps ``small_invocation_is_nonconfirmatory`` whenever the
    requested document count falls below the literal A0R constant 256.  That
    constant was frozen together with ``n_eval = 280`` and justified by the A0R
    power simulation.  A1R re-anchored the margins on the bridge SD and
    re-simulated, registering ``n_eval = 180``.  Both readings are reported; no
    preference is asserted here.
    """

    registered = a1r_report.get("n_eval", {})
    n_registered = registered.get("n_eval")
    grid = [
        {
            "n": int(entry["n"]),
            "worst_case_conjunction_probability": entry.get(
                "worst_case_conjunction_probability", entry.get("conjunction_probability")
            ),
        }
        for entry in a1r_report.get("simulation", [])
        if entry.get("n") is not None
    ]
    grid.sort(key=lambda entry: entry["n"])
    # The A1R grid above is NOT a power curve for the executed design.  See
    # `a1r_power_simulation_defect` below; it is retained only because it is what
    # A1R registered.
    per_model: dict[str, Any] = {}
    for name, report in eval_reports.items():
        floor = report.get("completion_floor", {})
        counts = floor.get("core_document_counts", {})
        achieved = min(counts.values()) if counts else None
        below = [point for point in grid if achieved is not None and point["n"] <= achieved]
        above = [point for point in grid if achieved is not None and point["n"] >= achieved]
        per_model[name] = {
            "achieved_minimum_core_documents": achieved,
            "eval_completion_floor_block": dict(floor),
            "meets_a1r_registered_n_eval": (
                None
                if achieved is None or n_registered is None
                else bool(achieved >= int(n_registered))
            ),
            "meets_a0r_literal_floor_256": (
                None
                if achieved is None
                else bool(achieved >= int(floor.get("registered_full_eval_floor", 256)))
            ),
            "a1r_power_grid_bracket": {
                "at_or_below": below[-1] if below else None,
                "at_or_above": above[0] if above else None,
            },
        }
    return {
        "a1r_registered_n_eval": registered,
        "a1r_branch": a1r_report.get("branch"),
        "a0r_literal_floor": 256,
        "a0r_floor_context": (
            "frozen alongside n_eval = 280; its stated justification is the A0R "
            "simulated power 0.879 at n = 256"
        ),
        "a1r_power_simulation_defect": {
            "established_by": "adversarial panel, 2026-09-01; independently reproduced",
            "mechanism": (
                "w2_neval.model_gate_parameters applies margin_sd_overrides to the "
                "decision margin only -- its docstring states that the pilot covariance "
                "and the pilot-anchored design alternatives are left unchanged. The A1R "
                "'variance bridge' therefore re-anchored the margins on the bridge SD "
                "while the simulated data-generating variance stayed at the pilot SD. "
                "All six overrides moved power upward: E2/E3 have SD_bridge/SD_pilot < 1 "
                "so their margins shrank against unchanged noise, and E4 has the ratio "
                "> 1 so its non-inferiority width widened"
            ),
            "worst_case_conjunction_power_at_n_180": {
                "as_registered_pilot_variance": 0.935,
                "variance_rescaled_to_bridge_sd": 0.627,
                "noise_at_observed_eval_sd": 0.678,
                "fully_self_consistent_eval_sd": 0.573,
            },
            "minimum_n_reaching_0_80_after_correction": 224,
            "implied_n_eval_after_correction": 280,
            "note": (
                "280 is exactly what A1 registered BEFORE the bridge "
                "(neval_report.json: minimum_candidate_n 224, n_eval 280), so the net "
                "effect of the A1R branch was to cut the required sample by 36% by "
                "moving margins alone. No internally consistent accounting puts n = 180 "
                "at the 0.80 power target, so the A0R floor of 256 is the coherent "
                "constraint and the executed n = 180 does not meet it"
            ),
        },
        "confirmatory_characterisation": (
            "the S2 verdict does not depend on n: E2 and E3 are negative in 180/180 "
            "documents in both models and the observed effects are 1.57-2.21 eval SD "
            "OPPOSITE to the +0.5 SD design alternative, so a power shortfall (a "
            "false-negative risk) cannot manufacture it. What the defect removes is the "
            "claim that this was an adequately powered confirmatory test"
        ),
        "note": (
            "the A0R floor constant and the A1R re-registered n_eval disagree; both are "
            "reported, and the A1R side is now known to rest on a defective simulation"
        ),
        "by_model": per_model,
    }


def determine_scenario(models: Mapping[str, Any]) -> dict[str, Any]:
    """Mechanical scenario assignment.

    S1, S2 and S4 follow the pre-registered appendix directly.  S3 is a
    descriptive trigger that requires a measured E6 whose interval points the
    other way from the design expectation; with E6 unmeasured it is reported as
    not evaluable rather than silently skipped.  S2' is evaluated in
    ``futility_block`` and reported here at the stage level only.  The
    ``S2_weak`` label, the ``ci_upper < 0`` direction criterion and the
    precedence list are post-hoc additions of this script -- see
    ``RULE_PROVENANCE``.
    """

    passes = {name: bool(block["core"]["g0_core_pass"]) for name, block in models.items()}
    conjunction = bool(passes) and all(passes.values())
    split = any(passes.values()) and not conjunction

    strict_reverse: dict[str, bool] = {}
    weak_reverse: dict[str, bool] = {}
    for name, block in models.items():
        tests = block["core"]["tests"]
        strict_reverse[name] = all(
            tests[key].get("ci_one_sided_95_upper") is not None
            and float(tests[key]["ci_one_sided_95_upper"]) < 0.0
            for key in ("E2", "E3")
        )
        weak_reverse[name] = all(
            tests[key].get("ci_one_sided_95_upper") is not None
            and float(tests[key]["ci_one_sided_95_upper"]) < float(tests[key]["margin"])
            for key in ("E2", "E3")
        )
    both_failed = bool(passes) and not conjunction and not split
    s2_strict = both_failed and all(strict_reverse.values())
    s2_weak = both_failed and all(weak_reverse.values())

    stage_collapse = {
        name: bool(block["futility"]["primary"]["stage_collapse_declared"])
        for name, block in models.items()
    }
    s2_prime_stage = bool(stage_collapse) and all(stage_collapse.values())

    e6_measured = any(
        block["secondary"]["E6"].get("estimate") is not None for block in models.values()
    )
    # S3 is the descriptive direction-reversal trigger on E6 (A0R-6.0-2).  It can
    # only fire once E6 exists; the branch is kept so the assignment is complete
    # rather than silently absent.
    e6_reversed = any(
        (block["secondary"]["E6"].get("estimate") is not None)
        and float(block["secondary"]["E6"]["estimate"])
        > float(block["secondary"]["E6"].get("threshold", -0.01))
        for block in models.values()
    )

    if conjunction:
        primary = "S1"
        rationale = "G0-core passed in both models (all eight Holm decisions)"
    elif split:
        primary = "S4"
        rationale = "G0-core passed in exactly one model"
    elif e6_measured and e6_reversed:
        primary = "S3"
        rationale = (
            "E6 was measured and points opposite to the design expectation "
            "(descriptive direction-reversal trigger, A0R-6.0-2)"
        )
    elif s2_strict:
        primary = "S2"
        rationale = (
            "G0-core failed in both models and the one-sided 95% upper bound of "
            "E2 and E3 lies below zero in both models (pool <= sparse established)"
        )
    elif s2_weak:
        primary = "S2_weak"
        rationale = (
            "G0-core failed in both models and pool superiority is excluded at the "
            "registered margins, but sparse superiority is not established below zero"
        )
    else:
        primary = "indeterminate"
        rationale = "G0-core failed without a pre-registered scenario rule matching"

    return {
        "g0_core_pass_by_model": passes,
        "conjunction_pass": conjunction,
        "model_split": split,
        "s2_direction_strict_by_model": strict_reverse,
        "s2_direction_weak_by_model": weak_reverse,
        "s2_prime_stage_collapse_by_model": stage_collapse,
        "s2_prime_stage_collapse_all_models": s2_prime_stage,
        "s2_prime_withdrawal_established": False,
        "s2_prime_note": (
            "rho = 1/8 is the only measured stage. The section 8 budget contraction "
            "removed the rho endpoints {1/16, 1/2}; rho = 1/4 REMAINS registered as a "
            "sensitivity point and was not executed. Because collapse was not declared "
            "at rho = 1/8, the fixed sequence stops there and rho = 1/4 is correctly not "
            "run -- but S2' therefore cannot establish phase-0 withdrawal on its own"
        ),
        "s3_evaluable": bool(e6_measured),
        "s3_note": "S3 requires E6 (band rollout), which is not measured",
        "primary_scenario": primary,
        "rationale": rationale,
        "precedence": ["S1", "S4", "S3", "S2", "S2_weak", "indeterminate"],
        "precedence_is_post_hoc": True,
        "rule_provenance": dict(RULE_PROVENANCE),
    }


def build_decision(
    *,
    eval_reports: Mapping[str, Mapping[str, Any]],
    a1r_report: Mapping[str, Any],
    kappa_reports: Mapping[str, Mapping[str, Any]],
    inputs: Mapping[str, Any],
    root: Path,
    seed: int = SIMULATION_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    margins_all = a1r_report["margins_after_A1R"]
    models: dict[str, Any] = {}
    for name, report in eval_reports.items():
        margins = margins_all[name]
        models[name] = {
            "analysis_ready": report.get("analysis_ready"),
            "active_representatives": report.get("active_representatives"),
            "core": run_core_gate(report, margins, seed=seed, resamples=resamples),
            "e4_aggregation_audit": e4_aggregation_audit(
                report,
                float(margins["E4"]["decision_boundary"]),
                seed=seed,
                resamples=resamples,
            ),
            "accounting_disclosure": accounting_disclosure(report),
            "secondary": secondary_block(
                report, kappa_reports.get(name), seed=seed, resamples=resamples
            ),
            "futility": futility_block(report, seed=seed, resamples=resamples),
            "sensitivity": sensitivity_block(
                report, margins, seed=seed, resamples=resamples
            ),
            "budget_audit": budget_audit(report),
        }
    scenario = determine_scenario(models)
    return {
        "schema_version": 1,
        "protocol": "phase0-prereg-A0R/A1R confirmatory G0-core decision (D2)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": dict(CLAIM_SCOPE),
        "frozen_rules": dict(FROZEN_RULES),
        "alpha": ALPHA,
        "bootstrap_resamples": resamples,
        "seed": seed,
        "inputs": dict(inputs),
        "execution": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "device": "cpu",
            "git": _git_state(root),
            "script_sha256": _sha256(Path(__file__).resolve()),
        },
        "models": models,
        "power_and_floor_audit": power_and_floor_audit(eval_reports, a1r_report),
        "conjunction": {
            "g0_core_pass": scenario["conjunction_pass"],
            "by_model": scenario["g0_core_pass_by_model"],
        },
        "scenario": scenario,
    }


def _format(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "pass" if value else "fail"
    if isinstance(value, float):
        return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def human_readable_report(decision: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# D2 判定メモ: G0-core 確証的判定")
    lines.append("")
    lines.append(f"- protocol: {decision['protocol']}")
    lines.append(f"- created (UTC): {decision['created_at_utc']}")
    lines.append(
        "- alpha={alpha}, cluster bootstrap B={b}, seed={seed}".format(
            alpha=decision["alpha"],
            b=decision["bootstrap_resamples"],
            seed=decision["seed"],
        )
    )
    scope = decision["claim_scope"]
    lines.append(
        "- claim scope: "
        + ", ".join(
            [
                scope["intervention"],
                scope["budget_match"],
                scope["band"],
                f"L={scope['sequence_length']}",
                scope["reference_steps"],
            ]
        )
    )
    lines.append("")
    for name, block in decision["models"].items():
        core = block["core"]
        lines.append(f"## {name} (n={core['n_documents']})")
        lines.append("")
        lines.append(
            "| estimand | estimate | margin | one-sided 95% CI lower | p | Holm alpha | verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for key in CORE_ESTIMANDS:
            entry = core["tests"][key]
            lines.append(
                "| {est} | {value} | {margin} | {lower} | {p} | {alpha} | {verdict} |".format(
                    est=key,
                    value=_format(entry.get("estimate_document_median")),
                    margin=_format(entry.get("margin")),
                    lower=_format(entry.get("ci_one_sided_95_lower")),
                    p=_format(entry.get("bootstrap_p_value"), 4),
                    alpha=_format(entry.get("holm_critical_alpha"), 4),
                    verdict=_format(entry.get("passed")),
                )
            )
        lines.append("")
        lines.append(f"- G0-core ({name}): **{_format(core['g0_core_pass'])}**")
        lines.append(f"- Holm order (ascending p): {', '.join(core['holm_order'])}")
        lines.append("")
        audit4 = block.get("e4_aggregation_audit", {})
        if audit4.get("registered_aggregation"):
            registered = audit4["registered_aggregation"]
            shipped = audit4["shipped_aggregation"]
            resolution = audit4["measurement_resolution"]
            pairwise = audit4["pairwise_state_difference"]
            lines.append("### E4 の集約仕様(登録 vs 実装)")
            lines.append("")
            lines.append(
                "- 登録({src}): 点推定={est}, 片側95%下限={lo}, **判定={v}**".format(
                    src=registered["source"],
                    est=_format(registered.get("estimate_document_median")),
                    lo=_format(registered.get("ci_one_sided_95_lower")),
                    v=_format(registered.get("passed_unadjusted")),
                )
            )
            lines.append(
                "- 実装({src}): 点推定={est}".format(
                    src=shipped["source"],
                    est=_format(shipped.get("estimate_document_median")),
                )
            )
            lines.append(
                "- 測定分解能: K={k}({deriv})、state 別 Jaccard の値域 {support}".format(
                    k=resolution["transferred_tokens_per_step_K"],
                    deriv=resolution["derivation"],
                    support=resolution["state_level_jaccard_support"],
                )
            )
            lines.append(
                "- (文書,state) 対差: 平均={mean}, 中央値={median}, 負の割合={frac}".format(
                    mean=_format(pairwise.get("mean")),
                    median=_format(pairwise.get("median")),
                    frac=_format(pairwise.get("fraction_negative"), 3),
                )
            )
            lines.append("")
        lines.append("### 感度分析 (margin 係数)")
        lines.append("")
        lines.append("| coefficients | per-test | G0-core |")
        lines.append("|---|---|---|")
        for label, entry in block["sensitivity"].items():
            per_test = ", ".join(
                f"{key}={_format(value)}" for key, value in entry["per_test_passed"].items()
            )
            lines.append(f"| {label} | {per_test} | {_format(entry['g0_core_pass'])} |")
        lines.append("")
        lines.append("### 二次推定量")
        lines.append("")
        secondary = block["secondary"]
        e5 = secondary["E5"]
        lines.append(
            "- E5: status={status}, descriptive median={median}".format(
                status=e5.get("status"),
                median=_format(e5.get("high_band_descriptive_median")),
            )
        )
        lines.append(f"- E6: status={secondary['E6'].get('status')}")
        e7 = secondary["E7"]
        lines.append(
            "- E7: estimate={est}, one-sided 95% CI lower={lower}, threshold={margin}, unadjusted={verdict}".format(
                est=_format(e7.get("estimate_document_median")),
                lower=_format(e7.get("ci_one_sided_95_lower")),
                margin=_format(e7.get("margin")),
                verdict=_format(e7.get("passed_unadjusted")),
            )
        )
        eligibility = e7.get("kappa_eligibility")
        if eligibility:
            lines.append(
                "  - kappa eligibility: observed={obs}, threshold={thr}, eligible={ok}".format(
                    obs=_format(
                        eligibility.get("observed_between_document_median_kl_nat")
                    ),
                    thr=_format(eligibility.get("threshold_nat")),
                    ok=_format(eligibility.get("eligible")),
                )
            )
        lines.append("")
        lines.append("### S2' futility (IUT, rho=1/8)")
        lines.append("")
        primary = block["futility"]["primary"]
        for component, entry in primary["components"].items():
            lines.append(
                "- {name}: estimate={est}, one-sided 95% CI upper={upper}, equivalence={verdict}".format(
                    name=component,
                    est=_format(entry.get("estimate_document_median")),
                    upper=_format(entry.get("ci_one_sided_95_upper")),
                    verdict=_format(entry.get("equivalence_passed")),
                )
            )
        lines.append(
            f"- stage collapse declared: {_format(primary['stage_collapse_declared'])}"
        )
        lines.append("")
        audit = block["budget_audit"]
        lines.append(
            "### 予算監査: violations={v}, completion floor={f}".format(
                v=audit["total_budget_violation_count"],
                f=json.dumps(audit["completion_floor"], ensure_ascii=False),
            )
        )
        lines.append("")
    audit = decision["power_and_floor_audit"]
    lines.append("## 完了フロアと検出力の突合")
    lines.append("")
    lines.append(
        "- A1R registered n_eval: {n} (branch: {branch})".format(
            n=audit["a1r_registered_n_eval"].get("n_eval"), branch=audit["a1r_branch"]
        )
    )
    lines.append(
        f"- A0R literal floor: {audit['a0r_literal_floor']} ({audit['a0r_floor_context']})"
    )
    lines.append("")
    lines.append(
        "| model | achieved n | >= A1R n_eval | >= A0R 256 | eval flag `small_invocation_is_nonconfirmatory` | A1R が登録した power(欠陥あり・下記参照) |"
    )
    lines.append("|---|---:|---|---|---|---|")
    for name, entry in audit["by_model"].items():
        bracket = entry["a1r_power_grid_bracket"]
        below = bracket.get("at_or_below")
        above = bracket.get("at_or_above")
        bracket_text = "{lo} -> {hi}".format(
            lo=(
                "n/a"
                if below is None
                else f"n={below['n']}: {_format(below['worst_case_conjunction_probability'], 4)}"
            ),
            hi=(
                "n/a"
                if above is None
                else f"n={above['n']}: {_format(above['worst_case_conjunction_probability'], 4)}"
            ),
        )
        lines.append(
            "| {model} | {n} | {a1r} | {a0r} | {flag} | {bracket} |".format(
                model=name,
                n=entry["achieved_minimum_core_documents"],
                a1r=_format(entry["meets_a1r_registered_n_eval"]),
                a0r=_format(entry["meets_a0r_literal_floor_256"]),
                flag=entry["eval_completion_floor_block"].get(
                    "small_invocation_is_nonconfirmatory"
                ),
                bracket=bracket_text,
            )
        )
    lines.append("")
    defect = audit.get("a1r_power_simulation_defect")
    if defect:
        power = defect["worst_case_conjunction_power_at_n_180"]
        lines.append("### A1R 検出力再シミュレーションの欠陥")
        lines.append("")
        lines.append(
            "| n=180 の worst-case conjunction power | 値 |\n|---|---:|"
        )
        for key, value in power.items():
            lines.append(f"| {key} | {_format(value, 3)} |")
        lines.append("")
        lines.append(
            "- 修正後に 0.80 へ到達する最小 n = {n} → n_eval = {ne}".format(
                n=defect["minimum_n_reaching_0_80_after_correction"],
                ne=defect["implied_n_eval_after_correction"],
            )
        )
        lines.append(f"- {defect['note']}")
        lines.append("")
        lines.append(f"- 確証性の性格づけ: {audit['confirmatory_characterisation']}")
        lines.append("")
    lines.append(f"- note: {audit['note']}")
    lines.append("")
    scenario = decision["scenario"]
    lines.append("## 総合判定")
    lines.append("")
    lines.append(
        f"- conjunction G0-core: **{_format(decision['conjunction']['g0_core_pass'])}**"
    )
    lines.append(f"- scenario: **{scenario['primary_scenario']}**")
    lines.append(f"- rationale: {scenario['rationale']}")
    lines.append(
        "- S2' stage collapse (all models): "
        + _format(scenario["s2_prime_stage_collapse_all_models"])
    )
    lines.append(f"- S2' note: {scenario['s2_prime_note']}")
    lines.append(
        f"- S3 evaluable: {_format(scenario['s3_evaluable'])} ({scenario['s3_note']})"
    )
    lines.append("")
    provenance = scenario.get("rule_provenance", {})
    if provenance:
        lines.append("### 規則の来歴")
        lines.append("")
        lines.append("事前登録:")
        for item in provenance.get("pre_registered", []):
            lines.append(f"- {item}")
        lines.append("")
        lines.append("**本スクリプトが事後に加えたもの(事前登録ではない):**")
        for item in provenance.get("post_hoc_added_by_this_script", []):
            lines.append(f"- {item}")
        lines.append("")
    first = next(iter(decision["models"].values()), {})
    disclosure = first.get("accounting_disclosure", {})
    retained = disclosure.get("retained_interactions_per_query_L2048_rho_0p125")
    if retained:
        lines.append("### 会計の開示(保持相互作用 / query、L=2048, rho=1/8)")
        lines.append("")
        for key, value in retained.items():
            if key == "source":
                continue
            lines.append(f"- {key}: {value}")
        lines.append("")
        lines.append(f"- {disclosure.get('reading')}")
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Confirmatory G0-core decision (D2)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--eval-llada", type=Path, default=None)
    parser.add_argument("--eval-dream", type=Path, default=None)
    parser.add_argument("--a1r", type=Path, default=None)
    parser.add_argument("--kappa-llada", type=Path, default=None)
    parser.add_argument("--kappa-dream", type=Path, default=None)
    parser.add_argument("--representatives", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SIMULATION_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    data = root / "phase0" / "data"
    paths = {
        "eval_llada": args.eval_llada or data / "eval_llada.json",
        "eval_dream": args.eval_dream or data / "eval_dream.json",
        "a1r": args.a1r or data / "a1r_report.json",
        "kappa_llada": args.kappa_llada or data / "kappa_llada.json",
        "kappa_dream": args.kappa_dream or data / "kappa_dream.json",
        "representatives": args.representatives or data / "representatives.json",
    }
    for key, path in paths.items():
        if not Path(path).exists():
            print(f"missing input {key}: {path}", file=sys.stderr)
            return 2

    def _load(path: Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    eval_reports = {
        "llada": _load(paths["eval_llada"]),
        "dream": _load(paths["eval_dream"]),
    }
    for name, report in eval_reports.items():
        if not report.get("analysis_ready"):
            print(f"{name}: analysis_ready is false; refusing to decide", file=sys.stderr)
            return 3
    a1r_report = _load(paths["a1r"])
    kappa_reports = {
        "llada": _load(paths["kappa_llada"]),
        "dream": _load(paths["kappa_dream"]),
    }
    inputs: dict[str, Any] = {}
    for key, path in paths.items():
        resolved = Path(path).resolve()
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError:
            relative = resolved.as_posix()
        inputs[key] = {
            "path": relative,
            "sha256": _sha256(resolved),
            "content_sha256": _content_sha256(resolved),
        }
    decision = build_decision(
        eval_reports=eval_reports,
        a1r_report=a1r_report,
        kappa_reports=kappa_reports,
        inputs=inputs,
        root=root,
        seed=args.seed,
        resamples=args.resamples,
    )
    _atomic_text(
        Path(args.output or data / "d2_decision.json"),
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
    )
    report_text = human_readable_report(decision)
    _atomic_text(Path(args.report or data / "d2_decision.md"), report_text)
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
