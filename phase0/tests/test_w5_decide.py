"""Synthetic checks for the confirmatory G0-core decision script."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w5_decide import (
    ALPHA,
    CORE_ESTIMANDS,
    bootstrap_endpoint,
    build_core_matrices,
    compute_e1s,
    core_margin_vector,
    determine_scenario,
    power_and_floor_audit,
    run_core_gate,
)


RESAMPLES = 2_000
MARGINS = {
    "E2": {
        "decision_boundary": 0.10,
        "coefficient": 0.15,
        "sd_anchor": 0.10 / 0.15,
        "sd_source": "test",
    },
    "E3": {
        "decision_boundary": 0.05,
        "coefficient": 0.15,
        "sd_anchor": 0.05 / 0.15,
        "sd_source": "test",
    },
    "E4": {
        "decision_boundary": -0.20,
        "coefficient": 0.30,
        "noninferiority_width": 0.20,
        "sd_anchor": 0.20 / 0.30,
        "sd_source": "test",
    },
}


def _values(base: float, *, n: int = 40, spread: float = 0.001) -> dict[str, float]:
    """Deterministic per-document values centred on ``base``."""

    return {f"doc{index:03d}": base + spread * (index - (n - 1) / 2) for index in range(n)}


def _report(
    *,
    e1p: float,
    e2: float,
    e3: float,
    e4: float,
    n: int = 40,
    sparse_gap: float = 0.5,
) -> dict:
    """Minimal eval report with the fields the decision script reads."""

    documents = [f"doc{index:03d}" for index in range(n)]
    null_kl = 1.0
    sparse_kl = null_kl - sparse_gap
    return {
        "analysis_ready": True,
        "active_representatives": {
            "pool": {"condition_id": "representative:pool:primary:p"},
            "sparse": {"condition_id": "representative:sparse:primary:s"},
        },
        "estimands": {
            "E1-P": {
                "document_values": _values(e1p, n=n),
                "documents_missing": 0,
                "missing_rate": 0.0,
            },
            "E2": {
                "document_values": _values(e2, n=n),
                "documents_missing": 0,
                "missing_rate": 0.0,
            },
            "E3": {
                "document_values": _values(e3, n=n),
                "documents_missing": 0,
                "missing_rate": 0.0,
            },
            "E4": {
                "document_values": _values(e4, n=n),
                "documents_missing": 0,
                "missing_rate": 0.0,
            },
            "E5": {
                "status": "indeterminate_range_requirements",
                "high_band_descriptive_rho_by_document": {},
            },
            "E6": {"status": "not_measured_deferred_band_rollout", "estimate": None},
            "E7": {"document_values": {}, "documents_missing": n, "missing_rate": 1.0},
        },
        "conditions": {
            "representative:sparse:primary:s": {
                "kind": "representative",
                "documents": [
                    {
                        "document_id": name,
                        "status": "ok",
                        "position_pair_kl_median": sparse_kl,
                    }
                    for name in documents
                ],
            },
            "random_sparse_null:seed_0": {
                "kind": "random_sparse_null",
                "documents": [
                    {
                        "document_id": name,
                        "status": "ok",
                        "position_pair_kl_median": null_kl,
                    }
                    for name in documents
                ],
            },
        },
        "completion_floor": {
            "core_document_counts": {name: n for name in CORE_ESTIMANDS},
            "registered_full_eval_floor": 256,
            "required_for_this_invocation": n,
            "small_invocation_is_nonconfirmatory": n < 256,
            "met": True,
        },
    }


def _gate(report: dict, **kwargs) -> dict:
    return run_core_gate(report, MARGINS, resamples=RESAMPLES, **kwargs)


# --- (a) margin-aware endpoint behaviour ------------------------------------


def test_endpoint_passes_only_above_the_margin():
    values = list(_values(0.30).values())
    above = bootstrap_endpoint(values, margin=0.10, direction="lower", resamples=RESAMPLES)
    below = bootstrap_endpoint(values, margin=0.50, direction="lower", resamples=RESAMPLES)
    assert above["passed_unadjusted"] is True
    assert below["passed_unadjusted"] is False
    assert above["ci_one_sided_95_lower"] > 0.10
    assert below["ci_one_sided_95_lower"] < 0.50


def test_noninferiority_margin_is_signed():
    """E4-style test: a small negative estimate stays inside a negative bound."""

    values = list(_values(-0.05).values())
    inside = bootstrap_endpoint(values, margin=-0.20, direction="lower", resamples=RESAMPLES)
    outside = bootstrap_endpoint(values, margin=-0.01, direction="lower", resamples=RESAMPLES)
    assert inside["passed_unadjusted"] is True
    assert outside["passed_unadjusted"] is False


def test_equivalence_direction_uses_the_upper_endpoint():
    low = bootstrap_endpoint(
        list(_values(0.002).values()), margin=0.01, direction="upper", resamples=RESAMPLES
    )
    high = bootstrap_endpoint(
        list(_values(0.50).values()), margin=0.01, direction="upper", resamples=RESAMPLES
    )
    assert low["passed_unadjusted"] is True
    assert high["passed_unadjusted"] is False
    assert low["ci_one_sided_95_upper"] < 0.01


def test_endpoint_reports_insufficient_documents():
    entry = bootstrap_endpoint([0.5], margin=0.0, direction="lower", resamples=RESAMPLES)
    assert entry["status"] == "insufficient_documents"
    assert entry["passed_unadjusted"] is False


# --- (b) Holm step-down ------------------------------------------------------


def test_holm_criticals_follow_the_step_down_ladder():
    report = _report(e1p=0.80, e2=0.60, e3=0.40, e4=0.00)
    gate = _gate(report)
    criticals = sorted(entry["holm_critical_alpha"] for entry in gate["tests"].values())
    assert criticals == pytest.approx([ALPHA / 4, ALPHA / 3, ALPHA / 2, ALPHA])
    ranks = sorted(entry["holm_rank"] for entry in gate["tests"].values())
    assert ranks == [1, 2, 3, 4]


def test_holm_order_is_ascending_in_p():
    report = _report(e1p=0.80, e2=0.60, e3=0.40, e4=0.00)
    gate = _gate(report)
    ordered_p = [gate["tests"][name]["gate_p_value"] for name in gate["holm_order"]]
    assert ordered_p == sorted(ordered_p)


def test_holm_does_not_block_tests_ranked_before_the_failure():
    """A failure at the largest p leaves the smaller-p tests untouched."""

    report = _report(e1p=0.80, e2=-5.00, e3=0.40, e4=0.00)
    gate = _gate(report)
    assert gate["holm_order"][-1] == "E2"
    assert gate["tests"]["E2"]["passed"] is False
    assert gate["tests"]["E3"]["passed"] is True
    assert gate["g0_core_pass"] is False


def _mixture(margin: float, above: int, *, n: int = 40) -> dict[str, float]:
    """Two-point values around ``margin``; ``above`` of ``n`` sit on the high side.

    The bootstrap median endpoint tail is monotone in ``above``, which is what
    the frozen gate compares against each Holm critical level.
    """

    return {
        f"doc{index:03d}": margin + (1.0 if index < above else -1.0)
        for index in range(n)
    }


def test_holm_blocks_tests_ranked_after_a_failure():
    """A mid-ladder failure blocks a later test that would clear its own level."""

    report = _report(e1p=0.0, e2=0.0, e3=0.0, e4=0.0)
    # Tied p-values put the tests on the ladder in family order, so the critical
    # levels are alpha/4, alpha/3, alpha/2, alpha for E1-P, E2, E3, E4.
    report["estimands"]["E1-P"]["document_values"] = _mixture(0.0, 28)
    report["estimands"]["E2"]["document_values"] = _mixture(
        MARGINS["E2"]["decision_boundary"], 26
    )
    report["estimands"]["E3"]["document_values"] = _mixture(
        MARGINS["E3"]["decision_boundary"], 27
    )
    report["estimands"]["E4"]["document_values"] = _mixture(
        MARGINS["E4"]["decision_boundary"], 28
    )
    gate = _gate(report)
    assert gate["holm_order"] == list(CORE_ESTIMANDS)
    assert gate["tests"]["E1-P"]["passed"] is True
    assert gate["tests"]["E2"]["passed"] is False
    # E3's own tail clears its rank-3 level, but Holm already stopped at E2.
    e3 = gate["tests"]["E3"]
    assert e3["gate_endpoint_tail_probability"] < e3["holm_critical_alpha"]
    assert e3["passed"] is False
    assert gate["tests"]["E4"]["passed"] is False
    assert gate["g0_core_pass"] is False


def test_all_four_core_tests_can_pass_together():
    report = _report(e1p=0.80, e2=0.60, e3=0.40, e4=0.00)
    gate = _gate(report)
    assert all(entry["passed"] for entry in gate["tests"].values())
    assert gate["g0_core_pass"] is True


# --- assembly helpers --------------------------------------------------------


def test_core_matrices_only_expose_core_slots():
    report = _report(e1p=0.8, e2=0.6, e3=0.4, e4=0.0)
    document_ids, values, available = build_core_matrices(report)
    assert len(document_ids) == 40
    assert values.shape == (1, 40, 7)
    assert available[0, :, :4].all()
    assert not available[0, :, 4:].any()


def test_margin_vector_uses_registered_boundaries_and_overrides():
    vector = core_margin_vector(MARGINS)
    assert vector[0] == 0.0
    assert vector[1] == pytest.approx(0.10)
    assert vector[3] == pytest.approx(-0.20)
    overridden = core_margin_vector(MARGINS, overrides={"E2": 0.42})
    assert overridden[1] == pytest.approx(0.42)


def test_e1s_mirrors_the_e1p_construction():
    report = _report(e1p=0.8, e2=0.6, e3=0.4, e4=0.0, sparse_gap=0.5)
    values = compute_e1s(report)
    assert len(values) == 40
    assert all(math.isclose(value, 0.5) for value in values.values())


def test_e1s_is_empty_without_null_conditions():
    report = _report(e1p=0.8, e2=0.6, e3=0.4, e4=0.0)
    del report["conditions"]["random_sparse_null:seed_0"]
    assert compute_e1s(report) == {}


# --- (c)/(d) conjunction and scenario branching ------------------------------


def _model_block(
    *,
    core_pass: bool,
    e2_upper: float,
    e3_upper: float,
    collapse: bool,
    e6_estimate: float | None = None,
) -> dict:
    return {
        "core": {
            "g0_core_pass": core_pass,
            "tests": {
                "E2": {"ci_one_sided_95_upper": e2_upper, "margin": 0.10},
                "E3": {"ci_one_sided_95_upper": e3_upper, "margin": 0.05},
            },
        },
        "futility": {"primary": {"stage_collapse_declared": collapse}},
        "secondary": {"E6": {"estimate": e6_estimate}},
    }


def test_scenario_s1_requires_both_models():
    passing = _model_block(core_pass=True, e2_upper=0.9, e3_upper=0.9, collapse=False)
    scenario = determine_scenario({"llada": passing, "dream": dict(passing)})
    assert scenario["conjunction_pass"] is True
    assert scenario["primary_scenario"] == "S1"


def test_scenario_s4_on_a_model_split():
    scenario = determine_scenario(
        {
            "llada": _model_block(core_pass=True, e2_upper=0.9, e3_upper=0.9, collapse=False),
            "dream": _model_block(core_pass=False, e2_upper=-0.5, e3_upper=-0.5, collapse=False),
        }
    )
    assert scenario["conjunction_pass"] is False
    assert scenario["model_split"] is True
    assert scenario["primary_scenario"] == "S4"


def test_scenario_s2_when_both_models_reverse_below_zero():
    failing = _model_block(core_pass=False, e2_upper=-0.5, e3_upper=-0.2, collapse=False)
    scenario = determine_scenario({"llada": failing, "dream": dict(failing)})
    assert scenario["primary_scenario"] == "S2"
    assert all(scenario["s2_direction_strict_by_model"].values())


def test_scenario_s2_weak_when_direction_is_not_established():
    weak = _model_block(core_pass=False, e2_upper=0.05, e3_upper=0.02, collapse=False)
    scenario = determine_scenario({"llada": weak, "dream": dict(weak)})
    assert scenario["primary_scenario"] == "S2_weak"
    assert not any(scenario["s2_direction_strict_by_model"].values())
    assert all(scenario["s2_direction_weak_by_model"].values())


def test_scenario_reports_s2_prime_stage_collapse_without_withdrawal():
    collapsed = _model_block(
        core_pass=False, e2_upper=-0.5, e3_upper=-0.2, collapse=True
    )
    scenario = determine_scenario({"llada": collapsed, "dream": dict(collapsed)})
    assert scenario["s2_prime_stage_collapse_all_models"] is True
    # Only the rho = 1/8 stage exists, so withdrawal is never established here.
    assert scenario["s2_prime_withdrawal_established"] is False


def test_scenario_s3_is_not_evaluable_without_e6():
    without = _model_block(core_pass=False, e2_upper=-0.5, e3_upper=-0.2, collapse=False)
    assert determine_scenario({"a": without, "b": dict(without)})["s3_evaluable"] is False
    with_e6 = _model_block(
        core_pass=False, e2_upper=-0.5, e3_upper=-0.2, collapse=False, e6_estimate=-0.02
    )
    assert determine_scenario({"a": with_e6, "b": dict(with_e6)})["s3_evaluable"] is True


# --- completion floor reconciliation ----------------------------------------


def test_power_and_floor_audit_reports_both_readings():
    report = _report(e1p=0.8, e2=0.6, e3=0.4, e4=0.0, n=40)
    a1r = {
        "n_eval": {"n_eval": 40},
        "branch": "test",
        "simulation": [
            {"n": 32, "worst_case_conjunction_probability": 0.5},
            {"n": 48, "worst_case_conjunction_probability": 0.9},
        ],
    }
    audit = power_and_floor_audit({"llada": report}, a1r)
    entry = audit["by_model"]["llada"]
    assert entry["achieved_minimum_core_documents"] == 40
    assert entry["meets_a1r_registered_n_eval"] is True
    assert entry["meets_a0r_literal_floor_256"] is False
    assert entry["a1r_power_grid_bracket"]["at_or_below"]["n"] == 32
    assert entry["a1r_power_grid_bracket"]["at_or_above"]["n"] == 48


# --- sensitivity -------------------------------------------------------------


def test_sensitivity_margins_scale_with_the_sd_anchor():
    from phase0.scripts.w5_decide import sensitivity_block

    report = _report(e1p=0.80, e2=0.60, e3=0.40, e4=0.00)
    block = sensitivity_block(report, MARGINS, resamples=RESAMPLES)
    assert len(block) == 2
    for entry in block.values():
        coefficients = entry["coefficients"]
        assert entry["margins"]["E2"] == pytest.approx(
            coefficients["E2"] * MARGINS["E2"]["sd_anchor"]
        )
        assert entry["margins"]["E4"] == pytest.approx(
            -coefficients["E4"] * MARGINS["E4"]["sd_anchor"]
        )
