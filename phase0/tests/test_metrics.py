"""Metric invariants and known protocol-v1.4 gating cases."""

from __future__ import annotations

import numpy as np
import pytest

from phase0.src.metrics import (
    aggregate_positions_by_document,
    cluster_bootstrap_ci,
    e5_spearman,
    e6_paired_nll_damage,
    entropy_normalized_kl,
    kendall_tau_b,
    null_relative_f,
    paired_kl,
    relative_l2_error,
    top2k_kendall_tau_b,
    topk_jaccard,
)


def test_kl_is_nonnegative_and_self_match_is_zero() -> None:
    p = np.array([[0.2, 0.3, 0.5], [0.01, 0.09, 0.9]])
    q = np.array([[0.3, 0.3, 0.4], [0.2, 0.2, 0.6]])
    assert np.all(paired_kl(p, q) >= 0)
    np.testing.assert_allclose(paired_kl(p, p), 0.0, atol=1e-12)
    np.testing.assert_allclose(relative_l2_error(p, p), 0.0)


def test_entropy_floor_excludes_low_entropy_and_reports_rate() -> None:
    p = np.array([[0.999, 0.001], [0.5, 0.5]])
    q = np.array([[0.9, 0.1], [0.6, 0.4]])
    result = entropy_normalized_kl(p, q)
    assert result.excluded.tolist() == [True, False]
    assert result.exclusion_rate == 0.5
    assert np.isnan(result.values[0]) and np.isfinite(result.values[1])


def test_four_null_f_and_small_denominator_prohibition_flag() -> None:
    nulls = {
        "uniform": [2.0, 2.0],
        "mean_pattern": [1.0, 1.0],
        "random_sparse": [0.0, 1.0],
        "position_shuffle": [4.0, 4.0],
    }
    result = null_relative_f([0.5, 0.25], nulls, minimum_null_kl=1e-4)
    assert result.values["uniform"][0] == pytest.approx(0.75)
    assert not result.reportable["random_sparse"]
    assert np.isnan(result.values["random_sparse"][0])
    assert all(result.reportable[name] for name in ("uniform", "mean_pattern", "position_shuffle"))


def test_jaccard_and_tau_b_known_cases() -> None:
    full = [5, 4, 3, 2, 1]
    same = [10, 8, 6, 4, 2]
    reverse = [1, 2, 3, 4, 5]
    assert topk_jaccard(full, same, 2) == 1.0
    assert topk_jaccard(full, reverse, 2) == 0.0
    assert kendall_tau_b([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert top2k_kendall_tau_b(full, same, 2) == pytest.approx(1.0)


def test_position_document_aggregation_and_cluster_bootstrap_are_seeded() -> None:
    values = {"a": [1, 100, 2], "b": [3, 4, 5], "c": [8, 9, 10]}
    aggregate = aggregate_positions_by_document(values)
    assert aggregate.document_values == {"a": 2.0, "b": 4.0, "c": 9.0}
    assert aggregate.estimate == 4.0
    first = cluster_bootstrap_ci(values, b=200, seed=4)
    second = cluster_bootstrap_ci(values, b=200, seed=4)
    np.testing.assert_array_equal(first.samples, second.samples)


GRID = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90, 0.95)


def _e5_documents(count: int) -> tuple[dict, dict]:
    adv = {f"d{i}": {t: [t, t + 0.001] for t in GRID} for i in range(count)}
    exclusion = {f"d{i}": {t: [0.1, 0.2] for t in GRID} for i in range(count)}
    return adv, exclusion


def test_e5_range_conditions_and_exact_seventy_percent_acceptance() -> None:
    adv, exclusion = _e5_documents(10)
    # Three documents miss the required t=.95 despite retaining ten points.
    for i in range(3):
        exclusion[f"d{i}"][0.95] = [0.31, 0.31]
    result = e5_spearman(adv, exclusion)
    assert result.acceptance_rate == pytest.approx(0.70)
    assert result.acceptance_requirement_met
    assert result.estimate == pytest.approx(1.0)
    assert "missing_t_0.95" in result.rejected_reasons["d0"]


def test_e5_rejects_below_rate_and_insufficient_low_range() -> None:
    adv, exclusion = _e5_documents(10)
    for i in range(4):
        exclusion[f"d{i}"][0.95] = 0.5
    # d4 has >=8 valid points but only one low-band point.
    exclusion["d4"][0.05] = 0.5
    exclusion["d4"][0.15] = 0.5
    result = e5_spearman(adv, exclusion)
    assert not result.acceptance_requirement_met
    assert "insufficient_low_band" in result.rejected_reasons["d4"]


def test_e6_pairs_per_token_nll_and_marks_ratio_descriptive() -> None:
    result = e6_paired_nll_damage(
        {"p0-s0": [0.1, 0.3], "p1-s0": [0.2, 0.4]},
        {"p0-s0": [0.4, 0.4], "p1-s0": [0.5, 0.5]},
    )
    assert result.estimate == pytest.approx(-0.2)
    assert result.ratio_descriptive
    assert np.isfinite(result.damage_ratio)
