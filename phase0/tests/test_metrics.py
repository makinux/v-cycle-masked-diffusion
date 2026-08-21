"""Metric invariants and known protocol-v1.4 gating cases."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from phase0.src.metrics import (
    aggregate_positions_by_document,
    cluster_bootstrap_ci,
    e5_spearman,
    e6_paired_nll_damage,
    entropy_normalized_kl,
    entropy_normalized_kl_torch,
    kendall_tau_b,
    kendall_tau_b_torch,
    logits_metric_columns_torch,
    logits_metric_suite_torch,
    null_relative_f,
    null_relative_f_torch,
    paired_kl,
    paired_kl_torch,
    relative_l2_error,
    summarize_logits_metric_suite_torch,
    top2k_kendall_tau_b,
    top2k_kendall_tau_b_torch,
    topk_jaccard,
    topk_jaccard_torch,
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


def test_torch_fp32_kl_nkl_matches_retained_numpy_reference() -> None:
    rng = np.random.default_rng(187)
    full = rng.normal(size=(11, 127)).astype(np.float32)
    approx = rng.normal(size=(11, 127)).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_t = torch.from_numpy(full).to(device)
    approx_t = torch.from_numpy(approx).to(device)

    expected_kl = paired_kl(full, approx, from_logits=True)
    expected_nkl = entropy_normalized_kl(full, approx, from_logits=True)
    actual_kl = paired_kl_torch(full_t, approx_t, from_logits=True)
    actual_nkl = entropy_normalized_kl_torch(full_t, approx_t, from_logits=True)

    assert actual_kl.dtype == actual_nkl.values.dtype == torch.float32
    np.testing.assert_allclose(actual_kl.cpu().numpy(), expected_kl, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        actual_nkl.entropy.cpu().numpy(), expected_nkl.entropy, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        actual_nkl.values.cpu().numpy(), expected_nkl.values, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_array_equal(actual_nkl.excluded.cpu().numpy(), expected_nkl.excluded)
    assert actual_nkl.exclusion_rate.item() == pytest.approx(expected_nkl.exclusion_rate)


def test_bf16_logits_are_promoted_and_chunked_before_host_transfer() -> None:
    generator = torch.Generator().manual_seed(29)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_cpu = torch.randn((1, 13, 193), generator=generator, dtype=torch.bfloat16)
    approx_cpu = torch.randn((1, 13, 193), generator=generator, dtype=torch.bfloat16)
    full = full_cpu.to(device)
    approx = approx_cpu.to(device)
    # Force several position chunks to exercise the bounded-workspace path.
    columns = logits_metric_columns_torch(
        full,
        approx,
        maximum_chunk_elements=2 * full.shape[-1],
    )
    full_np = full_cpu[0].float().numpy()
    approx_np = approx_cpu[0].float().numpy()
    expected_kl = paired_kl(full_np, approx_np, from_logits=True)
    expected_nkl = entropy_normalized_kl(full_np, approx_np, from_logits=True)

    for column in (
        columns.paired_kl,
        columns.entropy,
        columns.entropy_normalized_kl,
        columns.full_confidence,
        columns.approximate_confidence,
    ):
        assert column.shape == (13,)
        assert column.dtype == torch.float32
        assert column.device == full.device
    np.testing.assert_allclose(
        columns.paired_kl.cpu().numpy(), expected_kl, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        columns.entropy.cpu().numpy(), expected_nkl.entropy, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        columns.entropy_normalized_kl.cpu().numpy(),
        expected_nkl.values,
        atol=1e-5,
        rtol=1e-5,
    )


def test_torch_entropy_floor_keeps_frozen_strict_less_than_rule() -> None:
    full = torch.tensor([[0.999, 0.001], [0.5, 0.5]], dtype=torch.float32)
    approx = torch.tensor([[0.9, 0.1], [0.6, 0.4]], dtype=torch.float32)
    result = entropy_normalized_kl_torch(full, approx)
    assert result.excluded.tolist() == [True, False]
    assert result.exclusion_rate.item() == pytest.approx(0.5)
    assert torch.isnan(result.values[0]) and torch.isfinite(result.values[1])
    boundary = entropy_normalized_kl_torch(
        full[1:], approx[1:], entropy_floor=result.entropy[1].item()
    )
    assert boundary.excluded.tolist() == [False]


def test_torch_null_f_matches_reference_including_floor_nan_and_reportability() -> None:
    approx = np.asarray([0.5, 0.25, 0.125], dtype=np.float32)
    nulls = {
        "uniform": np.asarray([2.0, 2.0, 2.0], dtype=np.float32),
        "mean_pattern": np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
        "random_sparse": np.asarray([0.0, 1.0, np.nan], dtype=np.float32),
        "position_shuffle": np.asarray([4.0, 4.0, 4.0], dtype=np.float32),
    }
    expected = null_relative_f(approx, nulls, minimum_null_kl=1e-4)
    actual = null_relative_f_torch(
        torch.from_numpy(approx),
        {name: torch.from_numpy(values) for name, values in nulls.items()},
        minimum_null_kl=1e-4,
    )
    for name in nulls:
        np.testing.assert_allclose(
            actual.values[name].numpy(), expected.values[name], atol=1e-5, equal_nan=True
        )
        assert bool(actual.reportable[name]) is expected.reportable[name]
        assert actual.small_null_fraction[name].item() == pytest.approx(
            expected.small_null_fraction[name]
        )


@pytest.mark.parametrize(
    ("full", "approx", "k"),
    [
        ([5, 4, 3, 2, 1], [10, 8, 6, 4, 2], 2),
        # Stable top-K tie break selects the lower original positions.
        ([3, 3, 2, 2, 1, 1], [3, 2, 3, 2, 1, 1], 2),
        # One-sided and two-sided ties exercise all tau-b count cells.
        ([3, 3, 2, 2, 1, 1], [1, 2, 2, 2, 4, 4], 2),
    ],
)
def test_torch_jaccard_and_tau_b_match_reference_with_ties(
    full: list[int], approx: list[int], k: int
) -> None:
    full_t = torch.tensor(full, dtype=torch.float32)
    approx_t = torch.tensor(approx, dtype=torch.float32)
    assert topk_jaccard_torch(full_t, approx_t, k).item() == pytest.approx(
        topk_jaccard(full, approx, k)
    )
    assert kendall_tau_b_torch(full_t, approx_t).item() == pytest.approx(
        kendall_tau_b(full, approx), abs=1e-6
    )
    assert top2k_kendall_tau_b_torch(full_t, approx_t, k).item() == pytest.approx(
        top2k_kendall_tau_b(full, approx, k), abs=1e-6
    )


def test_torch_metric_suite_reduces_nulls_to_scalar_summaries() -> None:
    generator = torch.Generator().manual_seed(31)
    full = torch.randn((1, 8, 41), generator=generator)
    approx = torch.randn((1, 8, 41), generator=generator)
    nulls = {
        "uniform": torch.full((8,), 2.0),
        "mean_pattern": torch.full((8,), 1.0),
        "random_sparse": torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        "position_shuffle": torch.full((8,), 4.0),
    }
    result = logits_metric_suite_torch(full, approx, top_k=3, null_kls=nulls)
    summary = summarize_logits_metric_suite_torch(result)
    assert len(summary) == 5 + 3 * 4
    assert all(value.ndim == 0 and value.device == full.device for value in summary.values())
    assert summary["null_relative_f_random_sparse_reportable"].item() == 0.0
    assert summary["null_relative_f_random_sparse_small_fraction"].item() == pytest.approx(1 / 8)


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
