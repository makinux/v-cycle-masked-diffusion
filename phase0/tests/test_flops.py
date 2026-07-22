"""FLOPs counter, I-match solver, and trajectory-budget rules."""

from __future__ import annotations

import pytest
import torch

from phase0.src.approximators import dense_attention
from phase0.src.flops import (
    FlopCount,
    MetadataAccounting,
    audit_c_match,
    audit_eval_budgets,
    dense_attention_closed_form,
    solve_i_match,
    trajectory_flops,
)


def test_dense_counter_matches_independent_closed_form() -> None:
    torch.manual_seed(1)
    q = torch.randn(4, 10, 8)
    k = torch.randn(2, 10, 8)
    v = torch.randn(2, 10, 8)
    valid = torch.tensor([[1] * 8 + [0] * 2, [1] * 6 + [0] * 4], dtype=torch.bool)
    measured = dense_attention(q, k, v, valid).flops
    # Query heads 0/1 see 8 keys, heads 2/3 see 6.
    closed = dense_attention_closed_form(10, 8, heads=4, valid_keys=[8, 8, 6, 6])
    assert measured == closed
    assert measured.total == measured.qk + measured.softmax + measured.av


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("mean_pool", {}),
        ("nystrom", {}),
        ("random_projection", {}),
        ("sliding_window", {}),
        ("topk", {}),
        ("column_sparse", {}),
        ("random_sparse_null", {}),
        ("block_sparse", {"block_size": 4}),
        ("hybrid_pool", {}),
        ("hybrid_topk", {}),
    ],
)
@pytest.mark.parametrize("rho", [1 / 16, 1 / 8, 1 / 4, 1 / 2])
def test_i_match_solver_is_within_two_percent(method: str, kwargs: dict[str, int], rho: float) -> None:
    solution = solve_i_match(method, 256, rho, **kwargs)
    assert solution.relative_error <= 0.02
    assert abs(solution.achieved_ratio - rho) / rho <= 0.02


def test_metadata_three_way_accounting() -> None:
    steps = [FlopCount(qk=10, av=10)] * 5
    metadata = MetadataAccounting(every_step=3, refresh=11, trajectory_invariant=17, refresh_period=4)
    assert trajectory_flops(steps, metadata) == 5 * 20 + 5 * 3 + 2 * 11 + 17


def test_c_match_uses_ratio_of_totals_and_audits_per_trajectory_cap() -> None:
    dense = [[100], [900]]
    approx = [[50], [50]]
    audit = audit_c_match(dense, approx, rho=1 / 8)
    assert audit.total_ratio == pytest.approx(0.1)
    assert audit.average_constraint_met  # mean of ratios would incorrectly fail
    assert audit.trajectory_within_cap == (False, True)
    assert not audit.all_constraints_met


def test_eval_violation_is_missing_and_more_than_five_percent_disqualifies() -> None:
    dense = [100.0] * 20
    cap = 1.15 * (1 / 8) * 100
    one_bad = [cap] * 19 + [cap + 1]
    audit = audit_eval_budgets(dense, one_bad, rho=1 / 8, results=list(range(20)))
    assert audit.valid.count(False) == 1
    assert audit.missing_rate == pytest.approx(0.05)
    assert not audit.disqualified
    assert audit.masked_results is not None and audit.masked_results[-1] is None

    two_bad = [cap] * 18 + [cap + 1, cap + 2]
    audit = audit_eval_budgets(dense, two_bad, rho=1 / 8)
    assert audit.missing_rate == pytest.approx(0.10)
    assert audit.disqualified
