"""W1 acceptance tests for the paper-faithful BA-Att and PulseCol baselines."""

from __future__ import annotations

from math import ceil, sqrt

import pytest
import torch

from phase0.src.approximators import dense_attention
from phase0.src.faithful import (
    PulseColState,
    ba_att,
    pulsecol,
    pulsecol_refresh_steps,
)
from phase0.src.flops import solve_i_match, trajectory_flops


@pytest.fixture()
def tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(2605)
    q = torch.randn(2, 7, 4, generator=generator, dtype=torch.float32)
    k = torch.randn(2, 7, 4, generator=generator, dtype=torch.float32)
    v = torch.randn(2, 7, 4, generator=generator, dtype=torch.float32)
    valid = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    masked = torch.tensor(
        [[1, 1, 0, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0, 0]], dtype=torch.bool
    )
    return q, k, v, valid, masked


def _assert_same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_full_budget_endpoints_match_dense_fp32(tensors) -> None:
    q, k, v, valid, masked = tensors
    dense = dense_attention(q, k, v, valid, masked)

    ba = ba_att(
        q,
        k,
        v,
        valid,
        masked,
        block_size=2,
        num_blocks=ceil(q.shape[1] / 2),
    )
    _assert_same(ba.output, dense.output)
    _assert_same(ba.weights, dense.weights)

    refresh = pulsecol(
        q,
        k,
        v,
        valid,
        masked,
        num_columns=q.shape[1],
        query_group_size=3,
        step=1,
        total_steps=8,
        refresh_window_ratio=0.5,
        refresh_budget=2,
    )
    assert isinstance(refresh.metadata["state"], PulseColState)
    _assert_same(refresh.output, dense.output)
    _assert_same(refresh.weights, dense.weights)

    reuse = pulsecol(
        q,
        k,
        v,
        valid,
        masked,
        num_columns=q.shape[1],
        query_group_size=3,
        step=2,
        total_steps=8,
        refresh_window_ratio=0.5,
        refresh_budget=2,
        state=refresh.metadata["state"],
    )
    _assert_same(reuse.output, dense.output)
    _assert_same(reuse.weights, dense.weights)


def test_ba_att_norm_sort_is_nondecreasing_and_padding_neutral() -> None:
    q = torch.tensor([[3.0, 0.0], [1.0, 0.0], [4.0, 0.0], [2.0, 0.0]])
    k = torch.tensor([[2.0, 0.0], [0.5, 0.0], [99.0, 0.0], [1.0, 0.0]])
    v = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    valid = torch.tensor([1, 1, 0, 1], dtype=torch.bool)

    result = ba_att(q, k, v, valid, block_size=2, num_blocks=1)
    assert result.metadata["query_permutations"].tolist() == [[1, 3, 0, 2]]
    # Only valid keys participate in norm sorting; invalid padding is appended.
    assert result.metadata["key_permutations"].tolist() == [[1, 3, 0, 2]]
    assert torch.count_nonzero(result.weights[:, ~valid]) == 0


def test_ba_att_block_scores_follow_equation_14() -> None:
    q = torch.tensor([[1.0, 0.0], [3.0, 2.0], [0.5, 1.0], [2.0, 1.0]])
    k = torch.tensor([[2.0, 0.0], [0.5, 2.0], [3.0, 1.0], [1.0, 1.0]])
    v = torch.eye(4, 2)
    beta = 0.75
    result = ba_att(q, k, v, block_size=2, num_blocks=1, compensation_weight=beta)

    q_sorted = q[result.metadata["query_permutations"][0]]
    k_sorted = k[result.metadata["key_permutations"][0]]
    q_blocks = q_sorted.reshape(2, 2, 2)
    k_blocks = k_sorted.reshape(2, 2, 2)
    q_mean, k_mean = q_blocks.mean(1), k_blocks.mean(1)
    q_var = (q_blocks - q_mean[:, None]).square().mean(1)
    k_var = (k_blocks - k_mean[:, None]).square().mean(1)
    baseline = q_mean @ k_mean.T / sqrt(2)
    delta = (
        q_var[:, None] * k_mean[None].square()
        + k_var[None] * q_mean[:, None].square()
        + q_var[:, None] * k_var[None]
    ).sum(-1) / 2
    expected = baseline + beta * delta
    _assert_same(result.metadata["block_scores"][0, :2, :2], expected)

    expected_selected = torch.argsort(expected, dim=-1, descending=True, stable=True)[:, :1]
    assert torch.equal(result.metadata["selected_blocks"][0, :2], expected_selected)


def test_pulsecol_selects_top_group_average_attention_mass() -> None:
    q = torch.tensor([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0], [1.0, 2.0]])
    k = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0], [-1.0, -1.0]])
    v = torch.eye(4, 2)
    result = pulsecol(
        q,
        k,
        v,
        num_columns=2,
        query_group_size=2,
        step=1,
        total_steps=10,
        refresh_window_ratio=0.5,
        refresh_budget=2,
    )
    dense = dense_attention(q, k, v)
    for group, rows in enumerate((slice(0, 2), slice(2, 4))):
        mass = dense.weights[rows].mean(0)
        expected = torch.argsort(mass, descending=True, stable=True)[:2]
        assert torch.equal(result.metadata["selected_indices"][0, group, :2], expected)


def test_pulsecol_official_refresh_schedule_and_state_transition() -> None:
    assert pulsecol_refresh_steps(10, 0.5, 3) == (1, 3, 5)
    q = torch.ones(4, 1)
    v = torch.arange(4, dtype=torch.float32).reshape(4, 1)
    k_first = torch.tensor([[5.0], [1.0], [0.0], [-1.0]])
    k_later = torch.tensor([[-1.0], [0.0], [1.0], [5.0]])
    common = dict(
        num_columns=1,
        query_group_size=2,
        total_steps=10,
        refresh_window_ratio=0.5,
        refresh_budget=3,
    )

    first = pulsecol(q, k_first, v, step=1, **common)
    state1 = first.metadata["state"]
    assert state1.last_refresh_step == 1
    assert torch.equal(state1.selected_indices, torch.zeros_like(state1.selected_indices))

    reused = pulsecol(q, k_later, v, step=2, state=state1, **common)
    assert not reused.metadata["refreshed"]
    assert reused.metadata["state"] is state1
    assert reused.flops.selection == 0

    updated = pulsecol(q, k_later, v, step=3, state=state1, **common)
    state3 = updated.metadata["state"]
    assert updated.metadata["refreshed"]
    assert state3.last_refresh_step == 3
    assert torch.equal(state3.selected_indices, torch.full_like(state3.selected_indices, 3))

    # Past T_win, the final pattern persists even though content changes again.
    final = pulsecol(q, k_first, v, step=8, state=state3, **common)
    assert final.metadata["state"] is state3
    assert not final.metadata["refreshed"]


def test_faithful_flops_use_phase0_attention_convention() -> None:
    torch.manual_seed(9)
    length, d = 6, 3
    q = torch.randn(length, d)
    k = torch.randn(length, d)
    v = torch.randn(length, d)

    ba = ba_att(q, k, v, block_size=2, num_blocks=1)
    interactions = length * 2
    assert ba.flops.qk == 2 * d * interactions
    assert ba.flops.softmax == 5 * interactions
    assert ba.flops.av == 2 * d * interactions
    assert ba.flops.scatter == interactions
    assert ba.flops.selection > 0 and ba.flops.preprocessing > 0

    refresh = pulsecol(
        q,
        k,
        v,
        num_columns=2,
        query_group_size=3,
        step=1,
        total_steps=4,
        refresh_window_ratio=0.5,
        refresh_budget=1,
    )
    reuse = pulsecol(
        q,
        k,
        v,
        num_columns=2,
        query_group_size=3,
        step=2,
        total_steps=4,
        refresh_window_ratio=0.5,
        refresh_budget=1,
        state=refresh.metadata["state"],
    )
    assert refresh.flops.qk == 2 * d * length * length
    assert refresh.flops.softmax == 5 * length * length
    assert refresh.flops.av == 2 * d * length * length
    assert refresh.flops.selection > 0
    assert reuse.flops.qk == 2 * d * interactions
    assert reuse.flops.softmax == 5 * interactions
    assert reuse.flops.av == 2 * d * interactions
    assert reuse.flops.selection == 0
    assert trajectory_flops([refresh.flops, reuse.flops]) == refresh.flops.total + reuse.flops.total


@pytest.mark.parametrize(("method", "kwargs"), [("ba_att", {"block_size": 4}), ("pulsecol", {})])
@pytest.mark.parametrize("rho", [1 / 16, 1 / 8, 1 / 4, 1 / 2])
def test_faithful_methods_are_in_i_match_solver(method: str, kwargs: dict[str, int], rho: float) -> None:
    solution = solve_i_match(method, 256, rho, **kwargs)
    assert solution.relative_error <= 0.02
    assert solution.achieved_ratio == pytest.approx(rho, rel=0.02)


def test_pulsecol_rejects_stale_incompatible_state() -> None:
    q = k = v = torch.ones(4, 2)
    initial = pulsecol(
        q,
        k,
        v,
        num_columns=1,
        query_group_size=2,
        step=1,
        total_steps=4,
        refresh_window_ratio=0.5,
        refresh_budget=1,
    )
    with pytest.raises(ValueError, match="incompatible"):
        pulsecol(
            q,
            k,
            v,
            num_columns=2,
            query_group_size=2,
            step=2,
            total_steps=4,
            refresh_window_ratio=0.5,
            refresh_budget=1,
            state=initial.metadata["state"],
        )
