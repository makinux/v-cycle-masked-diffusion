"""Length-scaling regressions for every W3 member and the four E1 nulls."""

from __future__ import annotations

from math import ceil

import pytest
import torch

from phase0.src.approximators import (
    mean_pattern_null,
    position_shuffle_null,
    random_sparse_null,
    uniform_null,
)
from phase0.src.flops import (
    BA_ATT_BLOCK_SIZE_GRID,
    CMatchShape,
    CMatchTrajectory,
    _hybrid_pool_geometry,
    _sort_comparisons,
    c_match_trajectory_cost,
    dense_c_match_step_flops,
    solve_c_match,
)


HQ = 2
HKV = 1
D = 8


def _trajectory(length: int, *, step: int = 128) -> CMatchTrajectory:
    return CMatchTrajectory(
        masked=(tuple(False for _ in range(length)),),
        step_numbers=(step,),
    )


def _cost(
    method: str,
    parameters: dict[str, int],
    length: int,
    *,
    step: int = 128,
    refresh_period: int | None = None,
):
    return c_match_trajectory_cost(
        method,
        parameters,
        CMatchShape(length, HQ, HKV, D),
        _trajectory(length, step=step),
        refresh_period=refresh_period,
    )


@pytest.mark.parametrize("method", ("mean_pool", "mean_pool_mc"))
def test_mean_pool_application_is_quadratic_but_pooling_is_linear(method: str) -> None:
    small = _cost(method, {"g": 8}, 256)
    large = _cost(method, {"g": 8}, 512)
    assert large.application == 4 * small.application
    assert large.every_step == 2 * small.every_step
    assert small.refresh_amortized == small.trajectory_invariant == 0


def test_hybrid_pool_aggregates_once_per_head_not_once_per_query_row() -> None:
    _, _, small_work = _hybrid_pool_geometry(1024, 8, 32)
    _, _, large_work = _hybrid_pool_geometry(2048, 8, 32)
    assert small_work == 1024 + ceil(1024 / 8)
    assert large_work == 2 * small_work

    small = _cost("hybrid_pool", {"g": 8, "w": 32}, 1024)
    large = _cost("hybrid_pool", {"g": 8, "w": 32}, 2048)
    assert large.every_step == 2 * small.every_step
    # Query/component attention and weight scatter remain genuinely O(L^2).
    assert 3.5 < large.application / small.application < 4.5


def test_nystrom_separates_dense_av_from_linear_landmark_work() -> None:
    m = 4
    small_l, large_l = 256, 512
    small = _cost("nystrom", {"m": m}, small_l)
    large = _cost("nystrom", {"m": m}, large_l)

    def pieces(length: int) -> tuple[int, int, int, int, int]:
        dense_av = 2 * D * HQ * length**2
        linear_qk_softmax = (2 * D + 5) * HQ * 2 * length * m
        constant_qk_softmax = (2 * D + 5) * HQ * m**2
        linear_preprocessing = HQ * (2 * D * length + 4 * length * m**2)
        constant_preprocessing = HQ * 8 * m**3
        return (
            dense_av,
            linear_qk_softmax,
            constant_qk_softmax,
            linear_preprocessing,
            constant_preprocessing,
        )

    s_av, s_qk_l, s_qk_c, s_pre_l, s_pre_c = pieces(small_l)
    l_av, l_qk_l, l_qk_c, l_pre_l, l_pre_c = pieces(large_l)
    assert small.application == s_av + s_qk_l + s_qk_c
    assert large.application == l_av + l_qk_l + l_qk_c
    assert small.every_step == s_pre_l + s_pre_c
    assert large.every_step == l_pre_l + l_pre_c
    assert l_av == 4 * s_av
    assert l_qk_l == 2 * s_qk_l and l_qk_c == s_qk_c
    assert l_pre_l == 2 * s_pre_l and l_pre_c == s_pre_c


def test_random_projection_length_dependent_terms_are_linear_at_fixed_rank() -> None:
    small = _cost("random_projection", {"r": 8}, 256)
    large = _cost("random_projection", {"r": 8}, 512)
    assert large.application == 2 * small.application
    assert large.every_step == 2 * small.every_step
    assert large.trajectory_invariant == 2 * small.trajectory_invariant


def test_sliding_window_has_affine_linear_edge_growth_at_fixed_width() -> None:
    values = [
        _cost("sliding_window", {"w": 32}, length).application
        for length in (256, 512, 1024)
    ]
    assert values[2] - values[1] == 2 * (values[1] - values[0])
    assert all(_cost("sliding_window", {"w": 32}, length).every_step == 0 for length in (256, 512))


def test_ba_att_separates_linear_sparse_application_and_quadratic_block_pairs() -> None:
    block_size = 64
    small_l, large_l = 256, 512
    small = _cost(
        "ba_att", {"block_size": block_size, "blocks": 1}, small_l,
        refresh_period=1,
    )
    large = _cost(
        "ba_att", {"block_size": block_size, "blocks": 1}, large_l,
        refresh_period=1,
    )
    assert large.application == 2 * small.application

    def refresh_pieces(length: int) -> tuple[int, int]:
        query_blocks = key_blocks = ceil(length / block_size)
        selection = HQ * query_blocks * key_blocks * (10 * D + 8)
        preprocessing = (
            HQ * (6 * D * length + 2 * D * query_blocks + _sort_comparisons(length))
            + HKV * (6 * D * length + 2 * D * key_blocks + _sort_comparisons(length))
        )
        return selection, preprocessing

    s_selection, s_pre = refresh_pieces(small_l)
    l_selection, l_pre = refresh_pieces(large_l)
    assert small.refresh_amortized == s_selection + s_pre
    assert large.refresh_amortized == l_selection + l_pre
    assert l_selection == 4 * s_selection
    # Norms/moments are O(L), while the frozen global sort is O(L log L).
    assert 2 < l_pre / s_pre < 4


def test_ba_att_solver_searches_only_the_a0_frozen_block_grid() -> None:
    length = 2048
    shape = CMatchShape(length, 1, 1, 128)
    trajectory = CMatchTrajectory(
        masked=tuple(tuple(False for _ in range(length)) for _ in range(26)),
        step_numbers=tuple(range(1, 27)),
    )
    solution = solve_c_match(
        "ba_att", shape, (trajectory,), 1 / 8, refresh_period=16
    )
    assert solution.feasible
    assert solution.parameters["block_size"] in BA_ATT_BLOCK_SIZE_GRID
    assert solution.parameters == {"blocks": 3, "block_size": 64}


def test_pulsecol_sparse_reuse_is_linear_and_refresh_work_is_quadratic() -> None:
    reuse_small = _cost("pulsecol", {"k": 8}, 256, step=128)
    reuse_large = _cost("pulsecol", {"k": 8}, 512, step=128)
    assert reuse_large.application == 2 * reuse_small.application
    assert reuse_small.refresh_amortized == reuse_large.refresh_amortized == 0

    refresh_small = _cost("pulsecol", {"k": 8}, 256, step=1)
    refresh_large = _cost("pulsecol", {"k": 8}, 512, step=1)
    assert refresh_large.application == 4 * refresh_small.application
    assert refresh_large.refresh_amortized == 4 * refresh_small.refresh_amortized


def test_hybrid_topk_separates_sparse_reuse_from_full_qk_refresh() -> None:
    lengths = (256, 512, 1024)
    costs = [
        _cost(
            "hybrid_topk", {"w": 32, "k": 8}, length,
            refresh_period=1,
        )
        for length in lengths
    ]
    applications = [item.application for item in costs]
    assert applications[2] - applications[1] == pytest.approx(
        2 * (applications[1] - applications[0])
    )
    for length, item in zip(lengths, costs, strict=True):
        retained_edges = item.application / (4 * D + 6)
        full_score_and_compare = item.refresh_amortized + 2 * D * retained_edges
        assert full_score_and_compare == HQ * length**2 * (2 * D + 1)


def _null_inputs(length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + length)
    return tuple(
        torch.randn((length, 4), generator=generator) for _ in range(3)
    )  # type: ignore[return-value]


def test_null_family_length_scaling() -> None:
    q1, k1, v1 = _null_inputs(16)
    q2, k2, v2 = _null_inputs(32)

    random_1 = random_sparse_null(q1, k1, v1, retained_keys=2, seed=7).flops
    random_2 = random_sparse_null(q2, k2, v2, retained_keys=2, seed=7).flops
    assert random_2.total == 2 * random_1.total

    uniform_1 = uniform_null(q1, k1, v1).flops
    uniform_2 = uniform_null(q2, k2, v2).flops
    assert uniform_2.total == 4 * uniform_1.total

    pattern_1 = mean_pattern_null(q1, k1, v1, pattern=torch.ones(16)).flops
    pattern_2 = mean_pattern_null(q2, k2, v2, pattern=torch.ones(32)).flops
    assert pattern_2.total == 4 * pattern_1.total

    shuffle_1 = position_shuffle_null(q1, k1, v1, seed=7).flops
    shuffle_2 = position_shuffle_null(q2, k2, v2, seed=7).flops
    assert shuffle_2.qk == 4 * shuffle_1.qk
    assert shuffle_2.softmax == 4 * shuffle_1.softmax
    assert shuffle_2.av == 4 * shuffle_1.av
    assert shuffle_2.selection == 2 * shuffle_1.selection


def test_dense_reference_is_quadratic_when_length_doubles() -> None:
    small = dense_c_match_step_flops(CMatchShape(256, HQ, HKV, D))
    large = dense_c_match_step_flops(CMatchShape(512, HQ, HKV, D))
    assert large == 4 * small
