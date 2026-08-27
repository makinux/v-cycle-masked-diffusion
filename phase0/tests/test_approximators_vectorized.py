"""Numerical contracts between the frozen and vectorized Tier-D paths."""

from __future__ import annotations

import torch

from phase0.src import approximators as approx
from phase0.src import faithful


ATOL = 1e-6


def _gqa_tensors() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(4, 11, 6, generator=generator)
    k = torch.randn(2, 11, 6, generator=generator)
    v = torch.randn(2, 11, 6, generator=generator)
    # Different valid counts exercise padded/empty segments and GQA mapping.
    valid = torch.tensor(
        [
            [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
            [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
        ],
        dtype=torch.bool,
    )
    masked = torch.tensor(
        [
            [0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0],
            [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    return q, k, v, valid, masked


def _assert_result_equal(actual: approx.AttentionResult, reference: approx.AttentionResult) -> None:
    torch.testing.assert_close(actual.output, reference.output, atol=ATOL, rtol=0)
    torch.testing.assert_close(actual.weights, reference.weights, atol=ATOL, rtol=0)
    assert actual.flops == reference.flops


def test_mean_pool_variants_match_reference_with_gqa_mask_channels_and_shift() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    for offset in (-4, 2):
        _assert_result_equal(
            approx.mean_pool(q, k, v, valid, masked, group_size=3, offset=offset),
            approx._mean_pool_reference(q, k, v, valid, masked, group_size=3, offset=offset),
        )
        _assert_result_equal(
            approx.mean_pool_mc(q, k, v, valid, masked, group_size=3, offset=offset),
            approx._mean_pool_mc_reference(
                q, k, v, valid, masked, group_size=3, offset=offset
            ),
        )


def test_nystrom_matches_reference_for_variable_gqa_segments_and_boundary_shift() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    # Two landmarks keeps this comparison well-conditioned enough that the
    # batched and per-matrix SVD kernels agree at the protocol's fp32 tolerance.
    _assert_result_equal(
        approx.nystrom(q, k, v, valid, masked, num_landmarks=2, offset=3),
        approx._nystrom_reference(q, k, v, valid, masked, num_landmarks=2, offset=3),
    )


def test_sparse_and_projection_members_match_reference() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    for routing in ("G-a", "G-b"):
        _assert_result_equal(
            approx.topk(q, k, v, valid, masked, top_k=3, routing=routing),
            approx._topk_reference(q, k, v, valid, masked, top_k=3, routing=routing),
        )
    _assert_result_equal(
        approx.sliding_window(q, k, v, valid, masked, window_width=4, offset=-2),
        approx._sliding_window_reference(
            q, k, v, valid, masked, window_width=4, offset=-2
        ),
    )
    _assert_result_equal(
        approx.random_projection(q, k, v, valid, masked, rank=4, seed=9, offset=2),
        approx._random_projection_reference(
            q, k, v, valid, masked, rank=4, seed=9, offset=2
        ),
    )


def test_hybrid_pool_matches_reference_at_partial_blocks_and_window_edges() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    _assert_result_equal(
        approx.hybrid_pool(
            q, k, v, valid, masked, group_size=4, window_width=5, offset=2
        ),
        approx._hybrid_pool_reference(
            q, k, v, valid, masked, group_size=4, window_width=5, offset=2
        ),
    )


def test_ba_att_matches_reference_with_gqa_padding_and_windowed_sort() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    actual = faithful.ba_att(
        q, k, v, valid, masked,
        block_size=3, num_blocks=1, compensation_weight=0.7, sort_window=4,
    )
    reference = faithful._ba_att_reference(
        q, k, v, valid, masked,
        block_size=3, num_blocks=1, compensation_weight=0.7, sort_window=4,
    )
    _assert_result_equal(actual, reference)
    for key in ("query_permutations", "key_permutations", "selected_blocks"):
        assert torch.equal(actual.metadata[key], reference.metadata[key])
    torch.testing.assert_close(
        actual.metadata["block_scores"],
        reference.metadata["block_scores"],
        atol=ATOL,
        rtol=0,
    )


def test_pulsecol_refresh_and_reuse_match_reference_for_partial_query_group() -> None:
    q, k, v, valid, masked = _gqa_tensors()
    common = {
        "num_columns": 3,
        "query_group_size": 4,
        "total_steps": 10,
        "refresh_window_ratio": 0.5,
        "refresh_budget": 3,
    }
    actual_refresh = faithful.pulsecol(q, k, v, valid, masked, step=1, **common)
    reference_refresh = faithful._pulsecol_reference(
        q, k, v, valid, masked, step=1, **common
    )
    _assert_result_equal(actual_refresh, reference_refresh)
    assert torch.equal(
        actual_refresh.metadata["selected_indices"],
        reference_refresh.metadata["selected_indices"],
    )
    torch.testing.assert_close(
        actual_refresh.metadata["column_scores"],
        reference_refresh.metadata["column_scores"],
        atol=ATOL,
        rtol=0,
    )

    actual_reuse = faithful.pulsecol(
        q, k, v, valid, masked,
        step=2, state=actual_refresh.metadata["state"], **common,
    )
    reference_reuse = faithful._pulsecol_reference(
        q, k, v, valid, masked,
        step=2, state=reference_refresh.metadata["state"], **common,
    )
    _assert_result_equal(actual_reuse, reference_reuse)


def test_empty_key_groups_are_zero_and_match_all_references() -> None:
    q, k, v, _, masked = _gqa_tensors()
    valid = torch.zeros(k.shape[:2], dtype=torch.bool)
    pairs = [
        (
            approx.mean_pool(q, k, v, valid, masked, group_size=3, offset=1),
            approx._mean_pool_reference(q, k, v, valid, masked, group_size=3, offset=1),
        ),
        (
            approx.mean_pool_mc(q, k, v, valid, masked, group_size=3, offset=1),
            approx._mean_pool_mc_reference(q, k, v, valid, masked, group_size=3, offset=1),
        ),
        (
            approx.nystrom(q, k, v, valid, masked, num_landmarks=2, offset=1),
            approx._nystrom_reference(q, k, v, valid, masked, num_landmarks=2, offset=1),
        ),
        (
            approx.hybrid_pool(
                q, k, v, valid, masked, group_size=3, window_width=4, offset=1
            ),
            approx._hybrid_pool_reference(
                q, k, v, valid, masked, group_size=3, window_width=4, offset=1
            ),
        ),
        (
            approx.topk(q, k, v, valid, masked, top_k=2),
            approx._topk_reference(q, k, v, valid, masked, top_k=2),
        ),
    ]
    for actual, reference in pairs:
        _assert_result_equal(actual, reference)
        assert torch.count_nonzero(actual.output) == 0
        assert torch.count_nonzero(actual.weights) == 0



def test_registry_exposes_every_member_w4_eval_requests():
    """w4_eval が名前で引く全メンバー(null 族を含む)が registry にあること。

    2026-08-27 の eval で `APPROXIMATORS["random_sparse_null"]` が KeyError となり
    E1-P 用の null 測定 900 件が全滅した。名前解決の回帰を防ぐ。
    """
    from phase0.src.approximators import APPROXIMATORS

    required = {
        "mean_pool", "mean_pool_mc", "nystrom", "hybrid_pool", "random_projection",
        "sliding_window", "topk", "ba_att", "pulsecol", "hybrid_topk",
        "random_sparse_null", "uniform_null", "mean_pattern_null", "position_shuffle_null",
    }
    missing = sorted(required - set(APPROXIMATORS))
    assert not missing, f"registry is missing: {missing}"
