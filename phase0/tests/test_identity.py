"""§8 identity tests on synthetic fp32 tensors.

The tolerance here is 1e-5 because these are fp32 unit-level attention
outputs.  The protocol's 1e-2 tolerance applies separately to final logits of
real-model bf16 forwards and must not be substituted for this stricter test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from phase0.src.approximators import (
    block_sparse,
    column_sparse,
    dense_attention,
    hybrid_pool,
    hybrid_topk,
    mean_pool,
    mean_pool_mc,
    nystrom,
    random_projection,
    random_sparse_null,
    sliding_window,
    topk,
)
from phase0.src.adapters import _manual_sdpa
from phase0.src.faithful import ba_att
from phase0.src.hooks import HookContext, NoOpAttentionHook
from phase0.src.rollout import (
    ModelStepResult,
    ScheduleStep,
    deterministic_subsample,
    matched_band_steps,
    run_rollout,
)


@pytest.fixture()
def tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(4, 9, 5, generator=generator, dtype=torch.float32)
    k = torch.randn(2, 9, 5, generator=generator, dtype=torch.float32)
    v = torch.randn(2, 9, 5, generator=generator, dtype=torch.float32)
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    masked = torch.tensor([[1, 1, 0, 1, 0, 0, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    return q, k, v, valid, masked


def _assert_same(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_full_degenerate_endpoints_match_dense(tensors) -> None:
    q, k, v, valid, masked = tensors
    full = dense_attention(q, k, v, valid, masked)
    unpacked_output, unpacked_flops = full
    assert unpacked_output is full.output and unpacked_flops is full.flops
    candidates = [
        mean_pool(q, k, v, valid, masked, group_size=1),
        mean_pool_mc(q, k, v, valid, masked, group_size=1),
        topk(q, k, v, valid, masked, top_k=q.shape[1], routing="G-a"),
        topk(q, k, v, valid, masked, top_k=q.shape[1], routing="G-b"),
        sliding_window(q, k, v, valid, masked, window_width=q.shape[1]),
        nystrom(q, k, v, valid, masked, num_landmarks=q.shape[1]),
        block_sparse(q, k, v, valid, masked, block_size=3, num_blocks=3),
    ]
    for result in candidates:
        _assert_same(result.output, full.output)
        _assert_same(result.weights, full.weights)


def test_bf16_degenerate_endpoints_match_manual_sdpa_value_path_exactly() -> None:
    """Freeze fp32 QK/softmax -> bf16 probabilities -> bf16 AV ordering."""

    generator = torch.Generator().manual_seed(29)
    q = torch.randn(1, 4, 12, 8, generator=generator, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 12, 8, generator=generator, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 12, 8, generator=generator, dtype=torch.bfloat16)
    expected = _manual_sdpa(q, k, v, enable_gqa=True)[0]
    candidates = (
        dense_attention(q[0], k[0], v[0]),
        mean_pool(q[0], k[0], v[0], group_size=1),
        sliding_window(q[0], k[0], v[0], window_width=q.shape[-2]),
        topk(q[0], k[0], v[0], top_k=q.shape[-2], routing="G-a"),
        nystrom(q[0], k[0], v[0], num_landmarks=q.shape[-2]),
        ba_att(q[0], k[0], v[0], block_size=3, num_blocks=4),
    )
    for result in candidates:
        assert result.output.dtype == v.dtype
        assert torch.equal(result.output, expected)

    # Nyström's non-degenerate pinv also receives fp32 softmax matrices now;
    # no late fp32-AV-to-bf16 compatibility wrapper is needed.
    approximate_nystrom = nystrom(q[0], k[0], v[0], num_landmarks=3)
    assert approximate_nystrom.output.dtype == v.dtype
    assert torch.isfinite(approximate_nystrom.output).all()


def test_short_parameter_aliases_match_protocol_notation(tensors) -> None:
    q, k_tensor, v, valid, masked = tensors
    full = dense_attention(q, k_tensor, v, valid, masked)
    _assert_same(mean_pool(q, k_tensor, v, valid, masked, g=1).output, full.output)
    _assert_same(topk(q, k_tensor, v, valid, masked, k=q.shape[1]).output, full.output)
    _assert_same(
        topk(q=q, k=k_tensor, v=v, key_valid_mask=valid, token_masked=masked, top_k=q.shape[1]).output,
        full.output,
    )
    _assert_same(sliding_window(q, k_tensor, v, valid, masked, w=q.shape[1]).output, full.output)
    _assert_same(nystrom(q, k_tensor, v, valid, masked, m=q.shape[1]).output, full.output)


def test_noop_hook_is_bitwise_transparent(tensors) -> None:
    q, k, v, valid, masked = tensors
    dense = dense_attention(q, k, v, valid, masked).output
    hook = NoOpAttentionHook(layers={2}, heads={1}, mask_ratio_band=(0.75, 1.0))
    context = HookContext(layer=2, query_head=1, kv_head=0, mask_ratio=0.9, step=3)
    observed = hook.apply(dense, context, q=q, k=k, v=v, key_valid_mask=valid, token_masked=masked)
    assert observed is dense
    assert torch.equal(observed, dense)


def test_padding_empty_pool_all_invalid_and_all_masked_are_safe(tensors) -> None:
    q, k, v, valid, _ = tensors
    all_masked = torch.ones_like(valid)
    mixed = mean_pool_mc(q, k, v, valid, all_masked, group_size=4, offset=2)
    assert torch.isfinite(mixed.output).all()
    assert torch.isfinite(mixed.weights).all()
    _assert_same(mixed.weights.sum(-1), torch.ones_like(mixed.weights.sum(-1)))
    assert torch.count_nonzero(mixed.weights[..., 7:]) == 0

    no_keys = torch.zeros_like(valid)
    empty = mean_pool(q, k, v, no_keys, all_masked, group_size=32, offset=5)
    assert torch.equal(empty.output, torch.zeros_like(empty.output))
    assert torch.equal(empty.weights, torch.zeros_like(empty.weights))
    assert torch.isfinite(empty.output).all() and torch.isfinite(empty.weights).all()


@pytest.mark.parametrize("offset", [0, 2])
def test_hybrid_has_no_overlap_or_loss_and_rows_normalize(tensors, offset: int) -> None:
    q, k, v, valid, masked = tensors
    for result in (
        hybrid_pool(q, k, v, valid, masked, group_size=3, window_width=4, offset=offset),
        hybrid_topk(q, k, v, valid, masked, window_width=4, far_top_k=2, offset=offset),
    ):
        assert torch.isfinite(result.output).all()
        assert torch.isfinite(result.weights).all()
        _assert_same(result.weights.sum(-1), torch.ones_like(result.weights.sum(-1)))
        for qh, kvh in enumerate([0, 0, 1, 1]):
            assert torch.count_nonzero(result.weights[qh, :, ~valid[kvh]]) == 0


def test_random_sparse_null_is_seeded_valid_only_and_pre_softmax(tensors) -> None:
    q, k, v, valid, masked = tensors
    a = random_sparse_null(q, k, v, valid, masked, retained_keys=3, seed=11)
    b = random_sparse_null(q, k, v, valid, masked, retained_keys=3, seed=11)
    c = random_sparse_null(q, k, v, valid, masked, retained_keys=3, seed=12)
    assert torch.equal(a.weights, b.weights)
    assert not torch.equal(a.weights, c.weights)
    _assert_same(a.weights.sum(-1), torch.ones_like(a.weights.sum(-1)))
    assert torch.count_nonzero(a.weights[0, :, ~valid[0]]) == 0


def test_gqa_routing_and_column_refresh_contract(tensors) -> None:
    q, k, v, valid, masked = tensors
    shared = topk(q, k, v, valid, masked, top_k=2, routing="G-b")
    # Heads in the same KV group share candidates, but retain head-specific logits.
    assert torch.equal(shared.weights[0] != 0, shared.weights[1] != 0)
    assert torch.equal(shared.weights[2] != 0, shared.weights[3] != 0)
    assert not torch.equal(shared.weights[0], shared.weights[1])

    refreshed = column_sparse(q, k, v, valid, masked, num_columns=3, refresh=True, routing="G-b")
    cached = column_sparse(
        q, k, v, valid, masked, num_columns=3, refresh=False,
        cached_indices=refreshed.metadata["cached_indices"], routing="G-b",
    )
    _assert_same(refreshed.output, cached.output)
    assert cached.flops.selection == 0


def test_two_dimensional_inputs_preserve_shape_and_row_sums() -> None:
    torch.manual_seed(0)
    q = torch.randn(6, 4)
    k = torch.randn(6, 4)
    v = torch.randn(6, 4)
    valid = torch.tensor([1, 1, 0, 1, 1, 0], dtype=torch.bool)
    result = mean_pool(q, k, v, valid, torch.zeros(6, dtype=torch.bool), group_size=2, offset=1)
    assert result.output.shape == q.shape
    assert result.weights.shape == (6, 6)
    _assert_same(result.weights.sum(-1), torch.ones(6))
    projected = random_projection(q, k, v, valid, rank=3, seed=3)
    _assert_same(projected.weights.sum(-1), torch.ones(6))
    assert (projected.weights >= 0).all()


def test_rollout_matching_is_deterministic_and_cumulative_kl() -> None:
    schedule = [ScheduleStep(i, t) for i, t in enumerate([0.95, 0.9, 0.8, 0.75, 0.5, 0.25, 0.2])]
    assert deterministic_subsample(tuple(range(7)), 4) == (0, 2, 4, 6)
    high, low = matched_band_steps(schedule, (0.75, 1.0), (0.0, 0.25))
    assert high == (0, 3) and low == (5, 6)

    def toy(state: int, step: ScheduleStep, replace: bool) -> ModelStepResult:
        distribution = np.array([0.6, 0.4]) if not replace else np.array([0.5, 0.5])
        return ModelStepResult(distribution, state + 1, unmasked_tokens=1)

    result = run_rollout(0, schedule, toy, replacement_steps=high)
    assert result.final_state == len(schedule)
    assert result.cumulative_kl > 0
    assert np.all(np.diff([x.cumulative_kl for x in result.steps]) >= 0)
