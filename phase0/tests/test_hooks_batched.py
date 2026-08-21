"""Numerical equivalence checks for layer-batched attention hooks."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from phase0.src.approximators import AttentionResult, topk
from phase0.src.hooks import (
    AttentionReplacementHook,
    BatchedHookContext,
    FunctionalAttentionHook,
    HookContext,
)


def _context(batch: int, heads: int, kv_heads: int) -> BatchedHookContext:
    query_head = torch.arange(heads).expand(batch, -1)
    return BatchedHookContext(
        layer=3,
        query_head=query_head,
        kv_head=query_head // (heads // kv_heads),
        mask_ratio=torch.tensor([[0.8, 0.8, 0.2, 0.8]]).expand(batch, -1),
        step=torch.full((batch, heads), 7),
    )


class _LegacyHook(AttentionReplacementHook):
    """A custom per-head hook with no batched override."""

    def replace(
        self, dense_output: Tensor, context: HookContext, **attention_inputs: Any
    ) -> Tensor:
        q = attention_inputs["q"]
        k = attention_inputs["k"]
        assert isinstance(q, Tensor) and isinstance(k, Tensor)
        return dense_output + q + k.mean(dim=0) + context.kv_head


def test_default_batched_fallback_matches_per_head_apply() -> None:
    generator = torch.Generator().manual_seed(31)
    batch, heads, kv_heads, length, dim = 2, 4, 2, 5, 3
    dense = torch.randn(batch, heads, length, dim, generator=generator)
    q = torch.randn(batch, heads, length, dim, generator=generator)
    k = torch.randn(batch, kv_heads, length, dim, generator=generator)
    v = torch.randn(batch, kv_heads, length, dim, generator=generator)
    valid = torch.ones(batch, kv_heads, length, dtype=torch.bool)
    masked = torch.zeros(batch, length, dtype=torch.bool)
    context = _context(batch, heads, kv_heads)
    hook = _LegacyHook(layers={3}, heads={0, 1, 3}, mask_ratio_band=(0.5, 1.0))

    observed = hook.apply_batched(
        dense,
        context,
        q=q,
        k=k,
        v=v,
        key_valid_mask=valid,
        token_masked=masked,
    )
    expected = dense.clone()
    for b in range(batch):
        for h in range(heads):
            kvh = h // (heads // kv_heads)
            expected[b, h] = hook.apply(
                dense[b, h],
                HookContext(3, h, kvh, float(context.mask_ratio[b, h]), 7),
                q=q[b, h],
                k=k[b, kvh],
                v=v[b, kvh],
                key_valid_mask=valid[b, kvh],
                token_masked=masked[b],
            )

    torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-6)


def test_functional_batched_gqa_matches_per_head_and_calls_once() -> None:
    generator = torch.Generator().manual_seed(47)
    batch, heads, kv_heads, length, dim = 1, 4, 2, 7, 4
    dense = torch.randn(batch, heads, length, dim, generator=generator)
    q = torch.randn(batch, heads, length, dim, generator=generator)
    k = torch.randn(batch, kv_heads, length, dim, generator=generator)
    v = torch.randn(batch, kv_heads, length, dim, generator=generator)
    valid = torch.tensor(
        [[[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0]]],
        dtype=torch.bool,
    )
    masked = torch.tensor([[1, 0, 1, 0, 0, 0, 0]], dtype=torch.bool)
    context = _context(batch, heads, kv_heads)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def counted_topk(**kwargs: Any) -> AttentionResult:
        calls.append((tuple(kwargs["q"].shape), tuple(kwargs["k"].shape)))
        return topk(**kwargs)

    hook = FunctionalAttentionHook(
        counted_topk,
        approximator_kwargs={"top_k": 3, "routing": "G-a"},
        layers={3},
        heads={0, 1, 3},
        mask_ratio_band=(0.5, 1.0),
    )
    observed = hook.apply_batched(
        dense,
        context,
        q=q,
        k=k,
        v=v,
        key_valid_mask=valid,
        token_masked=masked,
    )
    assert calls == [((heads, length, dim), (kv_heads, length, dim))]

    calls.clear()
    expected = dense.clone()
    for h in range(heads):
        kvh = h // (heads // kv_heads)
        expected[0, h] = hook.apply(
            dense[0, h],
            HookContext(3, h, kvh, float(context.mask_ratio[0, h]), 7),
            q=q[0, h],
            k=k[0, kvh],
            v=v[0, kvh],
            key_valid_mask=valid[0, kvh],
            token_masked=masked[0],
        )
    torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-6)

