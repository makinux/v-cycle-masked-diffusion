"""Pure, synthetic-tensor attention approximators used by phase 0.

Every public approximator accepts per-head tensors shaped ``[L, d]`` or
``[H, L, d]`` and returns both the approximated output and measured FLOPs.
Sparse methods always mask logits before softmax.  Rows with no valid key are
defined as zero rather than NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, log, sqrt
from typing import Any, Literal, Sequence

import torch
from torch import Tensor

from .flops import FlopCount, attention_flops

RoutingMode = Literal["G-a", "G-b", "query_head", "kv_group"]


@dataclass(frozen=True)
class AttentionResult:
    output: Tensor
    flops: FlopCount
    weights: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        """Allow ``output, flops = result`` while retaining weights metadata."""

        yield self.output
        yield self.flops


@dataclass(frozen=True)
class _Inputs:
    q: Tensor
    k: Tensor
    v: Tensor
    valid: Tensor
    masked: Tensor
    head_map: Tensor
    squeeze: bool


def _prepare(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None,
    token_masked: Tensor | None,
) -> _Inputs:
    if q.ndim not in (2, 3) or k.ndim not in (2, 3) or v.ndim != k.ndim:
        raise ValueError("Q/K/V must all be [L,d] or [H,L,d]")
    squeeze = q.ndim == 2
    q3 = q.unsqueeze(0) if q.ndim == 2 else q
    k3 = k.unsqueeze(0) if k.ndim == 2 else k
    v3 = v.unsqueeze(0) if v.ndim == 2 else v
    if k3.shape != v3.shape or q3.shape[-1] != k3.shape[-1]:
        raise ValueError("K/V shapes and Q/K head dimensions must agree")
    hq, _, _ = q3.shape
    hkv, lk, _ = k3.shape
    if hq % hkv:
        raise ValueError("the number of query heads must be divisible by KV heads")
    if key_valid_mask is None:
        valid = torch.ones((hkv, lk), dtype=torch.bool, device=k3.device)
    else:
        valid = torch.as_tensor(key_valid_mask, dtype=torch.bool, device=k3.device)
        if valid.ndim == 1:
            valid = valid.unsqueeze(0).expand(hkv, -1)
        if valid.shape != (hkv, lk):
            raise ValueError("key_valid_mask must be [L] or [H_kv,L]")
    if token_masked is None:
        masked = torch.zeros((hkv, lk), dtype=torch.bool, device=k3.device)
    else:
        masked = torch.as_tensor(token_masked, dtype=torch.bool, device=k3.device)
        if masked.ndim == 1:
            masked = masked.unsqueeze(0).expand(hkv, -1)
        if masked.shape != (hkv, lk):
            raise ValueError("token_masked must be [L] or [H_kv,L]")
    group = hq // hkv
    head_map = torch.arange(hq, device=q3.device) // group
    return _Inputs(q3, k3, v3, valid, masked, head_map, squeeze)


def _finish(x: _Inputs, output: Tensor, weights: Tensor, flops: FlopCount, **metadata: Any) -> AttentionResult:
    if not torch.isfinite(output).all() or not torch.isfinite(weights).all():
        raise FloatingPointError("attention approximation produced NaN or Inf")
    if x.squeeze:
        output = output.squeeze(0)
        weights = weights.squeeze(0)
    return AttentionResult(output=output, weights=weights, flops=flops, metadata=metadata)


def _masked_softmax(logits: Tensor, keep: Tensor) -> Tensor:
    masked_logits = logits.masked_fill(~keep, -torch.inf)
    any_key = keep.any(dim=-1, keepdim=True)
    safe_logits = torch.where(any_key, masked_logits, torch.zeros_like(masked_logits))
    probs = torch.softmax(safe_logits, dim=-1)
    return torch.where(any_key, probs, torch.zeros_like(probs))


def _scaled_attention_scores(q: Tensor, k: Tensor) -> Tensor:
    """Match the materialized SDPA score path exactly.

    Model Q/K tensors are bf16 on dev187, but the materialized adapter computes
    QK and softmax in fp32.  Keeping this operation in one helper also prevents
    an accidental ``/ sqrt(d)`` spelling from changing the rounded fp32 score
    relative to :func:`phase0.src.adapters._manual_sdpa`, which multiplies by
    ``d ** -0.5``.
    """

    return torch.matmul(q.float(), k.float().transpose(-2, -1)) * (
        q.shape[-1] ** -0.5
    )


def _value_mix(weights: Tensor, value: Tensor) -> Tensor:
    """Apply attention weights using the materialized SDPA AV dtype path."""

    return torch.matmul(weights.to(value.dtype), value)


def _dense_weights(x: _Inputs) -> tuple[Tensor, Tensor]:
    mapped_k = x.k.index_select(0, x.head_map)
    logits = _scaled_attention_scores(x.q, mapped_k)
    keep = x.valid.index_select(0, x.head_map)[:, None, :].expand_as(logits)
    weights = _masked_softmax(logits, keep)
    return weights, keep


def _dense_tensors(x: _Inputs) -> tuple[Tensor, Tensor, Tensor]:
    mapped_v = x.v.index_select(0, x.head_map)
    weights, keep = _dense_weights(x)
    return _value_mix(weights, mapped_v), weights, keep


def _dense_interactions(x: _Inputs) -> int:
    return x.q.shape[1] * int(x.valid.index_select(0, x.head_map).sum().item())


def dense_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
) -> AttentionResult:
    """Reference scaled dot-product attention with padding-safe softmax."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    output, weights, _ = _dense_tensors(x)
    flops = attention_flops(_dense_interactions(x), x.q.shape[-1])
    return _finish(x, output, weights, flops, method="dense")


def _block_ids(length: int, group_size: int, offset: int) -> list[int]:
    if group_size <= 0:
        raise ValueError("group size must be positive")
    return [(i + offset) // group_size for i in range(length)]


def _parameter(primary: int | None, alias: int | None, name: str, default: int | None = None) -> int:
    if primary is not None and alias is not None and primary != alias:
        raise ValueError(f"conflicting values for {name}")
    value = primary if primary is not None else alias if alias is not None else default
    if value is None or value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _key_and_k_alias(key: Tensor | None, k: int | Tensor | None) -> tuple[Tensor, int | None]:
    """Support both ``topk(Q,K,V,k=...)`` and keyword ``k=K, top_k=...``."""

    if key is None and isinstance(k, Tensor):
        return k, None
    if key is None:
        raise ValueError("the key tensor is required")
    if isinstance(k, Tensor):
        raise ValueError("key tensor was supplied twice")
    return key, k


def _pool_groups(x: _Inputs, kv_head: int, group_size: int, offset: int, separate_mc: bool) -> list[Tensor]:
    ids = _block_ids(x.k.shape[1], group_size, offset)
    groups: dict[tuple[int, int], list[int]] = {}
    for i, block in enumerate(ids):
        if not bool(x.valid[kv_head, i]):
            continue
        channel = int(x.masked[kv_head, i].item()) if separate_mc else 0
        groups.setdefault((block, channel), []).append(i)
    return [torch.tensor(indices, device=x.k.device, dtype=torch.long) for indices in groups.values()]


def _mean_pool_impl_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None,
    token_masked: Tensor | None,
    *,
    group_size: int,
    offset: int,
    separate_mc: bool,
) -> AttentionResult:
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    outputs = torch.zeros((hq, lq, d), dtype=x.v.dtype, device=x.q.device)
    expanded = torch.zeros((hq, lq, lk), dtype=torch.float32, device=x.q.device)
    groups_by_kv = [_pool_groups(x, h, group_size, offset, separate_mc) for h in range(x.k.shape[0])]
    preprocessing = 0
    for kvh, groups in enumerate(groups_by_kv):
        n_valid = sum(int(idx.numel()) for idx in groups)
        preprocessing += 2 * d * (n_valid + len(groups))
    interactions = 0
    scatter = 0
    for qh in range(hq):
        kvh = int(x.head_map[qh])
        groups = groups_by_kv[kvh]
        if not groups:
            continue
        pooled_k = torch.stack([x.k[kvh, idx].mean(0) for idx in groups])
        pooled_v = torch.stack([x.v[kvh, idx].mean(0) for idx in groups])
        counts = torch.tensor([idx.numel() for idx in groups], dtype=x.q.dtype, device=x.q.device)
        logits = _scaled_attention_scores(x.q[qh], pooled_k) + counts.float().log()
        super_weights = torch.softmax(logits, dim=-1)
        outputs[qh] = _value_mix(super_weights, pooled_v)
        for j, idx in enumerate(groups):
            expanded[qh, :, idx] = super_weights[:, j, None] / counts[j]
        interactions += lq * len(groups)
        scatter += lq * sum(int(idx.numel()) for idx in groups)
    base = attention_flops(interactions, d, scatter=scatter)
    flops = base + FlopCount(preprocessing=preprocessing)
    return _finish(
        x, outputs, expanded, flops,
        method="mean_pool_mc" if separate_mc else "mean_pool",
        group_size=group_size, offset=offset,
    )


def _mean_pool_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    g: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Block mean pooling with ``+log(actual non-empty count)`` correction."""

    group_size = _parameter(group_size, g, "g", 8)
    return _mean_pool_impl_reference(
        q, k, v, key_valid_mask, token_masked,
        group_size=group_size, offset=offset, separate_mc=False,
    )


def _mean_pool_mc_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    g: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Pool masked and clean keys into separate channels inside each block."""

    group_size = _parameter(group_size, g, "g", 8)
    return _mean_pool_impl_reference(
        q, k, v, key_valid_mask, token_masked,
        group_size=group_size, offset=offset, separate_mc=True,
    )


def _pool_segment_ids(
    x: _Inputs,
    group_size: int,
    offset: int,
    separate_mc: bool,
) -> tuple[Tensor, int]:
    """Return fixed-width segment ids without enumerating tokens or blocks."""

    positions = torch.arange(x.k.shape[1], device=x.k.device)
    block_ids = torch.div(positions + offset, group_size, rounding_mode="floor")
    block_ids = block_ids - block_ids[0]
    channels = 2 if separate_mc else 1
    segment_ids = block_ids.unsqueeze(0).expand(x.k.shape[0], -1) * channels
    if separate_mc:
        segment_ids = segment_ids + x.masked.to(torch.long)
    num_segments = (int(block_ids[-1].item()) + 1) * channels
    return segment_ids.to(torch.long), num_segments


def _mean_pool_vectorized(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None,
    token_masked: Tensor | None,
    *,
    group_size: int,
    offset: int,
    separate_mc: bool,
) -> AttentionResult:
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    hkv, lk, _ = x.k.shape
    segment_ids, num_segments = _pool_segment_ids(x, group_size, offset, separate_mc)
    scatter_index = segment_ids.unsqueeze(-1).expand(-1, -1, d)
    valid_values = x.valid.unsqueeze(-1).to(x.k.dtype)

    sums_k = x.k.new_zeros((hkv, num_segments, d))
    sums_v = x.v.new_zeros((hkv, num_segments, d))
    sums_k.scatter_add_(1, scatter_index, x.k * valid_values)
    sums_v.scatter_add_(1, scatter_index, x.v * valid_values)
    counts = x.k.new_zeros((hkv, num_segments))
    counts.scatter_add_(1, segment_ids, x.valid.to(x.k.dtype))
    denominators = counts.clamp_min(1).unsqueeze(-1)
    pooled_k = sums_k / denominators
    pooled_v = sums_v / denominators

    mapped_counts = counts.index_select(0, x.head_map)
    mapped_segments = segment_ids.index_select(0, x.head_map)
    logits = _scaled_attention_scores(
        x.q, pooled_k.index_select(0, x.head_map)
    )
    logits = logits + mapped_counts.float().clamp_min(1).log().unsqueeze(1)
    segment_keep = mapped_counts[:, None, :].expand(hq, lq, -1) > 0
    super_weights = _masked_softmax(logits, segment_keep)
    output = _value_mix(super_weights, pooled_v.index_select(0, x.head_map))

    token_counts = mapped_counts.gather(1, mapped_segments).clamp_min(1)
    expanded = super_weights.gather(
        2, mapped_segments[:, None, :].expand(hq, lq, lk)
    ) / token_counts[:, None, :]
    mapped_valid = x.valid.index_select(0, x.head_map)
    expanded = expanded.masked_fill(~mapped_valid[:, None, :], 0)

    nonempty = (counts > 0).sum()
    valid_total = x.valid.sum()
    mapped_nonempty = (mapped_counts > 0).sum()
    mapped_valid_total = mapped_valid.sum()
    interactions = int((lq * mapped_nonempty).item())
    scatter = int((lq * mapped_valid_total).item())
    preprocessing = int((2 * d * (valid_total + nonempty)).item())
    flops = attention_flops(interactions, d, scatter=scatter) + FlopCount(preprocessing=preprocessing)
    return _finish(
        x,
        output,
        expanded,
        flops,
        method="mean_pool_mc" if separate_mc else "mean_pool",
        group_size=group_size,
        offset=offset,
    )


def mean_pool(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    g: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Vectorized block mean pooling with the frozen ``+log(n)`` rule."""

    group_size = _parameter(group_size, g, "g", 8)
    return _mean_pool_vectorized(
        q, k, v, key_valid_mask, token_masked,
        group_size=group_size, offset=offset, separate_mc=False,
    )


def mean_pool_mc(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    g: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Vectorized masked/clean-separated block mean pooling."""

    group_size = _parameter(group_size, g, "g", 8)
    return _mean_pool_vectorized(
        q, k, v, key_valid_mask, token_masked,
        group_size=group_size, offset=offset, separate_mc=True,
    )


def _nystrom_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_landmarks: int | None = None,
    m: int | None = None,
    offset: int = 0,
    pinv_rcond: float = 1e-6,
) -> AttentionResult:
    """Nyström attention using contiguous segment-mean landmarks and a pinv."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    num_landmarks = _parameter(num_landmarks, m, "m", 64)
    if x.q.shape[1] != x.k.shape[1]:
        raise ValueError("Nyström segment landmarks require self-attention lengths")
    # The full-landmark endpoint is intentionally the dense implementation: it
    # is the identity endpoint and avoids avoidable pinv roundoff in §8 tests.
    if num_landmarks >= x.k.shape[1]:
        result = dense_attention(q, k, v, key_valid_mask, token_masked)
        return AttentionResult(result.output, result.flops, result.weights, {"method": "nystrom", "identity_endpoint": True})
    hq, length, d = x.q.shape
    output = torch.zeros((hq, length, d), dtype=x.v.dtype, device=x.q.device)
    weights = torch.zeros((hq, length, length), dtype=torch.float32, device=x.q.device)
    qk_flops = softmax_flops = av_flops = preprocessing = 0
    for qh in range(hq):
        kvh = int(x.head_map[qh])
        valid_idx = torch.nonzero(x.valid[kvh], as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            continue
        if offset:
            valid_idx = torch.roll(valid_idx, shifts=-offset)
        m = min(num_landmarks, int(valid_idx.numel()))
        segments = [part for part in torch.tensor_split(valid_idx, m) if part.numel()]
        q_land = torch.stack([x.q[qh, idx].mean(0) for idx in segments])
        k_land = torch.stack([x.k[kvh, idx].mean(0) for idx in segments])
        a = torch.softmax(_scaled_attention_scores(x.q[qh], k_land), dim=-1)
        b = torch.softmax(_scaled_attention_scores(q_land, k_land), dim=-1)
        c_logits = _scaled_attention_scores(q_land, x.k[kvh])
        c_keep = x.valid[kvh][None, :].expand(m, -1)
        c = _masked_softmax(c_logits, c_keep)
        approx = a @ torch.linalg.pinv(b, rtol=pinv_rcond) @ c
        approx = approx.clamp_min(0)
        row_sum = approx.sum(-1, keepdim=True)
        approx = torch.where(row_sum > 0, approx / row_sum.clamp_min(torch.finfo(approx.dtype).tiny), approx)
        output[qh] = _value_mix(approx, x.v[kvh])
        weights[qh] = approx
        valid_count = int(valid_idx.numel())
        qk_flops += 2 * d * (length * m + m * m + m * valid_count)
        softmax_flops += 5 * (length * m + m * m + m * valid_count)
        av_flops += 2 * d * length * valid_count
        preprocessing += 2 * d * valid_count + 4 * length * m * m + 8 * m**3
    flops = FlopCount(qk=qk_flops, softmax=softmax_flops, av=av_flops, preprocessing=preprocessing)
    return _finish(x, output, weights, flops, method="nystrom", num_landmarks=num_landmarks, offset=offset)


def _landmark_segments(
    valid: Tensor, num_landmarks: int, offset: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Map tokens to ``torch.tensor_split``-equivalent segments in batch."""

    counts = valid.sum(dim=-1, dtype=torch.long)
    landmark_counts = counts.clamp_max(num_landmarks)
    normal_rank = valid.to(torch.long).cumsum(dim=-1) - 1
    safe_counts = counts.clamp_min(1)
    shifts = torch.remainder(torch.full_like(counts, offset), safe_counts)
    rolled_rank = torch.remainder(normal_rank - shifts[:, None], safe_counts[:, None])

    quotient = torch.div(safe_counts, landmark_counts.clamp_min(1), rounding_mode="floor")
    remainder = torch.remainder(safe_counts, landmark_counts.clamp_min(1))
    large_region = remainder * (quotient + 1)
    in_large = rolled_rank < large_region[:, None]
    large_segment = torch.div(rolled_rank, (quotient + 1)[:, None], rounding_mode="floor")
    small_segment = remainder[:, None] + torch.div(
        (rolled_rank - large_region[:, None]).clamp_min(0), quotient.clamp_min(1)[:, None],
        rounding_mode="floor",
    )
    segments = torch.where(in_large, large_segment, small_segment)
    segments = torch.where(valid, segments, torch.zeros_like(segments))
    return segments.to(torch.long), counts, landmark_counts, rolled_rank


def nystrom(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_landmarks: int | None = None,
    m: int | None = None,
    offset: int = 0,
    pinv_rcond: float = 1e-6,
) -> AttentionResult:
    """Head-batched Nyström attention with vectorized segment landmarks."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    num_landmarks = _parameter(num_landmarks, m, "m", 64)
    if x.q.shape[1] != x.k.shape[1]:
        raise ValueError("Nyström segment landmarks require self-attention lengths")
    if num_landmarks >= x.k.shape[1]:
        result = dense_attention(q, k, v, key_valid_mask, token_masked)
        return AttentionResult(
            result.output, result.flops, result.weights,
            {"method": "nystrom", "identity_endpoint": True},
        )

    hq, length, d = x.q.shape
    mapped_valid = x.valid.index_select(0, x.head_map)
    mapped_k = x.k.index_select(0, x.head_map)
    mapped_v = x.v.index_select(0, x.head_map)
    segments, valid_counts, landmark_counts, rolled_rank = _landmark_segments(
        mapped_valid, num_landmarks, offset
    )
    positions = torch.arange(length, device=x.q.device)
    order_keys = torch.where(mapped_valid, rolled_rank, length + positions[None, :])
    compact_order = torch.argsort(order_keys, dim=-1, stable=True)
    ordered_segments = segments.gather(1, compact_order)
    ordered_valid = mapped_valid.gather(1, compact_order)
    ordered_q = x.q.gather(1, compact_order.unsqueeze(-1).expand(-1, -1, d))
    ordered_k = mapped_k.gather(1, compact_order.unsqueeze(-1).expand(-1, -1, d))
    scatter_index = ordered_segments.unsqueeze(-1).expand(-1, -1, d)
    valid_values = ordered_valid.unsqueeze(-1).to(x.q.dtype)

    q_sums = x.q.new_zeros((hq, num_landmarks, d))
    k_sums = x.k.new_zeros((hq, num_landmarks, d))
    q_sums.scatter_add_(1, scatter_index, ordered_q * valid_values)
    k_sums.scatter_add_(1, scatter_index, ordered_k * valid_values)
    segment_counts = x.q.new_zeros((hq, num_landmarks))
    segment_counts.scatter_add_(1, ordered_segments, ordered_valid.to(x.q.dtype))
    denominators = segment_counts.clamp_min(1).unsqueeze(-1)
    q_land = q_sums / denominators
    k_land = k_sums / denominators
    landmark_ids = torch.arange(num_landmarks, device=x.q.device)
    landmark_valid = landmark_ids[None, :] < landmark_counts[:, None]

    a_logits = _scaled_attention_scores(x.q, k_land)
    a = _masked_softmax(a_logits, landmark_valid[:, None, :].expand_as(a_logits))
    b_logits = _scaled_attention_scores(q_land, k_land)
    b_keep = landmark_valid[:, :, None] & landmark_valid[:, None, :]
    b = _masked_softmax(b_logits, b_keep)
    c_logits = _scaled_attention_scores(q_land, mapped_k)
    c_keep = landmark_valid[:, :, None] & mapped_valid[:, None, :]
    c = _masked_softmax(c_logits, c_keep)

    bridge = torch.bmm(a, torch.linalg.pinv(b, rtol=pinv_rcond))
    approx = torch.bmm(bridge, c).clamp_min(0)
    row_sum = approx.sum(-1, keepdim=True)
    approx = torch.where(
        row_sum > 0,
        approx / row_sum.clamp_min(torch.finfo(approx.dtype).tiny),
        approx,
    )
    output = _value_mix(approx, mapped_v)

    lm = landmark_counts
    qk_terms = length * lm + lm.square() + lm * valid_counts
    softmax_terms = qk_terms
    qk_flops = int((2 * d * qk_terms.sum()).item())
    softmax_flops = int((5 * softmax_terms.sum()).item())
    av_flops = int((2 * d * length * valid_counts.sum()).item())
    preprocessing = int(
        (2 * d * valid_counts + 4 * length * lm.square() + 8 * lm.pow(3)).sum().item()
    )
    flops = FlopCount(
        qk=qk_flops,
        softmax=softmax_flops,
        av=av_flops,
        preprocessing=preprocessing,
    )
    return _finish(
        x, output, approx, flops,
        method="nystrom", num_landmarks=num_landmarks, offset=offset,
    )


def _window_keep(length_q: int, length_k: int, width: int, offset: int, device: torch.device) -> Tensor:
    if width <= 0:
        raise ValueError("window width must be positive")
    if width >= length_k:
        return torch.ones((length_q, length_k), dtype=torch.bool, device=device)
    left = (width - 1) // 2
    right = width - left - 1
    qi = torch.arange(length_q, device=device)[:, None] + offset
    kj = torch.arange(length_k, device=device)[None, :]
    return (kj >= qi - left) & (kj <= qi + right)


def _apply_sparse(
    x: _Inputs,
    keep: Tensor,
    *,
    qk_interactions: int | None = None,
    selection: int = 0,
    preprocessing: int = 0,
    method: str,
    metadata: dict[str, Any] | None = None,
) -> AttentionResult:
    hq, _, d = x.q.shape
    if keep.ndim == 2:
        keep = keep.unsqueeze(0).expand(hq, -1, -1)
    valid = x.valid.index_select(0, x.head_map)[:, None, :]
    keep = keep & valid
    mapped_k = x.k.index_select(0, x.head_map)
    mapped_v = x.v.index_select(0, x.head_map)
    logits = _scaled_attention_scores(x.q, mapped_k)
    weights = _masked_softmax(logits, keep)
    output = _value_mix(weights, mapped_v)
    edges = int(keep.sum().item())
    full_valid = torch.equal(keep, valid.expand_as(keep))
    base = attention_flops(edges, d, scatter=0 if full_valid else edges)
    if qk_interactions is not None:
        base = FlopCount(qk=2 * d * qk_interactions, softmax=base.softmax, av=base.av)
    flops = base + FlopCount(selection=selection, preprocessing=preprocessing)
    return _finish(x, output, weights, flops, method=method, **(metadata or {}))


def _sliding_window_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    window_width: int | None = None,
    w: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Symmetric window where ``window_width`` is the retained total width."""

    window_width = _parameter(window_width, w, "w")
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    keep = _window_keep(x.q.shape[1], x.k.shape[1], window_width, offset, x.q.device)
    return _apply_sparse(x, keep, method="sliding_window", metadata={"window_width": window_width, "offset": offset})


def sliding_window(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    window_width: int | None = None,
    w: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Fully tensorized symmetric local-window attention."""

    return _sliding_window_reference(
        q, k, v, key_valid_mask, token_masked,
        window_width=window_width, w=w, offset=offset,
    )


def _routing_scores_reference(x: _Inputs, routing: RoutingMode) -> tuple[Tensor, int]:
    """Return candidate scores [Hq,Lq,Lk] and score-computation interactions."""

    if routing not in {"G-a", "G-b", "query_head", "kv_group"}:
        raise ValueError("routing must be G-a/query_head or G-b/kv_group")
    mode = "G-a" if routing in {"G-a", "query_head"} else "G-b"
    d = x.q.shape[-1]
    if mode == "G-a":
        mapped_k = x.k.index_select(0, x.head_map)
        scores = _scaled_attention_scores(x.q, mapped_k)
        return scores, _dense_interactions(x)
    scores = torch.empty(
        (x.q.shape[0], x.q.shape[1], x.k.shape[1]),
        dtype=torch.float32,
        device=x.q.device,
    )
    score_edges = 0
    for kvh in range(x.k.shape[0]):
        members = torch.nonzero(x.head_map == kvh, as_tuple=False).flatten()
        shared_q = x.q.index_select(0, members).mean(0)
        shared = _scaled_attention_scores(shared_q, x.k[kvh])
        scores[members] = shared
        score_edges += x.q.shape[1] * int(x.valid[kvh].sum().item())
    return scores, score_edges


def _topk_keep_reference(scores: Tensor, valid: Tensor, k: int) -> Tensor:
    if k <= 0:
        raise ValueError("k must be positive")
    hq, lq, lk = scores.shape
    keep = torch.zeros((hq, lq, lk), dtype=torch.bool, device=scores.device)
    for h in range(hq):
        candidates = torch.nonzero(valid[h], as_tuple=False).flatten()
        amount = min(k, int(candidates.numel()))
        if amount:
            chosen = torch.topk(scores[h, :, candidates], amount, dim=-1, sorted=False).indices
            keep[h].scatter_(1, candidates[chosen], True)
    return keep


def _topk_reference(
    q: Tensor,
    key: Tensor | None = None,
    v: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    top_k: int | None = None,
    k: int | Tensor | None = None,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """Oracle top-k; full candidate scoring is included in the FLOPs record."""

    key, k_alias = _key_and_k_alias(key, k)
    if v is None:
        raise ValueError("the value tensor is required")
    top_k = _parameter(top_k, k_alias, "k")
    x = _prepare(q, key, v, key_valid_mask, token_masked)
    valid = x.valid.index_select(0, x.head_map)
    if top_k >= x.k.shape[1]:
        return _apply_sparse(x, torch.ones((x.q.shape[1], x.k.shape[1]), dtype=torch.bool, device=x.q.device), method="topk", metadata={"top_k": top_k, "routing": routing})
    scores, scored_edges = _routing_scores_reference(x, routing)
    keep = _topk_keep_reference(scores, valid, top_k)
    comparisons = x.q.shape[0] * x.q.shape[1] * x.k.shape[1]
    if routing in {"G-a", "query_head"}:
        qk_edges = scored_edges
        selection = comparisons
    else:
        qk_edges = int(keep.sum().item())
        selection = 2 * x.q.shape[-1] * scored_edges + comparisons
    del scores
    return _apply_sparse(
        x, keep, qk_interactions=qk_edges, selection=selection,
        method="topk", metadata={"top_k": top_k, "offset": offset, "routing": routing},
    )


def _routing_scores(x: _Inputs, routing: RoutingMode) -> tuple[Tensor, int]:
    """Vectorized GQA routing scores for all query heads."""

    if routing not in {"G-a", "G-b", "query_head", "kv_group"}:
        raise ValueError("routing must be G-a/query_head or G-b/kv_group")
    d = x.q.shape[-1]
    if routing in {"G-a", "query_head"}:
        mapped_k = x.k.index_select(0, x.head_map)
        return _scaled_attention_scores(x.q, mapped_k), _dense_interactions(x)

    hkv = x.k.shape[0]
    members_per_group = x.q.shape[0] // hkv
    shared_q = x.q.reshape(hkv, members_per_group, x.q.shape[1], d).mean(dim=1)
    shared = _scaled_attention_scores(shared_q, x.k)
    scores = shared.repeat_interleave(members_per_group, dim=0)
    score_edges = int((x.q.shape[1] * x.valid.sum()).item())
    return scores, score_edges


def _topk_keep(scores: Tensor, valid: Tensor, k: int) -> Tensor:
    if k <= 0:
        raise ValueError("k must be positive")
    take = min(k, scores.shape[-1])
    candidate_scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    chosen = torch.topk(candidate_scores, take, dim=-1, sorted=False).indices
    chosen_valid = valid[:, None, :].expand_as(scores).gather(2, chosen)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(2, chosen, chosen_valid)
    return keep


def topk(
    q: Tensor,
    key: Tensor | None = None,
    v: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    top_k: int | None = None,
    k: int | Tensor | None = None,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """Vectorized oracle top-k with frozen pre-softmax ``-inf`` masking."""

    key, k_alias = _key_and_k_alias(key, k)
    if v is None:
        raise ValueError("the value tensor is required")
    top_k = _parameter(top_k, k_alias, "k")
    x = _prepare(q, key, v, key_valid_mask, token_masked)
    valid = x.valid.index_select(0, x.head_map)
    if top_k >= x.k.shape[1]:
        return _apply_sparse(
            x,
            torch.ones((x.q.shape[1], x.k.shape[1]), dtype=torch.bool, device=x.q.device),
            method="topk",
            metadata={"top_k": top_k, "routing": routing},
        )
    scores, scored_edges = _routing_scores(x, routing)
    keep = _topk_keep(scores, valid, top_k)
    comparisons = scores.numel()
    if routing in {"G-a", "query_head"}:
        qk_edges = scored_edges
        selection = comparisons
    else:
        qk_edges = int(keep.sum().item())
        selection = 2 * x.q.shape[-1] * scored_edges + comparisons
    return _apply_sparse(
        x,
        keep,
        qk_interactions=qk_edges,
        selection=selection,
        method="topk",
        metadata={"top_k": top_k, "offset": offset, "routing": routing},
    )


def block_sparse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    block_size: int,
    num_blocks: int | None = None,
    block_fraction: float | None = None,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """Diagnostic block sparsity selected by query-to-mean-block scores."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    block_ids = _block_ids(x.k.shape[1], block_size, offset)
    unique_blocks = list(dict.fromkeys(block_ids))
    total_blocks = len(unique_blocks)
    if num_blocks is None:
        if block_fraction is None or not 0 < block_fraction <= 1:
            raise ValueError("specify num_blocks or a fraction in (0,1]")
        num_blocks = max(1, ceil(block_fraction * total_blocks))
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    if num_blocks >= total_blocks:
        return _apply_sparse(
            x, torch.ones((x.q.shape[1], x.k.shape[1]), dtype=torch.bool, device=x.q.device),
            method="block_sparse", metadata={"block_size": block_size, "num_blocks": num_blocks},
        )
    hq, lq, d = x.q.shape
    keep = torch.zeros((hq, lq, x.k.shape[1]), dtype=torch.bool, device=x.q.device)
    preprocessing = selection = 0
    per_kv_blocks: list[list[Tensor]] = []
    per_kv_means: list[Tensor] = []
    for kvh in range(x.k.shape[0]):
        blocks = []
        for block in unique_blocks:
            idx = torch.tensor(
                [i for i, b in enumerate(block_ids) if b == block and bool(x.valid[kvh, i])],
                dtype=torch.long, device=x.q.device,
            )
            if idx.numel():
                blocks.append(idx)
        per_kv_blocks.append(blocks)
        per_kv_means.append(torch.stack([x.k[kvh, idx].mean(0) for idx in blocks]) if blocks else x.k.new_empty((0, d)))
        preprocessing += d * (sum(int(i.numel()) for i in blocks) + len(blocks))
    mode_a = routing in {"G-a", "query_head"}
    for kvh in range(x.k.shape[0]):
        members = torch.nonzero(x.head_map == kvh, as_tuple=False).flatten()
        blocks, means = per_kv_blocks[kvh], per_kv_means[kvh]
        if not blocks:
            continue
        route_queries = x.q.index_select(0, members) if mode_a else x.q.index_select(0, members).mean(0, keepdim=True)
        scores = route_queries @ means.T / sqrt(d)
        take = min(num_blocks, len(blocks))
        chosen = torch.topk(scores, take, dim=-1, sorted=False).indices
        for local_h, qh in enumerate(members.tolist()):
            source_h = local_h if mode_a else 0
            for row in range(lq):
                for block_idx in chosen[source_h, row].tolist():
                    keep[qh, row, per_kv_blocks[kvh][block_idx]] = True
        selection += scores.numel() * 2 * d + scores.numel()
    return _apply_sparse(
        x, keep, selection=selection, preprocessing=preprocessing,
        method="block_sparse",
        metadata={"block_size": block_size, "num_blocks": num_blocks, "offset": offset, "routing": routing},
    )


def column_sparse(
    q: Tensor,
    key: Tensor | None = None,
    v: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_columns: int | None = None,
    k: int | Tensor | None = None,
    refresh: bool = True,
    cached_indices: Tensor | None = None,
    refresh_period: int = 1,
    offset: int = 0,
    routing: RoutingMode = "G-b",
) -> AttentionResult:
    """Column sparse attention with an explicit refresh/cache interface."""

    key, k_alias = _key_and_k_alias(key, k)
    if v is None:
        raise ValueError("the value tensor is required")
    num_columns = _parameter(num_columns, k_alias, "k")
    x = _prepare(q, key, v, key_valid_mask, token_masked)
    if refresh_period <= 0:
        raise ValueError("refresh_period must be positive")
    hq, lq, d = x.q.shape
    valid = x.valid.index_select(0, x.head_map)
    selection = 0
    if refresh:
        scores, score_edges = _routing_scores(x, routing)
        global_scores = scores.mean(dim=1)
        chosen_rows = []
        for h in range(hq):
            candidates = torch.nonzero(valid[h], as_tuple=False).flatten()
            take = min(num_columns, int(candidates.numel()))
            idx = candidates[torch.topk(global_scores[h, candidates], take, sorted=False).indices] if take else candidates
            chosen_rows.append(idx)
        width = max((int(i.numel()) for i in chosen_rows), default=0)
        chosen = torch.full((hq, width), -1, dtype=torch.long, device=x.q.device)
        for h, idx in enumerate(chosen_rows):
            chosen[h, : idx.numel()] = idx
        selection = 2 * d * score_edges + global_scores.numel()
    else:
        if cached_indices is None:
            raise ValueError("cached_indices are required when refresh=False")
        chosen = torch.as_tensor(cached_indices, dtype=torch.long, device=x.q.device)
        if chosen.ndim == 1:
            chosen = chosen.unsqueeze(0).expand(hq, -1)
        if chosen.shape[0] == x.k.shape[0]:
            chosen = chosen.index_select(0, x.head_map)
        if chosen.shape[0] != hq:
            raise ValueError("cached indices need one row per query or KV head")
    keep = torch.zeros((hq, lq, x.k.shape[1]), dtype=torch.bool, device=x.q.device)
    for h in range(hq):
        idx = chosen[h]
        idx = idx[(idx >= 0) & (idx < x.k.shape[1])]
        idx = idx[valid[h, idx]]
        if offset and idx.numel():
            idx = (idx + offset) % x.k.shape[1]
            idx = idx[valid[h, idx]]
        keep[h, :, idx] = True
    result = _apply_sparse(
        x, keep, selection=selection, method="column_sparse",
        metadata={
            "num_columns": num_columns, "refresh": refresh,
            "refresh_period": refresh_period, "cached_indices": chosen.detach().clone(),
            "routing": routing,
        },
    )
    return result


@dataclass(frozen=True)
class HybridTopKState:
    """Cached far-field indices for a protocol-level hybrid refresh period."""

    selected_indices: Tensor
    window_width: int
    far_top_k: int
    query_length: int
    key_length: int
    query_heads: int
    kv_heads: int


def hybrid_topk(
    q: Tensor,
    key: Tensor | None = None,
    v: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    window_width: int | None = None,
    far_top_k: int | None = None,
    w: int | None = None,
    k: int | Tensor | None = None,
    offset: int = 0,
    routing: RoutingMode = "G-a",
    state: HybridTopKState | None = None,
    refresh: bool = True,
) -> AttentionResult:
    """Exact local window plus oracle top-k over the disjoint far field."""

    key, k_alias = _key_and_k_alias(key, k)
    if v is None:
        raise ValueError("the value tensor is required")
    window_width = _parameter(window_width, w, "w")
    far_top_k = _parameter(far_top_k, k_alias, "k")
    x = _prepare(q, key, v, key_valid_mask, token_masked)
    local = _window_keep(x.q.shape[1], x.k.shape[1], window_width, offset, x.q.device)
    if window_width >= x.k.shape[1]:
        return _apply_sparse(x, local, method="hybrid_topk", metadata={"window_width": window_width, "far_top_k": far_top_k})
    valid = x.valid.index_select(0, x.head_map)[:, None, :]
    far_valid = valid & ~local.unsqueeze(0)
    far_keep = torch.zeros_like(far_valid)
    if far_top_k <= 0:
        raise ValueError("far_top_k must be positive")
    compatible = state is not None and (
        state.window_width == window_width
        and state.far_top_k == far_top_k
        and state.query_length == x.q.shape[1]
        and state.key_length == x.k.shape[1]
        and state.query_heads == x.q.shape[0]
        and state.kv_heads == x.k.shape[0]
    )
    if state is not None and not compatible:
        raise ValueError("HybridTopKState is incompatible with this call")
    if not refresh:
        if state is None:
            raise ValueError("a compatible HybridTopKState is required between refreshes")
        indices = state.selected_indices.to(x.q.device)
        expected = (x.q.shape[0], x.q.shape[1], far_top_k)
        if tuple(indices.shape) != expected:
            raise ValueError("HybridTopKState selected indices have an invalid shape")
        in_bounds = (indices >= 0) & (indices < x.k.shape[1])
        safe = indices.clamp(0, max(0, x.k.shape[1] - 1))
        chosen_valid = in_bounds & far_valid.gather(2, safe)
        far_keep.scatter_(2, safe, chosen_valid)
        keep = local.unsqueeze(0) | far_keep
        return _apply_sparse(
            x,
            keep,
            method="hybrid_topk",
            metadata={
                "window_width": window_width,
                "far_top_k": far_top_k,
                "offset": offset,
                "routing": routing,
                "refreshed": False,
                "state": state,
            },
        )

    scores, score_edges = _routing_scores(x, routing)
    selected = torch.full(
        (x.q.shape[0], x.q.shape[1], far_top_k),
        -1,
        dtype=torch.long,
        device=x.q.device,
    )
    take = min(far_top_k, x.k.shape[1])
    candidate_scores = scores.masked_fill(~far_valid, -torch.inf)
    chosen = torch.topk(candidate_scores, take, dim=-1, sorted=False).indices
    chosen_valid = far_valid.gather(2, chosen)
    far_keep.scatter_(2, chosen, chosen_valid)
    selected[:, :, :take] = torch.where(
        chosen_valid, chosen, torch.full_like(chosen, -1)
    )
    keep = local.unsqueeze(0) | far_keep
    qk_edges = score_edges if routing in {"G-a", "query_head"} else int(keep.sum().item())
    selection = scores.numel()
    if routing in {"G-b", "kv_group"}:
        selection += 2 * x.q.shape[-1] * score_edges
    next_state = HybridTopKState(
        selected_indices=selected.detach().clone(),
        window_width=window_width,
        far_top_k=far_top_k,
        query_length=x.q.shape[1],
        key_length=x.k.shape[1],
        query_heads=x.q.shape[0],
        kv_heads=x.k.shape[0],
    )
    return _apply_sparse(
        x, keep, qk_interactions=qk_edges, selection=selection,
        method="hybrid_topk",
        metadata={
            "window_width": window_width,
            "far_top_k": far_top_k,
            "offset": offset,
            "routing": routing,
            "refreshed": True,
            "state": next_state,
            "selected_indices": selected.detach().clone(),
        },
    )


def _hybrid_pool_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    window_width: int | None = None,
    g: int | None = None,
    w: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Exact local keys plus non-overlapping pooled far-field components."""

    group_size = _parameter(group_size, g, "g")
    window_width = _parameter(window_width, w, "w")
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    if window_width >= x.k.shape[1]:
        return _apply_sparse(
            x, torch.ones((x.q.shape[1], x.k.shape[1]), dtype=torch.bool, device=x.q.device),
            method="hybrid_pool", metadata={"group_size": group_size, "window_width": window_width},
        )
    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    local_mask = _window_keep(lq, lk, window_width, offset, x.q.device)
    ids = _block_ids(lk, group_size, offset)
    output = torch.zeros((hq, lq, d), dtype=x.v.dtype, device=x.q.device)
    expanded = torch.zeros((hq, lq, lk), dtype=torch.float32, device=x.q.device)
    interactions = scatter = 0
    # Fixed K/V blocks are aggregated once per query head and step.  Query-row
    # loops below construct the exact disjoint local/far weights, but must not
    # multiply this segment-pooling cost by L.
    preprocessing = 0
    for qh in range(hq):
        kvh = int(x.head_map[qh])
        valid_members = [
            index for index in range(lk) if bool(x.valid[kvh, index])
        ]
        valid_blocks = {ids[index] for index in valid_members}
        preprocessing += 2 * d * (len(valid_members) + len(valid_blocks))
    for qh in range(hq):
        kvh = int(x.head_map[qh])
        for row in range(lq):
            local = torch.nonzero(local_mask[row] & x.valid[kvh], as_tuple=False).flatten()
            far_groups: dict[int, list[int]] = {}
            for j in range(lk):
                if bool(x.valid[kvh, j]) and not bool(local_mask[row, j]):
                    far_groups.setdefault(ids[j], []).append(j)
            components_k: list[Tensor] = [x.k[kvh, j] for j in local.tolist()]
            components_v: list[Tensor] = [x.v[kvh, j] for j in local.tolist()]
            component_idx: list[Tensor] = [torch.tensor([j], device=x.q.device) for j in local.tolist()]
            corrections = [0.0] * len(components_k)
            for members in far_groups.values():
                idx = torch.tensor(members, dtype=torch.long, device=x.q.device)
                components_k.append(x.k[kvh, idx].mean(0))
                components_v.append(x.v[kvh, idx].mean(0))
                component_idx.append(idx)
                corrections.append(log(len(members)))
            if not components_k:
                continue
            ck = torch.stack(components_k)
            cv = torch.stack(components_v)
            corr = torch.tensor(corrections, dtype=torch.float32, device=x.q.device)
            logits = _scaled_attention_scores(x.q[qh, row], ck) + corr
            probs = torch.softmax(logits, dim=-1)
            output[qh, row] = _value_mix(probs, cv)
            for z, idx in enumerate(component_idx):
                expanded[qh, row, idx] = probs[z] / idx.numel()
            interactions += len(components_k)
            scatter += sum(int(i.numel()) for i in component_idx)
    flops = attention_flops(interactions, d, scatter=scatter) + FlopCount(preprocessing=preprocessing)
    return _finish(
        x, output, expanded, flops, method="hybrid_pool",
        group_size=group_size, window_width=window_width, offset=offset,
    )


def hybrid_pool(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    group_size: int | None = None,
    window_width: int | None = None,
    g: int | None = None,
    w: int | None = None,
    offset: int = 0,
) -> AttentionResult:
    """Vectorized exact-window plus disjoint far-field segment pooling."""

    group_size = _parameter(group_size, g, "g")
    window_width = _parameter(window_width, w, "w")
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    if window_width >= x.k.shape[1]:
        return _apply_sparse(
            x,
            torch.ones((x.q.shape[1], x.k.shape[1]), dtype=torch.bool, device=x.q.device),
            method="hybrid_pool",
            metadata={"group_size": group_size, "window_width": window_width},
        )

    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    local_mask = _window_keep(lq, lk, window_width, offset, x.q.device)
    mapped_valid = x.valid.index_select(0, x.head_map)
    mapped_k = x.k.index_select(0, x.head_map)
    mapped_v = x.v.index_select(0, x.head_map)
    local_keep = local_mask[None, :, :] & mapped_valid[:, None, :]
    far_keep = ~local_mask[None, :, :] & mapped_valid[:, None, :]

    positions = torch.arange(lk, device=x.q.device)
    block_ids = torch.div(positions + offset, group_size, rounding_mode="floor")
    block_ids = (block_ids - block_ids[0]).to(torch.long)
    num_blocks = int(block_ids[-1].item()) + 1
    scatter_ids = block_ids[None, None, :].expand(hq, lq, lk)

    token_logits = _scaled_attention_scores(x.q, mapped_k)
    far_sums = torch.zeros(
        (hq, lq, num_blocks), dtype=torch.float32, device=x.q.device
    )
    far_sums.scatter_add_(2, scatter_ids, token_logits.masked_fill(~far_keep, 0))
    far_counts = torch.zeros_like(far_sums)
    far_counts.scatter_add_(2, scatter_ids, far_keep.to(torch.float32))
    far_nonempty = far_counts > 0
    far_logits = far_sums / far_counts.clamp_min(1) + far_counts.clamp_min(1).log()

    local_logits = token_logits.masked_fill(~local_keep, -torch.inf)
    del token_logits, far_sums
    far_logits = far_logits.masked_fill(~far_nonempty, -torch.inf)
    normalizer = torch.maximum(
        local_logits.amax(dim=-1, keepdim=True),
        far_logits.amax(dim=-1, keepdim=True),
    )
    safe_normalizer = torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))
    local_exp = torch.exp(local_logits - safe_normalizer).masked_fill(~local_keep, 0)
    far_exp = torch.exp(far_logits - safe_normalizer).masked_fill(~far_nonempty, 0)
    del local_logits, far_logits, safe_normalizer
    denominator = local_exp.sum(dim=-1, keepdim=True) + far_exp.sum(dim=-1, keepdim=True)
    denominator = denominator.clamp_min(torch.finfo(denominator.dtype).tiny)
    local_weights = local_exp / denominator
    far_weights = far_exp / denominator
    del local_exp, far_exp, denominator

    far_weights = far_weights / far_counts.clamp_min(1)
    expanded = local_weights + far_weights.gather(2, scatter_ids).masked_fill(~far_keep, 0)
    output = _value_mix(expanded, mapped_v)

    local_components = local_keep.sum()
    far_components = far_nonempty.sum()
    interactions = int((local_components + far_components).item())
    scatter = int((lq * mapped_valid.sum()).item())
    # K/V segment sums are reusable across all query rows.  ``far_nonempty``
    # still determines row-specific attention components, while its row-wise
    # union gives the fixed non-empty block set charged for aggregation.
    pooled_tokens = mapped_valid.sum()
    pooled_groups = far_nonempty.any(dim=1).sum()
    preprocessing = int((2 * d * (pooled_tokens + pooled_groups)).item())
    flops = attention_flops(interactions, d, scatter=scatter) + FlopCount(
        preprocessing=preprocessing
    )
    return _finish(
        x,
        output,
        expanded,
        flops,
        method="hybrid_pool",
        group_size=group_size,
        window_width=window_width,
        offset=offset,
    )


def _random_projection_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    rank: int | None = None,
    r: int | None = None,
    seed: int = 0,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """Training-free Linformer-style fixed random sequence projection."""

    rank = _parameter(rank, r, "r")
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    r = min(rank, lk)
    if routing not in {"G-a", "G-b", "query_head", "kv_group"}:
        raise ValueError("routing must be G-a/query_head or G-b/kv_group")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection_logits = torch.randn((x.k.shape[0], r, lk), generator=generator, dtype=torch.float32)
    projection_logits = projection_logits.to(device=x.k.device)
    projection_keep = x.valid[:, None, :].expand_as(projection_logits)
    projection = _masked_softmax(projection_logits, projection_keep)
    if offset:
        projection = torch.roll(projection, shifts=offset, dims=-1)
        # Rolling may move mass onto padding. Mask and renormalize again.
        projection = projection.masked_fill(~projection_keep, 0)
        denominator = projection.sum(-1, keepdim=True)
        projection = torch.where(
            denominator > 0,
            projection / denominator.clamp_min(torch.finfo(projection.dtype).tiny),
            projection,
        )
    projected_k = _value_mix(projection, x.k)
    projected_v = _value_mix(projection, x.v)
    pk = projected_k.index_select(0, x.head_map)
    pv = projected_v.index_select(0, x.head_map)
    logits = _scaled_attention_scores(x.q, pk)
    weights_r = torch.softmax(logits, dim=-1)
    output = _value_mix(weights_r, pv)
    weights = weights_r @ projection.index_select(0, x.head_map)
    interactions = hq * lq * r
    preprocessing = 4 * x.k.shape[0] * r * lk * d + 5 * int(projection_keep.sum().item())
    flops = attention_flops(interactions, d) + FlopCount(preprocessing=preprocessing)
    return _finish(
        x, output, weights, flops, method="random_projection",
        rank=r, seed=seed, offset=offset, routing=routing,
    )


def random_projection(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    rank: int | None = None,
    r: int | None = None,
    seed: int = 0,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """Already-vectorized random sequence projection (reference-preserving wrapper)."""

    return _random_projection_reference(
        q,
        k,
        v,
        key_valid_mask,
        token_masked,
        rank=rank,
        r=r,
        seed=seed,
        offset=offset,
        routing=routing,
    )


def random_sparse_null(
    q: Tensor,
    key: Tensor | None = None,
    v: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    retained_keys: int | None = None,
    k: int | Tensor | None = None,
    seed: int,
    offset: int = 0,
    routing: RoutingMode = "G-a",
) -> AttentionResult:
    """I-matched random sparse null, sampled only from valid key positions."""

    key, k_alias = _key_and_k_alias(key, k)
    if v is None:
        raise ValueError("the value tensor is required")
    retained_keys = _parameter(retained_keys, k_alias, "k")
    x = _prepare(q, key, v, key_valid_mask, token_masked)
    hq, lq, lk = x.q.shape[0], x.q.shape[1], x.k.shape[1]
    keep = torch.zeros((hq, lq, lk), dtype=torch.bool, device=x.q.device)
    # Generate one random-priority table per KV-head route and select its
    # lowest priorities.  This is distributionally the same uniform sampling
    # without replacement as a per-row randperm, but avoids tens of thousands
    # of Python/CPU randperm calls per layer at L=2048 (the five-seed W4 null
    # would otherwise be operationally infeasible).  Reproducibility is frozen
    # per originating tensor device and seed.
    generator = torch.Generator(device=x.q.device).manual_seed(seed)
    mode_a = routing in {"G-a", "query_head"}
    for kvh in range(x.k.shape[0]):
        members = torch.nonzero(x.head_map == kvh, as_tuple=False).flatten().tolist()
        candidates = torch.nonzero(x.valid[kvh], as_tuple=False).flatten()
        take = min(retained_keys, int(candidates.numel()))
        routes = len(members) if mode_a else 1
        if take == 0 or routes == 0:
            continue
        priorities = torch.rand(
            (routes, lq, candidates.numel()),
            generator=generator,
            device=x.q.device,
            dtype=torch.float32,
        )
        local = priorities.topk(take, dim=-1, largest=False, sorted=False).indices
        chosen = candidates[local]
        del priorities, local
        if offset and chosen.numel():
            chosen = (chosen + offset) % lk
        chosen_valid = x.valid[kvh, chosen]
        for route in range(routes):
            targets = [members[route]] if mode_a else members
            for qh in targets:
                keep[qh].scatter_(1, chosen[route], chosen_valid[route])
    selection = int(keep.sum().item())
    return _apply_sparse(
        x, keep, selection=selection, method="random_sparse_null",
        metadata={"retained_keys": retained_keys, "seed": seed, "offset": offset, "routing": routing},
    )


def uniform_null(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
) -> AttentionResult:
    """Uniform attention over valid keys."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    valid = x.valid.index_select(0, x.head_map)[:, None, :].expand(hq, lq, -1)
    counts = valid.sum(-1, keepdim=True)
    weights = torch.where(counts > 0, valid.to(x.q.dtype) / counts.clamp_min(1), torch.zeros_like(valid, dtype=x.q.dtype))
    output = _value_mix(weights, x.v.index_select(0, x.head_map))
    edges = int(valid.sum().item())
    flops = FlopCount(av=2 * d * edges, preprocessing=edges)
    return _finish(x, output, weights, flops, method="uniform_null")


def mean_pattern_null(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    pattern: Tensor | None = None,
) -> AttentionResult:
    """Use a query-independent per-head mean attention pattern."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    if pattern is None:
        dense_weights, _ = _dense_weights(x)
        base = dense_weights.mean(dim=1, keepdim=True)
        preprocessing = dense_weights.numel()
        interactions = _dense_interactions(x)
        base_flops = FlopCount(
            qk=2 * x.q.shape[-1] * interactions,
            softmax=5 * interactions,
        )
    else:
        base = torch.as_tensor(pattern, dtype=x.q.dtype, device=x.q.device)
        if base.ndim == 1:
            base = base[None, None, :]
        if base.ndim == 2:
            base = base[:, None, :]
        if base.shape[0] == x.k.shape[0]:
            base = base.index_select(0, x.head_map)
        if base.shape != (x.q.shape[0], 1, x.k.shape[1]):
            raise ValueError("pattern must be [H,L] or [H,1,L]")
        preprocessing = 0
        base_flops = FlopCount()
    valid = x.valid.index_select(0, x.head_map)[:, None, :]
    base = base.masked_fill(~valid, 0).clamp_min(0)
    denom = base.sum(-1, keepdim=True)
    base = torch.where(denom > 0, base / denom.clamp_min(torch.finfo(base.dtype).tiny), torch.zeros_like(base))
    weights = base.expand(-1, x.q.shape[1], -1)
    output = _value_mix(weights, x.v.index_select(0, x.head_map))
    av = 2 * x.q.shape[-1] * int((weights != 0).sum().item())
    flops = base_flops + FlopCount(av=av, preprocessing=preprocessing)
    return _finish(x, output, weights, flops, method="mean_pattern_null")


def position_shuffle_null(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    seed: int,
) -> AttentionResult:
    """Shuffle dense attention columns among valid positions before applying V."""

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    weights, _ = _dense_weights(x)
    shuffled = weights.clone()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for qh in range(x.q.shape[0]):
        kvh = int(x.head_map[qh])
        valid_idx = torch.nonzero(x.valid[kvh], as_tuple=False).flatten()
        perm = torch.randperm(valid_idx.numel(), generator=generator).to(x.q.device)
        shuffled[qh, :, valid_idx] = weights[qh, :, valid_idx[perm]]
    output = _value_mix(shuffled, x.v.index_select(0, x.head_map))
    base = attention_flops(_dense_interactions(x), x.q.shape[-1])
    permutation_items = x.valid.index_select(0, x.head_map).sum()
    flops = base + FlopCount(selection=int(permutation_items.item()))
    return _finish(x, output, shuffled, flops, method="position_shuffle_null", seed=seed)


def ba_att(*args: Any, **kwargs: Any) -> AttentionResult:
    """Lazy registry bridge to the faithful BA-Att implementation."""

    from .faithful import ba_att as implementation

    return implementation(*args, **kwargs)


def pulsecol(*args: Any, **kwargs: Any) -> AttentionResult:
    """Lazy registry bridge to the faithful PulseCol implementation."""

    from .faithful import pulsecol as implementation

    return implementation(*args, **kwargs)


APPROXIMATORS = {
    "dense": dense_attention,
    "mean_pool": mean_pool,
    "mean_pool_mc": mean_pool_mc,
    "nystrom": nystrom,
    "hybrid_pool": hybrid_pool,
    "random_projection": random_projection,
    "sliding_window": sliding_window,
    "topk": topk,
    "block_sparse": block_sparse,
    "column_sparse": column_sparse,
    "ba_att": ba_att,
    "pulsecol": pulsecol,
    "hybrid_topk": hybrid_topk,
    # null 族(E1-P の床、および F の感度分析で使用)。flops.py は以前からこれらの
    # 名前を知っていたが registry に無く、w4_eval の APPROXIMATORS 参照が KeyError に
    # なっていた(2026-08-27 の eval で null 900 件が全滅した原因)。
    "random_sparse_null": random_sparse_null,
    "uniform_null": uniform_null,
    "mean_pattern_null": mean_pattern_null,
    "position_shuffle_null": position_shuffle_null,
}
