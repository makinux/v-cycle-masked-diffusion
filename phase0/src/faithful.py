"""Paper-faithful sparse-attention baselines for phase 0.

This module implements the mathematical algorithms in BA-Att
(arXiv:2605.19726v1, Algorithm 1) and PulseCol (arXiv:2605.20813v1,
Equations 5--8).  The implementations are deliberately written with ordinary
PyTorch operations so that their masks, state transitions, and FLOPs can be
tested on CPU.  They do not attempt to reproduce the papers' Triton kernels.

Both public functions use the same per-head interface and padding-safe
``-inf`` logit masking as :mod:`phase0.src.approximators`.  ``token_masked`` is
accepted for interface compatibility; neither paper makes masked/clean token
status part of its selection rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite, log2, sqrt
from typing import Any

import torch
from torch import Tensor

from .approximators import (
    AttentionResult,
    _apply_sparse,
    _dense_interactions,
    _dense_tensors,
    _finish,
    _prepare,
)
from .flops import FlopCount, attention_flops


def _stable_topk(scores: Tensor, amount: int) -> Tensor:
    """Return deterministic descending top-k indices (lower index wins ties)."""

    if amount < 0:
        raise ValueError("top-k amount must be nonnegative")
    if amount == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    return torch.argsort(scores, descending=True, stable=True)[:amount]


def _sort_permutation(scores: Tensor, window: int | None) -> Tensor:
    """Ascending stable norm order, globally or inside consecutive windows."""

    length = int(scores.numel())
    if window is None or window >= length:
        return torch.argsort(scores, stable=True)
    if window <= 0:
        raise ValueError("sort_window must be positive")
    chunks = []
    for start in range(0, length, window):
        local = torch.argsort(scores[start : start + window], stable=True)
        chunks.append(local + start)
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long, device=scores.device)


def _valid_key_permutation(k: Tensor, valid: Tensor, window: int | None) -> Tensor:
    """Sort valid keys by norm and append invalid positions unchanged.

    The papers do not discuss padding.  Keeping invalid positions out of block
    statistics makes padding neutral while retaining a full permutation for
    audit metadata.
    """

    valid_idx = torch.nonzero(valid, as_tuple=False).flatten()
    invalid_idx = torch.nonzero(~valid, as_tuple=False).flatten()
    if not valid_idx.numel():
        return invalid_idx
    norms = torch.linalg.vector_norm(k.index_select(0, valid_idx), dim=-1)
    local = _sort_permutation(norms, window)
    return torch.cat((valid_idx.index_select(0, local), invalid_idx))


def _chunks(indices: Tensor, size: int, *, limit: int | None = None) -> list[Tensor]:
    count = int(indices.numel()) if limit is None else limit
    return [indices[start : min(start + size, count)] for start in range(0, count, size)]


def _block_moments(values: Tensor, blocks: list[Tensor]) -> tuple[Tensor, Tensor]:
    if not blocks:
        d = values.shape[-1]
        return values.new_empty((0, d)), values.new_empty((0, d))
    means = torch.stack([values.index_select(0, idx).mean(0) for idx in blocks])
    # Eq. (14) writes Var as an expectation.  Use the population (1/n)
    # moment; unbiased sample variance would also produce NaN for size one.
    variances = torch.stack(
        [
            (values.index_select(0, idx) - means[block]).square().mean(0)
            for block, idx in enumerate(blocks)
        ]
    )
    return means, variances


def _sort_comparisons(length: int, window: int | None) -> int:
    """Deterministic comparison-count convention used by the phase-0 ledger."""

    if length <= 1:
        return 0
    if window is None or window >= length:
        return length * ceil(log2(length))
    return sum(n * ceil(log2(n)) for n in [
        min(window, length - start) for start in range(0, length, window)
    ] if n > 1)


def _moment_flops(blocks: list[Tensor], d: int) -> int:
    # Operational convention: mean (n adds + one scale), followed by residual,
    # square, reduction and scale.  The paper gives asymptotics, not constants.
    return sum(4 * int(idx.numel()) * d + 2 * d for idx in blocks)


def _ba_att_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    block_size: int,
    num_blocks: int | None = None,
    block_fraction: float | None = None,
    compensation_weight: float = 1.0,
    sort_window: int | None = None,
) -> AttentionResult:
    """BA-Att norm-rank attention with Eq. (14) covariance compensation.

    Queries and valid keys are stably sorted by non-decreasing L2 norm and
    partitioned into blocks of size ``block_size``.  For every query block the
    top ``num_blocks`` key blocks are selected by the compensated block logits,
    and exact token attention is evaluated only inside those block pairs.

    ``sort_window=None`` implements the global permutation in Equations (9--
    10).  A positive value implements Algorithm 1's otherwise unspecified
    "windowed sort" as independent sorting inside consecutive windows.
    """

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if sort_window is not None and sort_window <= 0:
        raise ValueError("sort_window must be positive")
    if not isfinite(float(compensation_weight)):
        raise ValueError("compensation_weight must be finite")
    if num_blocks is not None and block_fraction is not None:
        raise ValueError("specify num_blocks or block_fraction, not both")
    if num_blocks is None:
        if block_fraction is None or not 0 < block_fraction <= 1:
            raise ValueError("specify num_blocks or a block_fraction in (0, 1]")
    elif num_blocks <= 0:
        raise ValueError("num_blocks must be positive")

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    hkv, lk, _ = x.k.shape

    if num_blocks is None:
        # The paper defines the budget against the unpadded sequence length.
        num_blocks = max(1, ceil(float(block_fraction) * ceil(lk / block_size)))

    max_key_blocks = max(
        (ceil(int(x.valid[h].sum().item()) / block_size) for h in range(hkv)),
        default=0,
    )
    # The exact full-budget endpoint deliberately bypasses metadata work.  This
    # is the identity endpoint used by the W1 acceptance test and I-match.
    if num_blocks >= max_key_blocks:
        output, weights, _ = _dense_tensors(x)
        flops = attention_flops(_dense_interactions(x), d)
        next_state = BAAttState(
            query_permutations=torch.arange(lq, device=x.q.device).expand(hq, -1).clone(),
            key_permutations=torch.arange(lk, device=x.q.device).expand(hkv, -1).clone(),
            selected_blocks=torch.empty(
                (hq, ceil(lq / block_size), 0), dtype=torch.long, device=x.q.device
            ),
            block_size=block_size,
            num_blocks=num_blocks,
            query_length=lq,
            key_length=lk,
            query_heads=hq,
            kv_heads=hkv,
            identity_endpoint=True,
        )
        return _finish(
            x,
            output,
            weights,
            flops,
            method="ba_att",
            identity_endpoint=True,
            block_size=block_size,
            num_blocks=num_blocks,
            compensation_weight=float(compensation_weight),
            sort_window=sort_window,
            refreshed=True,
            state=next_state,
        )

    q_permutations = torch.stack(
        [_sort_permutation(torch.linalg.vector_norm(x.q[h], dim=-1), sort_window) for h in range(hq)]
    )
    k_permutations = torch.stack(
        [_valid_key_permutation(x.k[h], x.valid[h], sort_window) for h in range(hkv)]
    )

    q_blocks_by_head = [_chunks(q_permutations[h], block_size) for h in range(hq)]
    k_blocks_by_head = [
        _chunks(k_permutations[h], block_size, limit=int(x.valid[h].sum().item()))
        for h in range(hkv)
    ]
    max_key_blocks = max((len(blocks) for blocks in k_blocks_by_head), default=0)

    q_stats = [_block_moments(x.q[h], q_blocks_by_head[h]) for h in range(hq)]
    k_stats = [_block_moments(x.k[h], k_blocks_by_head[h]) for h in range(hkv)]
    max_query_blocks = max((len(blocks) for blocks in q_blocks_by_head), default=0)
    score_tensor = x.q.new_full((hq, max_query_blocks, max_key_blocks), -torch.inf)
    selected_tensor = torch.full(
        (hq, max_query_blocks, min(num_blocks, max_key_blocks)),
        -1,
        dtype=torch.long,
        device=x.q.device,
    )
    keep = torch.zeros((hq, lq, lk), dtype=torch.bool, device=x.q.device)
    selection_flops = 0

    for qh in range(hq):
        kvh = int(x.head_map[qh])
        q_means, q_vars = q_stats[qh]
        k_means, k_vars = k_stats[kvh]
        if not k_blocks_by_head[kvh]:
            continue
        baseline = q_means @ k_means.T / sqrt(d)
        # BA-Att Eq. (14), diagonal variance approximation.  Broadcasting gives
        # [query_block, key_block, feature] before reduction over feature.
        delta = (
            q_vars[:, None, :] * k_means[None, :, :].square()
            + k_vars[None, :, :] * q_means[:, None, :].square()
            + q_vars[:, None, :] * k_vars[None, :, :]
        ).sum(-1) / d
        compensated = baseline + float(compensation_weight) * delta
        score_tensor[qh, : compensated.shape[0], : compensated.shape[1]] = compensated

        take = min(num_blocks, compensated.shape[1])
        for qb, q_indices in enumerate(q_blocks_by_head[qh]):
            chosen = _stable_topk(compensated[qb], take)
            selected_tensor[qh, qb, :take] = chosen
            for key_block in chosen.tolist():
                k_indices = k_blocks_by_head[kvh][key_block]
                rows = q_indices[:, None].expand(-1, k_indices.numel())
                cols = k_indices[None, :].expand(q_indices.numel(), -1)
                keep[qh, rows, cols] = True

        pairs = len(q_blocks_by_head[qh]) * len(k_blocks_by_head[kvh])
        # Per block pair: 2d baseline dot, 8d Eq. (14), beta multiply/add,
        # five FLOPs per block-softmax item, and one top-k comparison item.
        selection_flops += pairs * (10 * d + 8)

    preprocessing = 0
    for qh, blocks in enumerate(q_blocks_by_head):
        preprocessing += 2 * d * lq + _sort_comparisons(lq, sort_window)
        preprocessing += _moment_flops(blocks, d)
    for kvh, blocks in enumerate(k_blocks_by_head):
        n_valid = int(x.valid[kvh].sum().item())
        preprocessing += 2 * d * n_valid + _sort_comparisons(n_valid, sort_window)
        preprocessing += _moment_flops(blocks, d)

    return _apply_sparse(
        x,
        keep,
        selection=selection_flops,
        preprocessing=preprocessing,
        method="ba_att",
        metadata={
            "block_size": block_size,
            "num_blocks": num_blocks,
            "compensation_weight": float(compensation_weight),
            "sort_window": sort_window,
            "query_permutations": q_permutations.detach().clone(),
            "key_permutations": k_permutations.detach().clone(),
            "block_scores": score_tensor.detach().clone(),
            "selected_blocks": selected_tensor.detach().clone(),
        },
    )


def _batched_window_argsort(scores: Tensor, window: int | None) -> Tensor:
    """Stable per-head argsort, optionally within fixed consecutive windows."""

    length = scores.shape[-1]
    if window is None or window >= length:
        return torch.argsort(scores, dim=-1, stable=True)
    padded_length = ceil(length / window) * window
    padded = scores.new_full((*scores.shape[:-1], padded_length), torch.inf)
    padded[..., :length] = scores
    chunks = padded.reshape(*scores.shape[:-1], padded_length // window, window)
    local = torch.argsort(chunks, dim=-1, stable=True)
    starts = torch.arange(0, padded_length, window, device=scores.device)
    local = local + starts.reshape(*([1] * (local.ndim - 2)), -1, 1)
    return local.flatten(-2)[..., :length]


def _batched_key_permutations(k: Tensor, valid: Tensor, window: int | None) -> Tensor:
    """Vectorized form of valid-norm-sort followed by unchanged padding."""

    valid_first = torch.argsort((~valid).to(torch.long), dim=-1, stable=True)
    compact_norms = torch.linalg.vector_norm(k, dim=-1).gather(1, valid_first)
    counts = valid.sum(dim=-1, dtype=torch.long)
    positions = torch.arange(k.shape[1], device=k.device)
    compact_norms = compact_norms.masked_fill(positions[None, :] >= counts[:, None], torch.inf)
    local = _batched_window_argsort(compact_norms, window)
    return valid_first.gather(1, local)


def _batched_block_moments(
    values: Tensor,
    permutations: Tensor,
    block_size: int,
    lengths: Tensor,
    num_blocks: int,
) -> tuple[Tensor, Tensor]:
    """Gather, pad and reduce all per-head blocks in one tensor program."""

    h, length, d = values.shape
    padded_length = num_blocks * block_size
    sorted_values = values.gather(1, permutations.unsqueeze(-1).expand(-1, -1, d))
    padded = values.new_zeros((h, padded_length, d))
    copy_length = min(length, padded_length)
    padded[:, :copy_length] = sorted_values[:, :copy_length]
    positions = torch.arange(padded_length, device=values.device)
    active = positions[None, :] < lengths[:, None]
    padded = padded.masked_fill(~active.unsqueeze(-1), 0)
    blocks = padded.reshape(h, num_blocks, block_size, d)
    block_active = active.reshape(h, num_blocks, block_size)
    counts = block_active.sum(dim=-1).clamp_min(1).to(values.dtype)
    means = blocks.sum(dim=2) / counts.unsqueeze(-1)
    residual = (blocks - means.unsqueeze(2)).masked_fill(~block_active.unsqueeze(-1), 0)
    variances = residual.square().sum(dim=2) / counts.unsqueeze(-1)
    return means, variances


def _sort_comparisons_tensor(lengths: Tensor, window: int | None) -> Tensor:
    """Vectorized ledger equivalent of :func:`_sort_comparisons`."""

    lengths = lengths.to(torch.long)

    def n_log_n(n: Tensor) -> Tensor:
        safe = n.clamp_min(1)
        value = n * torch.ceil(torch.log2(safe.to(torch.float64))).to(torch.long)
        return torch.where(n > 1, value, torch.zeros_like(value))

    if window is None:
        return n_log_n(lengths)
    full = torch.div(lengths, window, rounding_mode="floor")
    remainder = torch.remainder(lengths, window)
    window_tensor = torch.full_like(lengths, window)
    return full * n_log_n(window_tensor) + n_log_n(remainder)


@dataclass(frozen=True)
class BAAttState:
    """Cached BA-Att routing metadata between protocol refreshes."""

    query_permutations: Tensor
    key_permutations: Tensor
    selected_blocks: Tensor
    block_size: int
    num_blocks: int
    query_length: int
    key_length: int
    query_heads: int
    kv_heads: int
    identity_endpoint: bool = False


def ba_att(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    block_size: int,
    num_blocks: int | None = None,
    block_fraction: float | None = None,
    compensation_weight: float = 1.0,
    sort_window: int | None = None,
    state: BAAttState | None = None,
    refresh: bool = True,
) -> AttentionResult:
    """Head/block-batched BA-Att with the paper's frozen Eq. (14) rule."""

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if sort_window is not None and sort_window <= 0:
        raise ValueError("sort_window must be positive")
    if not isfinite(float(compensation_weight)):
        raise ValueError("compensation_weight must be finite")
    if num_blocks is not None and block_fraction is not None:
        raise ValueError("specify num_blocks or block_fraction, not both")
    if num_blocks is None:
        if block_fraction is None or not 0 < block_fraction <= 1:
            raise ValueError("specify num_blocks or a block_fraction in (0, 1]")
    elif num_blocks <= 0:
        raise ValueError("num_blocks must be positive")

    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    hkv, lk, _ = x.k.shape
    if num_blocks is None:
        num_blocks = max(1, ceil(float(block_fraction) * ceil(lk / block_size)))

    if state is not None:
        compatible = (
            state.block_size == block_size
            and state.num_blocks == num_blocks
            and state.query_length == lq
            and state.key_length == lk
            and state.query_heads == hq
            and state.kv_heads == hkv
        )
        if not compatible:
            raise ValueError("BAAttState is incompatible with this call")
    if not refresh:
        if state is None:
            raise ValueError("a compatible BAAttState is required between refreshes")
        if state.identity_endpoint:
            output, weights, _ = _dense_tensors(x)
            return _finish(
                x,
                output,
                weights,
                attention_flops(_dense_interactions(x), d),
                method="ba_att",
                identity_endpoint=True,
                refreshed=False,
                state=state,
            )

        query_blocks = ceil(lq / block_size)
        key_blocks = ceil(lk / block_size)
        q_permutations = state.query_permutations.to(x.q.device)
        k_permutations = state.key_permutations.to(x.q.device)
        selected_tensor = state.selected_blocks.to(x.q.device)
        if tuple(q_permutations.shape) != (hq, lq) or tuple(k_permutations.shape) != (hkv, lk):
            raise ValueError("BAAttState permutations have invalid shapes")
        if tuple(selected_tensor.shape[:2]) != (hq, query_blocks):
            raise ValueError("BAAttState selected blocks have an invalid shape")
        selected_block_mask = torch.zeros(
            (hq, query_blocks, key_blocks), dtype=torch.bool, device=x.q.device
        )
        selected_valid = (selected_tensor >= 0) & (selected_tensor < key_blocks)
        selected_block_mask.scatter_(
            2,
            selected_tensor.clamp(0, max(0, key_blocks - 1)),
            selected_valid,
        )
        sorted_q_blocks = torch.div(
            torch.arange(lq, device=x.q.device), block_size, rounding_mode="floor"
        ).expand(hq, -1)
        q_block_by_token = torch.empty_like(q_permutations)
        q_block_by_token.scatter_(1, q_permutations, sorted_q_blocks)
        sorted_k_blocks = torch.div(
            torch.arange(lk, device=x.q.device), block_size, rounding_mode="floor"
        ).clamp_max(key_blocks - 1).expand(hkv, -1)
        k_block_by_token = torch.empty_like(k_permutations)
        k_block_by_token.scatter_(1, k_permutations, sorted_k_blocks)
        selected_by_query = selected_block_mask.gather(
            1, q_block_by_token.unsqueeze(-1).expand(-1, -1, key_blocks)
        )
        mapped_k_blocks = k_block_by_token.index_select(0, x.head_map)
        keep = selected_by_query.gather(
            2, mapped_k_blocks[:, None, :].expand(hq, lq, lk)
        )
        keep &= x.valid.index_select(0, x.head_map)[:, None, :]
        return _apply_sparse(
            x,
            keep,
            method="ba_att",
            metadata={
                "block_size": block_size,
                "num_blocks": num_blocks,
                "refreshed": False,
                "state": state,
                "selected_blocks": selected_tensor,
            },
        )

    valid_counts = x.valid.sum(dim=-1, dtype=torch.long)
    key_block_counts = torch.div(
        valid_counts + block_size - 1, block_size, rounding_mode="floor"
    )
    max_key_blocks = int(key_block_counts.max().item()) if hkv else 0
    if num_blocks >= max_key_blocks:
        output, weights, _ = _dense_tensors(x)
        flops = attention_flops(_dense_interactions(x), d)
        return _finish(
            x,
            output,
            weights,
            flops,
            method="ba_att",
            identity_endpoint=True,
            block_size=block_size,
            num_blocks=num_blocks,
            compensation_weight=float(compensation_weight),
            sort_window=sort_window,
        )

    query_blocks = ceil(lq / block_size)
    q_norms = torch.linalg.vector_norm(x.q, dim=-1)
    q_permutations = _batched_window_argsort(q_norms, sort_window)
    k_permutations = _batched_key_permutations(x.k, x.valid, sort_window)
    q_lengths = torch.full((hq,), lq, dtype=torch.long, device=x.q.device)
    q_means, q_vars = _batched_block_moments(
        x.q, q_permutations, block_size, q_lengths, query_blocks
    )
    k_means, k_vars = _batched_block_moments(
        x.k, k_permutations, block_size, valid_counts, max_key_blocks
    )
    mapped_k_means = k_means.index_select(0, x.head_map)
    mapped_k_vars = k_vars.index_select(0, x.head_map)

    baseline = torch.bmm(q_means, mapped_k_means.transpose(1, 2)) / sqrt(d)
    delta = (
        torch.bmm(q_vars, mapped_k_means.square().transpose(1, 2))
        + torch.bmm(q_means.square(), mapped_k_vars.transpose(1, 2))
        + torch.bmm(q_vars, mapped_k_vars.transpose(1, 2))
    ) / d
    score_tensor = baseline + float(compensation_weight) * delta
    mapped_key_block_counts = key_block_counts.index_select(0, x.head_map)
    key_block_ids = torch.arange(max_key_blocks, device=x.q.device)
    block_valid = key_block_ids[None, :] < mapped_key_block_counts[:, None]
    score_tensor = score_tensor.masked_fill(~block_valid[:, None, :], -torch.inf)

    selected_width = min(num_blocks, max_key_blocks)
    chosen = torch.argsort(
        score_tensor, dim=-1, descending=True, stable=True
    )[:, :, :selected_width]
    chosen_valid = block_valid[:, None, :].expand_as(score_tensor).gather(2, chosen)
    selected_tensor = torch.where(chosen_valid, chosen, torch.full_like(chosen, -1))
    selected_block_mask = torch.zeros_like(score_tensor, dtype=torch.bool)
    selected_block_mask.scatter_(2, chosen, chosen_valid)

    sorted_q_blocks = torch.div(
        torch.arange(lq, device=x.q.device), block_size, rounding_mode="floor"
    ).expand(hq, -1)
    q_block_by_token = torch.empty_like(q_permutations)
    q_block_by_token.scatter_(1, q_permutations, sorted_q_blocks)
    sorted_k_blocks = torch.div(
        torch.arange(lk, device=x.q.device), block_size, rounding_mode="floor"
    ).clamp_max(max_key_blocks - 1).expand(hkv, -1)
    k_block_by_token = torch.empty_like(k_permutations)
    k_block_by_token.scatter_(1, k_permutations, sorted_k_blocks)
    selected_by_query = selected_block_mask.gather(
        1, q_block_by_token.unsqueeze(-1).expand(-1, -1, max_key_blocks)
    )
    mapped_k_blocks = k_block_by_token.index_select(0, x.head_map)
    keep = selected_by_query.gather(
        2, mapped_k_blocks[:, None, :].expand(hq, lq, lk)
    )
    keep = keep & x.valid.index_select(0, x.head_map)[:, None, :]

    pairs = query_blocks * mapped_key_block_counts.sum()
    selection_flops = int((pairs * (10 * d + 8)).item())
    q_sort = _sort_comparisons_tensor(q_lengths, sort_window).sum()
    k_sort = _sort_comparisons_tensor(valid_counts, sort_window).sum()
    preprocessing = int((
        hq * (6 * d * lq + 2 * d * query_blocks)
        + q_sort
        + 6 * d * valid_counts.sum()
        + 2 * d * key_block_counts.sum()
        + k_sort
    ).item())
    next_state = BAAttState(
        query_permutations=q_permutations.detach().clone(),
        key_permutations=k_permutations.detach().clone(),
        selected_blocks=selected_tensor.detach().clone(),
        block_size=block_size,
        num_blocks=num_blocks,
        query_length=lq,
        key_length=lk,
        query_heads=hq,
        kv_heads=hkv,
    )
    return _apply_sparse(
        x,
        keep,
        selection=selection_flops,
        preprocessing=preprocessing,
        method="ba_att",
        metadata={
            "block_size": block_size,
            "num_blocks": num_blocks,
            "compensation_weight": float(compensation_weight),
            "sort_window": sort_window,
            "query_permutations": q_permutations.detach().clone(),
            "key_permutations": k_permutations.detach().clone(),
            "block_scores": score_tensor.detach().clone(),
            "selected_blocks": selected_tensor.detach().clone(),
            "refreshed": True,
            "state": next_state,
        },
    )


@dataclass(frozen=True)
class PulseColState:
    """Reusable per-head, per-query-group PulseCol column indices."""

    selected_indices: Tensor
    last_refresh_step: int
    refresh_steps: tuple[int, ...]
    refresh_window_length: int
    total_steps: int
    num_columns: int
    query_group_size: int
    query_length: int
    key_length: int
    query_heads: int
    kv_heads: int


def pulsecol_refresh_steps(
    total_steps: int,
    refresh_window_ratio: float,
    refresh_budget: int,
) -> tuple[int, ...]:
    """Return PulseCol's official one-indexed uniform refresh set (Eq. 8)."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 < refresh_window_ratio <= 1:
        raise ValueError("refresh_window_ratio must be in (0, 1]")
    if refresh_budget <= 0:
        raise ValueError("refresh_budget must be positive")
    window = floor(refresh_window_ratio * total_steps)
    if window < 1:
        raise ValueError("refresh window must contain at least one step")
    if refresh_budget > window:
        raise ValueError("refresh_budget cannot exceed the refresh-window length")
    if refresh_budget == 1:
        return (1,)
    return tuple(
        1 + floor((r - 1) * (window - 1) / (refresh_budget - 1))
        for r in range(1, refresh_budget + 1)
    )


def _pulsecol_state_compatible(
    state: PulseColState,
    *,
    refresh_steps: tuple[int, ...],
    refresh_window_length: int,
    total_steps: int,
    num_columns: int,
    query_group_size: int,
    query_length: int,
    key_length: int,
    query_heads: int,
    kv_heads: int,
) -> bool:
    return (
        state.refresh_steps == refresh_steps
        and state.refresh_window_length == refresh_window_length
        and state.total_steps == total_steps
        and state.num_columns == num_columns
        and state.query_group_size == query_group_size
        and state.query_length == query_length
        and state.key_length == key_length
        and state.query_heads == query_heads
        and state.kv_heads == kv_heads
    )


def _pulsecol_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_columns: int,
    query_group_size: int = 32,
    step: int = 1,
    total_steps: int = 128,
    refresh_window_ratio: float = 0.30,
    refresh_budget: int = 16,
    state: PulseColState | None = None,
) -> AttentionResult:
    """PulseCol group-wise column attention with official periodic refresh.

    Steps are one-indexed as in the paper.  A refresh step evaluates full
    attention, averages its probability mass over each consecutive query
    group, selects the top columns, and returns a new :class:`PulseColState`.
    Other steps apply exact softmax attention only to the cached columns.
    """

    if num_columns <= 0:
        raise ValueError("num_columns must be positive")
    if query_group_size <= 0:
        raise ValueError("query_group_size must be positive")
    if not 1 <= step <= total_steps:
        raise ValueError("step must be in [1, total_steps]")

    refresh_steps = pulsecol_refresh_steps(total_steps, refresh_window_ratio, refresh_budget)
    refresh_window_length = floor(refresh_window_ratio * total_steps)
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    groups = [(start, min(start + query_group_size, lq)) for start in range(0, lq, query_group_size)]
    compatible = state is not None and _pulsecol_state_compatible(
        state,
        refresh_steps=refresh_steps,
        refresh_window_length=refresh_window_length,
        total_steps=total_steps,
        num_columns=num_columns,
        query_group_size=query_group_size,
        query_length=lq,
        key_length=lk,
        query_heads=hq,
        kv_heads=x.k.shape[0],
    )
    if state is not None and not compatible:
        raise ValueError("PulseColState is incompatible with this call")

    refreshed = step in refresh_steps
    if refreshed:
        dense_output, dense_weights, _ = _dense_tensors(x)
        selected = torch.full(
            (hq, len(groups), num_columns), -1, dtype=torch.long, device=x.q.device
        )
        column_scores = x.q.new_full((hq, len(groups), lk), -torch.inf)
        selection_flops = 0
        valid_by_q_head = x.valid.index_select(0, x.head_map)
        for qh in range(hq):
            candidates = torch.nonzero(valid_by_q_head[qh], as_tuple=False).flatten()
            take = min(num_columns, int(candidates.numel()))
            for group, (start, end) in enumerate(groups):
                if candidates.numel():
                    scores = dense_weights[qh, start:end].mean(dim=0)
                    column_scores[qh, group, candidates] = scores.index_select(0, candidates)
                    local = _stable_topk(scores.index_select(0, candidates), take)
                    selected[qh, group, :take] = candidates.index_select(0, local)
                    # Group aggregation (one add/read per probability and one
                    # division) plus one comparison item per candidate.
                    selection_flops += int(candidates.numel()) * ((end - start) + 2)

        next_state = PulseColState(
            selected_indices=selected.detach().clone(),
            last_refresh_step=step,
            refresh_steps=refresh_steps,
            refresh_window_length=refresh_window_length,
            total_steps=total_steps,
            num_columns=num_columns,
            query_group_size=query_group_size,
            query_length=lq,
            key_length=lk,
            query_heads=hq,
            kv_heads=x.k.shape[0],
        )
        flops = attention_flops(_dense_interactions(x), d) + FlopCount(selection=selection_flops)
        return _finish(
            x,
            dense_output,
            dense_weights,
            flops,
            method="pulsecol",
            refreshed=True,
            state=next_state,
            selected_indices=selected.detach().clone(),
            column_scores=column_scores.detach().clone(),
            refresh_steps=refresh_steps,
        )

    if state is None:
        raise ValueError("a compatible PulseColState is required on non-refresh steps")

    indices = state.selected_indices.to(device=x.q.device, dtype=torch.long)
    expected = (hq, len(groups), num_columns)
    if tuple(indices.shape) != expected:
        raise ValueError("PulseColState selected_indices have an invalid shape")
    valid_by_q_head = x.valid.index_select(0, x.head_map)
    keep = torch.zeros((hq, lq, lk), dtype=torch.bool, device=x.q.device)
    for qh in range(hq):
        for group, (start, end) in enumerate(groups):
            chosen = indices[qh, group]
            chosen = chosen[(chosen >= 0) & (chosen < lk)]
            chosen = chosen[valid_by_q_head[qh, chosen]]
            if chosen.numel():
                rows = torch.arange(start, end, device=x.q.device)[:, None].expand(-1, chosen.numel())
                cols = chosen[None, :].expand(end - start, -1)
                keep[qh, rows, cols] = True

    return _apply_sparse(
        x,
        keep,
        method="pulsecol",
        metadata={
            "refreshed": False,
            "state": state,
            "selected_indices": state.selected_indices,
            "refresh_steps": refresh_steps,
        },
    )


def pulsecol(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    key_valid_mask: Tensor | None = None,
    token_masked: Tensor | None = None,
    *,
    num_columns: int,
    query_group_size: int = 32,
    step: int = 1,
    total_steps: int = 128,
    refresh_window_ratio: float = 0.30,
    refresh_budget: int = 16,
    state: PulseColState | None = None,
) -> AttentionResult:
    """Vectorized PulseCol refresh selection and cached-column expansion."""

    if num_columns <= 0:
        raise ValueError("num_columns must be positive")
    if query_group_size <= 0:
        raise ValueError("query_group_size must be positive")
    if not 1 <= step <= total_steps:
        raise ValueError("step must be in [1, total_steps]")

    refresh_steps = pulsecol_refresh_steps(total_steps, refresh_window_ratio, refresh_budget)
    refresh_window_length = floor(refresh_window_ratio * total_steps)
    x = _prepare(q, k, v, key_valid_mask, token_masked)
    hq, lq, d = x.q.shape
    lk = x.k.shape[1]
    num_groups = ceil(lq / query_group_size)
    compatible = state is not None and _pulsecol_state_compatible(
        state,
        refresh_steps=refresh_steps,
        refresh_window_length=refresh_window_length,
        total_steps=total_steps,
        num_columns=num_columns,
        query_group_size=query_group_size,
        query_length=lq,
        key_length=lk,
        query_heads=hq,
        kv_heads=x.k.shape[0],
    )
    if state is not None and not compatible:
        raise ValueError("PulseColState is incompatible with this call")

    refreshed = step in refresh_steps
    if refreshed:
        dense_output, dense_weights, _ = _dense_tensors(x)
        padded_length = num_groups * query_group_size
        padded = dense_weights.new_zeros((hq, padded_length, lk))
        padded[:, :lq] = dense_weights
        group_sums = padded.reshape(hq, num_groups, query_group_size, lk).sum(dim=2)
        group_lengths = (
            lq - torch.arange(num_groups, device=x.q.device) * query_group_size
        ).clamp(max=query_group_size)
        group_scores = group_sums / group_lengths.to(x.q.dtype)[None, :, None]

        valid_by_q_head = x.valid.index_select(0, x.head_map)
        column_scores = group_scores.masked_fill(~valid_by_q_head[:, None, :], -torch.inf)
        take = min(num_columns, lk)
        ranked = torch.argsort(
            column_scores, dim=-1, descending=True, stable=True
        )[:, :, :take]
        ranked_valid = valid_by_q_head[:, None, :].expand_as(column_scores).gather(2, ranked)
        selected = torch.full(
            (hq, num_groups, num_columns), -1, dtype=torch.long, device=x.q.device
        )
        selected[:, :, :take] = torch.where(
            ranked_valid, ranked, torch.full_like(ranked, -1)
        )
        valid_counts = valid_by_q_head.sum(dim=-1, dtype=torch.long)
        selection_flops = int(
            (valid_counts * (lq + 2 * num_groups)).sum().item()
        )
        next_state = PulseColState(
            selected_indices=selected.detach().clone(),
            last_refresh_step=step,
            refresh_steps=refresh_steps,
            refresh_window_length=refresh_window_length,
            total_steps=total_steps,
            num_columns=num_columns,
            query_group_size=query_group_size,
            query_length=lq,
            key_length=lk,
            query_heads=hq,
            kv_heads=x.k.shape[0],
        )
        flops = attention_flops(_dense_interactions(x), d) + FlopCount(
            selection=selection_flops
        )
        return _finish(
            x,
            dense_output,
            dense_weights,
            flops,
            method="pulsecol",
            refreshed=True,
            state=next_state,
            selected_indices=selected.detach().clone(),
            column_scores=column_scores.detach().clone(),
            refresh_steps=refresh_steps,
        )

    if state is None:
        raise ValueError("a compatible PulseColState is required on non-refresh steps")
    indices = state.selected_indices.to(device=x.q.device, dtype=torch.long)
    expected = (hq, num_groups, num_columns)
    if tuple(indices.shape) != expected:
        raise ValueError("PulseColState selected_indices have an invalid shape")

    valid_by_q_head = x.valid.index_select(0, x.head_map)
    in_bounds = (indices >= 0) & (indices < lk)
    safe_indices = indices.clamp(0, max(lk - 1, 0))
    selected_valid = in_bounds & valid_by_q_head[:, None, :].expand(
        hq, num_groups, lk
    ).gather(2, safe_indices)
    group_hits = torch.zeros((hq, num_groups, lk), dtype=torch.long, device=x.q.device)
    group_hits.scatter_add_(2, safe_indices, selected_valid.to(torch.long))
    keep = (group_hits > 0).repeat_interleave(query_group_size, dim=1)[:, :lq]
    return _apply_sparse(
        x,
        keep,
        method="pulsecol",
        metadata={
            "refreshed": False,
            "state": state,
            "selected_indices": state.selected_indices,
            "refresh_steps": refresh_steps,
        },
    )


FAITHFUL_APPROXIMATORS: dict[str, Any] = {
    "ba_att": ba_att,
    "pulsecol": pulsecol,
}


__all__ = [
    "BAAttState",
    "FAITHFUL_APPROXIMATORS",
    "PulseColState",
    "ba_att",
    "pulsecol",
    "pulsecol_refresh_steps",
]
