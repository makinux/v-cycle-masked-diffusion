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


FAITHFUL_APPROXIMATORS: dict[str, Any] = {
    "ba_att": ba_att,
    "pulsecol": pulsecol,
}


__all__ = [
    "FAITHFUL_APPROXIMATORS",
    "PulseColState",
    "ba_att",
    "pulsecol",
    "pulsecol_refresh_steps",
]
