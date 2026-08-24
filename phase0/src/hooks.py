"""Attention replacement contracts used by the real adapters.

Concrete LLaDA, Dream, and SMDM model adapters live in :mod:`phase0.src.adapters`
so importing this light-weight contract never imports transformers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Collection

import torch
from torch import Tensor

from .approximators import AttentionResult


@dataclass(frozen=True)
class HookContext:
    layer: int
    query_head: int
    kv_head: int
    mask_ratio: float
    step: int | None = None


@dataclass(frozen=True)
class BatchedHookContext:
    """Per-layer metadata broadcastable to the ``[B, Hq]`` head batch.

    ``query_head``, ``kv_head``, ``mask_ratio``, and (when present) ``step``
    may be scalars or tensors broadcastable to ``[B, Hq]``.  Adapters provide
    full ``[B, Hq]`` tensors; accepting broadcastable values keeps direct use
    in custom integrations convenient.
    """

    layer: int
    query_head: Tensor | int
    kv_head: Tensor | int
    mask_ratio: Tensor | float
    step: Tensor | int | None = None


class AttentionReplacementHook(ABC):
    """Replace attention for selected layers, heads, and a mask-ratio band."""

    def __init__(
        self,
        *,
        layers: Collection[int] | None = None,
        heads: Collection[int] | None = None,
        mask_ratio_band: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        low, high = mask_ratio_band
        if not 0 <= low <= high <= 1:
            raise ValueError("mask_ratio_band must lie in [0,1]")
        self.layers = None if layers is None else frozenset(layers)
        self.heads = None if heads is None else frozenset(heads)
        self.mask_ratio_band = (low, high)

    def should_replace(self, context: HookContext) -> bool:
        return (
            (self.layers is None or context.layer in self.layers)
            and (self.heads is None or context.query_head in self.heads)
            and self.mask_ratio_band[0] <= context.mask_ratio <= self.mask_ratio_band[1]
        )

    def apply(
        self,
        dense_output: Tensor,
        context: HookContext,
        *,
        q: Tensor | None = None,
        k: Tensor | None = None,
        v: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
        token_masked: Tensor | None = None,
    ) -> Tensor:
        if not self.should_replace(context):
            return dense_output
        return self.replace(
            dense_output, context, q=q, k=k, v=v,
            key_valid_mask=key_valid_mask, token_masked=token_masked,
        )

    @staticmethod
    def _metadata_tensor(
        value: Tensor | int | float,
        shape: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.ndim == 1 and tensor.shape[0] == shape[1]:
            tensor = tensor.unsqueeze(0)
        try:
            return torch.broadcast_to(tensor, shape)
        except RuntimeError as error:
            raise ValueError(f"batched context {name} must broadcast to [B,H]") from error

    def _batched_metadata(
        self,
        context: BatchedHookContext,
        shape: tuple[int, int],
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        query_head = self._metadata_tensor(
            context.query_head, shape, device=device, dtype=torch.long, name="query_head"
        )
        kv_head = self._metadata_tensor(
            context.kv_head, shape, device=device, dtype=torch.long, name="kv_head"
        )
        mask_ratio = self._metadata_tensor(
            context.mask_ratio, shape, device=device, dtype=torch.float32, name="mask_ratio"
        )
        step = None
        if context.step is not None:
            step = self._metadata_tensor(
                context.step, shape, device=device, dtype=torch.long, name="step"
            )
        return query_head, kv_head, mask_ratio, step

    @staticmethod
    def _head_input(
        value: Tensor | None,
        batch_index: int,
        head_index: int,
        *,
        batch: int,
        heads: int,
    ) -> Tensor | None:
        if value is None:
            return None
        if value.ndim == 1:
            return value
        if value.ndim == 2:
            if value.shape[0] == batch:
                return value[batch_index]
            if value.shape[0] == heads:
                return value[head_index]
            return value
        if value.shape[0] != batch:
            raise ValueError("batched attention metadata must have leading batch dimension B")
        row = value[batch_index]
        if row.ndim >= 2 and row.shape[0] == heads:
            return row[head_index]
        return row

    @staticmethod
    def _batch_input(value: Tensor | None, batch_index: int, *, batch: int) -> Tensor | None:
        if value is None:
            return None
        if value.ndim >= 2 and value.shape[0] == batch:
            return value[batch_index]
        return value

    def apply_batched(
        self,
        dense_output: Tensor,
        context: BatchedHookContext,
        *,
        q: Tensor | None = None,
        k: Tensor | None = None,
        v: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
        token_masked: Tensor | None = None,
    ) -> Tensor:
        """Apply a hook to one layer's complete ``[B,Hq,L,D]`` output.

        The base implementation deliberately falls back to the legacy
        per-head :meth:`apply` contract.  Existing custom hooks therefore keep
        working unchanged; implementations that support head batches can
        override this method to avoid the Python loop.
        """

        if dense_output.ndim != 4:
            raise ValueError("batched attention output must be [B,H,L,D]")
        batch, heads = dense_output.shape[:2]
        shape = (batch, heads)
        query_heads, kv_heads, mask_ratios, steps = self._batched_metadata(
            context, shape, dense_output.device
        )
        if q is not None and q.shape[:2] != shape:
            raise ValueError("batched Q must have shape [B,Hq,L,D]")
        if (k is None) != (v is None):
            raise ValueError("batched K and V must either both be present or both be absent")
        if k is not None and (k.ndim != 4 or v is None or v.shape != k.shape or k.shape[0] != batch):
            raise ValueError("batched K/V must share shape [B,Hkv,L,D]")

        output = dense_output.clone()
        kv_count = heads if k is None else k.shape[1]
        for batch_index in range(batch):
            for head_index in range(heads):
                kv_head = int(kv_heads[batch_index, head_index].item())
                if not 0 <= kv_head < kv_count:
                    raise ValueError("batched context kv_head is outside the K/V head range")
                scalar_context = HookContext(
                    layer=context.layer,
                    query_head=int(query_heads[batch_index, head_index].item()),
                    kv_head=kv_head,
                    mask_ratio=float(mask_ratios[batch_index, head_index].item()),
                    step=(
                        None
                        if steps is None
                        else int(steps[batch_index, head_index].item())
                    ),
                )
                output[batch_index, head_index] = self.apply(
                    dense_output[batch_index, head_index],
                    scalar_context,
                    q=None if q is None else q[batch_index, head_index],
                    k=None if k is None else k[batch_index, kv_head],
                    v=None if v is None else v[batch_index, kv_head],
                    key_valid_mask=self._head_input(
                        key_valid_mask,
                        batch_index,
                        kv_head,
                        batch=batch,
                        heads=kv_count,
                    ),
                    token_masked=self._head_input(
                        token_masked,
                        batch_index,
                        kv_head,
                        batch=batch,
                        heads=kv_count,
                    ),
                )
        return output

    @abstractmethod
    def replace(self, dense_output: Tensor, context: HookContext, **attention_inputs: Any) -> Tensor:
        """Return replacement output for one selected attention head."""


class NoOpAttentionHook(AttentionReplacementHook):
    """Identity hook used to prove that hook plumbing is transparent."""

    def replace(self, dense_output: Tensor, context: HookContext, **attention_inputs: Any) -> Tensor:
        return dense_output


class FunctionalAttentionHook(AttentionReplacementHook):
    """Small adapter from a pure approximator function to the hook contract.

    Approximators must return the AV result in the value dtype.  In particular,
    this adapter does not repair a fp32 AV result with a late cast: doing so
    would reintroduce the bf16 rounding mismatch with materialized SDPA.
    """

    def __init__(
        self,
        approximator: Callable[..., AttentionResult],
        *,
        approximator_kwargs: dict[str, Any] | None = None,
        **selection: Any,
    ) -> None:
        super().__init__(**selection)
        self.approximator = approximator
        self.approximator_kwargs = dict(approximator_kwargs or {})

    def replace(self, dense_output: Tensor, context: HookContext, **attention_inputs: Any) -> Tensor:
        required = {name: attention_inputs[name] for name in ("q", "k", "v")}
        if any(value is None for value in required.values()):
            raise ValueError("functional replacement requires q, k, and v")
        kwargs = {
            "key_valid_mask": attention_inputs.get("key_valid_mask"),
            "token_masked": attention_inputs.get("token_masked"),
        }
        result = self.approximator(
            **required, **kwargs, **self.approximator_kwargs
        ).output
        value = required["v"]
        if not isinstance(value, Tensor) or result.dtype != value.dtype:
            raise ValueError(
                "functional replacement must compute AV in the value dtype"
            )
        return result

    def apply_batched(
        self,
        dense_output: Tensor,
        context: BatchedHookContext,
        *,
        q: Tensor | None = None,
        k: Tensor | None = None,
        v: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
        token_masked: Tensor | None = None,
    ) -> Tensor:
        """Run the pure approximator once per model batch, across all heads."""

        if dense_output.ndim != 4:
            raise ValueError("batched attention output must be [B,H,L,D]")
        if q is None or k is None or v is None:
            raise ValueError("functional replacement requires q, k, and v")
        batch, heads = dense_output.shape[:2]
        if q.shape[:2] != (batch, heads):
            raise ValueError("batched Q must have shape [B,Hq,L,D]")
        if k.ndim != 4 or v.shape != k.shape or k.shape[0] != batch:
            raise ValueError("batched K/V must share shape [B,Hkv,L,D]")
        if self.layers is not None and context.layer not in self.layers:
            return dense_output

        outputs: list[Tensor] = []
        for batch_index in range(batch):
            result = self.approximator(
                q=q[batch_index],
                k=k[batch_index],
                v=v[batch_index],
                key_valid_mask=self._batch_input(
                    key_valid_mask, batch_index, batch=batch
                ),
                token_masked=self._batch_input(
                    token_masked, batch_index, batch=batch
                ),
                **self.approximator_kwargs,
            ).output
            if result.shape != dense_output[batch_index].shape:
                raise ValueError("functional replacement output must match [Hq,L,D]")
            if result.dtype != v.dtype:
                raise ValueError(
                    "functional replacement must compute AV in the value dtype"
                )
            outputs.append(result)
        replacement = outputs[0].unsqueeze(0) if batch == 1 else torch.stack(outputs)
        if self.heads is None and self.mask_ratio_band == (0.0, 1.0):
            return replacement

        query_heads, _, mask_ratios, _ = self._batched_metadata(
            context, (batch, heads), dense_output.device
        )
        selected = (
            (mask_ratios >= self.mask_ratio_band[0])
            & (mask_ratios <= self.mask_ratio_band[1])
        )
        if self.heads is not None:
            allowed_heads = torch.tensor(
                tuple(self.heads), device=dense_output.device, dtype=query_heads.dtype
            )
            selected &= torch.isin(query_heads, allowed_heads)
        return torch.where(selected[..., None, None], replacement, dense_output)


class ModelAttentionAdapter(ABC):
    """Contract for installing/removing a replacement hook on a real model."""

    @abstractmethod
    def install(self, model: Any, hook: AttentionReplacementHook) -> Any:
        """Install hooks and return an opaque handle used by ``remove``."""

    @abstractmethod
    def remove(self, handle: Any) -> None:
        """Remove every hook represented by ``handle``."""
