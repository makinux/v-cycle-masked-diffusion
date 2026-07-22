"""Attention replacement hook contracts and model-specific adapter stubs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Collection

from torch import Tensor

from .approximators import AttentionResult


@dataclass(frozen=True)
class HookContext:
    layer: int
    query_head: int
    kv_head: int
    mask_ratio: float
    step: int | None = None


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

    @abstractmethod
    def replace(self, dense_output: Tensor, context: HookContext, **attention_inputs: Any) -> Tensor:
        """Return replacement output for one selected attention head."""


class NoOpAttentionHook(AttentionReplacementHook):
    """Identity hook used to prove that hook plumbing is transparent."""

    def replace(self, dense_output: Tensor, context: HookContext, **attention_inputs: Any) -> Tensor:
        return dense_output


class FunctionalAttentionHook(AttentionReplacementHook):
    """Small adapter from a pure approximator function to the hook contract."""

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
        return self.approximator(**required, **kwargs, **self.approximator_kwargs).output


class ModelAttentionAdapter(ABC):
    """Contract for installing/removing a replacement hook on a real model."""

    @abstractmethod
    def install(self, model: Any, hook: AttentionReplacementHook) -> Any:
        """Install hooks and return an opaque handle used by ``remove``."""

    @abstractmethod
    def remove(self, handle: Any) -> None:
        """Remove every hook represented by ``handle``."""


class LLaDAAdapter(ModelAttentionAdapter):
    """LLaDA adapter stub.

    TODO: bind the exact frozen LLaDA attention module names, recover
    layer/query/KV-head and scheduler mask ratio, and preserve the model's
    output tuple/cache contract.  No transformers dependency belongs in phase
    0 until the model commit is frozen at A0.
    """

    def install(self, model: Any, hook: AttentionReplacementHook) -> Any:
        raise NotImplementedError("LLaDA integration is intentionally deferred until A0")

    def remove(self, handle: Any) -> None:
        raise NotImplementedError("LLaDA integration is intentionally deferred until A0")


class DreamAdapter(ModelAttentionAdapter):
    """Dream adapter stub.

    TODO: bind the frozen Dream GQA modules, map every query head to its KV
    group for G-a/G-b routing, expose scheduler mask ratio, and preserve cache
    semantics.  The stub deliberately imports no model library.
    """

    def install(self, model: Any, hook: AttentionReplacementHook) -> Any:
        raise NotImplementedError("Dream integration is intentionally deferred until A0")

    def remove(self, handle: Any) -> None:
        raise NotImplementedError("Dream integration is intentionally deferred until A0")
