"""CPU checks for the W1 real-model identity acceptance script."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.scripts.w1_identity_check import (
    build_full_degenerate_conditions,
    evaluate_identity,
    identity_check_passed,
    parse_args,
    run_identity_check,
)
from phase0.src.adapters import BaseModelAdapter
from phase0.src.hooks import NoOpAttentionHook


class _ToyAttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, heads: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False)
        self.heads = heads

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        head_dim = width // self.heads
        q, k, v = self.qkv(hidden).chunk(3, dim=-1)

        def split_heads(value: torch.Tensor) -> torch.Tensor:
            return value.view(batch, length, self.heads, head_dim).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            split_heads(q), split_heads(k), split_heads(v)
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return hidden + self.output(attended)


class _ToySDPAModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden_size: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden_size)
        self.layers = nn.ModuleList(
            [_ToyAttentionBlock(hidden_size, heads) for _ in range(2)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab, bias=False)
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden_size,
            num_hidden_layers=len(self.layers),
            num_attention_heads=heads,
            num_key_value_heads=heads,
        )

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(self.norm(hidden)))


class _ToyAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__(
            repo="toy",
            mask_token_id=63,
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        torch.manual_seed(123)
        self._model = _ToySDPAModel().eval()
        self._register_runtime_pre_hook()
        self.forward_hook_types: list[type[object] | None] = []

    def forward_logits(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        step: int | None = None,
    ) -> torch.Tensor:
        self.forward_hook_types.append(
            None if self._hook is None else type(self._hook)
        )
        return super().forward_logits(ids, attention_mask=attention_mask, step=step)


def test_full_degenerate_condition_generation_uses_protocol_endpoints() -> None:
    length = 12
    conditions = build_full_degenerate_conditions(length)
    assert [condition.name for condition in conditions] == [
        "no-op hook",
        "mean_pool g=1",
        "sliding_window w=L",
        "topk k=L",
        "nystrom m=L",
        "ba_att all blocks",
    ]
    assert conditions[1].parameters == {"group_size": 1}
    assert conditions[2].parameters == {"window_width": length}
    assert conditions[3].parameters == {"top_k": length, "routing": "G-a"}
    assert conditions[4].parameters == {"num_landmarks": length}
    assert conditions[5].hook is not None
    assert (
        conditions[5].parameters["num_blocks"]
        * conditions[5].parameters["block_size"]
        >= length
    )


def test_identity_judgement_requires_delta_and_masked_top1() -> None:
    teacher = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 0.005, 0.004]]], dtype=torch.float32
    )
    masked = torch.tensor([[False, True]])

    passing = evaluate_identity(teacher, teacher.clone(), masked)
    assert passing.passed
    assert passing.max_abs_delta == 0
    assert passing.top1_agreement == 1.0

    top1_changed = teacher.clone()
    top1_changed[0, 1, 2] = 0.006
    top1_failure = evaluate_identity(teacher, top1_changed, masked)
    assert top1_failure.max_abs_delta <= 1e-2
    assert top1_failure.top1_agreement == 0.0
    assert not top1_failure.passed

    large_unmasked_delta = teacher.clone()
    large_unmasked_delta[0, 0, 0] += 0.02
    delta_failure = evaluate_identity(teacher, large_unmasked_delta, masked)
    assert delta_failure.top1_agreement == 1.0
    assert delta_failure.max_abs_delta == pytest.approx(0.02)
    assert not delta_failure.passed


def test_toy_sdpa_model_passes_every_full_degenerate_forward() -> None:
    adapter = _ToyAdapter()
    states = [
        torch.tensor([[1, 63, 63, 4, 63, 6, 63, 63, 9, 63, 11, 63]]),
        torch.tensor([[63, 2, 63, 63, 5, 63, 7, 63, 63, 10, 63, 12]]),
    ]
    attention_masks = [torch.ones_like(state) for state in states]
    token_masks = [state.eq(adapter.mask_token_id) for state in states]

    results = run_identity_check(
        adapter,
        states,
        attention_masks,
        token_masks,
        tolerance=1e-5,
    )
    assert identity_check_passed(results)
    assert all(result.status == "PASS" for result in results)
    assert all(result.metrics is not None for result in results)
    assert all(result.metrics.top1_agreement == 1.0 for result in results if result.metrics)
    assert adapter.forward_hook_types[: len(states)] == [
        NoOpAttentionHook
    ] * len(states)
    assert getattr(adapter, "_hook", None) is None


def test_cli_defaults_match_w1_request() -> None:
    args = parse_args(["--model", "dream"])
    assert args.model == "dream"
    assert args.seq_len == 2048
    assert args.docs == 2
    assert not args.random_ids
