"""CPU numerical tests for A1 M5/E7 head ablation and margin formulas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from phase0.scripts.a1_margins import (
    coefficient_sensitivity_from_sd,
    margin_table_from_structure,
)
from phase0.src.adapters import BaseModelAdapter
from phase0.src.head_importance import (
    HeadId,
    HeadMeasurementState,
    MeanAblationHook,
    _per_token_kl,
    collect_head_means,
    load_head_means,
    measure_batched_head_importance,
    measure_simultaneous_ablation,
    save_head_means,
    select_top_heads,
)
from phase0.src.hooks import BatchedHookContext, NoOpAttentionHook


class _ToyAttentionLayer(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.dim = hidden // heads
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)

    def _heads(self, value: Tensor) -> Tensor:
        batch, length, _ = value.shape
        return value.view(batch, length, self.heads, self.dim).transpose(1, 2)

    def forward(self, hidden: Tensor) -> Tensor:
        q, k, v = self._heads(self.q(hidden)), self._heads(self.k(hidden)), self._heads(self.v(hidden))
        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).contiguous().view_as(hidden)
        return torch.tanh(hidden + self.o(output))


class _ToyModel(nn.Module):
    def __init__(self, vocab: int = 13, hidden: int = 8, heads: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [_ToyAttentionLayer(hidden, heads), _ToyAttentionLayer(hidden, heads)]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def forward(self, ids: Tensor, **_: Any) -> Tensor:
        hidden = self.embedding(ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(hidden)


class _ToyAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__(
            repo="toy",
            mask_token_id=12,
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        torch.manual_seed(7103)
        self._model = _ToyModel().eval()
        self._register_runtime_pre_hook()


def _states() -> list[HeadMeasurementState]:
    raw = (
        ("doc-a", [1, 12, 3, 12, 5, 12], [0, 1, 0, 1, 0, 1]),
        ("doc-a", [2, 12, 4, 12, 6, 12], [0, 1, 0, 1, 0, 1]),
        ("doc-b", [7, 12, 8, 12, 9, 12], [0, 1, 0, 1, 0, 1]),
        ("doc-b", [10, 12, 1, 12, 2, 12], [0, 1, 0, 1, 0, 1]),
    )
    return [
        HeadMeasurementState(
            document_id=document,
            state=torch.tensor([tokens], dtype=torch.long),
            measurement_mask=torch.tensor(mask, dtype=torch.bool),
            step=index,
        )
        for index, (document, tokens, mask) in enumerate(raw)
    ]


def _forward(adapter: _ToyAdapter, state: Tensor, hook: Any, step: int | None) -> Tensor:
    handle = adapter.install(adapter.model, hook)
    try:
        return adapter.forward_logits(state, step=step)
    finally:
        adapter.remove(handle)


def test_batched_expansion_matches_sequential_ablation_fp32() -> None:
    adapter = _ToyAdapter()
    states = _states()
    collected = collect_head_means(adapter, states)
    path = Path("phase0/.pytest-tmp/head_means_toy.pt")
    save_head_means(path, collected, model="toy")
    frozen = load_head_means(path)

    sequential = measure_batched_head_importance(
        adapter, states, frozen.means, batch_heads=1
    )
    batched = measure_batched_head_importance(
        adapter, states, frozen.means, batch_heads=3
    )
    assert sequential.ablated_forward_count == len(states) * len(frozen.means)
    assert batched.ablated_forward_count == len(states) * 2
    for head_id in frozen.means:
        assert batched.importance[head_id] == pytest.approx(
            sequential.importance[head_id], abs=1e-6, rel=0
        )
        for document_id in ("doc-a", "doc-b"):
            assert batched.per_document[head_id][document_id] == pytest.approx(
                sequential.per_document[head_id][document_id], abs=1e-6, rel=0
            )


def test_mean_replacement_sets_expected_vector_per_batch_query_head() -> None:
    dense = torch.arange(2 * 3 * 4 * 2, dtype=torch.float32).view(2, 3, 4, 2)
    means = {
        HeadId(0, 0): torch.tensor([100.0, 101.0]),
        HeadId(0, 1): torch.tensor([200.0, 201.0]),
        HeadId(0, 2): torch.tensor([300.0, 301.0]),
    }
    hook = MeanAblationHook(
        means,
        targets_by_batch=((HeadId(0, 2),), (HeadId(0, 0), HeadId(0, 1))),
    )
    context = BatchedHookContext(
        layer=0,
        query_head=torch.arange(3).expand(2, -1),
        kv_head=torch.arange(3).expand(2, -1),
        mask_ratio=torch.ones(2, 3),
    )
    observed = hook.apply_batched(dense, context)

    torch.testing.assert_close(
        observed[0, 2], means[HeadId(0, 2)].expand(4, -1), atol=0, rtol=0
    )
    torch.testing.assert_close(
        observed[1, 0], means[HeadId(0, 0)].expand(4, -1), atol=0, rtol=0
    )
    torch.testing.assert_close(
        observed[1, 1], means[HeadId(0, 1)].expand(4, -1), atol=0, rtol=0
    )
    torch.testing.assert_close(observed[0, :2], dense[0, :2], atol=0, rtol=0)
    torch.testing.assert_close(observed[1, 2], dense[1, 2], atol=0, rtol=0)


def test_top_twenty_percent_and_simultaneous_document_aggregation() -> None:
    artificial = {HeadId(0, head): float(head) for head in range(10)}
    assert select_top_heads(artificial) == (HeadId(0, 9), HeadId(0, 8))

    adapter = _ToyAdapter()
    states = _states()
    means = collect_head_means(adapter, states).means
    importance = measure_batched_head_importance(
        adapter, states, means, batch_heads=4
    )
    selected = select_top_heads(importance.importance)
    assert len(selected) == 1  # ceil(20% of the toy model's four query heads)
    observed = measure_simultaneous_ablation(adapter, states, means, selected)

    parts: dict[str, list[np.ndarray]] = {"doc-a": [], "doc-b": []}
    for item in states:
        full = _forward(adapter, item.state, NoOpAttentionHook(), item.step)
        ablated = _forward(
            adapter,
            item.state,
            MeanAblationHook(means, (selected,)),
            item.step,
        )
        values = _per_token_kl(
            full[:, item.measurement_mask], ablated[:, item.measurement_mask]
        )[0]
        parts[item.document_id].append(values.detach().numpy())
    expected_documents = {
        document: float(np.median(np.concatenate(values)))
        for document, values in parts.items()
    }
    expected = float(np.median(list(expected_documents.values())))
    assert observed.per_document == pytest.approx(expected_documents, abs=1e-6, rel=0)
    assert observed.median == pytest.approx(expected, abs=1e-6, rel=0)
    assert observed.document_position_counts == {"doc-a": 6, "doc-b": 6}


def test_margin_numeric_table_frozen_formulas() -> None:
    sd = {"E1-P": 2.0, "E2": 4.0, "E3": 6.0, "E4": 8.0}
    structure = {
        "documents_total": 9,
        "documents_successful": 8,
        "sd": sd,
        "sd_bootstrap_95": {
            name: {
                "lower_95": value * 0.8,
                "upper_95": value * 1.2,
                "valid_resamples": 2_000,
            }
            for name, value in sd.items()
        },
    }
    table = margin_table_from_structure(structure)["estimands"]
    assert table["E1-P"]["margin"] == 0.0
    assert table["E1-P"]["sesoi"] == pytest.approx(1.0)
    assert table["E2"]["margin"] == pytest.approx(0.6)
    assert table["E2"]["sesoi"] == pytest.approx(2.0)
    assert table["E3"]["margin"] == pytest.approx(0.9)
    assert table["E3"]["sesoi"] == pytest.approx(3.0)
    assert table["E4"]["noninferiority_width"] == pytest.approx(2.4)
    assert table["E4"]["decision_boundary"] == pytest.approx(-2.4)
    assert table["E2"]["margin_bootstrap_95"] == pytest.approx(
        {"lower_95": 0.48, "upper_95": 0.72}
    )

    sensitivity = coefficient_sensitivity_from_sd({"toy": sd})
    assert len(sensitivity) == 4
    cell = next(
        row
        for row in sensitivity
        if row["margin_coefficient"] == 0.2 and row["sesoi_coefficient"] == 0.6
    )
    assert cell["models"]["toy"]["E2"] == pytest.approx(
        {"margin": 0.8, "sesoi": 2.4}
    )
    assert cell["models"]["toy"]["E4"]["noninferiority_width"] == pytest.approx(2.4)
