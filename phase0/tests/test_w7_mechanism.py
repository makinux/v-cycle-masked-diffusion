from __future__ import annotations

from pathlib import Path

import pytest
import torch

from phase0.scripts import w7_mechanism as w7
from phase0.src.hooks import BatchedHookContext


def _attention(
    seed: int = 71, *, length: int = 96, dim: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (length, dim)
    return tuple(torch.randn(shape, generator=generator) for _ in range(3))


def test_spectrum_uniform_attention_has_effective_rank_one() -> None:
    length = 7
    q = torch.zeros(length, 3)
    k = torch.randn(length, 3, generator=torch.Generator().manual_seed(1))
    v = torch.randn(length, 3, generator=torch.Generator().manual_seed(2))
    valid = torch.tensor([True, True, True, True, False, False, False])
    metrics = w7.spectrum_metrics(q, k, v, valid)

    assert metrics["effective_rows"] == metrics["effective_columns"] == 4
    assert metrics["stable_rank"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["participation_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["rank90"] == metrics["rank99"] == 1
    assert metrics["energy_capture"]["1"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["energy_capture"]["1024"] == pytest.approx(1.0, abs=1e-6)


def test_selection_metrics_are_deterministic_finite_and_bounded() -> None:
    q, k, v = _attention()
    first = w7.selection_metrics(q, k, v, seed=1234)
    second = w7.selection_metrics(q, k, v, seed=1234)

    assert first == second
    assert first["effective_rows"] == first["effective_columns"] == 96
    assert first["top_key_counts"] == {"far": 58, "total": 96}
    for name in (
        "normalized_entropy",
        "top58_mass",
        "top186_mass",
        "top58_pair_jaccard",
        "top58_local_fraction_pm64",
    ):
        assert 0.0 <= first[name]["min"] <= first[name]["max"] <= 1.0
    assert first["top58_pair_jaccard"]["count"] == 256
    assert first["union_sampled_queries"] == 96
    assert 0.0 < first["top58_union_coverage"] <= 1.0
    assert 1 <= first["top58_distinct_g16_blocks"]["median"] <= 6


def test_selection_honors_valid_rows_and_columns() -> None:
    q, k, v = _attention(length=80)
    valid = torch.tensor([True] * 70 + [False] * 10)
    metrics = w7.selection_metrics(q, k, v, valid, seed=99)
    assert metrics["effective_rows"] == metrics["effective_columns"] == 70
    assert metrics["top_key_counts"] == {"far": 58, "total": 70}
    assert metrics["top186_mass"]["median"] == pytest.approx(1.0, abs=1e-6)


def test_registered_layer_and_head_selection_is_fixed() -> None:
    assert w7.selected_layers(32) == (0, 10, 20, 31)
    assert w7.selected_layers(28) == (0, 9, 18, 27)
    layers = w7.selected_layers(32)
    first = w7.selected_heads(layers, 32)
    second = w7.selected_heads(layers, 32)
    assert first == second
    assert set(first) == set(layers)
    assert all(len(heads) == len(set(heads)) == 4 for heads in first.values())


def test_aggregation_applies_head_then_layer_then_document_state_medians() -> None:
    samples = []
    values = {
        (0, 0): (0.0, 100.0),
        (0, 1): (0.0, 0.0),
        (1, 0): (100.0, 100.0),
        (1, 1): (100.0, 0.0),
    }
    for document in (0, 1):
        for layer in (0, 1):
            for head, value in enumerate(values[(document, layer)]):
                samples.append(
                    {
                        "trajectory_index": document,
                        "document_id": f"doc-{document}",
                        "sample_index": 0,
                        "state_index": 4,
                        "mask_ratio": 0.9,
                        "layer": layer,
                        "head": head,
                        "metrics": {"score": value},
                    }
                )

    aggregate = w7.aggregate_samples(samples)
    by_document = {
        row["trajectory_index"]: row["metrics"]["score"]
        for row in aggregate["document_state_records"]
    }
    assert by_document == {0: 25.0, 1: 75.0}
    assert aggregate["overall"]["score"] == 50.0
    assert [row["layer"] for row in aggregate["layer_breakdown"]] == [0, 1]


def test_mechanism_hook_measures_synthetic_batched_qkv_without_replacement() -> None:
    generator = torch.Generator().manual_seed(51)
    q = torch.randn((1, 4, 20, 5), generator=generator)
    k = torch.randn((1, 2, 20, 5), generator=generator)
    v = torch.randn((1, 2, 20, 5), generator=generator)
    dense = torch.randn((1, 4, 20, 5), generator=generator)
    rows = []
    hook = w7.MechanismHook(
        task="selection", heads_by_layer={3: (0, 3)}, callback=rows.append
    )
    hook.begin_state(
        {
            "trajectory_index": 1,
            "document_id": "synthetic",
            "sample_index": 2,
            "state_index": 9,
            "official_step": 10,
            "mask_ratio": 0.82,
        },
        {(3, 0), (3, 3)},
    )
    context = BatchedHookContext(
        layer=3,
        query_head=torch.arange(4).unsqueeze(0),
        kv_head=torch.tensor([[0, 0, 1, 1]]),
        mask_ratio=torch.full((1, 4), 0.82),
    )
    actual = hook.apply_batched(
        dense,
        context,
        q=q,
        k=k,
        v=v,
        token_masked=torch.zeros((1, 20), dtype=torch.bool),
    )

    assert actual is dense
    assert hook.finish_state() == set()
    assert [(row["head"], row["kv_head"]) for row in rows] == [(0, 0), (3, 1)]
    assert all(row["metrics"]["effective_rows"] == 20 for row in rows)


def test_initialized_report_contains_registered_exploratory_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = Path("synthetic-w7-cache")
    rows = [
        {
            "trajectory_index": index,
            "document_id": f"doc-{index}",
            "cache_sha256": f"{index:064x}",
        }
        for index in range(32)
    ]
    index = {
        "signature": {
            "model": "llada",
            "docs": 32,
            "states_per_doc": 4,
            "sequence_length": 2048,
            "split": "tuning",
        },
        "trajectories": rows,
    }
    monkeypatch.setattr(w7, "file_sha256", lambda _path: "c" * 64)
    monkeypatch.setattr(
        w7,
        "_script_provenance",
        lambda: {
            "script": "w7_mechanism.py",
            "script_sha256": "a" * 64,
            "git": {"commit": "b" * 40, "dirty": True},
        },
    )
    report = w7._initialize_report(
        task="spectrum",
        model="llada",
        documents=8,
        cache_dir=cache_dir,
        index=index,
    )

    assert report["confirmatory"] is False
    assert report["purpose"] == (
        "exploratory mechanism measurement for the analysis report"
    )
    assert report["inputs"]["trajectory_cache"]["signature"] == index["signature"]
    assert report["seed"]["base"] == w7.W7_SEED
    assert report["sample_design"]["expected_sample_count"] == 512
    assert report["conventions"]["interpretation_anchor"][
        "interactions_retained_per_query"
    ] == 248
    assert report["reproducibility"]["script_sha256"] == "a" * 64
    assert report["reproducibility"]["git"]["dirty"] is True


@pytest.mark.parametrize("task", ["spectrum", "selection"])
def test_commands_fail_explicitly_without_cuda(
    monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        RuntimeError, match=rf"W7 {task} requires CUDA/ROCm.*is_available\(\) is False"
    ):
        w7.main([task, "--model", "llada"])
