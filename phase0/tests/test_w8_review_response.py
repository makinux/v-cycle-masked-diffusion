from __future__ import annotations

import pytest
import torch

from phase0.scripts import w8_review_response as w8
from phase0.src.flops import CMatchShape, CMatchTrajectory
from phase0.src.hooks import BatchedHookContext


def _qkv(
    *, length: int = 96, dim: int = 8, seed: int = 81
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn((length, dim), generator=generator) for _ in range(3)
    )


def test_masked_attention_uses_only_cached_measurement_rows() -> None:
    length = 12
    q = torch.zeros((length, 3))
    k = torch.randn((length, 3), generator=torch.Generator().manual_seed(1))
    v = torch.randn((length, 3), generator=torch.Generator().manual_seed(2))
    valid = torch.tensor([True] * 10 + [False, False])
    attention, rows, columns = w8._masked_attention(
        q, k, v, torch.tensor([3, 8]), valid
    )

    assert attention.shape == (2, 10)
    assert rows.tolist() == [3, 8]
    assert columns.tolist() == list(range(10))
    assert torch.allclose(attention, torch.full((2, 10), 0.1))


def test_subspace_capture_is_deterministic_and_block_projector_captures_uniform() -> None:
    attention = torch.full((3, 12), 1.0 / 12)
    rows = torch.tensor([3, 6, 9])
    columns = torch.arange(12)
    first = w8.subspace_metrics_from_attention(
        attention, rows, columns, configurations=((3, 4),), seed=99
    )
    second = w8.subspace_metrics_from_attention(
        attention, rows, columns, configurations=((3, 4),), seed=99
    )
    cell = first["configurations"]["g3_w4"]

    assert first == second
    assert first["effective_rows"] == 3
    assert cell["r_block"] == 7
    assert cell["captured_optimal_r_block"] == pytest.approx(1.0, abs=1e-6)
    assert cell["captured_block"] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= cell["captured_random"] <= 1.0
    assert 0.0 <= cell["principal_cos2_mean"] <= 1.0


def test_row_block_projection_matches_manual_far_block_average() -> None:
    # q=3, w=2 gives local positions {3,4}; the other columns form g=2 blocks.
    vector = torch.tensor([[1.0, 3.0, 5.0, 7.0, 11.0, 13.0]])
    energy, dimensions = w8._row_block_projection(
        vector,
        torch.tensor([3]),
        torch.arange(6),
        group_size=2,
        window_width=2,
    )
    expected = (1.0 + 3.0) ** 2 / 2 + 5.0**2 + 7.0**2 + 11.0**2 + 13.0**2
    assert energy.item() == pytest.approx(expected)
    assert dimensions.tolist() == [5]


def test_selection_masked_uses_far_top58_and_registered_block_denominators() -> None:
    key_count = 2048
    rows = torch.tensor([1800, 1900])
    columns = torch.arange(key_count)
    attention = torch.zeros((2, key_count), dtype=torch.float32)
    for index, query in enumerate(rows.tolist()):
        local = (columns - query).abs() <= w8.LOCAL_RADIUS
        far = ~local
        far_positions = torch.nonzero(far, as_tuple=False).flatten()[: w8.FAR_TOP_K]
        attention[index, local] = 0.9 / int(local.sum())
        attention[index, far_positions] = 0.1 / w8.FAR_TOP_K

    metrics = w8.selection_masked_metrics_from_attention(
        attention, rows, columns, seed=123
    )

    assert metrics["effective_rows"] == 2
    assert metrics["far_key_count"] == 58
    assert metrics["far58_mass"]["median"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["local_window_mass"]["median"] == pytest.approx(0.9, abs=1e-6)
    assert metrics["far58_distinct_blocks_denominator"] == 120
    assert metrics["far58_distinct_blocks_bs64_denominator"] == 30
    assert metrics["far58_pair_jaccard"]["count"] == w8.PAIR_COUNT


def test_review_hook_preserves_dense_output_and_restricts_rows() -> None:
    generator = torch.Generator().manual_seed(51)
    q = torch.randn((1, 4, 180, 5), generator=generator)
    k = torch.randn((1, 2, 180, 5), generator=generator)
    v = torch.randn((1, 2, 180, 5), generator=generator)
    dense = torch.randn((1, 4, 180, 5), generator=generator)
    captured: list[dict[str, object]] = []
    hook = w8.ReviewMechanismHook(
        task="selection_masked", heads_by_layer={3: (0, 3)}, callback=captured.append
    )
    hook.begin_state(
        {
            "trajectory_index": 1,
            "document_id": "synthetic",
            "sample_index": 2,
            "state_index": 9,
            "official_step": 10,
            "mask_ratio": 0.82,
            "measurement_position_count": 3,
            "measurement_positions": torch.tensor([100, 120, 140]),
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
        token_masked=torch.zeros((1, 180), dtype=torch.bool),
    )

    assert actual is dense
    assert hook.finish_state() == set()
    assert [(row["head"], row["kv_head"]) for row in captured] == [(0, 0), (3, 1)]
    assert all(row["metrics"]["effective_rows"] == 3 for row in captured)
    assert all("measurement_positions" not in row for row in captured)


def test_pool_specifications_include_frontier_and_explicit_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(w8, "POOL_WIDTHS", (4, 8))
    monkeypatch.setattr(w8, "POOL_DENSE_WIDTHS", (8,))
    monkeypatch.setattr(w8, "POOL_GROUP_SIZES", (2, 4))
    shape = CMatchShape(length=32, query_heads=2, kv_heads=2, head_dim=4, layers=2)
    profiles = (
        CMatchTrajectory(masked=((False,) * 32, (True,) * 32)),
    )
    specifications = w8._pool_specifications(shape, profiles)
    pairs = [(row["g"], row["w"]) for row in specifications]

    assert len(pairs) == len(set(pairs))
    assert (2, 8) in pairs and (4, 8) in pairs
    assert any("fixed_width_maximum_spent_flops" in row["sources"] for row in specifications)
    assert any("explicit_nonmonotone_grid" in row["sources"] for row in specifications)


def test_paired_eval_values_preserve_all_three_signed_metric_differences() -> None:
    best = {
        "document_id": "doc-0",
        "trajectory_index": 0,
        "status": "ok",
        "position_pair_kl_median": 0.2,
        "entropy_normalized_kl_median": 0.3,
        "topk_jaccard_median": 0.4,
    }
    references = {
        "hybrid_pool": {"doc-0": {**best, "position_pair_kl_median": 0.5}},
        "hybrid_topk": {"doc-0": {**best, "topk_jaccard_median": 0.9}},
    }
    rows = w8.paired_eval_values([best], references)

    assert len(rows) == 1
    assert rows[0]["best_minus_reference"]["hybrid_pool"][
        "position_pair_kl_median"
    ] == pytest.approx(-0.3)
    assert rows[0]["best_minus_reference"]["hybrid_topk"][
        "topk_jaccard_median"
    ] == pytest.approx(-0.5)


def test_base_report_marks_exact_exploratory_purpose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        w8,
        "_script_provenance",
        lambda: {
            "script": "w8_review_response.py",
            "script_sha256": "a" * 64,
            "git": {"commit": "b" * 40, "dirty": True},
        },
    )
    report = w8._base_report(
        task="subspace",
        model="llada",
        arguments={},
        inputs={},
        seed=w8.W8_SEED,
        conventions={},
    )
    assert report["confirmatory"] is False
    assert report["purpose"] == "measurements requested by the adversarial peer review"
    assert report["reproducibility"]["script_sha256"] == "a" * 64
    assert report["reproducibility"]["git"]["dirty"] is True


@pytest.mark.parametrize(
    "task", ("subspace", "selection_masked", "pool_grid", "pool_best_eval")
)
def test_commands_fail_explicitly_without_cuda(
    monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        RuntimeError,
        match=rf"W8 {task} requires CUDA/ROCm.*is_available\(\) is False",
    ):
        w8.main([task, "--model", "llada"])
