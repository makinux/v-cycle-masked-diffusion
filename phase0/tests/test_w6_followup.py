from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from phase0.scripts import w6_followup as w6
from phase0.src.approximators import APPROXIMATORS, nystrom
from phase0.src.flops import CMatchShape, CMatchTrajectory


def _attention(seed: int = 17, *, heads: int = 2, length: int = 12, dim: int = 4):
    generator = torch.Generator().manual_seed(seed)
    shape = (heads, length, dim)
    return tuple(torch.randn(shape, generator=generator) for _ in range(3))


def _trajectory(length: int, steps: int = 3) -> CMatchTrajectory:
    return CMatchTrajectory(masked=tuple((False,) * length for _ in range(steps)))


def test_nystrom_clamped_matches_frozen_implementation_and_right_matches_left() -> None:
    q, k, v = _attention()
    actual = w6.nystrom_variants(q, k, v, num_landmarks=4)
    frozen = nystrom(q, k, v, num_landmarks=4)

    torch.testing.assert_close(actual["outputs"]["clamped"], frozen.output)
    torch.testing.assert_close(
        actual["outputs"]["unclamped_right"],
        actual["outputs"]["unclamped_left"],
        atol=3e-5,
        rtol=3e-5,
    )
    assert 0.0 <= actual["raw_negative_count"] / actual["raw_element_count"] <= 1.0
    assert actual["raw_row_sums"].shape == (2 * 12,)
    assert torch.isfinite(actual["raw_row_sums"]).all()


def test_unclamped_right_public_path_is_finite_with_gqa_and_padding() -> None:
    generator = torch.Generator().manual_seed(18)
    q = torch.randn((4, 10, 5), generator=generator)
    k = torch.randn((2, 10, 5), generator=generator)
    v = torch.randn((2, 10, 5), generator=generator)
    valid = torch.tensor([True] * 8 + [False] * 2)
    output = w6.nystrom_variant_output(
        q,
        k,
        v,
        valid,
        num_landmarks=3,
        variant="unclamped_right",
    )
    assert output.shape == q.shape
    assert torch.isfinite(output).all()


def test_clamp_decision_uses_strict_registered_thresholds() -> None:
    safe = {
        "32": {
            "raw_row_sum_nonpositive_fraction": 0.01,
            "attention_output_relative_l2": {"clamped": 2.0, "unclamped_right": 3.0},
        }
    }
    assert w6.decide_clamp_required(safe)["clamp_required"] is False
    unsafe_rows = {
        "32": {
            "raw_row_sum_nonpositive_fraction": 0.010001,
            "attention_output_relative_l2": {"clamped": 2.0, "unclamped_right": 2.0},
        }
    }
    assert w6.decide_clamp_required(unsafe_rows)["clamp_required"] is True
    unsafe_l2 = {
        "64": {
            "raw_row_sum_nonpositive_fraction": 0.0,
            "attention_output_relative_l2": {"clamped": 2.0, "unclamped_right": 3.00001},
        }
    }
    assert w6.decide_clamp_required(unsafe_l2)["clamp_required"] is True


def test_right_associated_flops_remove_dense_l2_av_and_audit_rho() -> None:
    small = CMatchShape(length=64, query_heads=4, kv_heads=2, head_dim=8, layers=3)
    large = CMatchShape(length=128, query_heads=4, kv_heads=2, head_dim=8, layers=3)
    small_cost = w6.nystrom_right_step_flops(small, 8)
    large_cost = w6.nystrom_right_step_flops(large, 8)
    assert large_cost["right_associated_av"] / small_cost["right_associated_av"] < 2.1
    assert large_cost["dense"] / small_cost["dense"] == pytest.approx(4.0)

    production = CMatchShape(
        length=2048, query_heads=32, kv_heads=32, head_dim=128, layers=32
    )
    audit = w6.nystrom_right_cost_audit(
        production, (_trajectory(2048, steps=4),), 32
    )
    assert audit["formula"]["dense_L2_AV_term_present"] is False
    assert audit["feasible"] is True
    assert audit["total_ratio"] <= 0.125


def test_fixed_width_pool_solver_selects_maximum_feasible_cost() -> None:
    shape = CMatchShape(length=24, query_heads=4, kv_heads=2, head_dim=8, layers=2)
    trajectories = (_trajectory(24, 2), _trajectory(24, 4))
    solution = w6.solve_fixed_width_hybrid_pool(
        shape, trajectories, width=5, rho=0.5
    )
    assert solution.feasible
    assert solution.parameters["w"] == 5

    feasible = []
    for group_size in range(1, shape.length + 1):
        candidate = w6.solve_fixed_width_hybrid_pool(
            shape,
            trajectories,
            width=5,
            group_size=group_size,
            rho=0.5,
        )
        if candidate.feasible:
            feasible.append(candidate)
    assert sum(solution.approximate_totals) == max(
        sum(candidate.approximate_totals) for candidate in feasible
    )


def test_gpu_task_approximators_run_on_synthetic_tensors() -> None:
    q, k, v = _attention(length=24)
    pool = APPROXIMATORS["hybrid_pool"](
        q, k, v, group_size=6, window_width=5
    )
    assert pool.output.shape == q.shape
    assert torch.isfinite(pool.output).all()

    outputs = {}
    for name, kwargs in (
        ("uniform_null", {}),
        ("mean_pattern_null", {}),
        ("position_shuffle_null", {"seed": 6_104_501}),
    ):
        outputs[name] = APPROXIMATORS[name](q, k, v, **kwargs).output
        assert outputs[name].shape == q.shape
        assert torch.isfinite(outputs[name]).all()
    repeated = APPROXIMATORS["position_shuffle_null"](
        q, k, v, seed=6_104_501
    ).output
    torch.testing.assert_close(outputs["position_shuffle_null"], repeated)


def test_null_sensitivity_computes_f_signs_rankings_and_llada_rule() -> None:
    document_ids = ["a", "b", "c"]
    arms = {
        "pool": {key: 1.0 for key in document_ids},
        "sparse": {key: 0.5 for key in document_ids},
    }
    nulls = {
        "uniform": {key: 2.0 for key in document_ids},
        "mean_pattern": {key: 4.0 for key in document_ids},
        "random_sparse": {key: 0.5 for key in document_ids},
        "position_shuffle": {key: 3.0 for key in document_ids},
    }
    result = w6.compute_null_sensitivity(
        document_ids, arms, nulls, model="llada"
    )
    assert result["cells"]["pool"]["uniform"]["F_document_median"] == pytest.approx(0.5)
    assert result["cells"]["pool"]["random_sparse"]["sign"] == "negative"
    assert result["cross_null_consistency"]["arm_ranking_consistent_across_nulls"]
    rule = result["llada_random_sparse_artifact_rule"]
    assert rule["count"] == 3
    assert rule["artifact"] is True


@pytest.mark.parametrize("task", ["pool-frontier", "null-sensitivity"])
def test_gpu_commands_fail_explicitly_without_cuda(monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"requires CUDA/ROCm.*is_available\(\) is False"):
        w6.main([task, "--model", "llada"])


def test_synthetic_nystrom_command_writes_required_provenance() -> None:
    output = Path("phase0/tests/.runtime/test_w6_synthetic.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    try:
        assert (
            w6.main(
            [
                "nystrom-clamp",
                "--model",
                "dream",
                "--synthetic",
                "--states",
                "2",
                "--landmarks",
                "3",
                "5",
                "--synthetic-length",
                "10",
                "--synthetic-heads",
                "2",
                "--synthetic-head-dim",
                "4",
                "--out",
                str(output),
            ]
            )
            == 0
        )
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["confirmatory"] is False
        assert report["purpose"] == w6.PURPOSE
        assert len(report["reproducibility"]["script_sha256"]) == 64
        assert "commit" in report["reproducibility"]["git"]
        assert report["seed"]["base"] == w6.NYSTROM_SEED
        assert set(report["measurements"]["aggregate"]) == {"3", "5"}
        assert "criterion" in report["decision"]
    finally:
        output.unlink(missing_ok=True)
