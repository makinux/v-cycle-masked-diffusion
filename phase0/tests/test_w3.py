"""CPU-only W3 C-match and representative-selection contract tests."""

from __future__ import annotations

from hashlib import sha256
import json
import torch

from phase0.src.flops import CMatchShape, CMatchTrajectory, solve_c_match
from phase0.src.w3 import expand_configurations
from phase0.src.w3_selection import build_representatives, rank_grid
from phase0.scripts.w1_dryrun import build_phase_projection, phase_plan_counts
from phase0.src.approximators import hybrid_topk


def _trajectory(length: int, steps: int, masked_from: int) -> CMatchTrajectory:
    mask = tuple(index >= masked_from for index in range(length))
    return CMatchTrajectory(
        masked=tuple(mask for _ in range(steps)),
        step_numbers=tuple(range(1, steps + 1)),
    )


def test_c_match_solver_fills_budget_and_audits_every_trajectory() -> None:
    shape = CMatchShape(length=64, query_heads=4, kv_heads=2, head_dim=16, layers=2)
    trajectories = (
        _trajectory(64, 5, 48),
        _trajectory(64, 9, 32),
    )
    solution = solve_c_match("mean_pool", shape, trajectories, 0.125)
    assert solution.feasible and solution.all_constraints_met
    assert solution.total_ratio <= 0.125
    assert len(solution.trajectory_within_cap) == 2
    assert all(solution.trajectory_within_cap)
    assert solution.parameters["g"] > 1
    assert all(
        breakdown.every_step > 0 and breakdown.trajectory_invariant == 0
        for breakdown in solution.cost_breakdowns
    )


def test_c_match_records_infeasible_member_and_refresh_R_changes_cost() -> None:
    shape = CMatchShape(length=64, query_heads=4, kv_heads=4, head_dim=16)
    trajectories = (_trajectory(64, 16, 48),)
    nystrom = solve_c_match("nystrom", shape, trajectories, 0.125)
    assert not nystrom.feasible
    assert nystrom.reason is not None
    ba_r1 = solve_c_match(
        "ba_att", shape, trajectories, 0.25, refresh_period=1
    )
    ba_r16 = solve_c_match(
        "ba_att", shape, trajectories, 0.25, refresh_period=16
    )
    assert ba_r16.total_ratio < ba_r1.total_ratio or (
        ba_r16.feasible and not ba_r1.feasible
    )
    assert ba_r16.cost_breakdowns[0].refresh_amortized < (
        ba_r1.cost_breakdowns[0].refresh_amortized
    )


def _result(
    member: str,
    kl: float,
    flops: float,
    *,
    r: int | None = None,
    rho: float = 0.125,
    eligible: bool = True,
) -> dict[str, object]:
    return {
        "configuration_id": f"{member}-{rho}-{r}",
        "member": member,
        "rho": rho,
        "R": r,
        "status": "completed" if eligible else "infeasible",
        "solved_parameters": {"x": 1},
        "cost_audit": {
            "total_ratio": rho,
            "dense_total_flops": 1000.0,
            "approximate_total_flops": flops,
            "average_constraint_met": eligible,
            "trajectory_within_cap": [eligible, eligible],
            "all_constraints_met": eligible,
        },
        "tuning_fidelity": {
            "position_pair_kl_document_median_then_across_documents_median": kl
        },
    }


def _toy_grid() -> dict[str, object]:
    return {
        "model": "toy",
        "split": "tuning",
        "eval_accessed": False,
        "results": [
            _result("mean_pool", 0.10, 100.0),
            _result("mean_pool_mc", 0.10, 90.0),
            _result("random_projection", 0.20, 80.0),
            _result("nystrom", 0.01, 200.0, eligible=False),
            _result("ba_att", 0.05, 100.0, r=4),
            _result("sliding_window", 0.05, 100.0),
            _result("pulsecol", 0.10, 90.0, r=8),
            _result("mean_pool", 0.001, 50.0, rho=0.25),
        ],
    }


def test_selection_separates_families_breaks_ties_and_keeps_runner_up() -> None:
    ranked = rank_grid(_toy_grid())
    pool = ranked["families"]["pool"]
    sparse = ranked["families"]["sparse"]
    assert pool["primary"]["member"] == "mean_pool_mc"  # lower FLOPs fidelity tie
    assert pool["runner_up"]["member"] == "mean_pool"
    assert sparse["primary"]["member"] == "ba_att"  # lexical member tie-break
    assert sparse["runner_up"]["member"] == "sliding_window"
    assert all(row["rho"] == 0.125 for row in pool["ranking"])


def test_b_manifest_binds_input_bytes_and_records_every_configuration() -> None:
    grid = _toy_grid()
    raw = json.dumps(grid, sort_keys=True).encode("utf-8")
    payload = build_representatives([("toy-grid.json", grid, raw)])
    assert payload["input_grids"][0]["sha256"] == sha256(raw).hexdigest()
    model = payload["models"]["toy"]
    assert len(model["all_configurations"]) == len(grid["results"])
    assert "document" in payload["selection_rule"]
    assert payload["eval_accessed"] is False


def test_configuration_expansion_applies_R_only_where_registered() -> None:
    rows = expand_configurations(
        ("mean_pool", "ba_att", "pulsecol", "hybrid_topk"),
        (0.125, 0.25),
        (1, 4, 16),
        model_name="dream",
    )
    assert len(rows) == 2 + 6 + 2 + 6
    pulse = [row for row in rows if row.member == "pulsecol"]
    assert {row.refresh_period for row in pulse} == {8}
    assert all(row.refresh_policy == "official" for row in pulse)


def test_budget_projection_separates_full_tuning_sweep_from_reduced_eval() -> None:
    counts = phase_plan_counts(eval_docs=280, models=2)
    assert counts["tuning"]["configurations_per_model"] == 26
    assert counts["tuning"]["hooked_forwards"] == 2 * 32 * 4 * 26
    assert counts["eval"]["total_hooked_conditions"] == 11
    assert counts["eval"]["hooked_forwards"] == (
        counts["eval"]["base_cell_states"] * 11
    )
    units = {
        "teacher_forward": 1.0,
        "hooked_forward": {
            name: 1.0
            for name in (
                "mean_pool",
                "mean_pool_mc",
                "nystrom",
                "hybrid_pool",
                "random_projection",
                "sliding_window",
                "topk",
                "ba_att",
                "pulsecol",
            )
        },
        "metrics": 1.0,
        "profiling_per_layer": 1.0,
        "rollout_per_step": 1.0,
    }
    projection = build_phase_projection(units, eval_docs=280, models=2)
    assert projection["counts"] == counts
    assert "tuning_phase" in projection and "eval_phase" in projection
    assert projection["contraction_reassessment"]["already_applied"] == [
        "drop_tier_o",
        "drop_rho_endpoints_1_16_and_1_2",
    ]


def test_hybrid_topk_refresh_state_reuses_far_routing_on_cpu() -> None:
    generator = torch.Generator().manual_seed(77)
    q = torch.randn((2, 12, 4), generator=generator)
    k = torch.randn((2, 12, 4), generator=generator)
    v = torch.randn((2, 12, 4), generator=generator)
    refreshed = hybrid_topk(q, k, v, window_width=3, far_top_k=2)
    cached = hybrid_topk(
        q,
        k,
        v,
        window_width=3,
        far_top_k=2,
        state=refreshed.metadata["state"],
        refresh=False,
    )
    torch.testing.assert_close(cached.output, refreshed.output)
    assert cached.metadata["refreshed"] is False
    assert cached.flops.total < refreshed.flops.total
