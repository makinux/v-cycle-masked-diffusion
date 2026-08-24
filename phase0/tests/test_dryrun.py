"""CPU-only checks for the W1 dry-run timing and extrapolation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.scripts.w1_dryrun import (
    BenchmarkConfig,
    TIER_D_MEMBERS,
    benchmark_callable,
    build_projection,
    extrapolate_gpu_time,
    load_benchmark_documents,
    metric_suite,
    parse_args,
    plan_counts,
    reproject_from_report,
    run_dryrun,
)
from phase0.src.adapters import BaseModelAdapter
from phase0.src.hooks import NoOpAttentionHook
from phase0.src.schedulers import LLaDAScheduler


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

        def heads(value: torch.Tensor) -> torch.Tensor:
            return value.view(batch, length, self.heads, head_dim).transpose(1, 2)

        attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return hidden + self.output(attended)


class _ToyLogitsModel(nn.Module):
    """Small callable random model: vocabulary 512 and tested at L=64."""

    def __init__(self, vocab: int = 512, hidden_size: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden_size)
        self.layers = nn.ModuleList([_ToyAttentionBlock(hidden_size, heads)])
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
            mask_token_id=511,
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        torch.manual_seed(17)
        self._model = _ToyLogitsModel().eval()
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

    def scheduler(self) -> LLaDAScheduler:
        return LLaDAScheduler(self, mask_token_id=self.mask_token_id)


def _unit_seconds(value: float) -> dict[str, object]:
    return {
        "teacher_forward": value,
        "hooked_forward": {name: value for name in TIER_D_MEMBERS},
        "metrics": value,
        "profiling_per_layer": value,
        "rollout_per_step": value,
    }


@pytest.fixture()
def workspace_tmp() -> Path:
    path = Path("phase0/tests/.runtime") / uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def test_benchmark_callable_reports_requested_repeats_on_cpu() -> None:
    calls: list[int] = []
    timing, output = benchmark_callable(
        lambda: calls.append(len(calls)) or len(calls),
        device=torch.device("cpu"),
        warmups=1,
        repeats=3,
    )
    assert output == 4
    assert len(timing.samples_seconds) == 3
    assert timing.warmups == 1 and timing.repeats == 3
    assert timing.mean_seconds >= 0


def test_metric_suite_transfers_only_device_reduced_scalars() -> None:
    generator = torch.Generator().manual_seed(41)
    teacher = torch.randn((1, 16, 73), generator=generator, dtype=torch.bfloat16)
    hooked = torch.randn((1, 16, 73), generator=generator, dtype=torch.bfloat16)
    result = metric_suite(
        teacher,
        hooked,
        top_k=4,
        maximum_chunk_elements=2 * teacher.shape[-1],
    )
    assert result["positions"] == 16 and result["vocab"] == 73
    assert result["top_k"] == 4
    assert "top2k_kendall_tau_b" in result
    assert result["host_transfer_values"] == 5
    assert result["host_transfer_bytes"] == 5 * torch.tensor(0.0).element_size()


def test_cli_members_and_repeats_are_parsed() -> None:
    args = parse_args(
        [
            "--model",
            "llada",
            "--members",
            "mean_pool,topk",
            "--repeats",
            "5",
            "--eval-docs",
            "280",
        ]
    )
    assert args.members == ("mean_pool", "topk")
    assert args.repeats == 5
    assert args.eval_docs == 280

    reproject = parse_args(["--reproject-from", "old.json", "--eval-docs", "280"])
    assert reproject.model is None
    assert reproject.reproject_from == Path("old.json")


def test_missing_corpus_manifest_automatically_falls_back_to_random_ids() -> None:
    adapter = _ToyAdapter()
    config = BenchmarkConfig(
        seq_len=64,
        docs=2,
        rollout_steps=2,
        rollout_seq_len=64,
        warmups=0,
        repeats=1,
        profile_rank=8,
    )
    ids, masks, info = load_benchmark_documents(
        adapter,
        config,
        random_ids=False,
        corpus_dir=Path("phase0/data/definitely_missing_dryrun_test"),
    )
    assert len(ids) == len(masks) == 2
    assert ids[0].shape == masks[0].shape == (1, 64)
    assert info["source"] == "random_ids"
    assert info["automatic_fallback"]


def test_full_grid_count_formula_and_component_extrapolation() -> None:
    counts = plan_counts()
    assert counts["teacher_forwards"] == 2 * 11 * 2 * (32 + 64)
    assert counts["hooked_forwards_all_members"] == pytest.approx(
        2 * 11 * 2 * 9 * 4 * (1.0 + 1.3) * (32 + 64)
    )
    assert counts["profiling_layers"] == 2 * 11 * (32 + 28) * 8
    assert counts["rollout_steps"] == 128 * 256 * 8 * 2

    estimate = extrapolate_gpu_time(_unit_seconds(1.0))
    expected_seconds = (
        counts["teacher_forwards"]
        + counts["hooked_forwards_all_members"]
        + counts["metric_pairs"]
        + counts["profiling_layers"]
        + counts["rollout_steps"]
        + counts["pilot_steps"]
    )
    assert estimate["total_gpu_hours"] == pytest.approx(expected_seconds / 3600)

    expanded = plan_counts(eval_docs=280)
    assert expanded["teacher_forwards"] == 2 * 11 * 2 * (32 + 280)
    assert expanded["teacher_forwards"] > counts["teacher_forwards"]


def test_existing_json_can_be_reprojected_without_measurement(
    workspace_tmp: Path,
) -> None:
    source_path = workspace_tmp / "dryrun.json"
    units = _unit_seconds(1.0)
    source = {
        "schema_version": 1,
        "created_at_utc": "2026-08-21T00:00:00+00:00",
        "model": "llada",
        "arguments": {"members": list(TIER_D_MEMBERS)},
        "full_grid_constants": {"sequences": {"tuning": 32, "eval_assumed": 64}},
        "ASSUMPTIONS": ["source assumption"],
        "unit_costs_seconds": {
            "teacher_forward": {"mean_seconds": units["teacher_forward"]},
            "hooked_forward": {
                name: {"mean_seconds": value}
                for name, value in units["hooked_forward"].items()
            },
            "metrics_logits_pair": {"mean_seconds": units["metrics"]},
            "profiling_per_layer": {
                "mean_seconds": units["profiling_per_layer"]
            },
            "rollout_per_step": {"mean_seconds": units["rollout_per_step"]},
        },
    }
    source_path.write_text(json.dumps(source), encoding="utf-8")

    report = reproject_from_report(source_path, eval_docs=280)
    assert report["mode"] == "reprojection_without_measurement"
    assert report["arguments"]["eval_docs"] == 280
    assert report["full_grid_constants"]["sequences"]["eval_assumed"] == 280
    assert report["projection"]["base"]["eval_docs"] == 280
    assert report["projection"]["base"]["plan_counts"]["teacher_forwards"] == (
        2 * 11 * 2 * (32 + 280)
    )
    reconfirmation = report["budget_reconfirmation"]
    assert reconfirmation["trigger_gpu_days"] == 17.5
    assert reconfirmation["after_tier_o_and_rho_endpoints_gpu_days"] == (
        report["projection"]["degradation"]["ordered_stages"][1]["total_gpu_days"]
    )
    assert "No benchmark was rerun" in report["ASSUMPTIONS"][-1]


def test_overage_applies_all_four_degradation_stages_in_order() -> None:
    projection = build_projection(_unit_seconds(100.0))
    degradation = projection["degradation"]
    assert degradation["triggered"]
    stages = degradation["ordered_stages"]
    assert [stage["stage"] for stage in stages] == [
        "drop_tier_o",
        "drop_rho_endpoints_1_16_and_1_2",
        "drop_layer_band_mode",
        "halve_s_fwd_sequences",
    ]
    assert [stage["total_gpu_days"] for stage in stages] == sorted(
        (stage["total_gpu_days"] for stage in stages), reverse=True
    )
    assert "topk" not in stages[0]["retained_members"]
    assert stages[1]["budget_points"] == 2
    assert stages[2]["layer_mode_weight"] == 1.0
    assert stages[3]["s_fwd_scale"] == 0.5


def test_toy_adapter_runs_measurement_metrics_profile_rollout_and_projection() -> None:
    adapter = _ToyAdapter()
    report = run_dryrun(
        adapter,
        model_name="llada",
        config=BenchmarkConfig(
            seq_len=64,
            docs=1,
            rollout_steps=2,
            rollout_seq_len=64,
            warmups=0,
            repeats=1,
            profile_rank=16,
            metric_top_k=8,
        ),
        random_ids=True,
    )
    assert report["model_shape"]["vocab_size"] == 512
    assert report["model_shape"]["seq_len"] == 64
    assert set(report["unit_costs_seconds"]["hooked_forward"]) == set(TIER_D_MEMBERS)
    overhead = report["unit_costs_seconds"]["hooked_overhead_multipliers_vs_teacher"]
    assert set(overhead) == set(TIER_D_MEMBERS)
    assert all(value >= 0 for value in overhead.values())
    assert report["metric_sample"]["positions"] == 64
    assert report["metric_sample"]["vocab"] == 512
    assert report["profiling_sample"]["rsvd_rank"] == 16
    assert report["unit_costs_seconds"]["rollout_per_step"]["mean_seconds"] >= 0
    assert report["projection"]["base"]["total_gpu_days"] >= 0
    assert report["input"]["source"] == "random_ids"
    assert adapter.forward_hook_types[0] is NoOpAttentionHook
