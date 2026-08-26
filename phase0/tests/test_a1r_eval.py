"""CPU toy tests for the A1R bridge and interruptible W4 estimands."""

from __future__ import annotations

import pytest
import torch

from phase0.scripts.a1r_bridge import summarize_bridge_documents
from phase0.scripts.a1r_decide import evaluate_bridge_ratios
from phase0.scripts.w2_neval import ESTIMANDS, model_gate_parameters
from phase0.scripts.w4_eval import (
    audit_family_attempt,
    compute_eval_estimands,
    resume_document_condition,
    select_active_attempt,
)
from phase0.src.hooks import BatchedHookContext
from phase0.src.w3 import W3AccountingHook


def test_bridge_document_sd_is_ddof_one_and_arm_reversal_invariant() -> None:
    documents = [
        {
            "pool": {"E2": 1.0, "E3": 0.10, "E4": 0.9},
            "sparse": {"E2": 2.0, "E3": 0.20, "E4": 0.7},
        },
        {
            "pool": {"E2": 2.0, "E3": 0.25, "E4": 0.8},
            "sparse": {"E2": 4.0, "E3": 0.55, "E4": 0.5},
        },
        {
            "pool": {"E2": 4.0, "E3": 0.40, "E4": 0.7},
            "sparse": {"E2": 7.0, "E3": 0.90, "E4": 0.3},
        },
    ]
    summary = summarize_bridge_documents(documents, bootstrap_resamples=100, seed=7)
    # E2 paired document values are [1,2,3].
    assert summary["E2"]["sd_bridge"] == pytest.approx(1.0)
    assert summary["E2"]["sd_ddof"] == 1
    assert summary["E2"]["sd_bootstrap_95"]["valid_resamples"] == 100

    reversed_documents = [
        {"pool": row["sparse"], "sparse": row["pool"]} for row in documents
    ]
    reversed_summary = summarize_bridge_documents(
        reversed_documents, bootstrap_resamples=100, seed=7
    )
    for estimand in ("E2", "E3", "E4"):
        assert reversed_summary[estimand]["sd_bridge"] == pytest.approx(
            summary[estimand]["sd_bridge"]
        )
        assert reversed_summary[estimand]["absolute_arm_correlation"] == pytest.approx(
            summary[estimand]["absolute_arm_correlation"]
        )


def test_bridge_ratio_inclusive_boundaries_and_outside_values() -> None:
    pilot = {
        model: {"E2": 1.0, "E3": 2.0, "E4": 4.0}
        for model in ("llada", "dream")
    }
    bridge = {
        "llada": {"E2": 0.8, "E3": 2.5, "E4": 4.0},
        "dream": {"E2": 1.0, "E3": 2.0, "E4": 3.2},
    }
    inside = evaluate_bridge_ratios(bridge, pilot)
    assert inside["bridge_ok"]
    assert inside["ratios"]["llada"]["E2"]["within_inclusive_band"]
    assert inside["ratios"]["llada"]["E3"]["within_inclusive_band"]

    bridge["dream"]["E4"] = 5.000001
    outside = evaluate_bridge_ratios(bridge, pilot)
    assert not outside["bridge_ok"]
    assert outside["margin_sd_overrides"] == {"dream": {"E4": 5.000001}}


def test_bridge_margin_override_does_not_change_pilot_design_truth() -> None:
    structure = {"sd": {name: float(index + 1) for index, name in enumerate(ESTIMANDS)}}
    base = model_gate_parameters(structure)
    changed = model_gate_parameters(structure, margin_sd_overrides={"E2": 20.0, "E4": 40.0})
    assert changed["margins"][1] == pytest.approx(3.0)
    assert changed["margins"][3] == pytest.approx(-12.0)
    assert changed["margins"][2] == pytest.approx(base["margins"][2])
    assert changed["design_truths"] == pytest.approx(base["design_truths"])


def _metric_document(document_id: str, kl: float = 1.0) -> dict[str, object]:
    return {
        "document_id": document_id,
        "status": "ok",
        "position_pair_kl_median": kl,
        "entropy_normalized_kl_median": kl / 10,
        "topk_jaccard_median": 0.8,
        "state_values": [
            {
                "official_step": 1,
                "mask_ratio": 0.75,
                "entropy_normalized_kl_median": kl / 10,
            },
            {
                "official_step": 2,
                "mask_ratio": 0.95,
                "entropy_normalized_kl_median": kl / 5,
            },
        ],
    }


def test_eval_budget_disqualification_and_frozen_fallback_hook() -> None:
    documents = [_metric_document(f"d{i}") for i in range(20)]
    dense = [100.0] * 20
    # At rho=1/8 the cap is 14.375; exactly one missing document is 5%, not >5%.
    one_bad = [10.0] * 20
    one_bad[0] = 15.0
    primary_ok = audit_family_attempt(documents, dense, one_bad)
    assert primary_ok["missing_rate"] == pytest.approx(0.05)
    assert not primary_ok["disqualified"]

    two_bad = one_bad.copy()
    two_bad[1] = 15.0
    primary_bad = audit_family_attempt(documents, dense, two_bad)
    assert primary_bad["disqualified"]
    fallback_ok = audit_family_attempt(documents, dense, [10.0] * 20)
    attempts = [
        {"rank": "primary", "audit": primary_bad},
        {"rank": "runner_up", "audit": fallback_ok},
    ]
    assert select_active_attempt(attempts) is attempts[1]


def test_eval_condition_resume_preserves_successes_and_failures() -> None:
    condition: dict[str, object] = {"documents": []}
    calls: list[str] = []
    saves: list[int] = []

    def measure(index: int, document_id: str) -> dict[str, object]:
        calls.append(document_id)
        if index == 1:
            raise RuntimeError("toy failure")
        return _metric_document(document_id)

    def persist() -> None:
        saves.append(len(condition["documents"]))  # type: ignore[arg-type]

    ids = ["a", "b", "c"]
    resume_document_condition(condition, ids, measure, persist)
    assert calls == ids
    assert saves == [1, 2, 3]
    assert condition["documents"][1]["status"] == "failed"  # type: ignore[index]

    # A second invocation is a no-op, including for the recorded failure.
    resume_document_condition(condition, ids, measure, persist)
    assert calls == ids
    assert saves == [1, 2, 3]


def test_eval_estimands_and_explicit_secondary_unavailability() -> None:
    ids = ["a", "b"]
    pool = {"a": _metric_document("a", 1.0), "b": _metric_document("b", 2.0)}
    sparse = {"a": _metric_document("a", 1.5), "b": _metric_document("b", 3.0)}
    nulls = [
        {"a": _metric_document("a", 3.0 + seed), "b": _metric_document("b", 4.0 + seed)}
        for seed in range(5)
    ]
    e7_pool = {"a": _metric_document("a", 0.2), "b": _metric_document("b", 0.4)}
    e7_sparse = {"a": _metric_document("a", 0.5), "b": _metric_document("b", 1.0)}
    result = compute_eval_estimands(
        document_ids=ids,
        pool_documents=pool,
        sparse_documents=sparse,
        null_documents=nulls,
        e7_pool_documents=e7_pool,
        e7_sparse_documents=e7_sparse,
    )
    assert result["E1-P"]["document_values"]["a"] == pytest.approx(4.0)
    assert result["E2"]["document_values"] == pytest.approx({"a": 0.5, "b": 1.0})
    assert result["E3"]["document_values"] == pytest.approx({"a": 0.05, "b": 0.1})
    assert result["E4"]["document_values"] == pytest.approx({"a": 0.0, "b": 0.0})
    assert result["E7"]["document_values"] == pytest.approx({"a": 0.3, "b": 0.6})
    assert result["E5"]["status"] == "indeterminate_range_requirements"
    assert not result["E5"]["range_requirements_met"]
    assert result["E6"]["status"] == "not_measured_deferred_band_rollout"
    assert result["E6"]["estimate"] is None


def test_e7_hook_replaces_only_frozen_layer_head_pairs() -> None:
    generator = torch.Generator().manual_seed(3)
    dense = torch.randn(1, 2, 4, 2, generator=generator)
    q = torch.randn(1, 2, 4, 2, generator=generator)
    k = torch.randn(1, 2, 4, 2, generator=generator)
    v = torch.randn(1, 2, 4, 2, generator=generator)
    context = BatchedHookContext(
        layer=0,
        query_head=torch.tensor([[0, 1]]),
        kv_head=torch.tensor([[0, 1]]),
        mask_ratio=torch.ones(1, 2),
        step=torch.ones(1, 2, dtype=torch.long),
    )
    hook = W3AccountingHook(
        "sliding_window",
        {"window_width": 1},
        refresh_period=None,
        head_ids={(0, 1)},
    )
    output = hook.apply_batched(dense, context, q=q, k=k, v=v)
    assert torch.equal(output[:, 0], dense[:, 0])
    assert not torch.equal(output[:, 1], dense[:, 1])

    other_layer = BatchedHookContext(
        layer=1,
        query_head=context.query_head,
        kv_head=context.kv_head,
        mask_ratio=context.mask_ratio,
        step=context.step,
    )
    assert torch.equal(hook.apply_batched(dense, other_layer, q=q, k=k, v=v), dense)
