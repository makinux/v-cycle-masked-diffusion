"""CPU checks for W2 state sampling, blinding, aggregation, and n_eval."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.scripts.w2_neval import (
    CORE_INDICES,
    SECONDARY_INDICES,
    candidate_grid,
    choose_n_eval,
    estimate_pilot_structure,
    evaluate_model_gate,
    model_gate_parameters,
    simulate_power,
    simulate_sensitivity,
)
from phase0.src.adapters import BaseModelAdapter
from phase0.src.measurement import (
    SampledState,
    equally_spaced_indices,
    generate_sgen_states,
    make_blind_assignment,
    measure_sampled_states,
    sample_high_band_states,
    seal_blind_map,
)
from phase0.src.schedulers import LLaDAScheduler, SchedulerOutput, SchedulerTraceStep


class _ToyAttention(nn.Module):
    def __init__(self, width: int = 12, heads: int = 3) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.heads = heads

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        head_dim = width // self.heads
        q, k, v = self.qkv(hidden).chunk(3, dim=-1)

        def split(value: torch.Tensor) -> torch.Tensor:
            return value.view(batch, length, self.heads, head_dim).transpose(1, 2)

        attended = F.scaled_dot_product_attention(split(q), split(k), split(v))
        return hidden + self.proj(attended.transpose(1, 2).reshape(batch, length, width))


class _ToyModel(nn.Module):
    def __init__(self, vocab: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, 12)
        self.attention = _ToyAttention()
        self.head = nn.Linear(12, vocab, bias=False)
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=3,
        )

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        hidden = self.attention(self.embedding(input_ids))
        return SimpleNamespace(logits=self.head(hidden))


class _ToyAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__(
            repo="toy", mask_token_id=63, device_map="cpu", torch_dtype=torch.float32
        )
        torch.manual_seed(101)
        self._model = _ToyModel().eval()
        self._register_runtime_pre_hook()

    def forward_logits(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        step: int | None = None,
    ) -> torch.Tensor:
        logits = super().forward_logits(ids, attention_mask=attention_mask, step=step)
        # A scheduler must never choose the mask symbol as a generated token.
        logits = logits.clone()
        logits[..., self.mask_token_id] = -100.0
        return logits

    def scheduler(self) -> LLaDAScheduler:
        return LLaDAScheduler(self, mask_token_id=self.mask_token_id)


def _trace_step(step: int, transferred: tuple[int, ...]) -> SchedulerTraceStep:
    return SchedulerTraceStep(
        step=step,
        block=0,
        step_in_block=step,
        mask_count_before=(0,),
        mask_count_after=(0,),
        transfer_indices=(transferred,),
    )


def test_equal_interval_high_band_sampling_includes_band_endpoints() -> None:
    mask = 99
    history = []
    trace = []
    for index, masked in enumerate((19, 18, 17, 16, 15, 14)):
        state = torch.arange(22).reshape(1, -1)
        state[:, 2 : 2 + masked] = mask
        history.append(state)
        trace.append(_trace_step(index, (2 + masked,)))
    output = SchedulerOutput(history[-1], tuple(history), tuple(trace))
    sampled = sample_high_band_states(
        output,
        prompt_length=2,
        mask_token_id=mask,
        states_per_traj=3,
    )
    assert equally_spaced_indices(5, 3) == (0, 2, 4)
    assert [state.history_index for state in sampled] == [0, 2, 4]
    assert [state.mask_ratio for state in sampled] == pytest.approx([0.95, 0.85, 0.75])


def test_blind_assignment_is_fixed_and_map_is_separate() -> None:
    assignment = make_blind_assignment(77)
    assert assignment == make_blind_assignment(77)
    assert set(assignment) == {"arm_A", "arm_B"}
    assert {item["family"] for item in assignment.values()} == {"pool", "sparse"}
    destination = Path("phase0/.pytest-tmp/pilot_blind_map_test.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    try:
        seal_blind_map(destination, assignment, seed=77)
        sealed = json.loads(destination.read_text(encoding="utf-8"))
        assert sealed["sealed"] and sealed["assignment"] == assignment
        # Idempotent validation is allowed, but a conflicting fixed seed is not.
        seal_blind_map(destination, assignment, seed=77)
        with pytest.raises(RuntimeError, match="conflicting"):
            seal_blind_map(destination, make_blind_assignment(78), seed=78)
    finally:
        destination.unlink(missing_ok=True)


def test_toy_official_trace_and_blinded_document_aggregation() -> None:
    adapter = _ToyAdapter()
    sampled = generate_sgen_states(
        adapter,
        torch.tensor([[1]]),
        model_name="llada",
        trajectory_seed=19,
        gen_length=16,
        steps=8,
        states_per_traj=2,
    )
    assert len(sampled) == 2
    assert [item.mask_ratio for item in sampled] == pytest.approx([0.875, 0.75])
    row = measure_sampled_states(
        adapter,
        sampled,
        prompt_length=1,
        blind_assignment=make_blind_assignment(77),
    )
    assert not row["failed"] and row["states_measured"] == 2
    assert set(row["arms"]) == {"arm_A", "arm_B"}
    for arm in row["arms"].values():
        assert arm["position_count"] > 0
        assert 0 <= arm["entropy_floor_exclusion_rate"] <= 1
        assert 0 <= arm["topk_jaccard_median"] <= 1
        assert arm["i_match"]["rho"] == pytest.approx(1 / 8)
    # The analysis-facing row may not disclose either member name.
    serialized = json.dumps(row)
    assert "mean_pool_mc" not in serialized and "ba_att" not in serialized
    assert len(row["state_values"]) == 2


def _synthetic_pilot(model: str, shift: float) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    rates = (0.75, 0.80, 0.85, 0.90)
    for document in range(12):
        jitter = 0.002 * (document - 5.5)
        states = []
        for state_index, rate in enumerate(rates):
            dkl = shift + jitter + 0.001 * state_index
            dnkl = 0.5 * shift + jitter + 0.002 * state_index
            dj = 0.01 * np.sin(document + state_index)
            states.append(
                {
                    "generated_suffix_mask_ratio": rate,
                    "arms": {
                        "arm_A": {
                            "delta_kl_median": 0.05 + jitter,
                            "entropy_floor_exclusion_rate": 0.10 + 0.01 * (state_index % 2),
                        },
                        "arm_B": {
                            "delta_kl_median": 0.05 + jitter + dkl,
                            "entropy_floor_exclusion_rate": 0.11 + 0.01 * (state_index % 2),
                        },
                    },
                    "arm_B_minus_arm_A": {
                        "delta_kl_median": dkl,
                        "delta_nkl_median": dnkl,
                        "delta_jaccard": dj,
                    },
                }
            )
        rows.append(
            {
                "failed": False,
                "arms": {
                    "arm_A": {"delta_kl_median": 0.05 + jitter},
                    "arm_B": {"delta_kl_median": 0.05 + jitter + shift},
                },
                "arm_B_minus_arm_A": {
                    "delta_kl_median": shift + jitter,
                    "delta_nkl_median": 0.5 * shift + jitter,
                    "delta_jaccard_median": 0.01 * np.sin(document),
                },
                "state_values": states,
            }
        )
    rows.append({"failed": True, "failure": {"type": "SyntheticFailure"}})
    return {"model": model, "rows": rows}


def test_structure_estimation_and_neval_simulation_use_actual_gate() -> None:
    structures = {
        "llada": estimate_pilot_structure(_synthetic_pilot("llada", 0.02)),
        "dream": estimate_pilot_structure(_synthetic_pilot("dream", 0.025)),
    }
    for structure in structures.values():
        assert structure["documents_successful"] == 12
        assert structure["failure_rate"] == pytest.approx(1 / 13)
        assert set(structure["sd"]) == {
            "E1-P",
            "E2",
            "E3",
            "E4",
            "E5",
            "E6",
            "E7",
        }
        assert np.linalg.eigvalsh(np.asarray(structure["covariance"])).min() > 0
        assert set(structure["sd_bootstrap_95"]) == set(structure["sd"])

    llada_parameters = model_gate_parameters(structures["llada"])
    assert llada_parameters["margins"][0] == 0
    assert llada_parameters["margins"][1] == pytest.approx(
        0.15 * structures["llada"]["sd"]["E2"]
    )
    assert llada_parameters["margins"][3] == pytest.approx(
        -0.30 * structures["llada"]["sd"]["E4"]
    )
    assert llada_parameters["design_truths"][0] == pytest.approx(
        0.5 * structures["llada"]["sd"]["E1-P"]
    )
    assert candidate_grid() == list(range(24, 97, 8)) + list(range(112, 257, 16))

    # Deterministic design-truth documents prove that model-specific A0R margin
    # endpoints, four-test Holm, and the three secondary decisions are executed.
    parameters = llada_parameters
    values = np.broadcast_to(parameters["design_truths"], (4, 24, 7)).copy()
    available = np.ones_like(values, dtype=bool)
    gate = evaluate_model_gate(
        values,
        available,
        margins=parameters["margins"],
        bootstrap_resamples=499,
        seed=3,
    )
    assert np.all(gate["passed"])

    simulation = simulate_power(
        structures,
        candidates=(8, 16),
        iterations=24,
        bootstrap_resamples=499,
        seed=9,
    )
    assert [row["n"] for row in simulation] == [8, 16]
    assert all(0 <= row["conjunction_probability"] <= 1 for row in simulation)
    decision = choose_n_eval(
        [
            {"n": 24, "conjunction_probability": 0.79},
            {"n": 32, "conjunction_probability": 0.80},
        ]
    )
    assert decision["minimum_candidate_n"] == 32
    assert decision["n_eval"] == 40


def test_a0r_g0_core_does_not_depend_on_secondary_failures() -> None:
    structure = estimate_pilot_structure(
        _synthetic_pilot("llada", 0.02), sd_bootstrap_resamples=99
    )
    parameters = model_gate_parameters(structure)
    document = parameters["design_truths"].copy()
    document[SECONDARY_INDICES] = (0.0, 0.0, 0.0)
    values = np.broadcast_to(document, (3, 24, 7)).copy()
    available = np.ones_like(values, dtype=bool)
    gate = evaluate_model_gate(
        values,
        available,
        margins=parameters["margins"],
        bootstrap_resamples=199,
        seed=17,
    )
    assert np.all(gate["passed"][:, CORE_INDICES])
    assert not np.any(gate["passed"][:, SECONDARY_INDICES])


def test_both_arm_directions_are_symmetric_and_worse_side_is_adopted() -> None:
    structures = {
        "llada": estimate_pilot_structure(
            _synthetic_pilot("llada", 0.02), sd_bootstrap_resamples=99
        ),
        "dream": estimate_pilot_structure(
            _synthetic_pilot("dream", 0.025), sd_bootstrap_resamples=99
        ),
    }
    # Removing all cross-estimand covariance makes the two mapping directions
    # theoretically equivalent. Finite Monte Carlo results must agree within
    # their joint 4-SE envelope, and the reported value must be the lower one.
    for structure in structures.values():
        sd = np.asarray([structure["sd"][name] for name in structure["sd"]])
        structure["covariance"] = np.diag(sd**2).tolist()
        structure["failure_rate"] = 0.0
        structure["high_band_valid_t_probability"] = 0.99
        structure["exclusion_icc"] = 0.0
    row = simulate_power(
        structures,
        candidates=(24,),
        iterations=256,
        bootstrap_resamples=99,
        seed=29,
    )[0]
    direction = row["direction_results"]
    lower = direction[0]["conjunction_probability"]
    higher = direction[1]["conjunction_probability"]
    joint_se = np.sqrt(
        direction[0]["monte_carlo_standard_error"] ** 2
        + direction[1]["monte_carlo_standard_error"] ** 2
    )
    assert higher - lower <= 4 * joint_se + 1 / 256
    assert row["conjunction_probability"] == lower
    assert [item["rank"] for item in direction] == ["lower_power", "higher_power"]


def test_a0r_coefficient_sensitivity_smoke() -> None:
    structures = {
        "llada": estimate_pilot_structure(
            _synthetic_pilot("llada", 0.02), sd_bootstrap_resamples=49
        ),
        "dream": estimate_pilot_structure(
            _synthetic_pilot("dream", 0.025), sd_bootstrap_resamples=49
        ),
    }
    sensitivity = simulate_sensitivity(
        structures,
        candidates=(24,),
        iterations=8,
        bootstrap_resamples=49,
        seed=31,
    )
    assert len(sensitivity) == 9
    assert {
        (row["margin_coefficient"], row["sesoi_coefficient"])
        for row in sensitivity
    } == {
        (margin, sesoi)
        for margin in (0.10, 0.15, 0.20)
        for sesoi in (0.4, 0.5, 0.6)
    }
    assert all(len(row["simulation"][0]["direction_results"]) == 2 for row in sensitivity)
