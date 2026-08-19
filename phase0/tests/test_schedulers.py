"""CPU invariants for the faithful LLaDA scheduler port."""

from __future__ import annotations

import pytest
import torch

from phase0.src.rollout import run_scheduler_rollout
from phase0.src.schedulers import (
    LLaDAScheduler,
    SchedulerOutput,
    add_gumbel_noise,
    get_num_transfer_tokens,
    llada_generate,
)


MASK_ID = 8


class PositionConfidenceModel:
    """Argmax token and its confidence are unique functions of position."""

    def forward_logits(
        self,
        ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        step: int | None = None,
    ) -> torch.Tensor:
        del attention_mask, step
        batch, length = ids.shape
        logits = torch.full((batch, length, MASK_ID), -4.0, device=ids.device)
        positions = torch.arange(length, device=ids.device)
        target = positions.remainder(MASK_ID)
        strength = 0.25 * (positions + 1).float()
        logits[:, positions, target] = strength
        return logits


def _run(**overrides) -> SchedulerOutput:
    kwargs = dict(
        steps=4,
        gen_length=8,
        block_length=4,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=MASK_ID,
        return_trace=True,
    )
    kwargs.update(overrides)
    result = llada_generate(PositionConfidenceModel(), torch.tensor([[2, 3]]), **kwargs)
    assert isinstance(result, SchedulerOutput)
    return result


def test_temperature_zero_is_deterministic_across_rng_states() -> None:
    torch.manual_seed(1)
    first = _run()
    torch.manual_seed(987654)
    second = _run()
    assert torch.equal(first.sequences, second.sequences)
    assert first.trace == second.trace


def test_temperature_zero_gumbel_path_does_not_consume_rng() -> None:
    logits = torch.randn(2, 3, 5)
    before = torch.random.get_rng_state()
    observed = add_gumbel_noise(logits, 0.0)
    after = torch.random.get_rng_state()
    assert observed is logits
    assert torch.equal(before, after)


@pytest.mark.parametrize(
    ("mask_count", "steps", "expected"),
    [
        (8, 4, [2, 2, 2, 2]),
        (7, 4, [2, 2, 2, 1]),
        (2, 4, [1, 1, 0, 0]),
    ],
)
def test_linear_transfer_count_split(mask_count: int, steps: int, expected: list[int]) -> None:
    mask_index = torch.zeros(1, 9, dtype=torch.bool)
    mask_index[:, :mask_count] = True
    actual = get_num_transfer_tokens(mask_index, steps)
    assert actual.tolist() == [expected]


def test_mask_count_strictly_decreases_when_steps_do_not_exceed_block_size() -> None:
    result = _run()
    counts = [step.mask_count_after[0] for step in result.trace]
    assert all(after < before for before, after in zip([8, *counts[:-1]], counts))


def test_final_state_contains_no_generation_masks() -> None:
    result = _run()
    assert not torch.any(result.sequences[:, 2:] == MASK_ID)


def test_already_fixed_tokens_never_change() -> None:
    result = _run()
    previous = torch.full_like(result.sequences, MASK_ID)
    previous[:, :2] = torch.tensor([[2, 3]])
    for state in result.history:
        fixed = previous != MASK_ID
        assert torch.equal(state[fixed], previous[fixed])
        previous = state


def test_blocks_are_completed_left_to_right() -> None:
    result = _run()
    prompt_length = 2
    first_block_end = prompt_length + 4
    for step in result.trace[:2]:
        assert all(index < first_block_end for index in step.transfer_indices[0])
    assert not torch.any(result.history[1][:, prompt_length:first_block_end] == MASK_ID)
    assert torch.all(result.history[1][:, first_block_end:] == MASK_ID)
    for step in result.trace[2:]:
        assert all(index >= first_block_end for index in step.transfer_indices[0])


def test_trace_transfer_counts_follow_precomputed_schedule() -> None:
    result = _run()
    assert [len(step.transfer_indices[0]) for step in result.trace] == [2, 2, 2, 2]
    assert [step.block for step in result.trace] == [0, 0, 1, 1]
    assert [step.step_in_block for step in result.trace] == [0, 1, 0, 1]


def test_low_confidence_policy_fixes_highest_confidence_positions_first() -> None:
    result = _run(steps=2, gen_length=4, block_length=4)
    # Confidence grows strictly with absolute position in the toy model.
    assert set(result.trace[0].transfer_indices[0]) == {4, 5}
    assert set(result.trace[1].transfer_indices[0]) == {2, 3}


def test_trace_indices_are_exactly_newly_fixed_positions() -> None:
    result = _run()
    previous = torch.full_like(result.sequences, MASK_ID)
    previous[:, :2] = torch.tensor([[2, 3]])
    for state, step in zip(result.history, result.trace):
        newly_fixed = (previous == MASK_ID) & (state != MASK_ID)
        observed = set(torch.nonzero(newly_fixed[0], as_tuple=False).flatten().tolist())
        assert observed == set(step.transfer_indices[0])
        previous = state


def test_rollout_scheduler_interface_delegates_to_llada_scheduler() -> None:
    scheduler = LLaDAScheduler(PositionConfidenceModel(), mask_token_id=MASK_ID)
    result = run_scheduler_rollout(
        scheduler,
        torch.tensor([[2, 3]]),
        steps=2,
        gen_length=4,
        block_length=4,
        temperature=0.0,
        return_trace=True,
    )
    assert isinstance(result, SchedulerOutput)
    assert result.trace[-1].mask_count_after == (0,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 4, "gen_length": 5, "block_length": 4},
        {"steps": 3, "gen_length": 8, "block_length": 4},
    ],
)
def test_invalid_block_or_step_layout_is_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        llada_generate(
            PositionConfidenceModel(),
            torch.tensor([[2, 3]]),
            mask_id=MASK_ID,
            **kwargs,
        )
