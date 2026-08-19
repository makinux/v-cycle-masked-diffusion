"""Model-agnostic band-replacement rollout and cumulative-KL records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from .metrics import paired_kl


@dataclass(frozen=True)
class ScheduleStep:
    index: int
    mask_ratio: float


@dataclass(frozen=True)
class ModelStepResult:
    distribution: np.ndarray
    next_state: Any
    unmasked_tokens: int = 0
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class RolloutStepRecord:
    step: int
    mask_ratio: float
    replaced: bool
    kl: float
    cumulative_kl: float
    unmasked_tokens: int


@dataclass(frozen=True)
class RolloutResult:
    final_state: Any
    steps: tuple[RolloutStepRecord, ...]

    @property
    def cumulative_kl(self) -> float:
        return self.steps[-1].cumulative_kl if self.steps else 0.0


def deterministic_subsample(items: Sequence[int], count: int) -> tuple[int, ...]:
    """Equally spaced deterministic thinning including first and last."""

    values = tuple(items)
    if count < 0 or count > len(values):
        raise ValueError("count must lie between zero and the sequence length")
    if count == 0:
        return ()
    if count == 1:
        return (values[0],)
    if count == len(values):
        return values
    # floor(j*(N-1)/(count-1)) is unique for count<=N and fixes both ends.
    indices = [j * (len(values) - 1) // (count - 1) for j in range(count)]
    return tuple(values[i] for i in indices)


def band_steps(
    schedule: Sequence[ScheduleStep],
    band: tuple[float, float],
) -> tuple[int, ...]:
    low, high = band
    if not 0 <= low <= high <= 1:
        raise ValueError("band must lie in [0,1]")
    return tuple(step.index for step in schedule if low <= step.mask_ratio <= high)


def matched_band_steps(
    schedule: Sequence[ScheduleStep],
    first_band: tuple[float, float],
    second_band: tuple[float, float],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Match replacement-step counts by thinning the larger band only."""

    first = band_steps(schedule, first_band)
    second = band_steps(schedule, second_band)
    count = min(len(first), len(second))
    return deterministic_subsample(first, count), deterministic_subsample(second, count)


ModelCallable = Callable[[Any, ScheduleStep, bool], ModelStepResult]


class TokenScheduler(Protocol):
    """Generation scheduler surface shared by real-model rollout drivers."""

    def generate(self, prompt_ids: Any, **kwargs: Any) -> Any: ...


def run_scheduler_rollout(
    scheduler: TokenScheduler,
    prompt_ids: Any,
    **generation_kwargs: Any,
) -> Any:
    """Connect a scheduler object to rollout callers without model coupling."""

    return scheduler.generate(prompt_ids, **generation_kwargs)


def run_rollout(
    initial_state: Any,
    schedule: Sequence[ScheduleStep],
    model_step: ModelCallable,
    *,
    replacement_steps: Iterable[int],
) -> RolloutResult:
    """Run a free trajectory with full-vs-approx KL on each visited state.

    ``model_step(state, step, replace)`` is injected by the caller.  At a
    replacement step it is invoked twice on the identical approximate-trajectory
    state: full for the teacher distribution and approximate for transition.
    """

    replace_set = frozenset(replacement_steps)
    state = initial_state
    cumulative = 0.0
    records: list[RolloutStepRecord] = []
    for scheduled in schedule:
        if scheduled.index in replace_set:
            full = model_step(state, scheduled, False)
            approx = model_step(state, scheduled, True)
            kl_values = paired_kl(full.distribution, approx.distribution)
            kl = float(np.mean(kl_values))
            chosen = approx
        else:
            chosen = model_step(state, scheduled, False)
            kl = 0.0
        cumulative += kl
        state = chosen.next_state
        records.append(RolloutStepRecord(
            step=scheduled.index,
            mask_ratio=scheduled.mask_ratio,
            replaced=scheduled.index in replace_set,
            kl=kl,
            cumulative_kl=cumulative,
            unmasked_tokens=chosen.unmasked_tokens,
        ))
    return RolloutResult(state, tuple(records))


def run_matched_band_control(
    initial_state_factory: Callable[[], Any],
    schedule: Sequence[ScheduleStep],
    model_step: ModelCallable,
    *,
    high_band: tuple[float, float] = (0.75, 1.0),
    low_band: tuple[float, float] = (0.0, 0.25),
) -> tuple[RolloutResult, RolloutResult]:
    """Run high/low inverse-band controls with identical step counts."""

    high, low = matched_band_steps(schedule, high_band, low_band)
    return (
        run_rollout(initial_state_factory(), schedule, model_step, replacement_steps=high),
        run_rollout(initial_state_factory(), schedule, model_step, replacement_steps=low),
    )
