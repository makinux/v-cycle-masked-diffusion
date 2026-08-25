"""Faithful scheduler entry points used by phase-0 rollouts.

The LLaDA implementation is a line-for-line structural port of
``generate.py`` at commit ``f2683fd9cd10721f2853bafa52f8572ae8155d0c``:
https://github.com/ML-GSAI/LLaDA/blob/f2683fd9cd10721f2853bafa52f8572ae8155d0c/generate.py

Only two non-algorithmic additions are made: models may expose the phase-0
``forward_logits`` adapter method, and ``return_trace=True`` records states for
fidelity tests.  The default return value and sampling operations follow the
official function.  Dream is deliberately *not* reimplemented here; its
``DreamOfficialScheduler`` delegates to the checkpoint's bundled
``model.diffusion_generate`` implementation (HF revision
``ebb8da7fc21b8dccf8d53de7579d20410604208e``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

# dev187(gfx1151 + gfx1100 互換モード)では語彙次元の gather/topk 系カーネルが
# GPU hang を起こす(TheRock#5259 系の既知不安定、2026-08-19 実測)。
# VCYCLE_DECISION_DEVICE=cpu を設定すると、forward は GPU のまま、スケジューラの
# 決定演算(argmax/softmax/gather/topk)だけを指定デバイスに逃がす。
# 参照経路と rollout 経路は同一実装を共有するため、一致性は保たれる。
_DECISION_DEVICE = os.environ.get("VCYCLE_DECISION_DEVICE") or None


class LogitsModel(Protocol):
    """Smallest model surface required by the LLaDA scheduler."""

    def forward_logits(
        self,
        ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        step: int | None = None,
    ) -> Tensor: ...


@dataclass(frozen=True)
class SchedulerTraceStep:
    """One scheduler transition, with absolute token positions."""

    step: int
    block: int
    step_in_block: int
    mask_count_before: tuple[int, ...]
    mask_count_after: tuple[int, ...]
    transfer_indices: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SchedulerOutput:
    """Optional diagnostic form shared by LLaDA and Dream wrappers."""

    sequences: Tensor
    history: tuple[Tensor, ...]
    trace: tuple[SchedulerTraceStep, ...]


def add_gumbel_noise(logits: Tensor, temperature: float) -> Tensor:
    """Official LLaDA Gumbel-max transform (generate.py lines 6--17).

    In particular, temperature zero returns ``logits`` without drawing random
    numbers.  For positive temperatures the official code intentionally uses
    float64 and ``exp(logits) / (-log(U))**temperature``.
    """

    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: Tensor, steps: int) -> Tensor:
    """Precompute the official linear-noise per-step transfer counts."""

    if steps <= 0:
        raise ValueError("steps must be positive")
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = (
        torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64)
        + base
    )
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : remainder[i]] += 1
    return num_transfer_tokens


def _contains_token_sequence(tokens: Tensor, sequence: Tensor) -> bool:
    if sequence.numel() == 0 or tokens.numel() < sequence.numel():
        return False
    for start in range(tokens.numel() - sequence.numel() + 1):
        if torch.equal(tokens[start : start + sequence.numel()], sequence):
            return True
    return False


def _get_next_sequence_token_id(
    tokens: Tensor,
    position: int,
    sequence: Tensor,
    context_start: int,
) -> int:
    max_prefix_length = min(sequence.numel() - 1, position - context_start)
    for prefix_length in range(max_prefix_length, 0, -1):
        if torch.equal(
            tokens[position - prefix_length : position], sequence[:prefix_length]
        ):
            return int(sequence[prefix_length].item())
    return int(sequence[0].item())


def _apply_end_think_logit_boost(
    logits: Tensor,
    tokens: Tensor,
    candidate_mask_index: Tensor,
    context_start: int,
    total_gen_length: int,
    *,
    end_think_token_ids: tuple[int, ...] | list[int] | None = None,
    end_think_logit_boost: float = 0.0,
    end_think_boost_power: float = 2.0,
) -> Tensor:
    """Port of the optional post-2026 official end-of-thinking bias."""

    if (
        end_think_logit_boost <= 0
        or not end_think_token_ids
        or total_gen_length <= 0
    ):
        return logits
    if any(token_id < 0 or token_id >= logits.shape[-1] for token_id in end_think_token_ids):
        return logits
    sequence = torch.tensor(end_think_token_ids, dtype=torch.long, device=logits.device)
    logits = logits.clone()
    for batch_index in range(tokens.shape[0]):
        if _contains_token_sequence(tokens[batch_index, context_start:], sequence):
            continue
        candidate_positions = torch.nonzero(
            candidate_mask_index[batch_index], as_tuple=False
        ).flatten()
        if candidate_positions.numel() == 0:
            continue
        position = int(candidate_positions[0].item())
        generated_length = position - context_start + 1
        progress = min(max(generated_length / float(total_gen_length), 0.0), 1.0)
        boost = end_think_logit_boost * (progress**end_think_boost_power)
        token_id = _get_next_sequence_token_id(
            tokens[batch_index], position, sequence, context_start
        )
        logits[batch_index, position, token_id] += boost
    return logits


def _forward_logits(
    model: Any,
    ids: Tensor,
    attention_mask: Tensor | None,
    *,
    step: int,
) -> Tensor:
    device = getattr(model, "device", None)
    if device is not None:
        device = torch.device(device)
        if ids.device != device:
            ids = ids.to(device)
        if attention_mask is not None and attention_mask.device != device:
            attention_mask = attention_mask.to(device)
    if hasattr(model, "forward_logits"):
        return model.forward_logits(ids, attention_mask=attention_mask, step=step)
    output = model(ids, attention_mask=attention_mask)
    if isinstance(output, Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    raise TypeError("model must return logits or expose forward_logits(ids)")


@torch.no_grad()
def llada_generate(
    model: Any,
    prompt: Tensor,
    attention_mask: Tensor | None = None,
    *,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    logits_eos_inf: bool = False,
    confidence_eos_eot_inf: bool = False,
    end_think_token_ids: tuple[int, ...] | list[int] | None = None,
    end_think_logit_boost: float = 0.0,
    end_think_boost_power: float = 2.0,
    end_think_context_start: int | None = None,
    end_think_total_gen_length: int | None = None,
    return_trace: bool = False,
    stop_when_suffix_mask_below: float | None = None,
) -> Tensor | SchedulerOutput:
    """Generate with the official LLaDA low-confidence/block scheduler.

    Algorithmic statements correspond to official ``generate.py`` lines
    84--183 at the revision in this module's docstring.

    ``stop_when_suffix_mask_below`` truncates the loop once the generated
    suffix mask ratio falls below the given bound.  At temperature 0 the
    trajectory is deterministic and every step is computed from the state at
    its own iteration, so truncation leaves all earlier states bit-identical;
    it only skips work that would produce states outside the measured band.
    Default ``None`` reproduces the official full-length trajectory.  ``steps`` is the
    *total* forward budget and must divide the number of semi-AR blocks, just
    as in the official code.
    """

    if prompt.ndim != 2:
        raise ValueError("prompt must have shape [batch, length]")
    if gen_length <= 0 or block_length <= 0:
        raise ValueError("gen_length and block_length must be positive")
    if gen_length % block_length != 0:
        raise ValueError("gen_length must be divisible by block_length")
    num_blocks = gen_length // block_length
    if steps <= 0 or steps % num_blocks != 0:
        raise ValueError("steps must be positive and divisible by the number of blocks")

    # generate.py lines 108--119: initialize all future blocks as [MASK],
    # remember prompt positions, then convert total steps to steps per block.
    x = torch.full(
        (prompt.shape[0], prompt.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=prompt.device,
    )
    x[:, : prompt.shape[1]] = prompt.clone()
    if _DECISION_DEVICE is not None:
        x = x.to(_DECISION_DEVICE)
    if attention_mask is not None:
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    (prompt.shape[0], gen_length),
                    dtype=attention_mask.dtype,
                    device=prompt.device,
                ),
            ],
            dim=-1,
        )
    prompt_index = x != mask_id
    steps_per_block = steps // num_blocks

    if end_think_context_start is None:
        end_think_context_start = prompt.shape[1]
    if end_think_total_gen_length is None:
        end_think_total_gen_length = gen_length

    history: list[Tensor] = []
    trace: list[SchedulerTraceStep] = []
    global_step = 0
    for num_block in range(num_blocks):
        block_start = prompt.shape[1] + num_block * block_length
        block_end = block_start + block_length
        # The official slice ends at block_end; future blocks are excluded from
        # transfer-count computation even though they are already present in x.
        block_mask_index = x[:, block_start:block_end] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(
            block_mask_index, steps_per_block
        )

        for i in range(steps_per_block):
            mask_index = x == mask_id
            candidate_mask_index = mask_index.clone()
            candidate_mask_index[:, :block_start] = False
            candidate_mask_index[:, block_end:] = False
            before = tuple(int(v) for v in mask_index.sum(dim=1).tolist())

            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_for_model = torch.cat([x, un_x], dim=0)
                attention_for_model = (
                    None
                    if attention_mask is None
                    else torch.cat([attention_mask, attention_mask], dim=0)
                )
                logits = _forward_logits(
                    model,
                    x_for_model,
                    attention_for_model,
                    step=global_step,
                )
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = _forward_logits(
                    model, x, attention_mask, step=global_step
                )
            if logits.device != x.device:
                # 決定デバイスへ移動(fp32 化は公式の fp64 方向への近接でもある)
                logits = logits.to(x.device, torch.float32)

            logits = _apply_end_think_logit_boost(
                logits,
                x,
                candidate_mask_index,
                end_think_context_start,
                end_think_total_gen_length,
                end_think_token_ids=end_think_token_ids,
                end_think_logit_boost=end_think_logit_boost,
                end_think_boost_power=end_think_boost_power,
            )
            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            # Preserve the official assignment order exactly.  These options
            # are false in W1, but remain available for source compatibility.
            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = -torch.inf
                logits[:, :, 126348] = -torch.inf

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            # generate.py lines 173--181: forbid future blocks, retain already
            # fixed values, and transfer the highest-confidence masked tokens.
            x0_p[:, block_end:] = -torch.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                k = int(num_transfer_tokens[j, i].item())
                _, select_index = torch.topk(confidence[j], k=k)
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

            if return_trace:
                history.append(x.clone())
                after = tuple(int(v) for v in (x == mask_id).sum(dim=1).tolist())
                selected = tuple(
                    tuple(int(v) for v in torch.nonzero(row, as_tuple=False).flatten().tolist())
                    for row in transfer_index
                )
                trace.append(
                    SchedulerTraceStep(
                        step=global_step,
                        block=num_block,
                        step_in_block=i,
                        mask_count_before=before,
                        mask_count_after=after,
                        transfer_indices=selected,
                    )
                )
            global_step += 1

            if stop_when_suffix_mask_below is not None:
                # 生成 suffix のマスク率が下限を割ったら打ち切る。温度 0 の軌道は
                # 決定的で各ステップは自分の反復時点の状態のみから計算されるため、
                # 打ち切りは既出状態を一切変えない(測定帯域外の計算だけを省く)。
                suffix = x[:, prompt.shape[1] :]
                if suffix.numel() > 0:
                    ratio = float((suffix == mask_id).float().mean())
                    if ratio < stop_when_suffix_mask_below:
                        if return_trace:
                            return SchedulerOutput(x, tuple(history), tuple(trace))
                        return x

    if return_trace:
        return SchedulerOutput(x, tuple(history), tuple(trace))
    return x


class LLaDAScheduler:
    """Rollout-compatible object around :func:`llada_generate`."""

    def __init__(self, model: Any, *, mask_token_id: int = 126336) -> None:
        self.model = model
        self.mask_token_id = int(mask_token_id)

    def generate(self, prompt_ids: Tensor, **kwargs: Any) -> Tensor | SchedulerOutput:
        kwargs.setdefault("mask_id", self.mask_token_id)
        return llada_generate(self.model, prompt_ids, **kwargs)


def dream_output_to_trace(
    output: Any,
    prompt_ids: Tensor,
    *,
    mask_token_id: int,
    max_new_tokens: int,
) -> SchedulerOutput:
    """Normalize official Dream ``output_history`` without resampling."""

    sequences = output.sequences if hasattr(output, "sequences") else output
    raw_history = getattr(output, "history", None)
    if raw_history is None:
        raise ValueError("Dream fidelity tracing requires output_history=True")
    initial = F.pad(prompt_ids, (0, max_new_tokens), value=mask_token_id)
    previous = initial
    history: list[Tensor] = []
    trace: list[SchedulerTraceStep] = []
    for step, state in enumerate(raw_history):
        state = state.clone()
        before_mask = previous == mask_token_id
        after_mask = state == mask_token_id
        transferred = before_mask & ~after_mask
        trace.append(
            SchedulerTraceStep(
                step=step,
                block=0,
                step_in_block=step,
                mask_count_before=tuple(int(v) for v in before_mask.sum(dim=1).tolist()),
                mask_count_after=tuple(int(v) for v in after_mask.sum(dim=1).tolist()),
                transfer_indices=tuple(
                    tuple(int(v) for v in torch.nonzero(row, as_tuple=False).flatten().tolist())
                    for row in transferred
                ),
            )
        )
        history.append(state)
        previous = state
    return SchedulerOutput(sequences, tuple(history), tuple(trace))


class DreamOfficialScheduler:
    """Thin delegate to Dream's checkpoint-bundled official scheduler.

    This class contains no Dream sampling policy.  It calls an adapter's
    ``official_generate`` method (preferred, so the math-SDPA policy is active)
    or the model's own ``diffusion_generate`` method.
    """

    def __init__(self, adapter_or_model: Any, *, mask_token_id: int = 151666) -> None:
        self.target = adapter_or_model
        self.mask_token_id = int(mask_token_id)

    def generate(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int,
        return_trace: bool = False,
        stop_when_suffix_mask_below: float | None = None,
        **kwargs: Any,
    ) -> Tensor | SchedulerOutput:
        if return_trace:
            kwargs["return_dict_in_generate"] = True
            kwargs["output_history"] = True
        if stop_when_suffix_mask_below is not None:
            if not return_trace:
                raise ValueError("early stop requires return_trace=True")
            return self._generate_early_stop(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                bound=float(stop_when_suffix_mask_below),
                **kwargs,
            )
        if hasattr(self.target, "official_generate"):
            output = self.target.official_generate(
                prompt_ids, max_new_tokens=max_new_tokens, **kwargs
            )
        else:
            output = self.target.diffusion_generate(
                prompt_ids, max_new_tokens=max_new_tokens, **kwargs
            )
        if return_trace:
            return dream_output_to_trace(
                output,
                prompt_ids,
                mask_token_id=self.mask_token_id,
                max_new_tokens=max_new_tokens,
            )
        return output.sequences if hasattr(output, "sequences") else output

    class _EarlyStop(Exception):
        """Sentinel raised from the official token hook to end the trajectory."""

    def _generate_early_stop(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int,
        bound: float,
        **kwargs: Any,
    ) -> SchedulerOutput:
        """Truncate the official Dream trajectory once it leaves the high band.

        The checkpoint calls ``generation_tokens_hook_func(i, x, logits)``
        immediately before appending ``x`` to its own history, so the states
        recorded here are exactly the official ones.  With temperature 0 and
        ``alg_temp=0`` the trajectory is deterministic, so stopping early
        cannot change any state that was already produced.
        """

        history: list[Tensor] = []
        prompt_length = int(prompt_ids.shape[-1])

        def hook(step: Any, x: Tensor, logits: Any) -> Tensor:
            if step is None:  # pre-loop initialization call
                return x
            history.append(x.clone())
            suffix = x[:, prompt_length:]
            if suffix.numel() and float(
                (suffix == self.mask_token_id).float().mean()
            ) < bound:
                raise DreamOfficialScheduler._EarlyStop()
            return x

        target = self.target
        method = getattr(target, "official_generate", None) or target.diffusion_generate
        try:
            output = method(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                generation_tokens_hook_func=hook,
                **kwargs,
            )
            if not history:
                # 凍結 revision ebb8da7 には token hook が無く、この kwarg は黙って
                # 無視される(2026-08-25 実測: フック呼び出し 0 回)。その場合は
                # 全長を走り切った公式出力をそのまま正規化する(状態は公式そのもの、
                # 失うのは速度だけ)。hook を持つ revision では早期停止が働く。
                return dream_output_to_trace(
                    output,
                    prompt_ids,
                    mask_token_id=self.mask_token_id,
                    max_new_tokens=max_new_tokens,
                )
            sequences = output.sequences if hasattr(output, "sequences") else output
        except DreamOfficialScheduler._EarlyStop:
            if not history:
                raise RuntimeError("Dream early stop fired before any state") from None
            sequences = history[-1]
        except TypeError:
            # この checkpoint が token hook を受け付けない場合は、無加工の公式経路へ
            # フォールバックする(速度だけを失い、状態は同一)。
            output = method(prompt_ids, max_new_tokens=max_new_tokens, **kwargs)
            return dream_output_to_trace(
                output,
                prompt_ids,
                mask_token_id=self.mask_token_id,
                max_new_tokens=max_new_tokens,
            )

        class _Truncated:
            pass

        truncated = _Truncated()
        truncated.sequences = sequences
        truncated.history = tuple(history)
        return dream_output_to_trace(
            truncated,
            prompt_ids,
            mask_token_id=self.mask_token_id,
            max_new_tokens=max_new_tokens,
        )
