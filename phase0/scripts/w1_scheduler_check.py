"""W1 official-scheduler fidelity check for dev187.

Defaults intentionally keep every forward at total sequence length L=256 and
the scheduler budget at 64 steps.  Three prompts are run one-by-one so only one
model-sized batch is resident.  Dream's reference path calls the checkpoint's
``model.diffusion_generate`` directly; LLaDA's reference path calls the frozen
source port ``llada_generate`` directly.  The comparison path enters through
``rollout.run_scheduler_rollout`` and the model adapter's scheduler object.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.adapters import DreamAdapter, LLaDAAdapter
from phase0.src.rollout import run_scheduler_rollout
from phase0.src.schedulers import (
    SchedulerOutput,
    dream_output_to_trace,
    llada_generate,
)


PROMPTS = (
    "Explain why the sky appears blue during the day in two concise sentences.",
    "Write a Python function that returns the first n Fibonacci numbers.",
    "A shop discounts a 120 dollar item by 25 percent. What is the final price?",
)


def _encode(adapter: Any, text: str, prompt_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer = adapter.tokenizer
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.bos_token_id is not None:
            tokenizer.pad_token = tokenizer.bos_token
        else:
            raise RuntimeError("tokenizer has no pad/eos/bos token for fixed-L W1 input")
    tokenizer.padding_side = "left"
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        padding="max_length",
        max_length=prompt_length,
        return_tensors="pt",
    )
    return encoded["input_ids"].to(adapter.device), encoded["attention_mask"].to(adapter.device)


def _assert_same_trace(reference: SchedulerOutput, candidate: SchedulerOutput) -> None:
    if not torch.equal(reference.sequences, candidate.sequences):
        mismatch = torch.nonzero(reference.sequences != candidate.sequences, as_tuple=False)
        raise AssertionError(f"final token mismatch at {mismatch[:8].tolist()}")
    if len(reference.history) != len(candidate.history):
        raise AssertionError(
            f"history length mismatch: {len(reference.history)} != {len(candidate.history)}"
        )
    for step, (left, right) in enumerate(zip(reference.history, candidate.history)):
        if not torch.equal(left, right):
            mismatch = torch.nonzero(left != right, as_tuple=False)
            raise AssertionError(
                f"fixed-token mismatch at step {step}: {mismatch[:8].tolist()}"
            )
    if reference.trace != candidate.trace:
        for left, right in zip(reference.trace, candidate.trace):
            if left != right:
                raise AssertionError(
                    "fixation-order mismatch at step "
                    f"{left.step}: reference={left.transfer_indices}, "
                    f"candidate={right.transfer_indices}"
                )
        raise AssertionError("fixation-order trace mismatch")


def check_llada(args: argparse.Namespace) -> bool:
    adapter = LLaDAAdapter().load()
    scheduler = adapter.scheduler()
    all_passed = True
    generation = dict(
        attention_mask=None,
        steps=args.steps,
        gen_length=args.gen_length,
        block_length=args.block_length,
        temperature=0.0,
        cfg_scale=0.0,
        remasking="low_confidence",
        mask_id=adapter.mask_token_id,
        return_trace=True,
    )
    for index, prompt in enumerate(PROMPTS, 1):
        ids, attention_mask = _encode(adapter, prompt, args.prompt_length)
        generation["attention_mask"] = attention_mask
        try:
            reference = llada_generate(adapter, ids, **generation)
            candidate = run_scheduler_rollout(scheduler, ids, **generation)
            assert isinstance(reference, SchedulerOutput)
            assert isinstance(candidate, SchedulerOutput)
            _assert_same_trace(reference, candidate)
            print(f"PASS llada prompt={index} L={reference.sequences.shape[-1]} steps={args.steps}")
        except Exception as error:
            all_passed = False
            print(f"FAIL llada prompt={index}: {type(error).__name__}: {error}")
    return all_passed


def check_dream(args: argparse.Namespace) -> bool:
    adapter = DreamAdapter().load()
    scheduler = adapter.scheduler()
    all_passed = True
    generation = dict(
        steps=args.steps,
        temperature=0.0,
        alg="entropy",
        alg_temp=0.0,
        mask_token_id=adapter.mask_token_id,
        output_history=True,
        return_dict_in_generate=True,
    )
    for index, prompt in enumerate(PROMPTS, 1):
        ids, attention_mask = _encode(adapter, prompt, args.prompt_length)
        try:
            # Reference: invoke the remote-code method itself, with only the
            # adapter's scoped math-SDPA safety context around the call.
            with adapter.inference_context(ids), torch.no_grad():
                raw_reference = adapter.model.diffusion_generate(
                    inputs=ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.gen_length,
                    **generation,
                )
            reference = dream_output_to_trace(
                raw_reference,
                ids,
                mask_token_id=adapter.mask_token_id,
                max_new_tokens=args.gen_length,
            )
            # Comparison: rollout interface -> DreamOfficialScheduler ->
            # adapter.official_generate -> the same official remote method.
            candidate = run_scheduler_rollout(
                scheduler,
                ids,
                attention_mask=attention_mask,
                max_new_tokens=args.gen_length,
                return_trace=True,
                **{
                    key: value
                    for key, value in generation.items()
                    if key not in {"output_history", "return_dict_in_generate"}
                },
            )
            assert isinstance(candidate, SchedulerOutput)
            _assert_same_trace(reference, candidate)
            print(f"PASS dream prompt={index} L={reference.sequences.shape[-1]} steps={args.steps}")
        except Exception as error:
            all_passed = False
            print(f"FAIL dream prompt={index}: {type(error).__name__}: {error}")
    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("llada", "dream", "all"), default="all")
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--gen-length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--block-length", type=int, default=32)
    args = parser.parse_args()
    if args.prompt_length + args.gen_length != 256:
        parser.error("W1 fidelity run requires prompt-length + gen-length == 256")
    if args.steps > 64:
        parser.error("W1 fidelity run caps steps at 64")

    passed = True
    if args.model in {"llada", "all"}:
        passed = check_llada(args) and passed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.model in {"dream", "all"}:
        passed = check_dream(args) and passed
    print("W1 SCHEDULER CHECK " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
