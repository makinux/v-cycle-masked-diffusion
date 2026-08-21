"""Model-free latency smoke benchmark for the nine Tier-D approximators.

The defaults reproduce the phase-0 layer shape and the rho=1/8 I-match point:
``B=1, Hq=Hkv=32, L=2048, d=128``, one warmup and five measured calls.
The approximator API has no batch axis, so the fixed singleton batch is passed
as its head-batched ``[H, L, d]`` representation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.approximators import APPROXIMATORS, AttentionResult
from phase0.src.flops import MatchSolution, solve_i_match


MEMBERS = (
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


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but torch.cuda.is_available() is false")
    return device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _configuration(name: str, length: int, rho: float) -> tuple[MatchSolution, dict[str, Any]]:
    solution = solve_i_match(name, length, rho)
    value = int(solution.value)
    if name in {"mean_pool", "mean_pool_mc"}:
        kwargs = {"group_size": value}
    elif name == "nystrom":
        kwargs = {"num_landmarks": value}
    elif name == "hybrid_pool":
        kwargs = {
            "group_size": int(solution.parameters["g"]),
            "window_width": int(solution.parameters["w"]),
        }
    elif name == "random_projection":
        kwargs = {"rank": value, "routing": "G-a"}
    elif name == "sliding_window":
        kwargs = {"window_width": value}
    elif name == "topk":
        kwargs = {"top_k": value, "routing": "G-a"}
    elif name == "ba_att":
        kwargs = {
            "block_size": int(solution.parameters["block_size"]),
            "num_blocks": value,
        }
    elif name == "pulsecol":
        # Step one is an official refresh and deliberately includes its dense
        # attention/selection cost, matching the dry-run timing convention.
        kwargs = {"num_columns": value, "step": 1, "total_steps": 128}
    else:  # pragma: no cover - guarded by argparse/member validation
        raise ValueError(f"unsupported member: {name}")
    return solution, kwargs


def _measure(
    function: Callable[..., AttentionResult],
    call_kwargs: dict[str, Any],
    device: torch.device,
    warmup: int,
    repeats: int,
) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            result = function(**call_kwargs)
            _sync(device)
            del result
        _sync(device)
        started = time.perf_counter()
        for _ in range(repeats):
            result = function(**call_kwargs)
            _sync(device)
            del result
        elapsed = time.perf_counter() - started
    return 1_000.0 * elapsed / repeats


def _format_parameters(parameters: dict[str, Any]) -> str:
    return ",".join(f"{key}={value}" for key, value in parameters.items())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=32)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rho", type=float, default=1 / 8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--members", default=",".join(MEMBERS))
    args = parser.parse_args(argv)
    if args.heads <= 0 or args.kv_heads <= 0 or args.length <= 0 or args.head_dim <= 0:
        parser.error("heads, kv-heads, length and head-dim must be positive")
    if args.heads % args.kv_heads:
        parser.error("heads must be divisible by kv-heads (GQA requirement)")
    if not 0 < args.rho <= 1:
        parser.error("rho must be in (0, 1]")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("warmup must be nonnegative and repeats must be positive")
    requested = tuple(item.strip() for item in args.members.split(",") if item.strip())
    unknown = sorted(set(requested) - set(MEMBERS))
    if unknown:
        parser.error(f"unknown members: {', '.join(unknown)}")
    args.members = requested
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _device(args.device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    shape_q = (args.heads, args.length, args.head_dim)
    shape_kv = (args.kv_heads, args.length, args.head_dim)
    q = torch.randn(shape_q, generator=generator, dtype=torch.float32).to(device)
    k = torch.randn(shape_kv, generator=generator, dtype=torch.float32).to(device)
    v = torch.randn(shape_kv, generator=generator, dtype=torch.float32).to(device)
    valid = torch.ones((args.kv_heads, args.length), dtype=torch.bool, device=device)
    head_ids = torch.arange(args.kv_heads, device=device)[:, None]
    positions = torch.arange(args.length, device=device)[None, :]
    masked = torch.remainder(head_ids + positions, 2) == 1

    print(
        f"device={device} B=1 Hq={args.heads} Hkv={args.kv_heads} "
        f"L={args.length} d={args.head_dim} dtype=fp32 rho={args.rho:g} "
        f"warmup={args.warmup} repeats={args.repeats}"
    )
    rows: list[tuple[str, str, float, str]] = []
    for name in args.members:
        solution, parameters = _configuration(name, args.length, args.rho)
        kwargs = {
            "q": q,
            "k": k,
            "v": v,
            "key_valid_mask": valid,
            "token_masked": masked,
            **parameters,
        }
        milliseconds = _measure(
            APPROXIMATORS[name], kwargs, device, args.warmup, args.repeats
        )
        status = "PASS" if milliseconds <= 200.0 else "OVER"
        parameter_text = _format_parameters(parameters)
        rows.append((name, parameter_text, milliseconds, status))
        # Print incrementally so a long CPU run remains observable.
        print(f"  {name:<18} {milliseconds:10.3f} ms  {status}", flush=True)

    name_width = max(6, *(len(row[0]) for row in rows))
    parameter_width = max(10, *(len(row[1]) for row in rows))
    print()
    print(f"{'member':<{name_width}}  {'I-match parameters':<{parameter_width}}  {'ms/call':>10}  target")
    print(f"{'-' * name_width}  {'-' * parameter_width}  {'-' * 10}  ------")
    for name, parameters, milliseconds, status in rows:
        print(
            f"{name:<{name_width}}  {parameters:<{parameter_width}}  "
            f"{milliseconds:10.3f}  {status}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

