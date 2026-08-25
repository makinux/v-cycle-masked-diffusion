"""Freeze W3 tuning-only family representatives (CPU only).

Example::

    python phase0/scripts/w3_select_representatives.py \
      --grid phase0/data/w3_grid_llada.json \
      --grid phase0/data/w3_grid_dream.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.src.w3_selection import load_and_build


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid",
        type=Path,
        action="append",
        required=True,
        help="tuning grid JSON; repeat once per model",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("phase0/data/representatives.json"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = load_and_build(args.grid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)
    print(f"W3 representatives: {args.out}")
    for model, model_row in payload["models"].items():
        for family, family_row in model_row["families"].items():
            primary = family_row["primary"]
            runner = family_row["runner_up"]
            print(
                f"  {model}/{family}: primary={primary['member']} "
                f"(R={primary['R']}) runner-up={runner['member']} (R={runner['R']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
