"""Generate the A1 arm-reversal-invariant A0R margin numeric table.

This is a CPU-only analysis of the two blinded pilot JSON files.  It publishes
only document-level SDs, SD bootstrap intervals, and positive scale multiples;
no signed pilot location, covariance, or arm-orientation label is emitted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w2_neval import estimate_pilot_structure


CORE_ESTIMANDS = ("E1-P", "E2", "E3", "E4")
SD_BOOTSTRAP_RESAMPLES = 2_000
MARGIN_COEFFICIENT = 0.15
SESOI_COEFFICIENT = 0.5
E4_NONINFERIORITY_COEFFICIENT = 0.30
MARGIN_SENSITIVITY = (0.10, 0.20)
SESOI_SENSITIVITY = (0.4, 0.6)
MARGIN_SEED = 6_102_251


def _sha256_file(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unavailable", "git_dirty": None}


def _scaled_interval(interval: Mapping[str, Any], coefficient: float) -> dict[str, float]:
    lower = float(interval["lower_95"])
    upper = float(interval["upper_95"])
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("SD bootstrap interval must be finite")
    return {
        "lower_95": coefficient * lower,
        "upper_95": coefficient * upper,
    }


def margin_table_from_structure(structure: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the frozen primary formulas to one model's pilot structure."""

    sd = {name: float(structure["sd"][name]) for name in CORE_ESTIMANDS}
    intervals = {
        name: structure["sd_bootstrap_95"][name] for name in CORE_ESTIMANDS
    }
    if any(not math.isfinite(value) or value <= 0 for value in sd.values()):
        raise ValueError("all G0-core SD anchors must be finite and positive")

    rows: dict[str, Any] = {}
    for name in CORE_ESTIMANDS:
        base = {
            "sd_hat": sd[name],
            "sd_bootstrap_95": {
                "lower_95": float(intervals[name]["lower_95"]),
                "upper_95": float(intervals[name]["upper_95"]),
                "valid_resamples": int(intervals[name]["valid_resamples"]),
            },
            "sd_ddof": 1,
        }
        if name == "E1-P":
            rows[name] = base | {
                "margin": 0.0,
                "margin_coefficient": 0.0,
                "margin_bootstrap_95": {"lower_95": 0.0, "upper_95": 0.0},
                "sesoi": SESOI_COEFFICIENT * sd[name],
                "sesoi_coefficient": SESOI_COEFFICIENT,
                "sesoi_bootstrap_95": _scaled_interval(
                    intervals[name], SESOI_COEFFICIENT
                ),
                "decision_boundary": 0.0,
                "interpretation": "superiority: one-sided CI lower bound > 0",
            }
        elif name in {"E2", "E3"}:
            margin = MARGIN_COEFFICIENT * sd[name]
            rows[name] = base | {
                "margin": margin,
                "margin_coefficient": MARGIN_COEFFICIENT,
                "margin_bootstrap_95": _scaled_interval(
                    intervals[name], MARGIN_COEFFICIENT
                ),
                "sesoi": SESOI_COEFFICIENT * sd[name],
                "sesoi_coefficient": SESOI_COEFFICIENT,
                "sesoi_bootstrap_95": _scaled_interval(
                    intervals[name], SESOI_COEFFICIENT
                ),
                "decision_boundary": margin,
                "interpretation": "one-sided CI lower bound > 0.15 * SD_hat",
            }
        else:
            width = E4_NONINFERIORITY_COEFFICIENT * sd[name]
            rows[name] = base | {
                "noninferiority_width": width,
                "noninferiority_coefficient": E4_NONINFERIORITY_COEFFICIENT,
                "noninferiority_width_bootstrap_95": _scaled_interval(
                    intervals[name], E4_NONINFERIORITY_COEFFICIENT
                ),
                "decision_boundary": -width,
                "design_truth": 0.0,
                "interpretation": "one-sided CI lower bound > -0.30 * SD_hat",
            }
    return {
        "documents_total": int(structure["documents_total"]),
        "documents_successful": int(structure["documents_successful"]),
        "estimands": rows,
    }


def coefficient_sensitivity_from_sd(
    model_sds: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Return the preregistered 2x2 alternative-coefficient numeric grid."""

    grid: list[dict[str, Any]] = []
    for margin_coefficient in MARGIN_SENSITIVITY:
        for sesoi_coefficient in SESOI_SENSITIVITY:
            models: dict[str, Any] = {}
            for model, raw_sd in model_sds.items():
                sd = {name: float(raw_sd[name]) for name in CORE_ESTIMANDS}
                models[model] = {
                    "E1-P": {
                        "margin": 0.0,
                        "sesoi": sesoi_coefficient * sd["E1-P"],
                    },
                    "E2": {
                        "margin": margin_coefficient * sd["E2"],
                        "sesoi": sesoi_coefficient * sd["E2"],
                    },
                    "E3": {
                        "margin": margin_coefficient * sd["E3"],
                        "sesoi": sesoi_coefficient * sd["E3"],
                    },
                    "E4": {
                        "noninferiority_width": (
                            E4_NONINFERIORITY_COEFFICIENT * sd["E4"]
                        ),
                        "decision_boundary": (
                            -E4_NONINFERIORITY_COEFFICIENT * sd["E4"]
                        ),
                        "design_truth": 0.0,
                    },
                }
            grid.append(
                {
                    "margin_coefficient": margin_coefficient,
                    "sesoi_coefficient": sesoi_coefficient,
                    "models": models,
                }
            )
    return grid


def build_margin_report(
    pilot_reports: Mapping[str, Mapping[str, Any]],
    *,
    pilot_paths: Mapping[str, str | Path] | None = None,
    bootstrap_resamples: int = SD_BOOTSTRAP_RESAMPLES,
    seed: int = MARGIN_SEED,
) -> dict[str, Any]:
    """Build an A1 report containing only arm-reversal-invariant statistics."""

    if set(pilot_reports) != {"llada", "dream"}:
        raise ValueError("pilot_reports must contain exactly llada and dream")
    if bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    structures: dict[str, Any] = {}
    models: dict[str, Any] = {}
    for index, model in enumerate(("llada", "dream")):
        structure = estimate_pilot_structure(
            pilot_reports[model],
            sd_bootstrap_resamples=bootstrap_resamples,
            seed=seed + index * 10_007,
        )
        structures[model] = structure
        models[model] = margin_table_from_structure(structure)
    model_sds = {
        model: {
            name: float(structures[model]["sd"][name])
            for name in CORE_ESTIMANDS
        }
        for model in ("llada", "dream")
    }
    input_rows: dict[str, Any] = {}
    if pilot_paths is not None:
        for model in ("llada", "dream"):
            path = Path(pilot_paths[model])
            input_rows[model] = {"path": str(path), "sha256": _sha256_file(path)}
    return {
        "schema_version": 1,
        "protocol": "phase0-prereg-A0R A1 margin numeric table",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": models,
        "coefficient_sensitivity": coefficient_sensitivity_from_sd(model_sds),
        "frozen_constants": {
            "sd_ddof": 1,
            "sd_bootstrap_resamples": bootstrap_resamples,
            "sd_bootstrap_interval": "two-sided 95% percentile",
            "margin_coefficient_E2_E3": MARGIN_COEFFICIENT,
            "sesoi_coefficient_E1_P_E2_E3": SESOI_COEFFICIENT,
            "e4_noninferiority_coefficient": E4_NONINFERIORITY_COEFFICIENT,
            "e4_design_truth": 0.0,
            "margin_sensitivity": list(MARGIN_SENSITIVITY),
            "sesoi_sensitivity": list(SESOI_SENSITIVITY),
        },
        "blind_publication_audit": {
            "arm_reversal_invariant": True,
            "released_statistics": [
                "document-level SD (ddof=1)",
                "document-bootstrap interval of SD",
                "nonnegative coefficient multiples of SD",
            ],
            "not_released": [
                "signed location estimates",
                "signed covariance or signed correlations",
                "document-level proxy values",
                "mapping direction labels",
            ],
        },
        "input": input_rows,
        "execution": {
            "seed": seed,
            "seed_schedule": "llada=seed; dream=seed+10007",
            "device": "cpu",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "script_sha256": _sha256_file(Path(__file__)),
        }
        | _git_state(),
    }


def human_readable_table(report: Mapping[str, Any]) -> str:
    """Format primary values and the 2x2 sensitivity grid without rounding data."""

    lines = [
        "A1 margin numeric table (display rounded; JSON retains full precision)",
        "",
        "model  estimand  SD_hat [95% bootstrap]       margin/NI       SESOI/truth",
        "-----  --------  ---------------------------  --------------  --------------",
    ]
    for model in ("llada", "dream"):
        estimands = report["models"][model]["estimands"]
        for name in CORE_ESTIMANDS:
            row = estimands[name]
            interval = row["sd_bootstrap_95"]
            if name == "E4":
                margin = f"NI={row['noninferiority_width']:.8g}"
                alternative = "truth=0"
            else:
                margin = f"m={row['margin']:.8g}"
                alternative = f"SESOI={row['sesoi']:.8g}"
            lines.append(
                f"{model:<5}  {name:<8}  {row['sd_hat']:.8g} "
                f"[{interval['lower_95']:.8g}, {interval['upper_95']:.8g}]  "
                f"{margin:<14}  {alternative}"
            )
    lines.extend(
        [
            "",
            "Coefficient sensitivity (m=E2/E3 margin; s=E1-P/E2/E3 SESOI; E4 fixed):",
            "m       s       model  E1-P_SESOI  E2_margin  E2_SESOI  E3_margin  E3_SESOI  E4_NI",
        ]
    )
    for cell in report["coefficient_sensitivity"]:
        for model in ("llada", "dream"):
            rows = cell["models"][model]
            lines.append(
                f"{cell['margin_coefficient']:<7.2f} "
                f"{cell['sesoi_coefficient']:<7.1f} {model:<5}  "
                f"{rows['E1-P']['sesoi']:.7g}  {rows['E2']['margin']:.7g}  "
                f"{rows['E2']['sesoi']:.7g}  {rows['E3']['margin']:.7g}  "
                f"{rows['E3']['sesoi']:.7g}  {rows['E4']['noninferiority_width']:.7g}"
            )
    lines.extend(
        [
            "",
            "Blind-publication rule: only arm-reversal-invariant SD/SD intervals and their scale multiples are shown.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llada-pilot", type=Path, default=Path("phase0/data/pilot_llada.json")
    )
    parser.add_argument(
        "--dream-pilot", type=Path, default=Path("phase0/data/pilot_dream.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("phase0/data/a1_margins.json")
    )
    parser.add_argument(
        "--table-out", type=Path, default=Path("phase0/data/a1_margins.txt")
    )
    parser.add_argument("--bootstrap", type=int, default=SD_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=MARGIN_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = {"llada": args.llada_pilot, "dream": args.dream_pilot}
    reports = {
        model: json.loads(path.read_text(encoding="utf-8"))
        for model, path in paths.items()
    }
    report = build_margin_report(
        reports,
        pilot_paths=paths,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
    )
    table = human_readable_table(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    args.table_out.write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"JSON report: {args.out}")
    print(f"Human-readable table: {args.table_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
