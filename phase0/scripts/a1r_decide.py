"""CPU-only A1R bridge decision and conditional n_eval re-evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Callable, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase0.scripts.w2_neval import (
    BOOTSTRAP_RESAMPLES,
    PRIMARY_MARGIN_COEFFICIENT,
    PRIMARY_SESOI_COEFFICIENT,
    SD_BOOTSTRAP_RESAMPLES,
    SIMULATION_SEED,
    candidate_grid,
    choose_n_eval,
    estimate_pilot_structure,
    simulate_power,
)


MODELS = ("llada", "dream")
ESTIMANDS = ("E2", "E3", "E4")
BRIDGE_BAND = (0.8, 1.25)
MARGIN_COEFFICIENTS = {"E2": 0.15, "E3": 0.15, "E4": 0.30}
SECONDARY_THRESHOLDS = {
    "E5": {
        "threshold": 0.30,
        "direction": "lower",
        "rule": "CI lower bound > 0.30, subject to E5 range/adoption validity",
    },
    "E6": {
        "threshold": -0.01,
        "direction": "upper",
        "rule": "CI upper bound < -0.01 nat/token",
    },
    "E7": {
        "threshold": 0.01,
        "direction": "lower",
        "rule": "CI lower bound > 0.01 nat, with frozen kappa eligibility reported",
    },
}


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def evaluate_bridge_ratios(
    bridge_sds: Mapping[str, Mapping[str, float | None]],
    pilot_sds: Mapping[str, Mapping[str, float]],
    *,
    band: tuple[float, float] = BRIDGE_BAND,
) -> dict[str, Any]:
    """Apply the inclusive pre-registered bridge band to six SD ratios."""

    low, high = map(float, band)
    if not 0 < low <= high:
        raise ValueError("invalid bridge band")
    if set(bridge_sds) != set(MODELS) or set(pilot_sds) != set(MODELS):
        raise ValueError("bridge and pilot SD tables need llada and dream")
    ratios: dict[str, Any] = {}
    measurement_valid = True
    bridge_ok = True
    overrides: dict[str, dict[str, float]] = {}
    for model in MODELS:
        ratios[model] = {}
        overrides[model] = {}
        for name in ESTIMANDS:
            bridge_raw = bridge_sds[model].get(name)
            pilot = float(pilot_sds[model][name])
            bridge = math.nan if bridge_raw is None else float(bridge_raw)
            valid = (
                math.isfinite(bridge)
                and bridge > 0
                and math.isfinite(pilot)
                and pilot > 0
            )
            ratio = bridge / pilot if valid else math.nan
            within = bool(valid and low <= ratio <= high)
            measurement_valid &= valid
            bridge_ok &= within
            ratios[model][name] = {
                "sd_bridge": bridge if math.isfinite(bridge) else None,
                "sd_pilot": pilot if math.isfinite(pilot) else None,
                "ratio": ratio if math.isfinite(ratio) else None,
                "within_inclusive_band": within,
            }
            if valid and not within:
                overrides[model][name] = bridge
    return {
        "band": {"lower": low, "upper": high, "inclusive": True},
        "measurement_valid": measurement_valid,
        "bridge_ok": bool(bridge_ok and measurement_valid),
        "ratios": ratios,
        "margin_sd_overrides": {model: values for model, values in overrides.items() if values},
    }


def _inherited_margins(a1_margins: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    inherited: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        inherited[model] = {}
        for name in ESTIMANDS:
            row = a1_margins["models"][model]["estimands"][name]
            if name == "E4":
                inherited[model][name] = {
                    "sd_anchor": float(row["sd_hat"]),
                    "sd_source": "A1 pilot",
                    "coefficient": 0.30,
                    "noninferiority_width": float(row["noninferiority_width"]),
                    "decision_boundary": float(row["decision_boundary"]),
                }
            else:
                inherited[model][name] = {
                    "sd_anchor": float(row["sd_hat"]),
                    "sd_source": "A1 pilot",
                    "coefficient": 0.15,
                    "margin": float(row["margin"]),
                    "decision_boundary": float(row["decision_boundary"]),
                }
    return inherited


def _apply_margin_overrides(
    margins: dict[str, dict[str, Any]],
    overrides: Mapping[str, Mapping[str, float]],
) -> None:
    for model, values in overrides.items():
        for name, raw_sd in values.items():
            sd = float(raw_sd)
            row = margins[model][name]
            row["sd_anchor"] = sd
            row["sd_source"] = "A1R bridge"
            if name == "E4":
                width = MARGIN_COEFFICIENTS[name] * sd
                row["noninferiority_width"] = width
                row["decision_boundary"] = -width
            else:
                margin = MARGIN_COEFFICIENTS[name] * sd
                row["margin"] = margin
                row["decision_boundary"] = margin


def build_a1r_report(
    *,
    bridge_reports: Mapping[str, Mapping[str, Any]],
    pilot_reports: Mapping[str, Mapping[str, Any]],
    a1_margins: Mapping[str, Any],
    a1_neval: Mapping[str, Any],
    iterations: int = 2_000,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SIMULATION_SEED + 401,
    candidates: Sequence[int] | None = None,
    simulator: Callable[..., list[dict[str, Any]]] = simulate_power,
) -> dict[str, Any]:
    """Build the A1R decision; inject ``simulator`` for small CPU tests."""

    if set(bridge_reports) != set(MODELS) or set(pilot_reports) != set(MODELS):
        raise ValueError("bridge_reports and pilot_reports need exactly both models")
    structures: dict[str, Any] = {}
    bridge_sds: dict[str, dict[str, float | None]] = {}
    pilot_sds: dict[str, dict[str, float]] = {}
    for index, model in enumerate(MODELS):
        bridge = bridge_reports[model]
        if bridge.get("model") != model:
            raise ValueError(f"bridge report model mismatch for {model}")
        if int(bridge.get("arguments", {}).get("seq_len", -1)) != 2048:
            raise ValueError("A1R accepts only L=2048 bridge reports")
        if not bridge.get("publication_blinding", {}).get("arm_reversal_invariant", False):
            raise ValueError("bridge report does not attest arm-reversal invariance")
        bridge_sds[model] = {
            name: bridge.get("statistics", {}).get(name, {}).get("sd_bridge")
            for name in ESTIMANDS
        }
        pilot = pilot_reports[model]
        pilot_length = pilot.get("arguments", {}).get("seq_len")
        if pilot_length is None:
            pilot_length = pilot.get("input", {}).get("primary_sequence_length")
        if int(pilot_length or -1) != 2048:
            raise ValueError("A1R accepts only L=2048 pilot SD anchors")
        structures[model] = estimate_pilot_structure(
            pilot,
            sd_bootstrap_resamples=SD_BOOTSTRAP_RESAMPLES,
            seed=seed + index * 65_537,
        )
        pilot_sds[model] = {
            name: float(structures[model]["sd"][name]) for name in ESTIMANDS
        }

    decision = evaluate_bridge_ratios(bridge_sds, pilot_sds)
    margins = _inherited_margins(a1_margins)
    _apply_margin_overrides(margins, decision["margin_sd_overrides"])

    inherited_neval = dict(a1_neval["decision"])
    simulation: list[dict[str, Any]] | None = None
    if not decision["measurement_valid"]:
        neval_decision = {
            "status": "blocked_invalid_bridge_measurement",
            "minimum_candidate_n": None,
            "n_eval": None,
            "power_target": inherited_neval.get("power_target", 0.8),
            "safety_factor": inherited_neval.get("safety_factor", 1.25),
        }
        branch = "blocked"
    elif decision["bridge_ok"]:
        neval_decision = inherited_neval
        branch = "bridge_accepted_A1_margins_and_n_eval_inherited"
    else:
        simulation = simulator(
            structures,
            candidates=list(candidates or candidate_grid()),
            iterations=iterations,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            margin_coefficient=PRIMARY_MARGIN_COEFFICIENT,
            sesoi_coefficient=PRIMARY_SESOI_COEFFICIENT,
            margin_sd_overrides=decision["margin_sd_overrides"],
        )
        neval_decision = choose_n_eval(simulation)
        branch = "out_of_band_margins_reanchored_and_n_eval_resimulated"

    eval_authorized = bool(
        decision["measurement_valid"] and neval_decision.get("n_eval") is not None
    )
    return {
        "schema_version": 1,
        "protocol": "phase0-prereg-A1R variance bridge decision",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bridge_ok": decision["bridge_ok"],
        "bridge_measurement_valid": decision["measurement_valid"],
        "branch": branch,
        "eval_authorized": eval_authorized,
        "main_sequence_length": 2048,
        "llada_L4096_role": "exploratory_only_not_confirmatory",
        "band": decision["band"],
        "ratios": decision["ratios"],
        "margin_sd_overrides": decision["margin_sd_overrides"],
        "margins_after_A1R": margins,
        "n_eval": neval_decision,
        "simulation": simulation,
        "secondary_thresholds_registered": (
            SECONDARY_THRESHOLDS if decision["measurement_valid"] else None
        ),
        "secondary_threshold_registration_note": (
            "A0R placeholder absolute thresholds are registered unchanged at A1R; "
            "E5/E6/E7 remain secondary and cannot block G0-core"
        ),
        "frozen_constants": {
            "bridge_band": list(BRIDGE_BAND),
            "bridge_band_inclusive": True,
            "sd_ddof": 1,
            "bridge_sd_bootstrap_resamples": 2_000,
            "pilot_sd_bootstrap_resamples": SD_BOOTSTRAP_RESAMPLES,
            "margin_coefficients": MARGIN_COEFFICIENTS,
            "power_simulation_iterations": iterations if simulation is not None else None,
            "cluster_bootstrap_resamples": bootstrap_resamples if simulation is not None else None,
        },
        "execution": {
            "device": "cpu",
            "python": platform.python_version(),
            "seed": seed,
        },
    }


def human_readable_table(report: Mapping[str, Any]) -> str:
    lines = [
        "A1R C-match variance bridge (display rounded; JSON retains full precision)",
        f"bridge_ok={report['bridge_ok']}  branch={report['branch']}  "
        f"eval_authorized={report['eval_authorized']}",
        "",
        "model  est  SD_bridge   SD_pilot    ratio       band   final boundary",
        "-----  ---  ----------  ----------  ----------  -----  --------------",
    ]
    for model in MODELS:
        for name in ESTIMANDS:
            ratio = report["ratios"][model][name]
            margin = report["margins_after_A1R"][model][name]
            boundary = float(margin["decision_boundary"])
            ratio_text = "NA" if ratio["ratio"] is None else f"{ratio['ratio']:.6g}"
            bridge_text = "NA" if ratio["sd_bridge"] is None else f"{ratio['sd_bridge']:.6g}"
            pilot_text = "NA" if ratio["sd_pilot"] is None else f"{ratio['sd_pilot']:.6g}"
            lines.append(
                f"{model:<5}  {name:<3}  {bridge_text:<10}  {pilot_text:<10}  "
                f"{ratio_text:<10}  {'IN' if ratio['within_inclusive_band'] else 'OUT':<5}  "
                f"{boundary:.8g} ({margin['sd_source']})"
            )
    neval = report["n_eval"]
    lines.extend(
        [
            "",
            f"n_eval={neval.get('n_eval')}  minimum_candidate_n={neval.get('minimum_candidate_n')} "
            f"status={neval.get('status')}",
            "Secondary thresholds: E5 > 0.30; E6 upper CI < -0.01 nat/token; E7 > 0.01 nat (secondary only).",
        ]
    )
    return "\n".join(lines) + "\n"


def _load(path: Path, model: str | None = None) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if model is not None and payload.get("model") != model:
        raise ValueError(f"{path} is not a {model} report")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument(
            f"--bridge-{model}",
            type=Path,
            default=Path(f"phase0/data/bridge_{model}.json"),
        )
        parser.add_argument(
            f"--pilot-{model}",
            type=Path,
            default=Path(f"phase0/data/pilot_{model}.json"),
        )
    parser.add_argument("--a1-margins", type=Path, default=Path("phase0/data/a1_margins.json"))
    parser.add_argument("--a1-neval", type=Path, default=Path("phase0/data/neval_report.json"))
    parser.add_argument("--iterations", type=int, default=2_000)
    parser.add_argument("--n-min", type=int, default=24)
    parser.add_argument("--n-max", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SIMULATION_SEED + 401)
    parser.add_argument("--out", type=Path, default=Path("phase0/data/a1r_report.json"))
    parser.add_argument("--table-out", type=Path, default=Path("phase0/data/a1r_report.txt"))
    args = parser.parse_args(argv)
    if args.iterations < 2_000:
        parser.error("A1R re-simulation requires --iterations >= 2000")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bridge_paths = {model: getattr(args, f"bridge_{model}") for model in MODELS}
    pilot_paths = {model: getattr(args, f"pilot_{model}") for model in MODELS}
    report = build_a1r_report(
        bridge_reports={model: _load(path, model) for model, path in bridge_paths.items()},
        pilot_reports={model: _load(path, model) for model, path in pilot_paths.items()},
        a1_margins=_load(args.a1_margins),
        a1_neval=_load(args.a1_neval),
        iterations=args.iterations,
        seed=args.seed,
        candidates=candidate_grid(args.n_min, args.n_max),
    )
    report["inputs"] = {
        "bridge": {
            model: {"path": str(path), "sha256": _sha256(path)}
            for model, path in bridge_paths.items()
        },
        "pilot": {
            model: {"path": str(path), "sha256": _sha256(path)}
            for model, path in pilot_paths.items()
        },
        "a1_margins": {"path": str(args.a1_margins), "sha256": _sha256(args.a1_margins)},
        "a1_neval": {"path": str(args.a1_neval), "sha256": _sha256(args.a1_neval)},
    }
    table = human_readable_table(report)
    _atomic_text(
        args.out,
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_text(args.table_out, table)
    print(table, end="")
    print(f"JSON report: {args.out}\nTable: {args.table_out}")
    return 0 if report["eval_authorized"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
