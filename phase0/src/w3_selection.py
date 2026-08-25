"""CPU-only W3 family ranking and phase0-prereg-B manifest construction."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


PRIMARY_RHO = 1.0 / 8.0
FAMILIES: dict[str, tuple[str, ...]] = {
    "pool": (
        "mean_pool",
        "mean_pool_mc",
        "nystrom",
        "hybrid_pool",
        "random_projection",
    ),
    "sparse": (
        "sliding_window",
        "ba_att",
        "pulsecol",
        "hybrid_topk",
    ),
}

SELECTION_RULE = (
    "Within each model and family, retain only tuning-split configurations at "
    "C-match rho=1/8 that satisfy both the cell total-FLOPs ratio <= rho and "
    "every trajectory's approximate FLOPs <= 1.15 * B_rho,i. Rank eligible "
    "configurations by the teacher-relative position-pair KL aggregated as "
    "median within document then median across documents (ascending). Break an "
    "exact fidelity tie by smaller total approximate FLOPs, then member name "
    "lexicographically. Remaining exact within-member ties are resolved by R "
    "and canonical configuration id solely to make serialization deterministic. "
    "The first two configurations are frozen as primary and runner-up. Eval is "
    "never read or used."
)


def family_for_member(member: str) -> str | None:
    for family, members in FAMILIES.items():
        if member in members:
            return family
    return None


def _finite_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"ranking value must be finite, got {value!r}")
    return result


def _candidate_row(result: Mapping[str, Any]) -> dict[str, Any]:
    member = str(result.get("member", ""))
    family = family_for_member(member)
    rho = float(result.get("rho", math.nan))
    cost = result.get("cost_audit", {})
    fidelity = result.get("tuning_fidelity", {})
    status = str(result.get("status", "unknown"))
    reasons: list[str] = []
    if family is None:
        reasons.append("member_not_in_frozen_family")
    if not math.isclose(rho, PRIMARY_RHO, rel_tol=0.0, abs_tol=1e-12):
        reasons.append("not_primary_rho")
    if status != "completed":
        reasons.append(f"status_{status}")
    if not bool(cost.get("average_constraint_met", False)):
        reasons.append("cell_total_flops_ratio_violation")
    if not all(bool(value) for value in cost.get("trajectory_within_cap", [])):
        reasons.append("trajectory_cap_violation")
    if not bool(cost.get("all_constraints_met", False)):
        reasons.append("c_match_not_satisfied")

    try:
        kl = _finite_float(
            fidelity["position_pair_kl_document_median_then_across_documents_median"]
        )
    except (KeyError, TypeError, ValueError):
        kl = math.inf
        reasons.append("missing_or_nonfinite_tuning_kl")
    try:
        total_flops = _finite_float(cost["approximate_total_flops"])
    except (KeyError, TypeError, ValueError):
        total_flops = math.inf
        reasons.append("missing_or_nonfinite_total_flops")

    return {
        "configuration_id": str(result.get("configuration_id", "")),
        "family": family,
        "member": member,
        "rho": rho,
        "R": result.get("R"),
        "parameters": dict(result.get("solved_parameters", {})),
        "actual_cost_ratio": cost.get("total_ratio"),
        "approximate_total_flops": cost.get("approximate_total_flops"),
        "dense_total_flops": cost.get("dense_total_flops"),
        "tuning_fidelity": dict(fidelity),
        "eligible": not reasons,
        "ineligibility_reasons": reasons,
        "_sort_kl": kl,
        "_sort_flops": total_flops,
    }


def _sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    refresh = row.get("R")
    refresh_key = -1 if refresh is None else int(refresh)
    return (
        float(row["_sort_kl"]),
        float(row["_sort_flops"]),
        str(row["member"]),
        refresh_key,
        str(row["configuration_id"]),
    )


def rank_grid(grid: Mapping[str, Any]) -> dict[str, Any]:
    """Rank both frozen families in one model's W3 grid."""

    if str(grid.get("split")) != "tuning":
        raise ValueError("representative selection accepts only a tuning grid")
    if bool(grid.get("eval_accessed", False)):
        raise ValueError("grid declares eval access; refusing representative selection")
    model = str(grid.get("model", ""))
    if not model:
        raise ValueError("grid is missing its model label")
    candidates = [_candidate_row(item) for item in grid.get("results", [])]
    families: dict[str, Any] = {}
    for family in FAMILIES:
        relevant = [
            row
            for row in candidates
            if row["family"] == family
            and math.isclose(row["rho"], PRIMARY_RHO, abs_tol=1e-12)
        ]
        eligible = sorted((row for row in relevant if row["eligible"]), key=_sort_key)
        ineligible = sorted(
            (row for row in relevant if not row["eligible"]),
            key=lambda row: (str(row["member"]), str(row["configuration_id"])),
        )
        if len(eligible) < 2:
            raise RuntimeError(
                f"model={model} family={family} has {len(eligible)} eligible "
                "rho=1/8 configurations; primary plus runner-up require two"
            )
        ranking: list[dict[str, Any]] = []
        for rank, row in enumerate(eligible, start=1):
            clean = {key: value for key, value in row.items() if not key.startswith("_sort_")}
            clean["rank"] = rank
            ranking.append(clean)
        for row in ineligible:
            clean = {key: value for key, value in row.items() if not key.startswith("_sort_")}
            clean["rank"] = None
            ranking.append(clean)
        families[family] = {
            "primary": ranking[0],
            "runner_up": ranking[1],
            "ranking": ranking,
        }
    return {
        "model": model,
        "families": families,
        "all_configurations": [
            {key: value for key, value in row.items() if not key.startswith("_sort_")}
            for row in candidates
        ],
    }


def build_representatives(
    grids: Sequence[tuple[str | Path, Mapping[str, Any], bytes]],
) -> dict[str, Any]:
    """Build the multi-model B-tag payload and bind every input by SHA-256."""

    if not grids:
        raise ValueError("at least one W3 grid is required")
    models: dict[str, Any] = {}
    inputs: list[dict[str, Any]] = []
    for path, grid, raw in grids:
        ranked = rank_grid(grid)
        model = ranked["model"]
        if model in models:
            raise ValueError(f"duplicate W3 grid model: {model}")
        models[model] = {
            "families": ranked["families"],
            "all_configurations": ranked["all_configurations"],
        }
        inputs.append(
            {
                "path": str(path),
                "model": model,
                "sha256": sha256(raw).hexdigest(),
            }
        )
    return {
        "schema_version": 1,
        "protocol": "MDLM phase0-prereg-B W3 tuning representative freeze",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "tuning",
        "eval_accessed": False,
        "primary_rho": PRIMARY_RHO,
        "selection_rule": SELECTION_RULE,
        "tie_break_order": [
            "smaller tuning document-median-then-document-median position-pair KL",
            "smaller total approximate FLOPs",
            "member name lexicographic order",
            "R then configuration id only for otherwise identical within-member rows",
        ],
        "families": {name: list(members) for name, members in FAMILIES.items()},
        "input_grids": inputs,
        "models": models,
    }


def load_and_build(paths: Sequence[str | Path]) -> dict[str, Any]:
    records = []
    for value in paths:
        path = Path(value)
        raw = path.read_bytes()
        records.append((path, json.loads(raw.decode("utf-8")), raw))
    return build_representatives(records)


__all__ = [
    "FAMILIES",
    "PRIMARY_RHO",
    "SELECTION_RULE",
    "build_representatives",
    "family_for_member",
    "load_and_build",
    "rank_grid",
]
