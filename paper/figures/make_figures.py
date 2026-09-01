"""Figures for the phase-0 technical report.

Every number is read from the frozen artifacts in ``phase0/data``; nothing is
hard-coded except the palette and the labels.

Palette follows the project data-viz reference instance and was validated with
``validate_palette.js``:

* F2 scatter, all-pairs pairlist, slots 1-2 -> PASS
* F3 grouped bars, adjacent pairlist, slots 1-2 -> PASS
* F4 ordinal ramp (blue steps 250/450/650), ``--ordinal`` -> PASS

Figures are light-surface only: they are printed in a PDF, so a dark variant is
deliberately not produced. Axis labels are in English so the PDF embeds no CJK
glyphs in the figures; the report body is Japanese.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phase0" / "data"
OUT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase0.src.flops import interaction_count  # noqa: E402

# --- design tokens ----------------------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8984"
SERIES_1 = "#2a78d6"  # slot 1, blue
SERIES_2 = "#eb6834"  # slot 2, orange
ORDINAL = ("#86b6ef", "#2a78d6", "#104281")  # blue steps 250 / 450 / 650

MODELS = ("llada", "dream")
MODEL_LABEL = {"llada": "LLaDA-8B-Base", "dream": "Dream-v0-Base-7B"}
L = 2048

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": INK_MUTED,
        "axes.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
    }
)


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _despine(ax, keep=("left", "bottom")) -> None:
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)


def _save(fig, stem: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf / {stem}.png")


# --- F1: document-level family contrast -------------------------------------


def figure_1() -> None:
    """Every document value sits on one side of zero, far from the margin."""

    a1r = _load("a1r_report.json")["margins_after_A1R"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2))
    for row, model in enumerate(MODELS):
        report = _load(f"eval_{model}.json")
        for col, estimand in enumerate(("E2", "E3")):
            ax = axes[row][col]
            values = np.array(
                list(report["estimands"][estimand]["document_values"].values()),
                dtype=float,
            )
            margin = float(a1r[model][estimand]["decision_boundary"])
            ax.hist(values, bins=28, color=SERIES_1, edgecolor=SURFACE, linewidth=0.5)
            ax.axvline(0.0, color=INK_2, linewidth=0.9)
            ax.axvline(margin, color=SERIES_2, linewidth=1.4)
            # 0 and the margin are one line apart at this scale, so the numbers go
            # in the corner rather than as colliding tick annotations.
            ax.text(
                0.03,
                0.95,
                f"median {statistics.median(values):+.3f}\n"
                f"{int((values < 0).sum())}/{values.size} negative\n"
                f"margin +{margin:.4f} (orange)",
                transform=ax.transAxes,
                color=INK_2,
                ha="left",
                va="top",
                fontsize=7,
                linespacing=1.5,
            )
            ax.set_title(f"{MODEL_LABEL[model]} · {estimand}", color=INK, loc="left")
            ax.set_xlabel("sparse − pool  (positive = pool benefit)")
            ax.set_ylabel("documents")
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            _despine(ax)
    fig.tight_layout()
    _save(fig, "F1_document_contrast")


# --- F2: the fidelity/budget landscape (main figure) ------------------------


def _retained(member: str, params: dict) -> int:
    if member in {"mean_pool", "mean_pool_mc"}:
        total = interaction_count(member, L, params["g"])
    elif member == "hybrid_pool":
        total = interaction_count(member, L, params["g"], local_width=params["w"])
    elif member == "hybrid_topk":
        total = interaction_count(member, L, params["k"], local_width=params["w"])
    elif member in {"sliding_window", "random_projection"}:
        key = "w" if member == "sliding_window" else "r"
        total = interaction_count(member, L, params[key])
    elif member == "ba_att":
        total = interaction_count(
            member, L, params["blocks"], block_size=params["block_size"]
        )
    else:
        raise ValueError(member)
    return total // L


POOL_MEMBERS = {"mean_pool", "mean_pool_mc", "hybrid_pool", "random_projection"}
# ba_att selects key blocks per query block by score (see faithful.ba_att), so it
# belongs on the adaptive side; it is the axis's counterexample, not a
# content-agnostic method.  Marker shape still carries the family.
ADAPTIVE_MEMBERS = {"hybrid_topk", "ba_att"}
SHORT = {
    "mean_pool": "mean_pool",
    "mean_pool_mc": "mean_pool_mc",
    "hybrid_pool": "hybrid_pool",
    "random_projection": "rand_proj",
    "sliding_window": "sliding_window",
    "ba_att": "ba_att",
    "hybrid_topk": "hybrid_topk",
}
# Hand-placed where the default right-of-marker position would collide.
LABEL_OFFSET: dict[tuple[str, str], tuple[tuple[int, int], str]] = {
    ("llada", "ba_att"): ((-8, -2), "right"),
    ("llada", "sliding_window"): ((7, 3), "left"),
    ("llada", "hybrid_pool"): ((8, 3), "left"),
    ("dream", "rand_proj"): ((-8, 2), "right"),
    ("dream", "mean_pool"): ((7, -6), "left"),
    ("dream", "ba_att"): ((-8, -2), "right"),
    ("dream", "sliding_window"): ((7, 3), "left"),
    ("dream", "hybrid_pool"): ((8, -6), "left"),
}


def figure_2() -> None:
    """Content-adaptive selection is an order of magnitude below everything else."""

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, model in zip(axes, MODELS):
        grid = _load(f"w3_grid_{model}.json")
        frontier = _load(f"w6_pool_frontier_{model}.json")

        seen: set[str] = set()
        for entry in grid["results"]:
            if entry.get("status") != "completed":
                continue
            member = entry["member"]
            if member in seen and member == "ba_att":
                continue  # R only changes refresh, not the geometry
            seen.add(member)
            kl = entry["tuning_fidelity"][
                "position_pair_kl_document_median_then_across_documents_median"
            ]
            x = _retained(member, entry["solved_parameters"])
            adaptive = member in ADAPTIVE_MEMBERS
            ax.scatter(
                x,
                kl,
                s=64,
                marker="o" if member in POOL_MEMBERS else "^",
                facecolor=SERIES_1 if adaptive else SERIES_2,
                edgecolor=SURFACE,
                linewidth=1.2,
                zorder=3,
            )
            offset, align = LABEL_OFFSET.get((model, member), ((7, -2), "left"))
            ax.annotate(
                SHORT[member],
                (x, kl),
                textcoords="offset points",
                xytext=offset,
                ha=align,
                fontsize=6.5,
                color=INK if adaptive else INK_2,
                fontweight="bold" if adaptive else "normal",
                zorder=4,
            )

        sweep = sorted(
            (
                (entry["retained_interactions_per_query"],
                 entry["tuning_fidelity"][
                     "position_pair_kl_document_median_then_across_documents_median"
                 ],
                 entry["solved_parameters"]["w"])
                for entry in frontier["results"]
                if entry["point_id"].startswith("frontier_")
            )
        )
        xs = [row[0] for row in sweep]
        ys = [row[1] for row in sweep]
        ax.plot(xs, ys, color=SERIES_2, linewidth=1.2, alpha=0.55, zorder=2)
        ax.scatter(
            xs, ys, s=26, marker="o", facecolor=SURFACE,
            edgecolor=SERIES_2, linewidth=1.2, zorder=3,
        )
        ax.annotate(
            "hybrid_pool (g,w) sweep",
            (float(np.mean(xs)), min(ys)),
            textcoords="offset points",
            xytext=(0, -16),
            ha="center",
            va="top",
            fontsize=6.5,
            color=INK_2,
        )

        ax.set_yscale("log")
        ax.set_title(MODEL_LABEL[model], color=INK, loc="left")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        _despine(ax)
    axes[0].set_ylabel("teacher-relative paired KL  (log, lower is better)")
    fig.supxlabel(
        "retained interactions per query   (budget: C-match ρ = 1/8)",
        color=INK_2,
        fontsize=8.5,
        y=0.04,
    )

    handles = [
        plt.Line2D([], [], marker="^", linestyle="none", markersize=8,
                   markerfacecolor=SERIES_1, markeredgecolor=SURFACE,
                   label="query-adaptive selection"),
        plt.Line2D([], [], marker="^", linestyle="none", markersize=8,
                   markerfacecolor=SERIES_2, markeredgecolor=SURFACE,
                   label="query-agnostic, sparse family"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=8,
                   markerfacecolor=SERIES_2, markeredgecolor=SURFACE,
                   label="query-agnostic, pooling family"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=6,
                   markerfacecolor=SURFACE, markeredgecolor=SERIES_2,
                   label="pooling geometry sweep"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, "F2_fidelity_budget_landscape")


# --- F3: behaviour against the four nulls -----------------------------------


def figure_3() -> None:
    """Arm ordering is identical under every null; only the I-matched one bites."""

    order = ["uniform", "mean_pattern", "position_shuffle", "random_sparse"]
    label = {
        "uniform": "uniform\n(dense)",
        "mean_pattern": "mean pattern\n(dense)",
        "position_shuffle": "position shuffle\n(dense)",
        "random_sparse": "random sparse\n(I-matched)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    width = 0.36
    positions = np.arange(len(order))
    for ax, model in zip(axes, MODELS):
        cells = _load(f"w6_null_sensitivity_{model}.json")["sensitivity"]["cells"]
        for offset, (arm, color) in enumerate(
            (("pool", SERIES_2), ("sparse", SERIES_1))
        ):
            values = [cells[arm][null]["F_document_median"] for null in order]
            bars = ax.bar(
                positions + (offset - 0.5) * width,
                values,
                width=width - 0.02,
                color=color,
                edgecolor=SURFACE,
                linewidth=1.0,
                label=arm,
                zorder=3,
            )
            for rect, value in zip(bars, values):
                ax.annotate(
                    f"{value:+.2f}",
                    (rect.get_x() + rect.get_width() / 2, value),
                    textcoords="offset points",
                    xytext=(0, 3 if value >= 0 else -11),
                    ha="center",
                    fontsize=6.5,
                    color=INK_2,
                    zorder=4,
                )
        ax.axhline(0.0, color=INK_2, linewidth=0.9, zorder=2)
        ax.set_xticks(positions)
        ax.set_xticklabels([label[null] for null in order], fontsize=7)
        ax.set_title(MODEL_LABEL[model], color=INK, loc="left")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        _despine(ax)
    axes[0].set_ylabel("F = 1 − KL$_{arm}$ / KL$_{null}$\n(higher is better)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    _save(fig, "F3_null_sensitivity")


# --- F4: the top-K Jaccard resolution problem -------------------------------


def figure_4() -> None:
    """K = 2 leaves the decided-set metric with three possible values."""

    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    rows: list[tuple[str, list[float]]] = []
    for model in MODELS:
        report = _load(f"eval_{model}.json")
        conditions = report["conditions"]
        for arm in ("sparse", "pool"):
            condition = conditions[report["active_representatives"][arm]["condition_id"]]
            values = [
                state["topk_jaccard"]
                for document in condition["documents"]
                if document.get("status") == "ok"
                for state in document["state_values"]
            ]
            total = len(values)
            shares = [
                sum(1 for value in values if abs(value - level) < 1e-6) / total
                for level in (0.0, 1 / 3, 1.0)
            ]
            rows.append((f"{MODEL_LABEL[model]} · {arm}", shares))

    labels = [row[0] for row in rows]
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for index, (level, color) in enumerate(zip(("0", "1/3", "1"), ORDINAL)):
        widths = np.array([row[1][index] for row in rows])
        ax.barh(y, widths, left=left, height=0.62, color=color,
                edgecolor=SURFACE, linewidth=1.2, label=f"J = {level}", zorder=3)
        for position, (width_value, offset) in enumerate(zip(widths, left)):
            if width_value > 0.045:
                ax.annotate(
                    f"{width_value:.0%}",
                    (offset + width_value / 2, position),
                    ha="center", va="center", fontsize=7,
                    color=SURFACE if index == 2 else INK,
                    zorder=4,
                )
        left += widths
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of measured states  (K = gen_length / T$_{ref}$ = 2, so J ∈ {0, 1/3, 1})")
    ax.set_title(
        "Top-K Jaccard against the teacher: only three attainable values",
        color=INK, loc="left", pad=10,
    )
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.30), columnspacing=2.4)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    _despine(ax, keep=("bottom",))
    fig.tight_layout()
    _save(fig, "F4_jaccard_resolution")


# --- F5: the mechanism -------------------------------------------------------


def figure_5() -> None:
    """Low-rank, yet not poolable: the subspace is not the positional one."""

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    # (a) energy capture curves per layer, with the pooling budget marked
    ax = axes[0]
    styles = {"llada": ("-", SERIES_1), "dream": ("--", SERIES_2)}
    for model in MODELS:
        spectrum = _load(f"w7_spectrum_{model}.json")["aggregate"]
        linestyle, color = styles[model]
        for entry in spectrum["layer_breakdown"]:
            capture = entry["metrics"]["energy_capture"]
            ranks = sorted(int(key) for key in capture)
            ax.plot(
                ranks,
                [capture[str(rank)] for rank in ranks],
                linestyle=linestyle,
                color=color,
                linewidth=1.1,
                alpha=0.55,
                zorder=2,
            )
        overall = spectrum["overall"]["energy_capture"]
        ranks = sorted(int(key) for key in overall)
        ax.plot(
            ranks,
            [overall[str(rank)] for rank in ranks],
            linestyle=linestyle,
            color=color,
            linewidth=2.2,
            zorder=3,
            label=f"{MODEL_LABEL[model]} (median)",
        )
    ax.axvline(248, color=INK_2, linewidth=1.0, zorder=4)
    ax.annotate(
        "pooling budget\n248 interactions/query",
        (248, 0.18),
        textcoords="offset points",
        xytext=(-7, 0),
        ha="right",
        fontsize=6.5,
        color=INK_2,
        zorder=5,
    )
    ax.axhline(0.90, color=INK_MUTED, linewidth=0.8, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("singular values retained (log$_2$)")
    ax.set_ylabel("cumulative spectral energy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Attention is low-rank — thin lines are layers", color=INK, loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    _despine(ax)

    # (b) why the positional subspace is the wrong one
    ax = axes[1]
    metrics = [
        ("top58_local_fraction_pm64", "top-58 keys inside a ±64 window"),
        ("top58_pair_jaccard", "Jaccard between two queries'\ntop-58 sets"),
    ]
    positions = np.arange(len(metrics))
    width = 0.36
    for offset, model in enumerate(MODELS):
        overall = _load(f"w7_selection_{model}.json")["aggregate"]["overall"]
        values = [overall[key]["median"] for key, _ in metrics]
        bars = ax.barh(
            positions + (offset - 0.5) * width,
            values,
            height=width - 0.03,
            color=SERIES_1 if model == "llada" else SERIES_2,
            edgecolor=SURFACE,
            linewidth=1.0,
            label=MODEL_LABEL[model],
            zorder=3,
        )
        for rect, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}",
                (value, rect.get_y() + rect.get_height() / 2),
                textcoords="offset points",
                xytext=(4, 0),
                va="center",
                fontsize=7,
                color=INK_2,
                zorder=4,
            )
    ax.set_yticks(positions)
    ax.set_yticklabels([label for _, label in metrics], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("median over 512 samples")
    ax.set_title("…but not in the positional subspace", color=INK, loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    _despine(ax, keep=("bottom",))

    fig.tight_layout()
    _save(fig, "F5_mechanism")


if __name__ == "__main__":
    figure_1()
    figure_2()
    figure_3()
    figure_4()
    figure_5()
