"""Render the paper's three quantitative figures from the verified receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "paper" / "figures"
INK = "#26343a"
TEAL = "#246779"
RUST = "#a75236"
GRAY = "#68767c"
RULE = "#dce4e5"
WIDTH = 6.75


def new_figure(height: float) -> Figure:
    return plt.figure(figsize=(WIDTH, height), facecolor="white")


def axis_style(ax: Axes, ticks: list[float], *, percent: bool = True) -> None:
    ax.set_xticks(ticks)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8, length=2.5, width=0.55, pad=4, colors=GRAY)
    ax.grid(False)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def marker(ax: Axes, x: float, y: float, color: str, *, symbol: str = "o") -> None:
    ax.plot(x, y, marker=symbol, linestyle="none", color=color,
            markersize=5.8, zorder=3)


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def entry_feedback(paper: dict, figures: Path) -> None:
    fig = new_figure(1.95)
    ax = fig.add_axes((0.397, 0.235, 0.563, 0.70))
    ax.set(xlim=(-0.035, 1.035), ylim=(-0.02, 3.85))
    axis_style(ax, [0, 0.25, 0.50, 0.75, 1])
    ax.spines["bottom"].set_bounds(0, 1)

    fig.text(0.022, 0.895, "Frozen Llama 3.2 Instruct", fontsize=8.4, color=GRAY)
    sections = (("Unaided generation", "First answer token is 000", 2.95),
                ("After supplying 000", "Next answer token is 000", 0.98))
    for title, event, center in sections:
        ax.text(-0.665, center + 0.22, title, transform=ax.get_yaxis_transform(),
                weight="bold", fontsize=11, va="center")
        ax.text(-0.665, center - 0.32, event, transform=ax.get_yaxis_transform(),
                fontsize=8.9, va="center", color=GRAY)

    tails = ("periodic", "shuffled")
    models = (("1b", "frozen", "1B", TEAL, "o", 0.38),
              ("3b", "3b", "3B", RUST, "s", -0.38))
    for natural_key, forced_key, label, color, symbol, offset in models:
        cohorts = paper["natural"][natural_key].values()
        starts = sum(cohort[tail]["first_zero"] for cohort in cohorts for tail in tails)
        prompts = sum(cohort["n_pairs"] * len(tails) for cohort in cohorts)
        forced = paper["forced"][forced_key]["zero"]
        for (_, _, center), (count, n) in zip(
            sections, ((starts, prompts), (forced["next_zero"], forced["n"])), strict=True
        ):
            y, rate = center + offset, count / n
            ax.text(-0.05, y, label, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", weight="bold", fontsize=9.4, color=color)
            marker(ax, rate, y, color, symbol=symbol)
            horizontal = -7 if rate == 1 else 7
            ax.annotate(f"{count:,}/{n:,}", (rate, y), xytext=(horizontal, 0),
                        textcoords="offset points", va="center", fontsize=9.2,
                        ha="right" if rate == 1 else "left")
    fig.text(0.682, 0.053, "Share of prompts", ha="center", fontsize=8.6, color=GRAY)
    save(fig, figures / "entry-feedback.svg")


def swap_outcomes(paper: dict, figures: Path) -> None:
    fig = new_figure(2.36)
    patches = paper["patch"]
    n = patches["1b"]["clean"]["zero"]["n"]
    rows = (("clean", "Clean"), ("random-0-mlp", "Norm-matched random"),
            ("0-mlp", "MLP output swap"))
    outcomes = ("Immediate\nstop", "2–39\nnew 000s", "40\nnew 000s")
    column = 0.104
    high = to_rgb("#b8d1d8")

    for tail, title, left in (("zero", "Recipient ends in 000", 0.306),
                              ("001", "Recipient ends in 001", 0.654)):
        fig.text(left + 1.5 * column, 0.917, title, ha="center",
                 fontsize=10, weight="bold")
        for index, outcome in enumerate(outcomes):
            fig.text(left + (index + 0.5) * column, 0.775, outcome, ha="center",
                     va="center", color=GRAY, fontsize=8.5)
        for model, name, start in (("1b", "1B", 0.63), ("3b", "3B", 0.305)):
            if tail == "zero":
                fig.text(0.024, start - 0.09, name, va="center", weight="bold", fontsize=9.6)
            for offset, (arm, label) in enumerate(rows):
                y = start - offset * 0.09
                row = patches[model][arm][tail]
                stop, repeat, cap = row["immediate_stop"], row["repeat_two"], row["repeat_cap"]
                if (row["n"] != n or row["next_zero"] != repeat or stop + repeat != n
                        or not 0 <= cap <= repeat):
                    raise ValueError("Observed stopping and repetition must partition each swap arm.")
                weight = "bold" if arm == "0-mlp" else "normal"
                if tail == "zero":
                    fig.text(0.092, y, label, va="center", fontsize=8.6, weight=weight)
                for index, count in enumerate((stop, repeat - cap, cap)):
                    x = left + index * column
                    fill = tuple(1 - (1 - channel) * count / n for channel in high)
                    fig.add_artist(Rectangle((x + 0.002, y - 0.041), column - 0.004, 0.082,
                                             facecolor=fill, edgecolor=RULE, linewidth=0.45))
                    fig.text(x + column / 2, y, str(count), ha="center", va="center",
                             fontsize=9.4, color=INK if count else GRAY, weight=weight)
    save(fig, figures / "swap-outcomes.svg")


def lora_repetition(paper: dict, base: dict, figures: Path) -> None:
    fig = new_figure(1.91)
    names = (("frozen", "Frozen 1B", GRAY, "o"),
             ("native", "Native-target LoRA", TEAL, "s"),
             ("digit", "Digit-target LoRA", RUST, "D"))
    short = {key: paper["forced"][key]["zero"] for key, *_ in names}
    long = {key: base["models"][key]["trajectories"]["loop"]["32"] for key, *_ in names}
    short_n, long_n = short["frozen"]["n"], long["frozen"]["n"]
    if any(row["n"] != short_n for row in short.values()) or any(
        row["n"] != long_n for row in long.values()
    ):
        raise ValueError("Checkpoints in each LoRA comparison must use the same prompts.")

    fig.text(0.226, 0.926, "After one supplied 000", fontsize=10.6, weight="bold")
    fig.text(0.226, 0.822, f"Same {short_n} prompts per condition", color=GRAY, fontsize=8.6)
    fig.text(0.757, 0.926, "32 supplied 000s", fontsize=10.6, weight="bold")
    fig.text(0.757, 0.822, f"{long_n} original 1B loop cases", color=GRAY, fontsize=8.6)
    panels = ((0.226, "Next token is 000", short, "next_zero"),
              (0.474, "Run of ≥9 new 000s", short, "nine_more"),
              (0.757, "Next token is 000", long, "chose_zero"))
    for left, title, rows, field in panels:
        ax = fig.add_axes((left, 0.221, 0.150, 0.396))
        ax.set(xlim=(-0.045, 1.045), ylim=(2.47, -0.47))
        axis_style(ax, [0, 0.5, 1])
        fig.text(left, 0.681, title, weight="bold", fontsize=9.3)
        for y, (key, name, color, symbol) in enumerate(names):
            row = rows[key]
            count, n = row[field], row["n"]
            marker(ax, count / n, y, color, symbol=symbol)
            ax.text(1.09, y, f"{count}/{n}", transform=ax.get_yaxis_transform(),
                    va="center", color=color, fontsize=8.6)
            if field == "next_zero":
                ax.text(-0.105, y, name, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=8.9)
    fig.text(0.557, 0.032, "Share of prompts", ha="center", color=GRAY, fontsize=8.4)
    save(fig, figures / "lora-repetition.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "evidence")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    if args.evidence_dir.resolve() != (ROOT / "evidence").resolve() and args.figures_dir.resolve() == FIGURES:
        parser.error("Use --figures-dir to keep recomputed exhibits separate from published ones.")
    paper = json.loads((args.evidence_dir / "paper.json").read_text(encoding="utf-8"))
    base = json.loads((args.evidence_dir / "zero-loop.json").read_text(encoding="utf-8"))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "numeric-termination-study",
    })
    entry_feedback(paper, args.figures_dir)
    swap_outcomes(paper, args.figures_dir)
    lora_repetition(paper, base, args.figures_dir)


if __name__ == "__main__":
    main()
