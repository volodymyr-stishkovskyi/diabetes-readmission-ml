"""Shared figure style so every PNG in figures/ reads as one set in the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
DPI = 300

# Validated categorical order (blue, orange, aqua, ...); colour follows the entity:
# blue is always "not readmitted <30", orange always "readmitted <30".
COLOR_NEGATIVE = "#2a78d6"
COLOR_POSITIVE = "#eb6834"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Models are entities of their own; they avoid blue/orange, which already mean the two classes.
MODEL_COLORS = {
    "Dummy (prior)": "#898781",
    "Logistic Regression": "#1baf7a",
    "Random Forest": "#6250d6",
    "XGBoost": "#eda100",
    "kNN": "#e87ba4",
}
DIVERGING_CMAP = "RdBu_r"  # blue <-> red with a light neutral midpoint, for correlations
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def apply_style() -> None:
    """Recessive grid and axes, thin marks, readable labels at report size."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "legend.frameon": False,
            "font.size": 10,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: plt.Figure, name: str) -> Path:
    """Save as figures/<name>.png at 300 dpi (report-ready) and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    return path


def plot_rate_bars(
    table: pd.DataFrame,
    title: str,
    overall_rate: float,
    xlabel: str = "",
    horizontal: bool = False,
) -> plt.Figure:
    """Readmission rate per category with 95% CI whiskers and the overall rate as reference.

    `table` is the output of src.eda.rate_by (index = category, columns rate/ci_low/ci_high/n).
    """
    labels = [f"{idx}\n(n={n:,})" if not horizontal else f"{idx}  (n={n:,})" for idx, n in table["n"].items()]
    rates = table["rate"].to_numpy() * 100
    err = [rates - table["ci_low"].to_numpy() * 100, table["ci_high"].to_numpy() * 100 - rates]
    positions = range(len(table))
    if horizontal:
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.2))
        ax.barh(positions, rates, height=0.6, color=COLOR_POSITIVE, xerr=err, ecolor=INK_SECONDARY, capsize=2)
        ax.axvline(overall_rate * 100, color=INK_MUTED, linestyle="--", linewidth=1)
        ax.set_yticks(list(positions), labels)
        ax.invert_yaxis()
        ax.set_xlabel("Readmitted within 30 days (%)")
        ax.grid(axis="y", visible=False)
        for pos, rate, high in zip(positions, rates, err[1]):
            ax.text(rate + high + 0.3, pos, f"{rate:.1f}%", va="center", fontsize=8, color=INK_SECONDARY)
    else:
        fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(table) + 1.5), 4))
        ax.bar(positions, rates, width=0.6, color=COLOR_POSITIVE, yerr=err, ecolor=INK_SECONDARY, capsize=2)
        ax.axhline(overall_rate * 100, color=INK_MUTED, linestyle="--", linewidth=1)
        ax.set_xticks(list(positions), labels, fontsize=8)
        ax.set_ylabel("Readmitted within 30 days (%)")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
        for pos, rate, high in zip(positions, rates, err[1]):
            ax.text(pos, rate + high + 0.3, f"{rate:.1f}%", ha="center", fontsize=8, color=INK_SECONDARY)
    ax.set_title(title, loc="left", pad=20)
    ax.text(
        0, 1.02, f"Dashed line = overall rate {overall_rate:.1%}; whiskers = 95% Wilson confidence interval",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK_MUTED,
    )
    return fig
