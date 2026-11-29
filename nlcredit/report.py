from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1f2933"
MUTED = "#7b8794"
BLUE = "#2f6fae"
ORANGE = "#c2571a"
GREEN = "#3a8f5c"
LABELS = {
    "market_leverage": "market leverage, liabilities / (liabilities + market equity)",
    "cash_flow_coverage": "cash-flow coverage, EBITDA / total liabilities",
    "working_capital": "working capital / total assets",
}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_pd_curves(curves: dict, thresholds: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 4.0))
    for ax, (variable, (model, empirical)) in zip(np.atleast_1d(axes), curves.items()):
        ax.scatter(empirical.value, 100 * empirical.rate, s=18, color=INK, label="observed default rate, 20 bins (unconditional)", zorder=3)
        ax.plot(model.value, 100 * model.linear, color=BLUE, lw=2, label="logit, linear (other ratios at median)")
        ax.plot(model.value, 100 * model.nonlinear, color=ORANGE, lw=2, label="logit, splines (other ratios at median)")
        row = thresholds[thresholds.variable == variable]
        if len(row):
            r = row.iloc[0]
            ax.axvspan(r.threshold_lo, r.threshold_hi, color=GREEN, alpha=0.12, lw=0)
            ax.axvline(r.threshold, color=GREEN, lw=1.2, ls="--", label="estimated threshold (90% band)")
        ax.set_yscale("log")
        ax.set_xlabel(LABELS.get(variable, variable), fontsize=9)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("probability of bankruptcy next year, %", fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_simulation(lev: pd.DataFrame, grid: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    bottom = np.zeros(len(lev))
    for col, color, label in (("share_solvency", BLUE, "solvency (equity exhausted)"), ("share_liquidity_run", ORANGE, "liquidity run"), ("share_distress_intensity", GREEN, "distress intensity")):
        ax.bar(lev.leverage, 100 * lev[col], width=0.04, bottom=100 * bottom, color=color, label=label)
        bottom += lev[col].to_numpy()
    ax.set_xlabel("book leverage", fontsize=9)
    ax.set_ylabel("10-year default probability, %", fontsize=9)
    ax.set_title("default probability and cause", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax = axes[1]
    pivot = grid.pivot(index="short_term_share", columns="leverage", values="pd_10y")
    im = ax.imshow(100 * pivot.to_numpy(), origin="lower", aspect="auto", cmap="Oranges", extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()])
    ax.set_xlabel("book leverage", fontsize=9)
    ax.set_ylabel("short-term share of liabilities", fontsize=9)
    ax.set_title("10-year default probability, %", fontsize=10, color=INK)
    fig.colorbar(im, ax=ax)
    ax = axes[2]
    cost = 100 * (1 - lev.value_default_adjusted / lev.value_no_default)
    ax.plot(lev.leverage, cost, color=ORANGE, lw=2, marker="o", ms=3)
    ax.set_xlabel("book leverage", fontsize=9)
    ax.set_ylabel("equity value lost to default risk, %", fontsize=9)
    ax.set_title("value ignored by a no-default DCF", fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_summary(out: Path) -> Path:
    parts = ["# Results\n"]
    for name, title in (
        ("data_repair.csv", "Data repair"),
        ("model_comparison.csv", "Hazard models, out of sample 2012-2018"),
        ("thresholds.csv", "Thresholds"),
        ("nested_tests.csv", "Firm-clustered Wald tests of nested blocks, with and without year fixed effects"),
        ("effects.csv", "Erosion, maturity and zombie effects"),
        ("simulation_leverage.csv", "Simulation: leverage"),
        ("simulation_short_term_share.csv", "Simulation: short-term funding"),
        ("simulation_duration.csv", "Simulation: asset duration"),
    ):
        p = out / name
        if p.exists():
            parts += [f"## {title}\n", markdown(pd.read_csv(p)) + "\n"]
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
