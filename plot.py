"""
plot.py — Visualization: accuracy curves, sigmoid fits, per-question breakdown.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ── Sigmoid ────────────────────────────────────────────────────────────────────

def sigmoid(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


# ── Comparison plot ────────────────────────────────────────────────────────────

def plot_comparison(
    summaries: list[tuple[str, pd.DataFrame, str]],
    output_dir: str = ".",
) -> None:
    """
    Generate and save two figures:
      1. Accuracy vs. ε with error bars for all models.
      2. Per-model sigmoid fits.

    Parameters
    ----------
    summaries : list of (label, df_summary, color)
    output_dir : directory to save PNGs
    """
    os.makedirs(output_dir, exist_ok=True)

    # Derive a filename prefix from the model label(s) so single-model runs
    # don't overwrite each other's plots.
    safe = lambda s: s.replace(":", "_").replace("/", "_").replace(" ", "_")
    prefix = "__".join(safe(label) for label, _, _ in summaries)

    # — Accuracy curves —
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, df, color in summaries:
        ax.errorbar(
            df["eps"], df["acc_mean"], yerr=df["acc_std"],
            marker="o", capsize=3, label=label, color=color,
        )
    ax.set_xlabel("Character corruption rate (ε)")
    ax.set_ylabel("Accuracy (mean ± std)")
    ax.set_title("Verbal arithmetic robustness under character noise")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}__accuracy.png")
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()

    # — Sigmoid fits —
    ncols = len(summaries)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    for ax, (label, df, color) in zip(axes, summaries):
        x    = df["eps"].to_numpy()
        y    = df["acc_mean"].to_numpy()
        yerr = df["acc_std"].to_numpy()
        ax.errorbar(x, y, yerr=yerr, marker="o", linestyle="None", color=color)
        try:
            (x0, k), pcov = curve_fit(sigmoid, x, y, p0=[0.25, -15.0], maxfev=10_000)
            se_x0, se_k = np.sqrt(np.diag(pcov))
            ci_x0 = 1.96 * se_x0
            ci_k  = 1.96 * se_k
            xfit  = np.linspace(x.min(), x.max(), 400)
            legend_label = f"ε₅₀={x0:.3f}±{ci_x0:.3f}\nk={k:.1f}±{ci_k:.1f} (95% CI)"
            ax.plot(xfit, sigmoid(xfit, x0, k), color=color, label=legend_label)
            print(f"{label}: ε₅₀ = {x0:.3f} ± {ci_x0:.3f}, slope k = {k:.1f} ± {ci_k:.1f} (95% CI)")
            ax.legend(fontsize=8)
        except RuntimeError:
            print(f"{label}: sigmoid fit did not converge")
        ax.set_title(f"{label} — Sigmoid fit")
        ax.set_xlabel("ε")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True)

    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}__sigmoid.png")
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


# ── Edit-distance x-axis plot ─────────────────────────────────────────────────

def plot_edit_distance(
    summaries: list[tuple[str, pd.DataFrame, str]],
    output_dir: str = ".",
) -> None:
    """
    Plot accuracy vs. mean normalised edit distance (alternative to ε x-axis).
    Only runs if the summary DataFrames contain a 'mean_edit_norm' column.
    """
    if "mean_edit_norm" not in summaries[0][1].columns:
        return

    os.makedirs(output_dir, exist_ok=True)
    safe = lambda s: s.replace(":", "_").replace("/", "_").replace(" ", "_")
    prefix = "__".join(safe(label) for label, _, _ in summaries)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, df, color in summaries:
        ax.errorbar(
            df["mean_edit_norm"], df["acc_mean"], yerr=df["acc_std"],
            marker="o", capsize=3, label=label, color=color,
        )
    ax.set_xlabel("Mean normalised edit distance (per character)")
    ax.set_ylabel("Accuracy (mean ± std)")
    ax.set_title("Verbal arithmetic robustness vs. edit distance")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}__edit_distance.png")
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


# ── Per-question breakdown ─────────────────────────────────────────────────────

def print_per_question_breakdown(traces: list[pd.DataFrame]) -> None:
    """Print mean accuracy per (model, question) averaged over all ε and draws."""
    all_trace = pd.concat(traces, ignore_index=True)
    pivot = (
        all_trace.groupby(["model", "qid", "orig_question"])["is_correct"]
        .mean()
        .reset_index()
        .rename(columns={"is_correct": "accuracy"})
    )
    print("\nPer-question accuracy (averaged over all ε and draws):")
    print(pivot.to_string(index=False))
