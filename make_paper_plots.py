"""
make_paper_plots.py — Generate publication-quality figures for the paper.

Reads summary CSVs and produces:
  paper/paper_accuracy.pdf   — accuracy vs ε, all models
  paper/paper_sigmoid.pdf    — sigmoid fits grid
  paper/paper_table.tex      — LaTeX table of ε₅₀ and slope k

Flags:
  --human-only   plot only the human curve alongside the LLM curves
                 (reads results/summary_human.csv; skips models with missing CSVs)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

OUT = "paper"
os.makedirs(OUT, exist_ok=True)

human_only = "--human-only" in sys.argv

# ── Model metadata ─────────────────────────────────────────────────────────────
ALL_MODELS = [
    ("openai:gpt-4o",      "GPT-4o",       "#1f77b4", "results/summary_openai_gpt-4o.csv"),
    ("openai:gpt-4o-mini", "GPT-4o-mini",  "#ff7f0e", "results/summary_openai_gpt-4o-mini.csv"),
    ("jamba:jamba-mini",   "Jamba-Mini",   "#2ca02c", "results/summary_jamba_jamba-mini.csv"),
    ("mercury:mercury-2",  "Mercury-2",    "#d62728", "results/summary_mercury_mercury-2.csv"),
    ("together:llama-3.3-70b", "Llama-3.3-70B", "#e377c2",
        "results/summary_together_meta-llama_Llama-3.3-70B-Instruct-Turbo.csv"),
    ("human",              "Human",        "#9467bd", "results/summary_human.csv"),
]

# Skip entries whose CSV doesn't exist yet
MODELS = [(mid, label, color, path) for mid, label, color, path in ALL_MODELS
          if os.path.exists(path)]

if human_only:
    # Keep LLMs for comparison but highlight that human data is the new addition
    print("--human-only: plotting human data alongside existing LLM curves")

def sigmoid(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))

def fit_sigmoid(df):
    x = df["eps"].to_numpy()
    y = df["acc_mean"].to_numpy()
    try:
        (x0, k), pcov = curve_fit(sigmoid, x, y, p0=[0.25, -15.0], maxfev=20_000)
        se_x0, se_k = np.sqrt(np.diag(pcov))
        return x0, k, 1.96 * se_x0, 1.96 * se_k
    except RuntimeError:
        return None, None, None, None

# ── Load data ─────────────────────────────────────────────────────────────────
summaries = []
for model_id, label, color, path in MODELS:
    df = pd.read_csv(path)
    summaries.append((label, df, color))

print(f"Loaded {len(summaries)} model(s): {[s[0] for s in summaries]}")

# ── Figure 1: Accuracy curves ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
for label, df, color in summaries:
    ax.errorbar(
        df["eps"], df["acc_mean"], yerr=df["acc_std"],
        marker="o", markersize=4, capsize=3, linewidth=1.4,
        label=label, color=color,
    )
ax.set_xlabel("Character corruption rate $\\varepsilon$", fontsize=11)
ax.set_ylabel("Accuracy", fontsize=11)
ax.set_ylim(-0.05, 1.08)
ax.set_xlim(-0.01, 0.47)
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
path1 = os.path.join(OUT, "paper_accuracy.pdf")
plt.savefig(path1, bbox_inches="tight")
print(f"Saved: {path1}")
plt.close()

# ── Figure 2: Sigmoid fits (auto grid) ────────────────────────────────────────
n = len(summaries)
ncols = min(n, 3)
nrows = (n + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows), sharex=True, sharey=True)
axes = np.array(axes).flatten()
# Hide any unused subplots
for ax in axes[n:]:
    ax.set_visible(False)

fit_results = {}
for ax, (label, df, color) in zip(axes, summaries):
    x    = df["eps"].to_numpy()
    y    = df["acc_mean"].to_numpy()
    yerr = df["acc_std"].to_numpy()
    ax.errorbar(x, y, yerr=yerr, marker="o", markersize=4, linestyle="None",
                capsize=2, color=color, alpha=0.7)
    x0, k, ci_x0, ci_k = fit_sigmoid(df)
    if x0 is not None:
        fit_results[label] = (x0, k, ci_x0, ci_k)
        xfit = np.linspace(x.min(), x.max(), 400)
        ax.plot(xfit, sigmoid(xfit, x0, k), color=color, linewidth=1.6,
                label=f"$\\varepsilon_{{50}}={x0:.3f}\\pm{ci_x0:.3f}$\n$k={k:.1f}\\pm{ci_k:.1f}$")
        ax.legend(fontsize=7.5)
    ax.set_title(label, fontsize=10)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle="--", alpha=0.4)

# Bottom row gets x-label, left column gets y-label
for ax in axes[(nrows-1)*ncols : (nrows-1)*ncols + ncols]:
    ax.set_xlabel("$\\varepsilon$", fontsize=10)
for i in range(nrows):
    axes[i*ncols].set_ylabel("Accuracy", fontsize=10)

plt.tight_layout()
path2 = os.path.join(OUT, "paper_sigmoid.pdf")
plt.savefig(path2, bbox_inches="tight")
print(f"Saved: {path2}")
plt.close()

# ── Table: ε₅₀ and slope k ───────────────────────────────────────────────────
lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Sigmoid fit parameters for each model."
    r" $\varepsilon_{50}$ is the inflection point (50\,\% accuracy);"
    r" $k$ is the (negative) slope steepness."
    r" Values shown as mean $\pm$ 95\,\% CI.}",
    r"\label{tab:sigmoid}",
    r"\begin{tabular}{lcc}",
    r"\toprule",
    r"Model & $\varepsilon_{50}$ & $k$ \\",
    r"\midrule",
]
for label, df, color in summaries:
    x0, k, ci_x0, ci_k = fit_sigmoid(df)
    if x0 is not None:
        lines.append(f"{label} & ${x0:.3f} \\pm {ci_x0:.3f}$ & ${k:.1f} \\pm {ci_k:.1f}$ \\\\")
    else:
        lines.append(f"{label} & --- & --- \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

table_path = os.path.join(OUT, "paper_table.tex")
with open(table_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"Saved: {table_path}")

# ── Print fit summary ─────────────────────────────────────────────────────────
print("\nSigmoid fit summary:")
print(f"{'Model':<15}  {'ε₅₀':>12}  {'k':>12}")
print("-" * 42)
for label, (x0, k, ci_x0, ci_k) in fit_results.items():
    print(f"{label:<15}  {x0:.3f}±{ci_x0:.3f}  {k:.1f}±{ci_k:.1f}")
