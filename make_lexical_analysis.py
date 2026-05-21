"""
make_lexical_analysis.py -- Tokenizer-agnostic lexical-structure analysis.

For each (eps) we compute two metrics from the (orig, corrupted) trace data:

  word_retention   fraction of whitespace-separated words in the original
                   that appear identically in the corrupted form
  english_fraction fraction of whitespace-separated tokens in the corrupted
                   form that are valid English words (per the english_words
                   web2 list, ~234k entries; "hand-augmented" with the
                   number words used in the question bank)

These act as a tokenizer-agnostic proxy for the mechanism by which BPE
tokenizers degrade under noise: when whole words can no longer be matched,
tokenizers fall back to multi-token sub-word splits and the input embedding
loses its lexical structure.

Both metrics are properties of the *inputs only* (the same corrupted strings
were sent to every model), so we compute one curve per metric and overlay
the per-model accuracy ε50 markers to show alignment.

Output:
  paper/paper_lexical.pdf       single 2-panel figure
"""

from __future__ import annotations
import os
from collections import defaultdict
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from english_words import get_english_words_set

OUT = "paper"
os.makedirs(OUT, exist_ok=True)

# ── English vocabulary (lowercase) ────────────────────────────────────────────
ENGLISH = set(get_english_words_set(["web2"], lower=True))
# Hand-augment with arithmetic-relevant words used in the question bank
EXTRAS = {
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
    "seventeen","eighteen","nineteen","twenty","thirty","forty","fifty",
    "sixty","seventy","eighty","ninety","hundred","thousand","plus","minus",
    "times","divided","by","squared","cubed","double","triple","half","of",
    "a","score","gross","dozen","square","root",
}
ENGLISH |= EXTRAS

# ── Subjects (load each trace once; orig/corrupted are model-independent so
#    we deduplicate after) ────────────────────────────────────────────────────
SUBJECTS = [
    ("openai:gpt-4o",      "GPT-4o",      "#1f77b4", "results/summary_openai_gpt-4o.csv",         "results/trace_openai_gpt-4o.csv"),
    ("openai:gpt-4o-mini", "GPT-4o-mini", "#ff7f0e", "results/summary_openai_gpt-4o-mini.csv",    "results/trace_openai_gpt-4o-mini.csv"),
    ("jamba:jamba-mini",   "Jamba-Mini",  "#2ca02c", "results/summary_jamba_jamba-mini.csv",      "results/trace_jamba_jamba-mini.csv"),
    ("mercury:mercury-2",  "Mercury-2",   "#d62728", "results/summary_mercury_mercury-2.csv",     "results/trace_mercury_mercury-2.csv"),
    ("together:llama-3.3-70b", "Llama-3.3-70B", "#e377c2",
        "results/summary_together_meta-llama_Llama-3.3-70B-Instruct-Turbo.csv",
        "results/trace_together_meta-llama_Llama-3.3-70B-Instruct-Turbo.csv"),
    ("human",              "Human",       "#9467bd", "results/summary_human.csv",                 "results/trace_human.csv"),
]
SUBJECTS = [s for s in SUBJECTS if os.path.exists(s[3]) and os.path.exists(s[4])]

# ── Sigmoid utility ───────────────────────────────────────────────────────────
def sigmoid(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))

def fit_sigmoid(eps: np.ndarray, y: np.ndarray) -> Tuple[float, float] | Tuple[None, None]:
    try:
        (x0, k), _ = curve_fit(sigmoid, eps, y, p0=[0.25, -15.0], maxfev=20_000)
        return x0, k
    except (RuntimeError, ValueError):
        return None, None


def split_words(s: str) -> list[str]:
    return [w for w in str(s).strip().split() if w]


# ── Compute lexical metrics across all unique (eps, qid, draw) inputs ─────────
def compute_lexical_metrics() -> pd.DataFrame:
    """Returns DataFrame with columns: eps, word_retention, english_fraction.
    Inputs are the same across all models (corruption is model-independent),
    so we just deduplicate over (eps, qid, draw, corrupted_question)."""
    seen = set()
    per_eps = defaultdict(lambda: {"orig_words": 0, "kept_words": 0,
                                    "corr_words": 0, "english_corr_words": 0})

    for _mid, label, _color, _summary, trace_csv in SUBJECTS:
        df = pd.read_csv(trace_csv)
        for _, r in df[["eps", "qid", "draw", "orig_question",
                         "corrupted_question"]].iterrows():
            key = (round(float(r["eps"]), 6), int(r["qid"]),
                   int(r["draw"]), str(r["corrupted_question"]))
            if key in seen:
                continue
            seen.add(key)
            orig = split_words(r["orig_question"])
            corr = split_words(r["corrupted_question"])
            corr_set = set(corr)

            entry = per_eps[round(float(r["eps"]), 6)]
            entry["orig_words"] += len(orig)
            entry["kept_words"] += sum(1 for w in orig if w in corr_set)
            entry["corr_words"] += len(corr)
            entry["english_corr_words"] += sum(
                1 for w in corr if w.lower() in ENGLISH
            )

    rows = []
    for eps, e in sorted(per_eps.items()):
        if e["orig_words"] == 0 or e["corr_words"] == 0:
            continue
        rows.append({
            "eps": eps,
            "word_retention": e["kept_words"] / e["orig_words"],
            "english_fraction": e["english_corr_words"] / e["corr_words"],
            "n_orig": e["orig_words"],
            "n_corr": e["corr_words"],
        })
    return pd.DataFrame(rows)


# ── Per-model accuracy ε50 (for overlay markers) ──────────────────────────────
def fit_accuracy_eps50():
    out = []
    for _mid, label, color, summary_csv, _trace in SUBJECTS:
        df = pd.read_csv(summary_csv)
        x0, k = fit_sigmoid(df["eps"].to_numpy(), df["acc_mean"].to_numpy())
        if x0 is None:
            continue
        out.append((label, color, x0))
    return out


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_lexical(lex: pd.DataFrame, accuracy_eps50):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    # Fit sigmoids to the lexical curves so we can report inflection points
    eps = lex["eps"].to_numpy()
    fits = {}
    for col, ax, ylabel, color in [
        ("word_retention", axes[0],
         "Word retention rate", "#444444"),
        ("english_fraction", axes[1],
         "Fraction of corrupted words in English vocabulary", "#444444"),
    ]:
        y = lex[col].to_numpy()
        ax.plot(eps, y, marker="o", markersize=5, color=color, linewidth=1.6,
                label="empirical")
        x0, k = fit_sigmoid(eps, y)
        fits[col] = (x0, k)
        if x0 is not None:
            xfit = np.linspace(eps.min(), eps.max(), 400)
            ax.plot(xfit, sigmoid(xfit, x0, k), linestyle="--", linewidth=1.2,
                    color=color, alpha=0.7,
                    label=f"sigmoid fit  $\\varepsilon^{{lex}}_{{50}} = {x0:.3f}$")

        # Overlay each model's accuracy ε50 as a vertical mark
        ymin, ymax = -0.05, 1.05
        ax.set_ylim(ymin, ymax)
        for label, mc, x in accuracy_eps50:
            ax.axvline(x, color=mc, linewidth=1.0, alpha=0.45, linestyle=":")
            ax.text(x, 1.02, label, color=mc, rotation=75, fontsize=7,
                    ha="center", va="bottom")

        ax.set_xlim(-0.01, 0.47)
        ax.set_xlabel(r"Character corruption rate $\varepsilon$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    out = os.path.join(OUT, "paper_lexical.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()
    return fits


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Computing lexical metrics...")
    lex = compute_lexical_metrics()
    print(lex.to_string(index=False))

    accuracy_eps50 = fit_accuracy_eps50()
    print("\nAccuracy ε50 overlays:")
    for label, _color, x0 in accuracy_eps50:
        print(f"  {label:<14}  ε50={x0:.3f}")

    fits = plot_lexical(lex, accuracy_eps50)
    print("\nLexical-curve sigmoid inflections:")
    for col, (x0, k) in fits.items():
        if x0 is not None:
            print(f"  {col:<18}  ε^lex_50={x0:.3f}  k={k:.2f}")
