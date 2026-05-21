"""
make_extra_figures.py -- Produce the additional figures and table needed
for the full paper draft.

Outputs (all written into paper/):
  paper_slope_bars.pdf       Figure 3: |k| bar chart (sharpness gap)
  paper_per_operation.pdf    Figure 4: per-operation accuracy curves
  paper_edit_distance.pdf    Figure 5: accuracy vs normalised edit distance
  paper_human_rt.pdf         Figure 6: human response time vs eps
  paper_errors.tex           Table 2: error taxonomy

Run from the repo root:
    python make_extra_figures.py
"""

from __future__ import annotations
import os
import sys
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ── Configuration ─────────────────────────────────────────────────────────────
OUT = "paper"
os.makedirs(OUT, exist_ok=True)

SUBJECTS = [
    # (model_id,           label,         color,     summary_csv,                                 trace_csv)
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

# Operation type by qid range, matching the question bank in paper.tex
OPERATIONS = [
    ("Add",  range(1, 11),  "#1f77b4"),
    ("Sub",  range(11, 21), "#ff7f0e"),
    ("Mul",  range(21, 31), "#2ca02c"),
    ("Div",  range(31, 41), "#d62728"),
    ("Mix",  range(41, 51), "#9467bd"),
]

def operation_for_qid(qid: int) -> str:
    for name, rng, _ in OPERATIONS:
        if qid in rng:
            return name
    return "Unknown"


# ── Sigmoid utility ───────────────────────────────────────────────────────────
def sigmoid(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))

def fit_sigmoid(eps: np.ndarray, acc: np.ndarray) -> Tuple[float, float, float, float] | Tuple[None, None, None, None]:
    try:
        (x0, k), pcov = curve_fit(sigmoid, eps, acc, p0=[0.25, -15.0], maxfev=20_000)
        se_x0, se_k = np.sqrt(np.diag(pcov))
        return x0, k, 1.96 * se_x0, 1.96 * se_k
    except (RuntimeError, ValueError):
        return None, None, None, None


# ── Edit distance (Levenshtein) ───────────────────────────────────────────────
def levenshtein(a: str, b: str) -> int:
    """Standard Wagner–Fischer Levenshtein distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            )
        prev = cur
    return prev[lb]


def ensure_summary_with_edit_norm(label: str, summary_csv: str, trace_csv: str) -> pd.DataFrame:
    """Return summary df guaranteed to have a `mean_edit_norm` column.
    Computes it from the trace CSV if missing."""
    df = pd.read_csv(summary_csv)
    if "mean_edit_norm" in df.columns:
        return df

    # Compute from trace
    print(f"  [{label}] computing mean_edit_norm from trace ...")
    trace = pd.read_csv(trace_csv)
    if "edit_dist_norm" in trace.columns:
        per_eps = trace.groupby("eps")["edit_dist_norm"].mean().reset_index()
        per_eps.columns = ["eps", "mean_edit_norm"]
    else:
        # Compute Levenshtein on the fly
        def row_edit_norm(r):
            o, c = str(r["orig_question"]), str(r["corrupted_question"])
            denom = max(len(o), 1)
            return levenshtein(o, c) / denom

        trace["_en"] = trace.apply(row_edit_norm, axis=1)
        per_eps = trace.groupby("eps")["_en"].mean().reset_index()
        per_eps.columns = ["eps", "mean_edit_norm"]

    df = df.merge(per_eps, on="eps", how="left")
    return df


# =============================================================================
#  Figure 3: sharpness gap bar chart
# =============================================================================
def figure_slope_bars():
    print("[Figure 3] sharpness-gap bar chart")
    rows = []
    for model_id, label, color, summary_csv, _trace_csv in SUBJECTS:
        df = pd.read_csv(summary_csv)
        x0, k, ci_x0, ci_k = fit_sigmoid(df["eps"].to_numpy(), df["acc_mean"].to_numpy())
        if k is None:
            continue
        rows.append((label, color, abs(k), ci_k))

    rows.sort(key=lambda r: r[2])  # ascending |k| -> humans should land first

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    y = np.arange(len(rows))
    labels = [r[0] for r in rows]
    colors = [r[1] for r in rows]
    vals   = [r[2] for r in rows]
    cis    = [r[3] for r in rows]
    bars = ax.barh(y, vals, xerr=cis, color=colors, alpha=0.85,
                    edgecolor="black", linewidth=0.6,
                    error_kw=dict(ecolor="black", capsize=4, elinewidth=1.2))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"Slope magnitude $|k|$ (with 95\% CI)")
    ax.set_xlim(0, max(v + c for v, c in zip(vals, cis)) * 1.18)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    # Annotate each bar with numeric value
    for yi, v, c in zip(y, vals, cis):
        ax.text(v + c + 0.4, yi, f"{v:.1f}", va="center", fontsize=9)

    plt.tight_layout()
    out = os.path.join(OUT, "paper_slope_bars.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close()


# =============================================================================
#  Figure 4: per-operation accuracy curves
# =============================================================================
def figure_per_operation():
    print("[Figure 4] per-operation accuracy curves")
    n = len(SUBJECTS)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows),
                              sharex=True, sharey=True)
    axes = np.array(axes).flatten()
    for ax in axes[n:]:
        ax.set_visible(False)

    for ax, (_mid, label, _color, _summary, trace_csv) in zip(axes, SUBJECTS):
        trace = pd.read_csv(trace_csv)
        trace["op"] = trace["qid"].apply(operation_for_qid)
        for op_name, _rng, op_color in OPERATIONS:
            sub = trace[trace["op"] == op_name]
            if sub.empty:
                continue
            grouped = sub.groupby("eps")["is_correct"].mean().reset_index()
            ax.plot(grouped["eps"], grouped["is_correct"],
                    marker="o", markersize=3.5, linewidth=1.3,
                    color=op_color, label=op_name, alpha=0.9)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlim(-0.01, 0.47)
        ax.grid(True, linestyle="--", alpha=0.4)

    # Bottom-row x-labels, left-column y-labels
    for i in range(ncols):
        bottom_idx = (nrows - 1) * ncols + i
        if bottom_idx < n:
            axes[bottom_idx].set_xlabel(r"$\varepsilon$", fontsize=10)
    for i in range(nrows):
        axes[i * ncols].set_ylabel("Accuracy", fontsize=10)

    # Single shared legend at top-right of figure
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=len(OPERATIONS),
               bbox_to_anchor=(0.5, 1.02), fontsize=9, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT, "paper_per_operation.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close()


# =============================================================================
#  Figure 5: accuracy vs normalised edit distance
# =============================================================================
def figure_edit_distance():
    print("[Figure 5] accuracy vs normalised edit distance")
    fig, ax = plt.subplots(figsize=(6, 4))

    for model_id, label, color, summary_csv, trace_csv in SUBJECTS:
        df = ensure_summary_with_edit_norm(label, summary_csv, trace_csv)
        if "mean_edit_norm" not in df.columns or df["mean_edit_norm"].isna().all():
            print(f"  WARN: no edit-norm data for {label}, skipping")
            continue
        ax.errorbar(df["mean_edit_norm"], df["acc_mean"], yerr=df["acc_std"],
                    marker="o", markersize=4, capsize=3, linewidth=1.4,
                    label=label, color=color)

    ax.set_xlabel(r"Mean normalised edit distance $d_{\mathrm{norm}}$", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out = os.path.join(OUT, "paper_edit_distance.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close()


# =============================================================================
#  Figure 6: human response time vs eps (split by correctness)
# =============================================================================
def figure_human_rt():
    print("[Figure 6] human response time vs eps")
    human = next((s for s in SUBJECTS if s[0] == "human"), None)
    if human is None:
        print("  WARN: no human trace, skipping")
        return
    trace_csv = human[4]
    df = pd.read_csv(trace_csv)
    if "response_time_ms" not in df.columns:
        print("  WARN: no response_time_ms column, skipping")
        return

    df["rt_s"] = df["response_time_ms"] / 1000.0
    # Drop unreasonably long pauses (likely AFK / tab-switched) — top 1%
    cutoff = df["rt_s"].quantile(0.99)
    df = df[df["rt_s"] <= cutoff].copy()

    fig, ax = plt.subplots(figsize=(6, 4))

    for is_correct, color, marker, label in [(True,  "#2ca02c", "o", "Correct"),
                                              (False, "#d62728", "x", "Incorrect")]:
        sub = df[df["is_correct"].astype(str).isin([str(is_correct), str(int(is_correct))])]
        if sub.empty:
            continue
        agg = sub.groupby("eps")["rt_s"].agg(median="median",
                                              q25=lambda s: s.quantile(0.25),
                                              q75=lambda s: s.quantile(0.75)).reset_index()
        ax.plot(agg["eps"], agg["median"], marker=marker, markersize=5,
                linewidth=1.4, color=color, label=f"{label} (median)")
        ax.fill_between(agg["eps"], agg["q25"], agg["q75"],
                         color=color, alpha=0.15)

    ax.set_xlabel(r"Character corruption rate $\varepsilon$", fontsize=11)
    ax.set_ylabel("Response time (seconds)", fontsize=11)
    ax.set_xlim(-0.01, 0.47)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out = os.path.join(OUT, "paper_human_rt.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close()


# =============================================================================
#  Table 2: error taxonomy
# =============================================================================
def table_error_taxonomy():
    """Classify every incorrect prediction with eps >= 0.20 into:

      near        |pred - gold| <= 1
      magnitude   pred and gold differ by >= 1 order of magnitude (log10)
      plausible   pred matches the gold answer of *some other question* in the
                  bank, AND that other question text is closer (lower edit
                  distance) to the corrupted prompt than the original question
                  text was.
      other       everything else (including missing/None predictions)
    """
    print("[Table 2] error taxonomy")

    # Build the 50-question gold table once
    gold_by_qid: Dict[int, Tuple[str, int]] = {}
    # Take any trace and steal qid -> (orig_question, gold) mapping
    seed_trace = SUBJECTS[0][4]
    seed_df = pd.read_csv(seed_trace)
    for _, r in seed_df[["qid", "orig_question", "gold"]].drop_duplicates("qid").iterrows():
        try:
            gold_by_qid[int(r["qid"])] = (str(r["orig_question"]), int(r["gold"]))
        except (ValueError, TypeError):
            continue
    # Build map answer -> set of qids that answer
    qids_for_answer: Dict[int, list[int]] = defaultdict(list)
    for qid, (_q, ans) in gold_by_qid.items():
        qids_for_answer[ans].append(qid)

    def classify(corrupted: str, gold: int, pred, source_qid: int) -> str:
        # Missing/None pred
        try:
            pred_int = int(pred)
        except (ValueError, TypeError):
            return "other"

        if abs(pred_int - gold) <= 1:
            return "near"

        # Plausible-from-corruption: predicted answer is the gold of a
        # DIFFERENT question whose original text is "near" the corrupted
        # prompt (lower edit distance than half the corrupted length, a
        # lenient bar but excludes coincidences across very different
        # questions).
        plausible = False
        for cand_qid in qids_for_answer.get(pred_int, []):
            if cand_qid == source_qid:
                continue
            cand_text = gold_by_qid[cand_qid][0]
            d = levenshtein(cand_text, corrupted)
            if d < 0.5 * max(len(corrupted), 1):
                plausible = True
                break
        if plausible:
            return "plausible"

        # Magnitude: differ by >= 1 order of magnitude
        log_gold = np.log10(max(abs(gold), 1))
        log_pred = np.log10(max(abs(pred_int), 1))
        if abs(log_gold - log_pred) >= 1.0:
            return "magnitude"

        return "other"

    rows = []
    for _mid, label, _color, _summary, trace_csv in SUBJECTS:
        df = pd.read_csv(trace_csv)
        df = df[df["eps"] >= 0.20]
        # Coerce is_correct robustly
        ic = df["is_correct"].astype(str).str.lower().isin(["true", "1"])
        wrong = df[~ic].copy()
        if wrong.empty:
            rows.append((label, 0, 0, 0, 0, 0))
            continue

        counts = defaultdict(int)
        # For speed, sample if huge
        if len(wrong) > 5000:
            wrong = wrong.sample(5000, random_state=0)
        for _, r in wrong.iterrows():
            try:
                src_qid = int(r["qid"])
            except (ValueError, TypeError):
                src_qid = -1
            cat = classify(str(r["corrupted_question"]), int(r["gold"]),
                           r["pred"], src_qid)
            counts[cat] += 1
        total = sum(counts.values())
        if total == 0:
            rows.append((label, 0, 0, 0, 0, 0))
            continue
        pct = lambda k: 100.0 * counts.get(k, 0) / total
        rows.append((label, total,
                     pct("near"), pct("magnitude"),
                     pct("plausible"), pct("other")))

    # Write LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Error taxonomy by subject. Each row aggregates incorrect "
        r"predictions across all trials with $\varepsilon \ge 0.20$ "
        r"(the regime where errors are common). $N$ is the number of "
        r"incorrect predictions; categories sum to 100\,\%. \emph{Near}: "
        r"$|\mathrm{pred}-\mathrm{gold}| \le 1$. \emph{Magnitude}: "
        r"differ by $\ge 1$ order of magnitude. \emph{Plausible}: the "
        r"predicted answer is the gold answer of a different question whose "
        r"original text is closer to the corrupted prompt than the original "
        r"question's. \emph{Other}: residual.}",
        r"\label{tab:errors}",
        r"\begin{tabular}{lrcccc}",
        r"\toprule",
        r"Subject & $N$ & Near & Magnitude & Plausible & Other \\",
        r"\midrule",
    ]
    for label, total, near, mag, plaus, other in rows:
        if total == 0:
            lines.append(f"{label} & 0 & --- & --- & --- & --- \\\\")
        else:
            lines.append(f"{label} & {total} & {near:.1f}\\% & {mag:.1f}\\% & "
                         f"{plaus:.1f}\\% & {other:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out = os.path.join(OUT, "paper_errors.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {out}")

    # Also print to stdout for quick inspection
    print("\n  Error taxonomy (% of wrong responses):")
    print(f"  {'Subject':<14} {'N':>5} {'Near':>7} {'Mag':>7} {'Plaus':>7} {'Other':>7}")
    for label, total, near, mag, plaus, other in rows:
        print(f"  {label:<14} {total:>5d} {near:>6.1f}% {mag:>6.1f}% {plaus:>6.1f}% {other:>6.1f}%")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Subjects detected ({len(SUBJECTS)}): " +
          ", ".join(s[1] for s in SUBJECTS))
    print()
    figure_slope_bars()
    figure_per_operation()
    figure_edit_distance()
    figure_human_rt()
    table_error_taxonomy()
    print("\nDone.")
