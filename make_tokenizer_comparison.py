"""
make_tokenizer_comparison.py -- BPE-family tokenizer comparison under
character-level corruption.

Run on a machine with unrestricted network. All tokenizers used here are
public and non-gated (no HuggingFace login required).

Tokenizers compared:
  * GPT-2 BPE              (HuggingFace `gpt2`, 50,257 vocab)
  * tiktoken cl100k_base   (GPT-3.5 / GPT-4 family, 100,277 vocab)
  * tiktoken o200k_base    (GPT-4o family, 199,997 vocab)

For every unique (eps, qid, draw, corrupted_question) input that appears
in any trace CSV, we tokenize both the original and corrupted prompts
with each tokenizer and record:

  expansion_ratio    len(tokens(corrupted)) / len(tokens(original))
  retention_rate     LCS over token-IDs / len(tokens(original))
  fertility          mean tokens-per-whitespace-word in the corrupted form

Outputs:
  paper/paper_tokenization.pdf       2-panel figure
  paper/tokenization_summary.csv     raw numbers per (tokenizer, eps)

Run from the repo root:
    pip install tiktoken transformers
    python make_tokenizer_comparison.py
"""

from __future__ import annotations
import os
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper"
os.makedirs(OUT, exist_ok=True)


# ── Tokenizer specs ───────────────────────────────────────────────────────────
TOKENIZERS = [
    # (id_for_loader,   short_label,           long_label,                  kind,        color)
    ("gpt2",            "GPT-2 (50k)",         "GPT-2 BPE (50,257 vocab)",  "hf",        "#1f77b4"),
    ("cl100k_base",     "cl100k (100k)",       "tiktoken cl100k_base (100,277 vocab)", "tiktoken", "#ff7f0e"),
    ("o200k_base",      "o200k (200k)",        "tiktoken o200k_base (199,997 vocab)",  "tiktoken", "#2ca02c"),
]


def load_encoder(spec) -> Callable[[str], List[int]]:
    name, _short, _long, kind, _color = spec
    if kind == "tiktoken":
        import tiktoken
        enc = tiktoken.get_encoding(name)
        return enc.encode
    elif kind == "hf":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        return lambda s: tok.encode(s, add_special_tokens=False)
    else:
        raise ValueError(f"unknown tokenizer kind: {kind}")


# ── Trace inputs ──────────────────────────────────────────────────────────────
TRACE_FILES = [
    "results/trace_openai_gpt-4o.csv",
    "results/trace_openai_gpt-4o-mini.csv",
    "results/trace_jamba_jamba-mini.csv",
    "results/trace_mercury_mercury-2.csv",
    "results/trace_human.csv",
]
TRACE_FILES = [p for p in TRACE_FILES if os.path.exists(p)]


def collect_unique_inputs() -> List[Tuple[float, str, str]]:
    """Return de-duplicated list of (eps, orig, corrupted) tuples across all
    trace files."""
    seen = set()
    out: List[Tuple[float, str, str]] = []
    for path in TRACE_FILES:
        df = pd.read_csv(path, usecols=["eps", "qid", "draw",
                                         "orig_question", "corrupted_question"])
        for _, r in df.iterrows():
            key = (round(float(r["eps"]), 6), int(r["qid"]),
                   int(r["draw"]), str(r["corrupted_question"]))
            if key in seen:
                continue
            seen.add(key)
            out.append((round(float(r["eps"]), 6),
                         str(r["orig_question"]),
                         str(r["corrupted_question"])))
    return out


# ── Token-sequence utilities ──────────────────────────────────────────────────
def lcs_length(a: List[int], b: List[int]) -> int:
    """Length of longest common subsequence of two integer sequences (DP, O(la*lb))."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


# ── Analyse one tokenizer over all inputs ─────────────────────────────────────
def analyse_one(spec, inputs: List[Tuple[float, str, str]],
                 max_inputs: int = 20_000) -> pd.DataFrame:
    name, short, long_label, kind, color = spec
    print(f"[{short}] loading ...")
    encode = load_encoder(spec)
    print(f"[{short}] tokenizing {min(len(inputs), max_inputs)} inputs ...")

    if len(inputs) > max_inputs:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(inputs), size=max_inputs, replace=False)
        sample = [inputs[i] for i in idx]
    else:
        sample = inputs

    per_eps: Dict[float, dict] = {}
    for eps, orig, corr in sample:
        try:
            o = encode(orig)
            c = encode(corr)
        except Exception:
            continue
        n_orig = max(len(o), 1)
        n_corr = max(len(c), 1)
        n_words = max(len(corr.split()), 1)
        retention = lcs_length(o, c) / n_orig
        ratio = n_corr / n_orig
        fertility = n_corr / n_words

        d = per_eps.setdefault(eps, {"ratio": [], "retention": [], "fertility": []})
        d["ratio"].append(ratio)
        d["retention"].append(retention)
        d["fertility"].append(fertility)

    rows = []
    for eps, d in sorted(per_eps.items()):
        rows.append({
            "tokenizer": short,
            "tokenizer_long": long_label,
            "color": color,
            "eps": eps,
            "expansion_ratio": np.mean(d["ratio"]),
            "expansion_ratio_std": np.std(d["ratio"]),
            "retention_rate": np.mean(d["retention"]),
            "retention_rate_std": np.std(d["retention"]),
            "fertility": np.mean(d["fertility"]),
            "n": len(d["ratio"]),
        })
    return pd.DataFrame(rows)


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for short_label in summary["tokenizer"].unique():
        sub = summary[summary["tokenizer"] == short_label].sort_values("eps")
        if sub.empty:
            continue
        color = sub["color"].iloc[0]
        long_label = sub["tokenizer_long"].iloc[0]

        axes[0].plot(sub["eps"], sub["expansion_ratio"], marker="o", markersize=4,
                     linewidth=1.6, color=color, label=long_label)
        axes[1].plot(sub["eps"], sub["retention_rate"], marker="o", markersize=4,
                     linewidth=1.6, color=color, label=long_label)

    axes[0].axhline(1.0, color="grey", linestyle=":", alpha=0.5)
    axes[0].set_xlabel(r"Character corruption rate $\varepsilon$", fontsize=11)
    axes[0].set_ylabel("Token-count expansion ratio", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8, loc="upper left")

    axes[1].set_xlabel(r"Character corruption rate $\varepsilon$", fontsize=11)
    axes[1].set_ylabel("Token retention (LCS / orig length)", fontsize=11)
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out = os.path.join(OUT, "paper_tokenization.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"\nSaved {out}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not TRACE_FILES:
        print("No trace files found under results/. Exiting.")
        sys.exit(1)

    print(f"Collecting unique inputs from {len(TRACE_FILES)} trace files ...")
    inputs = collect_unique_inputs()
    print(f"  {len(inputs)} unique (eps, qid, draw, corrupted) inputs\n")

    all_rows = []
    for spec in TOKENIZERS:
        try:
            df = analyse_one(spec, inputs)
            all_rows.append(df)
        except Exception as e:
            print(f"  ERROR loading {spec[1]}: {e}")
            continue

    if not all_rows:
        print("No tokenizers loaded. Exiting.")
        sys.exit(1)

    summary = pd.concat(all_rows, ignore_index=True)
    summary.to_csv(os.path.join(OUT, "tokenization_summary.csv"), index=False)
    print(f"\nSaved {OUT}/tokenization_summary.csv")

    plot(summary)

    print("\nVocab-axis comparison:")
    print(f"  {'Tokenizer':<28}  {'eps':>6}  {'ratio':>6}  {'retain':>6}")
    for _, r in summary.iterrows():
        if r["eps"] in (0.0, 0.15, 0.3, 0.45):
            print(f"  {r['tokenizer_long']:<28}  {r['eps']:>6.3f}  "
                  f"{r['expansion_ratio']:>6.2f}  {r['retention_rate']:>6.2f}")
