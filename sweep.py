"""
sweep.py — Core evaluation loop.

run_sweep iterates over epsilon values, applies character-level corruption,
queries a model backend, and records per-trial accuracy.
"""

import random

import numpy as np
import pandas as pd

from config import QUESTIONS, NQ, corrupt_letters, build_prompt


def _levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            prev, dp[j] = dp[j], prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
    return dp[n]


def run_sweep(
    backend_name: str,
    call_fn,
    eps_values,
    draws_per_eps: int = 5,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run a sweep over corruption rates.

    Parameters
    ----------
    backend_name : str
        Label for this model (used in output DataFrames).
    call_fn : callable
        ``call_fn(prompt, n) -> (predictions, raw_text)``
    eps_values : iterable of float
        Corruption rates to evaluate (e.g. np.linspace(0.0, 0.45, 11)).
    draws_per_eps : int
        Number of independent random trials per epsilon value.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    df_summary : pd.DataFrame
        One row per epsilon: model, eps, draws_per_eps, acc_mean, acc_std.
    df_trace : pd.DataFrame
        One row per (eps, draw, question): full per-trial detail.
    """
    rng     = random.Random(seed)
    gold    = [a for _, a in QUESTIONS]
    orig_qs = [q for q, _ in QUESTIONS]

    trace_rows: list[dict]   = []
    summary_rows: list[dict] = []

    for eps in map(float, eps_values):
        draw_accs = []

        for d in range(draws_per_eps):
            corrupted_qs = [corrupt_letters(q, eps, rng) for q in orig_qs]
            try:
                preds, raw_text = call_fn(build_prompt(corrupted_qs), NQ)
            except Exception as e:
                # One bad call shouldn't kill a 200+ call sweep. Log, mark
                # this draw's predictions as None (counted as incorrect),
                # and move on.
                print(f"  [{backend_name}] eps={eps:.3f} draw={d}: FAILED ({type(e).__name__}: {str(e)[:120]}); recording as null")
                preds = [None] * NQ
                raw_text = f"<call_failed: {type(e).__name__}>"

            acc = sum(p == g for p, g in zip(preds, gold)) / NQ
            draw_accs.append(acc)

            for i in range(NQ):
                edit_dist = _levenshtein(orig_qs[i], corrupted_qs[i])
                trace_rows.append({
                    "model":              backend_name,
                    "eps":                eps,
                    "draw":               d,
                    "qid":                i + 1,
                    "orig_question":      orig_qs[i],
                    "corrupted_question": corrupted_qs[i],
                    "edit_dist":          edit_dist,
                    "edit_dist_norm":     edit_dist / max(len(orig_qs[i]), 1),
                    "gold":               gold[i],
                    "pred":               preds[i],
                    "is_correct":         preds[i] == gold[i],
                    "raw_response":       raw_text,
                })

        acc_mean = float(np.mean(draw_accs))
        acc_std  = float(np.std(draw_accs))
        # Mean normalised edit distance across all questions and draws for this eps
        eps_rows = [r for r in trace_rows if r["eps"] == eps and r["model"] == backend_name]
        mean_edit_norm = float(np.mean([r["edit_dist_norm"] for r in eps_rows]))
        summary_rows.append({
            "model":            backend_name,
            "eps":              eps,
            "draws_per_eps":    draws_per_eps,
            "acc_mean":         acc_mean,
            "acc_std":          acc_std,
            "mean_edit_norm":   mean_edit_norm,
        })
        print(f"  [{backend_name}] eps={eps:.3f} | acc={acc_mean:.3f}±{acc_std:.3f}")

    return pd.DataFrame(summary_rows), pd.DataFrame(trace_rows)
