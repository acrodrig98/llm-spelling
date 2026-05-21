"""
replot.py — Regenerate plots from existing CSVs without calling any APIs.

Usage:
  python replot.py
  python replot.py --output-dir results
"""

import argparse
import os
import pandas as pd
from plot import plot_comparison, plot_edit_distance, print_per_question_breakdown

MODELS = [
    ("openai:gpt-4o-mini",  "summary_openai_gpt-4o-mini.csv",  "trace_openai_gpt-4o-mini.csv",  "steelblue"),
    ("jamba:jamba-mini",    "summary_jamba_jamba-mini.csv",    "trace_jamba_jamba-mini.csv",    "darkorange"),
    ("mercury:mercury-2",   "summary_mercury_mercury-2.csv",   "trace_mercury_mercury-2.csv",   "seagreen"),
    ("openai:gpt-4o",       "summary_openai_gpt-4o.csv",       "trace_openai_gpt-4o.csv",       "crimson"),
]


def main():
    parser = argparse.ArgumentParser(description="Replot from saved CSVs")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    summaries, traces = [], []
    for label, summary_file, trace_file, color in MODELS:
        sp = os.path.join(args.output_dir, summary_file)
        tp = os.path.join(args.output_dir, trace_file)
        if not os.path.exists(sp):
            print(f"Skipping {label}: {sp} not found")
            continue
        summaries.append((label, pd.read_csv(sp), color))
        if os.path.exists(tp):
            traces.append(pd.read_csv(tp))

    if not summaries:
        print("No CSV files found.")
        return

    plot_comparison(summaries, output_dir=args.output_dir)
    plot_edit_distance(summaries, output_dir=args.output_dir)
    if traces:
        print_per_question_breakdown(traces)


if __name__ == "__main__":
    main()
