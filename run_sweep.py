"""
run_sweep.py — CLI entry point for spelling phase transition experiments.

Usage examples
--------------
# OpenAI GPT-4o-mini only:
  python run_sweep.py --models openai:gpt-4o-mini

# Jamba-Mini only:
  python run_sweep.py --models jamba:jamba-mini

# Side-by-side comparison:
  python run_sweep.py --models openai:gpt-4o-mini jamba:jamba-mini mercury:mercury-2

# Quick smoke-test (3 eps values, 2 draws):
  python run_sweep.py --models openai:gpt-4o-mini --eps-steps 3 --draws 2

Environment variables
---------------------
  OPENAI_API_KEY    — OpenAI API key      (or enter interactively)
  ANTHROPIC_API_KEY — Anthropic API key   (or enter interactively)
  AI21_API_KEY      — AI21 API key        (or enter interactively)
  INCEPTION_API_KEY — Inception API key   (or enter interactively)
  TOGETHER_API_KEY  — Together AI API key (or enter interactively)
"""

import os
import argparse

import numpy as np

from sweep import run_sweep
from plot  import plot_comparison, plot_edit_distance, print_per_question_breakdown


COLORS = ["steelblue", "darkorange", "seagreen", "crimson", "mediumpurple",
          "saddlebrown", "deeppink", "olive"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spelling Phase Transitions — Multi-Model Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--models", nargs="+",
        default=["openai:gpt-4o-mini", "jamba:jamba-mini"],
        help=(
            "Models to evaluate. "
            "Syntax: 'openai:<model_name>', 'jamba:<model_name>', or 'mercury:<model_name>'. "
            "Example: --models openai:gpt-4o-mini jamba:jamba-mini mercury:mercury-2"
        ),
    )
    parser.add_argument(
        "--eps-steps", type=int, default=11,
        help="Number of epsilon values from 0.0 to 0.45 (default: 11)",
    )
    parser.add_argument(
        "--draws", type=int, default=6,
        help="Random draws per epsilon value (default: 6)",
    )
    parser.add_argument("--seed", type=int, default=123, help="Random seed (default: 123)")
    parser.add_argument("--force", action="store_true", help="Re-run even if CSVs already exist")
    parser.add_argument(
        "--output-dir", default="results",
        help="Directory for CSV and PNG outputs (default: results/)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    eps_values = np.linspace(0.0, 0.45, args.eps_steps)

    # Lazy-load backends only when needed
    openai_client = None

    summaries, traces = [], []

    for model_str, color in zip(args.models, COLORS):
        label = model_str
        safe_name = model_str.replace(":", "_").replace("/", "_")
        summary_path = os.path.join(args.output_dir, f"summary_{safe_name}.csv")
        trace_path   = os.path.join(args.output_dir, f"trace_{safe_name}.csv")

        if not args.force and os.path.exists(summary_path) and os.path.exists(trace_path):
            print(f"\n=== {model_str} (loading from cache) ===")
            import pandas as pd
            df_summary = pd.read_csv(summary_path)
            df_trace   = pd.read_csv(trace_path)
            summaries.append((label, df_summary, color))
            traces.append(df_trace)
            continue

        print(f"\n=== {model_str} ===")

        if model_str.startswith("openai:"):
            from backends import load_openai_client, ask_openai
            if openai_client is None:
                openai_client = load_openai_client()
            model_name = model_str.split(":", 1)[1]
            call_fn = lambda prompt, n, _m=model_name: ask_openai(openai_client, _m, prompt, n)

        elif model_str.startswith("anthropic:"):
            from backends import ask_anthropic
            model_name = model_str.split(":", 1)[1]
            call_fn = lambda prompt, n, _m=model_name: ask_anthropic(prompt, n, model=_m)

        elif model_str.startswith("jamba:"):
            from backends import ask_jamba
            model_name = model_str.split(":", 1)[1]
            call_fn = lambda prompt, n, _m=model_name: ask_jamba(prompt, n, model=_m)

        elif model_str.startswith("mercury:"):
            from backends import ask_mercury
            model_name = model_str.split(":", 1)[1]
            call_fn = lambda prompt, n, _m=model_name: ask_mercury(prompt, n, model=_m)

        elif model_str.startswith("together:"):
            from backends import ask_together
            # Together model names contain slashes; preserve everything after "together:"
            model_name = model_str.split(":", 1)[1]
            call_fn = lambda prompt, n, _m=model_name: ask_together(prompt, n, model=_m)

        else:
            print(f"  Unknown backend '{model_str}'. Supported prefixes: "
                  "openai:, anthropic:, jamba:, mercury:, together:")
            continue

        df_summary, df_trace = run_sweep(
            label, call_fn, eps_values,
            draws_per_eps=args.draws,
            seed=args.seed,
        )

        df_summary.to_csv(summary_path, index=False)
        df_trace.to_csv(trace_path,     index=False)
        print(f"  CSVs saved to {args.output_dir}/")

        summaries.append((label, df_summary, color))
        traces.append(df_trace)

    if summaries:
        plot_comparison(summaries, output_dir=args.output_dir)
        plot_edit_distance(summaries, output_dir=args.output_dir)
        print_per_question_breakdown(traces)
    else:
        print("No models were successfully evaluated.")


if __name__ == "__main__":
    main()
