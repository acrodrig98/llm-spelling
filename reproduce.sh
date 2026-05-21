#!/usr/bin/env bash
# reproduce.sh — Regenerate every figure and table in the paper from the
# committed trace data in results/.
#
# Does NOT call any LLM API. To re-collect raw data, see run_sweep.py.
#
# Usage:
#   ./reproduce.sh           # all figures and tables
#   ./reproduce.sh --quick   # skip the slow tokenizer-comparison figure
#
# Outputs land in paper/*.pdf and paper/*.tex.

set -euo pipefail

cd "$(dirname "$0")"

QUICK=0
for arg in "$@"; do
    [ "$arg" = "--quick" ] && QUICK=1
done

mkdir -p paper

echo "=== Figure 1 (accuracy curves) + Figure 2 (sigmoid grid) + Table 1 ==="
python make_paper_plots.py

echo
echo "=== Figure 3 (slope bars), Figure 5 (per-op), Figure 6 (edit dist), Figure 7 (RT), Table 3 (errors) ==="
python make_extra_figures.py

echo
echo "=== Figure 4 (lexical structure) ==="
python make_lexical_analysis.py

if [ "$QUICK" = "0" ]; then
    echo
    echo "=== Figure 8 (BPE tokenizer comparison) ==="
    echo "  (downloads gpt2 tokenizer + tiktoken vocabs; ~30 s first run)"
    python make_tokenizer_comparison.py
else
    echo
    echo "=== Figure 8 skipped (--quick) ==="
fi

echo
echo "All outputs written to paper/:"
ls -1 paper/*.pdf paper/*.tex 2>/dev/null | sort
