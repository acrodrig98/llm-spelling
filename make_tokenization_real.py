"""
DEPRECATED -- replaced by make_tokenizer_comparison.py.

The original per-model approach required access to each LLM's actual
tokenizer. The Jamba tokenizer is gated on HuggingFace, and Mercury's is
not publicly released, so all four models collapsed onto the same
o200k_base tokenizer in practice and the figure became uninformative.

The replacement script compares three public, non-gated BPE tokenizers
spanning a ~4x vocab range (GPT-2 50k, cl100k 100k, o200k 200k). This
holds the inputs fixed and varies the tokenizer along the dimension that
actually matters for the mechanism story: vocabulary size.

Run the new script instead:
    python make_tokenizer_comparison.py
"""
raise SystemExit(
    "This script is deprecated. Run make_tokenizer_comparison.py instead."
)
