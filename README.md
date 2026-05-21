# Humans Bend, LLMs Snap

**Sharper Phase Transitions in Language Model Robustness to Character-Level Noise**

Companion code, data, and human-study platform for our NeurIPS 2026 submission.
We measure how five LLMs and 16 human participants degrade as a per-character
substitution rate ε grows from 0 to 0.45 on a verbal arithmetic task, and we fit
a logistic phase-transition model to each accuracy curve.

> **TL;DR.** Humans and the strongest LLMs reach 50 % accuracy at the same level
> of character corruption on verbal arithmetic, but every LLM transitions from
> competent to broken roughly 1.5× more sharply than humans — **humans bend,
> LLMs snap.**

[`paper/paper.pdf`](paper/paper.pdf) is the current draft.

---

## Main results

Each curve is fit with the logistic
*f*(ε) = 1 / (1 + exp(−*k*(ε − ε₅₀))).
*ε₅₀* is the inflection point (50 % accuracy); *k* < 0 controls the slope; values
are mean ± 95 % CI from the diagonal of the parameter covariance.

| Subject              | ε₅₀                | *k*                | Architecture           |
|----------------------|--------------------|--------------------|------------------------|
| Mercury-2            | 0.268 ± 0.011      | −14.6 ± 2.1        | Diffusion              |
| GPT-4o               | 0.261 ± 0.012      | −12.6 ± 1.9        | Autoregressive (OpenAI)|
| **Human (n=16)**     | **0.245 ± 0.017**  | **−9.2 ± 1.6**     | —                      |
| GPT-4o-mini          | 0.223 ± 0.006      | −14.2 ± 1.2        | Autoregressive (OpenAI)|
| Llama-3.3-70B        | 0.191 ± 0.005      | −13.5 ± 0.9        | Autoregressive (Meta)  |
| Jamba-Mini           | 0.157 ± 0.019      | −10.4 ± 2.2        | Hybrid Transformer–Mamba |

Numbers are produced by `make_paper_plots.py` from the trace CSVs under
`results/` and match Table 1 of the paper exactly.

Three takeaways:

1. **Threshold parity.** Mercury-2, GPT-4o, and humans are statistically
   indistinguishable on *ε₅₀* — the strongest LLMs match the human corruption
   threshold.
2. **Sharpness gap.** Every LLM transitions more steeply than humans (|*k*| ≈
   10–15 vs. 9.2). The 95 % CIs for human *k* exclude the point estimates of
   four of the five LLMs.
3. **Scale is not the lever.** Llama-3.3-70B (70 B params) is *less* robust than
   GPT-4o-mini. Tokenizer choice and lexical-distribution effects dominate
   parameter count, supported by the BPE vocabulary-size sweep in Appendix G.

---

## Repository layout

```
llm-spelling/
├── README.md                       — this file
├── paper/                          — LaTeX source + compiled draft + figure PDFs
│   ├── paper.tex                   — NeurIPS-formatted manuscript
│   ├── paper.pdf                   — compiled draft (latest)
│   ├── references.bib              — bibliography
│   ├── neurips_2026.sty            — official NeurIPS style
│   ├── paper_accuracy.pdf          — Figure 1 (accuracy vs ε, all subjects)
│   ├── paper_sigmoid.pdf           — Figure 2 (per-subject sigmoid fits)
│   ├── paper_slope_bars.pdf        — Figure 3 (sharpness gap, sorted |k|)
│   ├── paper_lexical.pdf           — Figure 4 (lexical-structure mechanism)
│   ├── paper_per_operation.pdf     — Figure 5 (per-op breakdown, Appendix C)
│   ├── paper_edit_distance.pdf     — Figure 6 (alt. parameterisation, Appendix D)
│   ├── paper_human_rt.pdf          — Figure 7 (human RT, Appendix E)
│   ├── paper_tokenization.pdf     — Figure 8 (BPE vocab sweep, Appendix G)
│   ├── paper_table.tex             — Table 1 (sigmoid fit parameters)
│   ├── paper_errors.tex            — Table 3 (error taxonomy, Appendix F)
│   └── figures-needed.md           — figure spec / TODO log
│
├── config.py                       — 50-question bank, corruption, prompt builder, JSON parser
├── backends.py                     — API wrappers (OpenAI, Anthropic, AI21 Jamba, Inception Mercury, Together)
├── sweep.py                        — core sweep loop (ε grid × draws × 50 questions)
├── run_sweep.py                    — CLI entrypoint
├── plot.py                         — basic per-model accuracy plots
├── replot.py                       — re-render existing summary CSVs without re-running APIs
│
├── make_paper_plots.py             — Figs 1 + 2, Table 1
├── make_extra_figures.py           — Figs 3, 5, 6, 7, Table 3
├── make_lexical_analysis.py        — Fig 4 (lexical-structure mechanism)
├── make_tokenizer_comparison.py    — Fig 8 (BPE vocab sweep)
├── make_tokenization_real.py       — helper for the tokenizer figure
├── reproduce.sh                    — regenerate every figure and table at once
│
├── results/                        — committed measurement data
│   ├── summary_<backend>.csv       — mean ± std accuracy per ε per model
│   ├── trace_<backend>.csv         — per-trial detail (ε, draw, qid, orig, corrupted, pred, gold, is_correct)
│   ├── summary_human.csv           — 16-participant human study (committed)
│   └── trace_human.csv             — per-trial human responses
│
├── web/                            — Cloudflare Pages + D1 site for the human study
│   ├── README.md                   — deploy / wrangler instructions
│   ├── public/                     — landing + experiment + results HTML/JS
│   ├── functions/                  — Pages Functions (session, response, export APIs)
│   └── migrations/                 — D1 schema
│
├── requirements.txt
├── reproduce.sh                    — one-command figure regeneration
└── .gitignore
```

---

## Reproducing every figure and table

The full set of measurement CSVs is checked in under `results/`, so figures can
be regenerated without an API key. From the repo root:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./reproduce.sh                     # all 8 figures + 2 tables
# ./reproduce.sh --quick           # skip the (slow) tokenizer-comparison figure
```

Outputs land in `paper/*.pdf` and `paper/*.tex`. The compiled paper picks them
up automatically:

```bash
cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

| Figure / Table | Script                          | Reads from                                | Writes to                       |
|----------------|---------------------------------|-------------------------------------------|---------------------------------|
| Fig 1, 2, Tab 1 | `make_paper_plots.py`          | `results/summary_*.csv`                   | `paper/paper_accuracy.pdf`, `paper/paper_sigmoid.pdf`, `paper/paper_table.tex` |
| Fig 3          | `make_extra_figures.py`         | `results/summary_*.csv`                   | `paper/paper_slope_bars.pdf`    |
| Fig 4          | `make_lexical_analysis.py`      | `results/trace_*.csv`, web2 wordlist      | `paper/paper_lexical.pdf`       |
| Fig 5          | `make_extra_figures.py`         | `results/trace_*.csv`                     | `paper/paper_per_operation.pdf` |
| Fig 6          | `make_extra_figures.py`         | `results/summary_*.csv`, `trace_*.csv`    | `paper/paper_edit_distance.pdf` |
| Fig 7          | `make_extra_figures.py`         | `results/trace_human.csv`                 | `paper/paper_human_rt.pdf`      |
| Fig 8          | `make_tokenizer_comparison.py`  | `results/trace_*.csv` + tiktoken / gpt-2  | `paper/paper_tokenization.pdf`, `paper/tokenization_summary.csv` |
| Tab 3          | `make_extra_figures.py`         | `results/trace_*.csv`                     | `paper/paper_errors.tex`        |

---

## Re-collecting raw data

This rebuilds the CSVs under `results/` by hitting the model APIs. Costs
roughly **$5–10 for the full five-model sweep** at 19 ε values × 11 draws ×
50 questions per draw, dominated by GPT-4o and Mercury-2.

Set whichever API keys you need:

```bash
export OPENAI_API_KEY="sk-..."
export TOGETHER_API_KEY="..."
export AI21_API_KEY="..."             # studio.ai21.com (free tier)
export INCEPTION_API_KEY="..."        # inceptionlabs.ai
export ANTHROPIC_API_KEY="..."        # only if rerunning Anthropic data
```

Then:

```bash
# Smoke-test on one cheap model (3 ε values, 2 draws)
python run_sweep.py --models openai:gpt-4o-mini --eps-steps 3 --draws 2

# Full paper sweep (5 models, ε grid of 19, 11 draws)
python run_sweep.py \
  --models openai:gpt-4o openai:gpt-4o-mini \
           together:meta-llama/Llama-3.3-70B-Instruct-Turbo \
           jamba:jamba-mini \
           mercury:mercury-2 \
  --eps-steps 19 --draws 11 \
  --output-dir results
```

Caching: `run_sweep.py` skips any model whose `summary_*.csv` and `trace_*.csv`
already exist under `--output-dir`. Pass `--force` to overwrite.

### Supported backends

| Spec prefix | Provider        | Env var              | Notes                                                     |
|-------------|-----------------|----------------------|-----------------------------------------------------------|
| `openai:`   | OpenAI          | `OPENAI_API_KEY`     | `max_tokens=1024`, temperature 0                          |
| `together:` | Together AI     | `TOGETHER_API_KEY`   | Llama / Qwen / Mixtral via OpenAI-compatible endpoint     |
| `anthropic:`| Anthropic       | `ANTHROPIC_API_KEY`  | Not used in the final paper, but supported                |
| `jamba:`    | AI21 Studio     | `AI21_API_KEY`       | Jamba hybrid Transformer–Mamba; `max_tokens=200`           |
| `mercury:`  | Inception Labs  | `INCEPTION_API_KEY`  | Diffusion LM; adaptive `max_tokens` 4096–65536            |

`max_tokens` is held at **1024 for every autoregressive backend** for matched
generation budgets (see §B and §6 of the paper).

---

## The human study

Human data was collected via a Cloudflare Pages + D1 site (`web/`). It runs
the same 50-question bank, the same `corrupt_letters` corruption scheme (ported
to JS), and exports CSVs in the same schema as the Python sweep. See
[`web/README.md`](web/README.md) for wrangler / D1 deployment instructions.

Participants were recruited and compensated justly, and informed consent was
obtained before each session. No personally identifiable information was
collected; only session-level response data (question, corrupted form,
answer, response time).

`results/summary_human.csv` and `results/trace_human.csv` are the exact CSVs
exported from the deployed site for the 16 sessions used in the paper.

---

## Citation

```bibtex
@inproceedings{llm-spelling-2026,
  title  = {Humans Bend, LLMs Snap: Sharper Phase Transitions in Language
            Model Robustness to Character-Level Noise},
  author = {Anonymous},
  booktitle = {Submitted to NeurIPS 2026},
  year   = {2026},
}
```

## License

Code is released under the MIT License (see `LICENSE`).
The 50-question arithmetic bank and human-trace data are released under
CC BY 4.0.
