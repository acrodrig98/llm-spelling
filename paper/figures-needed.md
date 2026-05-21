# Figures and analyses still to be produced

This file tracks every figure/table referenced in `paper.tex` that does not yet exist
on disk. Existing figures (`paper_accuracy.pdf`, `paper_sigmoid.pdf`, `paper_table.tex`)
are produced by `make_paper_plots.py` and do not need new code.

For each item below: where it slots in, what it shows, what code is needed,
and roughly how long it should take.

---

## Figure 3 — Sharpness gap bar chart (`paper_slope_bars.pdf`)

**Slots into:** Section 5.2, replacing the placeholder box.
**Why it matters:** This is the paper's headline finding. A horizontal bar chart of `|k|`
with 95% CIs makes the sharpness gap immediately visible — humans clearly to the left.

**Spec:**
- Read `results/summary_*.csv` for all 5 subjects.
- For each subject, fit `sigmoid(x, x0, k)` (already implemented in `make_paper_plots.py:fit_sigmoid`).
- Plot `|k|` as horizontal bar with 95% CI as error bar, one row per subject.
- Sort rows by `|k|` ascending so humans are visually distinct at the bottom.
- Same color palette as the other figures.

**Code change:** add a new function to `make_paper_plots.py` (call it `plot_slope_bars`)
or write a small standalone script. Probably 30 lines.

**Effort:** ~15 minutes.

---

## Figure 4 — Per-operation breakdown (`paper_per_operation.pdf`)

**Slots into:** Section 5.3.
**Why it matters:** Reviewers will ask whether the sharpness gap is driven by a particular
operation type. This figure shows it isn't.

**Spec:**
- Read each `results/trace_*.csv`. The `qid` column maps directly to operation type:
  - `qid` 1–10: addition
  - `qid` 11–20: subtraction
  - `qid` 21–30: multiplication
  - `qid` 31–40: division
  - `qid` 41–50: mixed
- For each (subject, operation) pair, compute mean accuracy at each `eps`.
- Two layout options:
  - **(a) Compact:** one panel per subject (5 panels), 5 colored curves per panel (one per operation).
  - **(b) Grid:** 5×5 grid (rows = subjects, columns = operations), 25 panels total.
- I recommend (a) — easier to read, fits in one figure-width.

**Code:** new script `plot_per_operation.py` reading the trace CSVs.
The trace files have `qid`, `eps`, `is_correct` — straightforward groupby.

**Effort:** ~30 minutes.

---

## Figure 5 — Accuracy vs normalised edit distance (`paper_edit_distance.pdf`)

**Slots into:** Section 5.4.
**Why it matters:** Robustness check that the sigmoid story isn't an artefact of how
ε is sampled.

**Spec:**
- Read `results/summary_*.csv` for all 5 subjects.
- Each summary CSV has a `mean_edit_norm` column already.
- Plot accuracy vs `mean_edit_norm` (instead of vs `eps`) with the same error bars as
  Figure 1.
- Optionally overlay the existing eps-axis curve as a faded duplicate to show the
  near-linear ε→edit relationship.

**Code:** trivial extension to `make_paper_plots.py` — copy the Figure 1 block and
swap the x-axis.

**Effort:** ~10 minutes.

**Note:** check that `summary_jamba_jamba-mini.csv` has a `mean_edit_norm` column —
the file I read appears to be missing it (only 5 columns, not 6). May need to
regenerate or compute it from the trace.

---

## Figure 6 — Human response time vs ε (`paper_human_rt.pdf`)

**Slots into:** Section 5.5.
**Why it matters:** Provides the qualitative argument for "humans degrade gracefully":
times grow smoothly, suggesting effortful but successful decoding, rather than the
sudden collapse seen in LLMs.

**Spec:**
- Read `results/trace_human.csv`. `response_time_ms` column has the raw times.
- For each `eps` level, compute median and IQR (25th/75th percentiles) across all
  trials.
- Plot median as a line with shaded IQR band, x = ε.
- Optionally split by `is_correct` (two lines, one for correct trials, one for
  incorrect) to show that incorrect trials at low ε take longer than correct ones —
  a classic effort signal.

**Code:** new script `plot_human_rt.py`. ~25 lines.

**Effort:** ~20 minutes.

---

## Table 2 — Error taxonomy (`paper_errors.tex`)

**Slots into:** Section 5.6, replacing the TBD-filled placeholder.
**Why it matters:** Shifts the analysis from "how often" to "how" — gives reviewers
qualitative intuition about failure modes.

**Spec:**
- Read each `results/trace_*.csv` and the question bank in `config.py`.
- For each incorrect prediction (`is_correct == False`), classify into one of:
  - **Near-miss:** `abs(pred - gold) <= 1`
  - **Wrong-magnitude:** `abs(log10(max(pred, 1)) - log10(max(gold, 1))) >= 1`
  - **Plausible-from-corruption:** `pred` is the gold answer of some *other* question
    in the bank, AND that other question's text has lower edit distance to the
    corrupted prompt than the original. (This is the only nontrivial part — needs
    a small lexical search.)
  - **Other:** everything else.
- Aggregate over all trials with `eps >= 0.20` (where errors are common).
- Output as a 5-row × 4-column LaTeX table.

**Code:** new script `compute_error_taxonomy.py`. ~80 lines including the
plausible-from-corruption logic.

**Effort:** ~1 hour. The plausible-from-corruption category is the slow part.

**Alternative:** drop this analysis if time is tight — the paper can stand
without it. Section 5.6 and Table 2 can be removed in one block.

---

## Web interface screenshot (`web_interface.pdf`)

**Slots into:** Appendix.
**Why it matters:** Lets reviewers evaluate the UX and check for obvious bias in
how the task was presented to humans.

**Spec:**
- Take a screenshot of `web/public/index.html` (landing) and `experiment.html`
  (a question being shown).
- Combine into a single 2-panel figure (side-by-side), export as PDF.

**Code:** none. Just need to take screenshots manually:
- `cd web && npx wrangler pages dev public`
- Open `localhost:8788`, screenshot landing page.
- Click through to a question, screenshot.
- Use Preview / any image tool to combine into one PDF.

**Effort:** ~10 minutes manual work.

---

## Per-question LLM re-runs (Appendix C)

**Slots into:** `app:per-question-llm` reference in Section 3.5.
**Why it matters:** Addresses the protocol-asymmetry concern (humans answer one
question at a time, LLMs answer all 50 in a batch). If we don't have this data,
we should remove the appendix and soften the corresponding sentence in
Section 3.5.

**Spec:**
- Modify `sweep.py` to accept a `--per-question` flag that prompts the model
  with one question at a time.
- Re-run for at least one model (GPT-4o is the most informative).
- Plot the resulting accuracy curve overlaid on the batched curve.

**Code:** ~50 lines in `sweep.py` + `backends.py`. API costs ~10x higher per
sweep because you're paying per-question prompt overhead.

**Effort:** ~2 hours coding + however long the API sweep takes.

**Status decision needed:** worth running, or remove the appendix? My
recommendation: run it for GPT-4o only. Reviewers will ask.

---

## TODOs in `paper.tex` that don't need new figures, just info from you

These are marked with `TODO(tony)` or red text in the LaTeX:

1. **§3.5 Human Study — Participants paragraph.** Recruitment channel, compensation,
   IRB / consent process. Review-critical.
2. **§7 Limitations — Sample size.** Same recruitment-channel field.
3. **Appendix B Prompts.** Paste the exact prompt template from `config.py` and
   per-API decoding parameters.
4. **Author block.** Currently `\author{Anonymous}` — fine for review, but you'll
   need to swap for camera-ready.

---

## Existing figures (no action needed)

| File | Section | Status |
|------|---------|--------|
| `paper_accuracy.pdf` | §5.1 Fig 1 | Exists, regenerated by `make_paper_plots.py` |
| `paper_sigmoid.pdf` | §5.1 Fig 2 | Exists, regenerated by `make_paper_plots.py` |
| `paper_table.tex` | §5.1 Table 1 | Exists, regenerated by `make_paper_plots.py` |

All three are written into the `paper/` directory by the existing script. No changes needed.

---

## Suggested order of operations

1. **Fastest wins first:** Figure 5 (edit distance), Figure 3 (slope bars), Figure 6 (human RT).
   ~45 min total, all from existing CSVs.
2. **Then:** Figure 4 (per-operation). ~30 min.
3. **Then:** the human-study TODOs (recruitment / IRB text). 10 min once you know them.
4. **Then:** Appendix B prompt paste. 5 min.
5. **Optional but recommended:** Figure 7 / Table 2 error taxonomy. ~1 hour.
6. **Optional but recommended:** Per-question LLM re-runs (Appendix C). ~2 hr coding + sweep time.
7. **Last:** Web screenshot. 10 min.

That gets the paper fully through review-readiness in roughly half a day of work
plus API time, and most of the items can be done in any order.
