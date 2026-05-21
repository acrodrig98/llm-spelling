# LLM Spelling — Human Experiment Website

Cloudflare Pages + Workers D1 site that runs the human version of the
verbal arithmetic corruption experiment.

## Stack

| Layer | Product |
|-------|---------|
| Frontend | Cloudflare Pages (static HTML/CSS/JS, no build step) |
| API | Cloudflare Pages Functions (co-deployed Workers) |
| Database | Cloudflare D1 (SQLite) |

## One-time setup

### 1. Install Wrangler

```bash
cd web/
npm install
```

### 2. Login

```bash
npx wrangler login
```

### 3. Create the D1 database

```bash
npx wrangler d1 create llm-spelling-responses
```

Copy the `database_id` from the output and paste it into `wrangler.toml`:

```toml
[[d1_databases]]
binding = "DB"
database_name = "llm-spelling-responses"
database_id = "PASTE_YOUR_ID_HERE"
```

### 4. Apply the schema

```bash
npx wrangler d1 execute llm-spelling-responses --file=migrations/0001_init.sql
```

### 5. Deploy

```bash
npx wrangler pages deploy public
```

Cloudflare will print a `*.pages.dev` URL.
To use a custom domain, go to the Pages project in the Cloudflare dashboard → Custom domains.

### 6. (Optional) Connect GitHub for automatic deploys

Push this folder to a GitHub repo, then in the Cloudflare dashboard:
- Pages → Create project → Connect to Git → select your repo
- Build command: *(leave blank — no build step)*
- Build output directory: `public`
- Add the D1 binding under Settings → Functions → D1 database bindings (name: `DB`)

---

## Local development

```bash
npx wrangler pages dev public --d1=DB
```

This runs the site at `http://localhost:8788` with a local D1 instance.

---

## Exporting data for analysis

After collecting responses, download CSVs that drop directly into the
existing Python analysis pipeline:

```bash
# Summary CSV (matches results/summary_*.csv format)
curl https://your-project.pages.dev/api/export/summary > results/summary_human.csv

# Trace CSV (matches results/trace_*.csv format)
curl https://your-project.pages.dev/api/export/trace > results/trace_human.csv
```

Then run the existing plot script with the human data added:

```python
import pandas as pd
from plot import plot_comparison

summaries = [
    ("GPT-4o",      pd.read_csv("results/summary_openai_gpt-4o.csv"),      "#1f77b4"),
    ("GPT-4o-mini", pd.read_csv("results/summary_openai_gpt-4o-mini.csv"), "#ff7f0e"),
    ("Jamba-Mini",  pd.read_csv("results/summary_jamba_jamba-mini.csv"),   "#2ca02c"),
    ("Mercury-2",   pd.read_csv("results/summary_mercury_mercury-2.csv"),   "#d62728"),
    ("Human",       pd.read_csv("results/summary_human.csv"),               "#9467bd"),
]
plot_comparison(summaries, output_dir="results")
```

Or use the `--models` flag once a `human` backend is wired into `run_sweep.py`.

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/session` | Create session, get 19 pre-computed questions |
| `GET`  | `/api/session?id=<id>` | Recover a session after page refresh |
| `POST` | `/api/response` | Submit one answer |
| `POST` | `/api/complete` | Mark session done, get full summary |
| `GET`  | `/api/export/summary` | Download `summary_human.csv` |
| `GET`  | `/api/export/trace` | Download `trace_human.csv` |

---

## File structure

```
web/
├── wrangler.toml               — Cloudflare config (add your database_id)
├── package.json
├── migrations/
│   └── 0001_init.sql           — D1 schema
├── public/                     — Static frontend
│   ├── index.html              — Landing page
│   ├── experiment.html         — Question-answering UI
│   ├── results.html            — End-of-session results
│   └── style.css
└── functions/                  — Pages Functions (API)
    ├── _shared.js              — QUESTIONS, corrupt_letters, levenshtein (JS ports)
    └── api/
        ├── session.js          — POST/GET /api/session
        ├── response.js         — POST /api/response
        ├── complete.js         — POST /api/complete
        └── export/
            ├── summary.js      — GET /api/export/summary
            └── trace.js        — GET /api/export/trace
```
