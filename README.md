# RoleRadar

**A conversational job-search agent over a live index of company career pages, which flags listings that are probably not real openings ("ghost jobs").**

**Live demo:** https://roleradar-vfcx.onrender.com  (free hosting: the first visit after idle takes ~1 min to wake up)

You describe the role you want ("backend roles in Bengaluru, Python + Postgres, 1 yr exp, no sales-heavy
teams"). The agent turns hard requirements into exact filters, searches **~17,000 open roles from
111 companies** (Stripe, Databricks, OpenAI, Meesho, Paytm, Sarvam, …) pulled straight from their
Greenhouse / Lever / Ashby boards, remembers your preferences across sessions, and explains each match
with quotes from the job description that are **verified in code**.

![RoleRadar on desktop](docs/desktop.png)

<details><summary>Phone layout</summary>

![RoleRadar on a phone](docs/phone.png)
</details>

## What's different

**1. Ghost-job detection from posting history.** An estimated 14-27% of online listings are "ghost
jobs": real postings with no active hiring behind them. Job boards flag *scams*; RoleRadar flags
*stale* listings. Because the index keeps history (first seen, last seen, closed, edit count), it can
see signals a one-off scrape cannot:

| Signal | Example reason shown to the user |
|---|---|
| Age | "open for 359 days" |
| Repost after closing | "reposted 2x after closing" |
| Identical openings in the same city | "21 identical openings in the same city" |
| Evergreen wording | "evergreen / talent-pool wording" |
| Churn | "description edited 5x while open" |

On the live index, **25%** of open listings get some ghost risk (≥ 0.3), in line with the published 14-27%
estimates, and **3%** are high risk (≥ 0.5). Risky jobs are down-ranked, not hidden, and the reason is always shown.

**2. Grounded explanations.** `explain_match` must back every matched skill and every gap with a quote
from the job description. Quotes are checked against the text in code (verbatim, or ≥ 85% word coverage
inside a local window); unsupported claims are dropped and counted.

**3. Typed long-term memory.** Preferences live in a validated profile (skills, locations, salary
floor, dealbreakers, excluded companies) that the agent edits through a tool. Excluded companies become
SQL filters, so they hold on every later search; the user can see and clear their profile.

## Architecture

```
Greenhouse / Lever / Ashby public APIs
        │  async fetch (111 boards), every 3 h
        ▼
indexer ── normalise (location, seniority, skills, salary) ── version / close / reopen
        │                                                     └─ ghost scoring (history signals)
        ▼
SQLite (WAL): companies · jobs (+history) · jobs_fts (FTS5) · user_profiles · messages · tool_calls · feedback
        │                                  └─ BGE-small embeddings (local ONNX)
        ▼
search: SQL hard filters → BM25 + dense → reciprocal-rank fusion → LLM rerank → ghost penalty
        ▼
agent (Llama 3.3 70B on Groq, OpenAI-compatible): search_jobs · get_job_details · explain_match ·
        compare_jobs · update_profile   →  FastAPI  →  web UI
```

## Results

**Retrieval** (`python -m eval.retrieval_eval`): 25 queries that describe the *work* rather than
repeat job titles ("keep production reliable, on-call, Kubernetes"), each run with no filter /
India / remote: 69 answerable cases. Relevance = the result's title is in the intended role family.

| Retrieval | Precision@10 | nDCG@10 | MRR |
|---|---|---|---|
| BM25 (FTS5, field-weighted) | 0.552 | 0.759 | 0.680 |
| Dense (BGE-small) | 0.442 | 0.641 | 0.569 |
| **Hybrid (reciprocal-rank fusion)** | **0.596** | **0.799** | **0.749** |

Hybrid beats BM25 on every metric (95% bootstrap CIs overlap, see `eval/RETRIEVAL.md`). An ablation
on *what to embed* (`eval/EMBED_ABLATION.md`) found that adding description text to the embedded
string made retrieval slightly worse and embedding ~2× slower, so jobs are embedded as title + department +
skills while BM25 indexes the full description. Caveat: relevance is title-based, which favours
lexical matching.

**Index:** ~16.8k open roles · 111 companies · ~1,000 in India · full refresh of unchanged boards in
~35 s · full re-embed in ~4 min on a laptop CPU.

<!-- AGENT_RESULTS -->

## Run locally

```bash
python -m venv .venv && .venv/Scripts/activate      # source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
echo GROQ_API_KEY=gsk_... > .env                     # free key: console.groq.com
python -m app.indexer                                # first build of the index (~10 min)
uvicorn app.api:app --port 7860                      # http://localhost:7860
pytest -q                                            # unit tests
python -m eval.retrieval_eval                        # retrieval benchmark
```

## Deployment: serving and indexing are separate

| | Where | What it does | Memory |
|---|---|---|---|
| **Web app** | Render free instance (512 MB), `INDEXER_IN_APP=0` | restores the latest index snapshot at boot, serves search + agent | ~280 MB peak (measured) |
| **Indexer** | GitHub Actions, every 6 h (`.github/workflows/refresh-index.yml`) | restore snapshot → fetch 111 boards → embed new jobs → rescore → publish snapshot | runner has ~7 GB |
| **Snapshot** | private Hugging Face dataset | SQLite file (jobs, history, FTS, embeddings) | |

Why: the first deployment refreshed inside the web process and was OOM-killed four times on the
512 MB instance. Serving alone measured ~280 MB, so indexing moved to a scheduled job.

**LLM fallback:** on free tiers the primary model (gpt-oss-120b on Groq) has a 200k tokens/day cap.
With `LLM_FALLBACK_PROVIDER=gemini` the client switches to Gemini Flash-Lite for 30 minutes when the
daily quota is exhausted, so the public demo keeps answering. Off by default so evaluations never mix models.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | agent turn `{message, user_id, session_id, config?}`; `config` toggles retrieval mode, rerank, memory, ghost filter |
| `GET /api/search?q=&country=&workplace=` | retrieval only (no LLM) |
| `GET /api/jobs/{id}` | job details |
| `POST /api/feedback` | save / dismiss a job |
| `GET/DELETE /api/profile/{user_id}` | view / forget long-term memory |
| `GET /api/stats` | index statistics |
| `GET /api/export/catalog` | structured catalog of open jobs (for evaluation) |

## Design notes

* **Public ATS APIs, not scraping**: stable JSON that companies publish to power their own careers pages.
* **Filters before retrieval**: hard constraints are SQL predicates, so results can never violate them.
* **Hybrid retrieval**: BM25 catches exact terms ("Kafka", "SDE-2"); embeddings catch paraphrase;
  reciprocal-rank fusion combines them without score calibration.
* **Interpretable ghost scoring**: there is no labelled ghost-job dataset, so signals are transparent
  heuristics with reasons; saved/dismissed feedback is logged so a learned model can follow.
* **Provider-agnostic LLM layer**: any OpenAI-compatible endpoint via env vars; malformed tool calls
  and 429s are retried.

## Limitations

* Covers companies using Greenhouse, Lever or Ashby (many Indian companies use other ATSs).
* Ghost scores are heuristics, not ground truth; repost signals strengthen as the index ages.
* Salary is only present where the company publishes it (~29% of listings).
