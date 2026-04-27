# SEC AI Analytics

Natural-language analytics over SEC EDGAR financial filings.
Deterministic SQL first, LLM fallback last.

## What it does

Ask questions like "top 10 companies by revenue growth" or "which companies are financially strong?" and get back a validated answer plus a plain-English takeaway. Questions are routed through three tiers:

| Tier | Handler                  | When it fires                                     | Correctness guarantee |
|------|--------------------------|---------------------------------------------------|-----------------------|
| 1    | Multi-metric engine      | Complex questions mapping to known metrics        | Deterministic SQL     |
| 2    | Single-metric engine     | Clean metric + ranking questions                  | Deterministic SQL     |
| 3    | LLM planner (fallback)   | Free-form questions no template covers            | Validated SQL         |

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. configure
cp .env.example .env
# Fill in OPENAI_API_KEY and your Snowflake credentials.

# 3. run tests (offline, no credentials needed)
pytest tests/ evals/ -k offline

# 4. launch the app
streamlit run app.py
```

## Layout

```
sec_ai_analytics_prod/
├── app.py                  # Streamlit UI
├── analysis_router.py      # Three-tier dispatcher with observability
├── metrics_engine.py       # Deterministic SQL templates per metric
├── multi_metric_engine.py  # Join + condition-filter on multiple metrics
├── llm_analyst.py          # LLM intent parser + SQL planner + validators
├── db_runner.py            # Snowflake engine + read-only SQL guard
├── entity_resolver.py      # Ticker/alias → canonical SEC name
├── cache.py                # In-process TTL cache (Redis-shaped interface)
├── logger.py               # Structured JSON logging
├── schemas.py              # Pydantic models for LLM I/O
├── config.py               # All tunable knobs in one place
├── evals/
│   ├── test_cases.py       # Gold evaluation set
│   └── run_evals.py        # Offline + live eval runner (pytest)
└── tests/                  # Unit tests (no external deps)
```

## Design principles

1. **Deterministic first.** The LLM never touches the numbers until we've exhausted the SQL templates. Wrong-but-fast answers are worse than no answer.
2. **Defense in depth on validation.** Every LLM-produced SQL is validated by `llm_analyst.validate_generated_sql`, re-validated by `db_runner.validate_read_only_sql`, and — for questions naming specific companies — cross-checked against the resulting dataframe.
3. **Everything tunable is in `config.py`.** Thresholds, materiality floors, routing markers, model names, cache sizes. No magic numbers buried in hot paths.
4. **Failures cascade, loudly.** The router returns a `tier_trace` showing which tiers were tried and why each failed. The UI displays this. Silent fallthrough is the enemy of trust.
5. **Tests don't need credentials.** Unit tests and offline evals run with no Snowflake, no OpenAI. CI stays fast.

## Observability

Every LLM call, DB query, and tier decision emits a structured JSON log line. To tail in development:

```bash
LOG_LEVEL=DEBUG streamlit run app.py | jq .
```

Cache hit rates are visible in the Streamlit sidebar.

## Running evals

```bash
# Offline — routing + entity resolution, no network, runs in CI
pytest evals/run_evals.py -k offline

# Live — full stack, needs Snowflake + OpenAI credentials
pytest evals/run_evals.py -m "live_db and live_llm"
```

Add new cases to `evals/test_cases.py` as you find questions the system handles poorly — that's the feedback loop.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | required | — |
| `OPENAI_MODEL_SMART` | SQL generation + narration | `gpt-4.1` |
| `OPENAI_MODEL_INTENT` | cheap intent parsing | `gpt-4.1-mini` |
| `OPENAI_MODEL_INSIGHT` | cheap narration | `gpt-4.1-mini` |
| `SNOWFLAKE_*` | connection credentials | — |
| `LOG_LEVEL` | `DEBUG` / `INFO` / `WARN` | `INFO` |
| `LLM_TIMEOUT_SECONDS` | per-call timeout | `45` |
| `LLM_MAX_RETRIES` | planner retries on validation fail | `2` |
| `QUERY_CACHE_MAX_ENTRIES` | LRU bound | `256` |
| `QUERY_CACHE_TTL_SECONDS` | cache freshness | `900` |
| `INSIGHT_SAMPLE_MAX_ROWS` | max rows sent to insight LLM | `25` |
| `ENABLE_QUERY_CACHE` | toggle query cache | `true` |
| `ENABLE_LLM_INTENT_CACHE` | toggle intent cache | `true` |
| `STRICT_VALIDATION` | tighter SQL + company checks | `true` |

## What's deliberately out of scope (for now)

- **Conversation memory** — each question is independent. Follow-ups like "now filter to tech" don't work yet.
- **Sector-relative thresholds** — "high ROE" is a constant, not "top-quartile within sector."
- **Time-series mode** — rankings use the latest filing per company. Trend charts would need a separate query shape.
- **Auto-charting** — results render as tables only.
- **Multi-user / auth** — single-session Streamlit app; not hardened for concurrent writers.

These are tracked as enhancements in the project documentation, not bugs.

## Deploy (Docker)

```bash
docker build -t sec-ai-analytics .
docker run -p 8501:8501 --env-file .env sec-ai-analytics
```
