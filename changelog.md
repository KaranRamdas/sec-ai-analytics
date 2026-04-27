# Changelog

All notable changes from the original prototype to the production-aware version.

## 1.0.0 — production-aware rewrite

### Correctness fixes

- **Real model strings.** Replaced the non-existent `gpt-5.2` with env-configurable defaults (`gpt-4.1` for smart tier, `gpt-4.1-mini` for intent/insight). See `config.py`.
- **Expanded SQL validation.** `llm_analyst.validate_generated_sql` now scans a shared `FORBIDDEN_SQL_KEYWORDS` list (includes `GRANT`, `REVOKE`). `db_runner.validate_read_only_sql` enforces the same list — one source of truth, two enforcement points.
- **Insight summarizer no longer quietly samples.** When the result set exceeds `INSIGHT_SAMPLE_MAX_ROWS` (25 by default), the UI warns the user that the narration reflects a sample, and the prompt explicitly tells the LLM the row count it is seeing.
- **Entity resolution no longer silently drops unknown companies.** Unresolved names surface to the UI as a warning instead of disappearing.
- **Pydantic models** replace hand-rolled JSON parsing in `llm_analyst`. Validation errors now name the offending field.

### Observability

- **Structured JSON logging** via `logger.py`. Every tier decision, LLM call, and SQL execution emits a parseable event with elapsed ms and (when available) token usage.
- **Router returns `tier_trace`** — the UI shows which tiers were tried and why each failed. No more silent fallthrough.
- **Cache hit/miss counters** visible in the Streamlit sidebar.

### Performance

- **TTL LRU cache** for deterministic metric queries and LLM intent parses (`cache.py`). Redis-shaped interface so it can be swapped without touching callers.
- **Snowflake statement timeout** set at session level to prevent runaway queries.
- **Connection retry** via `tenacity` with exponential backoff.

### Product

- **Entity resolver expanded** from 5 hard-coded companies to 15+ mega-caps plus group aliases (MAANG / FAANG / Magnificent Seven). Ticker symbols (`AAPL`, `NVDA`, …) now resolve.
- **Config centralization** — thresholds, materiality floors, routing markers, cache sizes, model names, and feature flags all live in `config.py`. Analysts can tune without reading hot paths.

### Testing

- **`tests/`** — unit tests for entity resolver, metrics engine, router heuristics, schemas, and cache. ~40 assertions. Run offline, no credentials.
- **`evals/test_cases.py`** — a 15-case gold set. `evals/run_evals.py` has an offline mode (routing + entity checks) and a live mode (full stack, marked `live_db`/`live_llm`, skipped by default).

### Ops

- **`Dockerfile`** — non-root user, healthcheck, slim base image.
- **`.github/workflows/ci.yml`** — matrix test across Python 3.10 / 3.11, lint + type-check + offline tests.
- **`.env.example`** — all env vars documented in one place.
- **`pyproject.toml`** — ruff, mypy, pytest config pinned.
- **`README.md`** — run instructions, design principles, what's deliberately out of scope.

## 0.1.0 — original prototype (your upload)

- Streamlit UI, three-tier router, 10 deterministic metric templates.
- Single hard-coded company map (5 companies).
- `gpt-5.2` model string (did not exist).
- Bare `except Exception` + `print(...)` for error handling.
- No tests, no evals, no config file, no Dockerfile, no logging.