"""
Central configuration for SEC AI Analytics.

All tunable knobs live here or are read from environment variables so that
behavior changes do not require code edits in hot paths.

Priority for resolving a setting:
    1. explicit argument (caller-level override)
    2. environment variable
    3. default defined in this module
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict


# --- Models ------------------------------------------------------------------
# The LLM surface is intentionally split into "cheap" vs "smart" tiers so that
# low-complexity work (intent parsing) can route to a cheaper model while SQL
# generation and narration get the smart model. Defaults err on the side of
# "widely available".

OPENAI_MODEL_SMART = os.getenv("OPENAI_MODEL_SMART", "gpt-4.1")
OPENAI_MODEL_INTENT = os.getenv("OPENAI_MODEL_INTENT", "gpt-4.1-mini")
OPENAI_MODEL_INSIGHT = os.getenv("OPENAI_MODEL_INSIGHT", "gpt-4.1-mini")

LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# --- Snowflake ---------------------------------------------------------------

SNOWFLAKE_CONNECT_RETRIES = int(os.getenv("SNOWFLAKE_CONNECT_RETRIES", "3"))
SNOWFLAKE_STATEMENT_TIMEOUT_SECONDS = int(
    os.getenv("SNOWFLAKE_STATEMENT_TIMEOUT_SECONDS", "60")
)

# --- Cache -------------------------------------------------------------------

QUERY_CACHE_MAX_ENTRIES = int(os.getenv("QUERY_CACHE_MAX_ENTRIES", "256"))
QUERY_CACHE_TTL_SECONDS = int(os.getenv("QUERY_CACHE_TTL_SECONDS", "900"))  # 15m

# --- Insight summarization ---------------------------------------------------

# Max rows passed to the insight LLM. If the result set exceeds this number the
# UI is told so the user knows the narration reflects a sample.
INSIGHT_SAMPLE_MAX_ROWS = int(os.getenv("INSIGHT_SAMPLE_MAX_ROWS", "25"))

# --- Metric thresholds -------------------------------------------------------
# "High" / "low" conditions in the multi-metric engine. Pulled out of code so
# an analyst (not an engineer) can tune them. Values are percentile-agnostic
# defaults; a future enhancement is sector-relative thresholds.


@dataclass(frozen=True)
class MetricThresholds:
    """Two-sided thresholds for the multi-metric condition filters."""

    high: float | None = None
    low: float | None = None


METRIC_THRESHOLDS: Dict[str, MetricThresholds] = {
    "debt_to_assets": MetricThresholds(high=None, low=0.50),
    "roe": MetricThresholds(high=0.15, low=None),
    "net_margin": MetricThresholds(high=0.10, low=0.00),
    "gross_margin": MetricThresholds(high=0.25, low=None),
    "revenue_growth": MetricThresholds(high=0.15, low=None),
    "net_income_growth": MetricThresholds(high=0.15, low=None),
    "current_ratio": MetricThresholds(high=1.50, low=1.00),
}

# --- Metric materiality floors -----------------------------------------------
# Minimum absolute USD value to treat a fact as non-noise. Keeps shell filings
# out of rankings.

METRIC_MIN_ABS_USD: Dict[str, float] = {
    "revenue": 1_000_000,
    "gross_profit": 1_000_000,
    "net_income": 1_000_000,
    "current_assets": 10_000_000,
    "current_liabilities": 10_000_000,
    "total_assets": 10_000_000,
    "total_liabilities": 0,  # allow zero liabilities
    "stockholders_equity": 1_000_000,
}

# --- Routing -----------------------------------------------------------------
# The router uses two substring sets to decide the first tier to try. The
# intent is to bias toward deterministic paths. Markers live here so they can
# be tuned without touching router logic.

COMPLEX_QUESTION_MARKERS: tuple[str, ...] = (
    " and ",
    " but ",
    " while ",
    " versus ",
    " vs ",
    "compare ",
    "strong",
    "weak",
    "improving",
    "declining",
    "financially strong",
    "summary",
    "financial summary",
    "overview",
    "report",
    "how did",
    "key differences",
    "perform financially",
)

SUPPORTED_METRIC_MARKERS: tuple[str, ...] = (
    "revenue",
    "sales",
    "gross profit",
    "net income",
    "profit",
    "current ratio",
    "gross margin",
    "net margin",
    "profitability",
    "debt to assets",
    "debt",
    "roe",
    "return on equity",
    "returns",
    "growth",
    "summary",
    "financial summary",
    "overview",
    "report",
    "financially",
    "key differences",
    "perform",
)

# --- Forbidden SQL -----------------------------------------------------------
# Single source of truth for "read-only enforcement". Used by both the LLM
# validator and the db_runner pre-execution guard.

FORBIDDEN_SQL_KEYWORDS: tuple[str, ...] = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "MERGE",
    "COPY ",
    "GRANT",
    "REVOKE",
)


# --- Feature flags -----------------------------------------------------------

@dataclass(frozen=True)
class FeatureFlags:
    enable_query_cache: bool = os.getenv("ENABLE_QUERY_CACHE", "true").lower() == "true"
    enable_llm_intent_cache: bool = (
        os.getenv("ENABLE_LLM_INTENT_CACHE", "true").lower() == "true"
    )
    strict_validation: bool = (
        os.getenv("STRICT_VALIDATION", "true").lower() == "true"
    )


FEATURES = FeatureFlags()
