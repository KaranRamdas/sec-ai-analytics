"""
Typed models for LLM inputs and outputs.

The original code did JSON parsing by hand in `llm_analyst._safe_json_loads`
and then ad-hoc dict digging for intent fields. That surface was fragile: a
slightly-malformed LLM response would either raise a cryptic KeyError deep in
the engine or silently default values, hiding the problem.

Pydantic models give us:
    - a single place where the expected shape is declared
    - strong coercion (strings to ints, null-tolerant lists, etc.)
    - validation errors that say *which field* is wrong
    - a single `.model_validate_json()` path instead of hand-rolled parsing

These schemas are also reused by the eval harness to assert structural
correctness of generated SQL plans.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# --- Supported metric vocabulary ---------------------------------------------

SUPPORTED_METRICS: frozenset[str] = frozenset({
    "revenue",
    "gross_profit",
    "net_income",
    "current_ratio",
    "gross_margin",
    "net_margin",
    "debt_to_assets",
    "roe",
    "revenue_growth",
    "net_income_growth",
})

SUMMARY_KEYWORDS: frozenset[str] = frozenset({
    "summary",
    "financial summary",
})

FormScope = Literal["annual", "quarterly"]
Condition = Literal["high", "low"]


# --- Intent parser output ----------------------------------------------------

class MultiMetricIntent(BaseModel):
    """
    Structured output of the multi-metric intent parser.

    The LLM is asked to return an object that matches this schema. We then run
    a second normalization pass (in `multi_metric_engine`) that expands
    summary bundles and cross-checks metrics against SUPPORTED_METRICS.
    """

    multi_metric: bool = True
    metrics: List[str] = Field(default_factory=list)
    conditions: Dict[str, Condition] = Field(default_factory=dict)
    form_scope: FormScope = "annual"
    limit: int = 10
    company_filter: Optional[List[str]] = None
    output_columns: Optional[List[str]] = None
    insight_focus: List[str] = Field(default_factory=list)

    @field_validator("limit")
    @classmethod
    def _limit_positive(cls, v: int) -> int:
        if v is None or v <= 0:
            return 10
        return min(v, 500)  # hard cap so LLM can't ask for 10M rows

    @field_validator("company_filter")
    @classmethod
    def _normalize_company_filter(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if not v:
            return None
        cleaned = [c.strip() for c in v if isinstance(c, str) and c.strip()]
        # preserve order, drop dupes
        seen: list[str] = []
        for c in cleaned:
            if c not in seen:
                seen.append(c)
        return seen or None


# --- LLM SQL plan output (tier 3 fallback) -----------------------------------

class AnalysisPlan(BaseModel):
    """
    Output of the final-tier LLM planner.

    The model must produce a complete SQL statement plus display hints. Both
    are validated separately by the caller before execution.
    """

    sql: str
    display_columns: Dict[str, str] = Field(default_factory=dict)
    insight_focus: List[str] = Field(default_factory=list)

    @field_validator("sql")
    @classmethod
    def _non_empty_sql(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Plan is missing SQL.")
        return v.strip()


# --- Result envelope ---------------------------------------------------------
# Returned from the router to app.py. We use a TypedDict-like structure rather
# than a Pydantic model because the `df` field is a pandas DataFrame and we
# don't want Pydantic validating column types at every boundary.

from typing import Any, TypedDict


class RunResult(TypedDict, total=False):
    mode: Literal["multi_metric", "single_metric_fallback", "deterministic", "llm"]
    metric: Optional[str]
    metrics: Optional[List[str]]
    sql: Optional[str]
    df: Any  # pandas.DataFrame
    display_columns: Optional[Dict[str, str]]
    insight_focus: Optional[List[str]]
    intent: Optional[Dict[str, Any]]
    tier_trace: List[Dict[str, Any]]  # observability: which tiers we tried
