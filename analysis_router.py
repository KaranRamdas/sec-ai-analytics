"""
Three-tier analysis router.

Changes vs. the original:
    - bare `except Exception` + print(...) is replaced with structured logging
      and a `tier_trace` that is returned to the caller so the UI can show
      which tiers were attempted and why each failed.
    - the first-tier decision logic is still heuristic (cheap and
      deterministic) but the markers live in config.py now.
    - markers and thresholds are unit-testable in isolation.

Tier order:
    1. Multi-metric deterministic    (complex but structured questions)
    2. Single-metric deterministic   (one metric + ranking)
    3. LLM planner fallback          (free-form)
"""

from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy.engine import Engine

from config import COMPLEX_QUESTION_MARKERS, SUPPORTED_METRIC_MARKERS
from db_runner import run_sql_to_df
from llm_analyst import (
    generate_analysis_plan_with_llm,
    get_schema_context,
    validate_result_matches_question,
)
from logger import get_logger, log_event
from metrics_engine import get_metric_df
from multi_metric_engine import run_multi_metric_analysis

log = get_logger(__name__)


def is_complex_question(question: str) -> bool:
    q = question.lower()
    return any(marker in q for marker in COMPLEX_QUESTION_MARKERS)


def has_supported_metric_signal(question: str) -> bool:
    q = question.lower()
    return any(marker in q for marker in SUPPORTED_METRIC_MARKERS)


def run_analysis(question: str, engine: Engine) -> Dict[str, Any]:
    """
    Try each tier in order. Returns a dict with a `tier_trace` field so the
    UI can display which tiers were attempted.
    """
    tier_trace: List[Dict[str, Any]] = []

    # ---- Tier 1: multi-metric deterministic --------------------------------
    if is_complex_question(question) and has_supported_metric_signal(question):
        try:
            result = run_multi_metric_analysis(question, engine)
            tier_trace.append({"tier": "multi_metric", "status": "ok"})
            result["tier_trace"] = tier_trace
            return result
        except Exception as exc:  # noqa: BLE001 - cascading is intentional
            log_event(
                "tier.multi_metric.failed",
                level="WARN",
                question=question,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            tier_trace.append({
                "tier": "multi_metric",
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

    # ---- Tier 2: single-metric deterministic -------------------------------
    try:
        metric, sql, df = get_metric_df(question, engine)
        tier_trace.append({"tier": "single_metric", "status": "ok", "metric": metric})
        return {
            "mode": "deterministic",
            "metric": metric,
            "sql": sql,
            "df": df,
            "display_columns": None,
            "insight_focus": [metric],
            "tier_trace": tier_trace,
        }
    except Exception as exc:  # noqa: BLE001 - cascading is intentional
        log_event(
            "tier.single_metric.failed",
            level="WARN",
            question=question,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        tier_trace.append({
            "tier": "single_metric",
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
        })

    # ---- Tier 3: LLM planner fallback --------------------------------------
    schema_context = get_schema_context()
    try:
        plan = generate_analysis_plan_with_llm(question, schema_context)
    except Exception as exc:
        log_event(
            "tier.llm_plan.failed",
            level="ERROR",
            question=question,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        tier_trace.append({
            "tier": "llm_plan",
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        raise

    df = run_sql_to_df(plan.sql, engine, label="tier3:llm")
    validate_result_matches_question(df, question)

    tier_trace.append({"tier": "llm_plan", "status": "ok"})
    return {
        "mode": "llm",
        "metric": None,
        "sql": plan.sql,
        "df": df,
        "display_columns": plan.display_columns,
        "insight_focus": plan.insight_focus,
        "tier_trace": tier_trace,
    }
