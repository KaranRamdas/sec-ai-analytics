"""
LLM surface for SEC Analytics.

Responsibilities (intentionally narrow):
    1. Parse user intent into a typed `MultiMetricIntent`
    2. Generate a free-form `AnalysisPlan` (SQL + display hints) as tier-3 fallback
    3. Validate any LLM-produced SQL against multiple layers of guards

Design notes vs. the original:
    - real, configurable models (gpt-5.2 was a ghost)
    - Pydantic parsing replaces hand-rolled JSON digging
    - validation is expanded: metric, form_scope, and companies are all checked
    - intent results are cached (same question -> same parse) to cut cost
    - every LLM call is timed and logged with token usage when available
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from cache import LLM_INTENT_CACHE, stable_key
from config import (
    FEATURES,
    FORBIDDEN_SQL_KEYWORDS,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
    OPENAI_MODEL_INTENT,
    OPENAI_MODEL_SMART,
)
from entity_resolver import resolve_companies
from logger import get_logger, log_event, timed
from schemas import AnalysisPlan, MultiMetricIntent, SUPPORTED_METRICS

log = get_logger(__name__)


# --- Client bootstrapping ----------------------------------------------------

def _get_client() -> OpenAI:
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)


# --- Schema context (the rulebook the LLM sees) -----------------------------

def get_schema_context() -> str:
    return """
You are working with Snowflake SEC financial data.

Available tables:

1. RAW.sub_clean
   - adsh: filing id
   - cik: company id
   - name: company name
   - form: filing type (10-K, 10-Q, 20-F)
   - fy: fiscal year
   - fp: fiscal period
   - period: reporting period
   - filed: filing date

2. RAW.num_clean
   - adsh: filing id
   - tag: financial concept
   - ddate: date for fact
   - qtrs: number of quarters represented
   - uom: unit of measure
   - value: numeric value

Core SEC data rules:
- Use only RAW.sub_clean and RAW.num_clean
- Join tables using adsh
- Only SELECT/WITH queries are allowed
- Forbidden: INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, MERGE, COPY, GRANT, REVOKE
- Ignore amendment forms like 10-K/A and 10-Q/A unless asked
- For balance sheet / instant metrics: qtrs = 0 and ddate = period
- For flow metrics (revenue, gross profit, net income): qtrs > 0
- Use uom = 'USD'
- Never rank 10-K alongside 10-Q
- For annual analysis: forms in ('10-K', '20-F')
- For quarterly analysis: form = '10-Q'
- filed and period are numeric YYYYMMDD-style fields, not DATE types

Preferred tag priority:
- Revenue:
    RevenueFromContractWithCustomerExcludingAssessedTax > Revenues > SalesRevenueNet
- Net income: NetIncomeLoss > ProfitLoss
- Current assets: AssetsCurrent
- Current liabilities: LiabilitiesCurrent
- Total assets: Assets
- Total liabilities: Liabilities
- Equity: StockholdersEquity > StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest
- Gross profit: GrossProfit

Quality rules:
- Apply materiality filters for ranking queries
- Protect denominators with NULLIF
- Use latest valid filing per company for rankings
- For growth calculations, both observations must be the same form type
- Compute derived aliases in a CTE, then filter in an outer query
- Return only valid Snowflake SQL, no markdown, no comments
- Never emit bracket characters [ or ]

Company filter rules:
- If the user names companies, every named company must appear in the SQL filter
- Do not match substrings (e.g., "PINEAPPLE" for Apple)
- Use canonical SEC-style names when filtering

Output rules:
- Always use descriptive column aliases (revenue, net_income, gross_margin, etc.)
- Never use metric_1, metric_2 style names
"""


# --- Validators -------------------------------------------------------------

def validate_generated_sql(sql: str) -> None:
    if not sql or not sql.strip():
        raise ValueError("LLM returned empty SQL.")

    stripped = sql.strip()
    upper = stripped.upper()

    for keyword in FORBIDDEN_SQL_KEYWORDS:
        if keyword in upper:
            raise ValueError(f"Forbidden SQL detected: {keyword.strip()}")

    if stripped.endswith("]") or "[" in stripped or "]" in stripped:
        raise ValueError("Malformed SQL detected: bracket characters present.")

    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only SELECT/WITH SQL is allowed.")


def validate_sql_matches_question(sql: str, question: str) -> None:
    """
    Structural check that the generated SQL at least mentions every company
    named in the question. Does not guarantee semantic correctness.
    """
    resolved, _ = resolve_companies(_simple_company_hits(question))
    if not resolved:
        return

    upper_sql = sql.upper()
    missing = []
    for name in resolved:
        first_token = name.split()[0]  # e.g. "APPLE" from "APPLE INC"
        if first_token not in upper_sql:
            missing.append(name)
    if missing:
        raise ValueError(f"Generated SQL may be missing requested company filter: {missing}")


def validate_result_matches_question(df: pd.DataFrame, question: str) -> None:
    resolved, _ = resolve_companies(_simple_company_hits(question))
    if not resolved:
        return

    if df is None or df.empty:
        raise ValueError("LLM query returned no rows.")

    candidate_columns = [c for c in ["name", "company_name", "company", "sec_name"] if c in df.columns]
    if not candidate_columns:
        raise ValueError("Returned result has no company-identifying column.")

    seen_text = " | ".join(
        df[candidate_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.upper()
        .tolist()
    )

    missing = [name for name in resolved if name.split()[0] not in seen_text]
    if missing:
        raise ValueError(f"Returned result is missing requested companies: {missing}")


def _simple_company_hits(question: str) -> List[str]:
    """Pull alias-level hits from the question, delegating normalization."""
    from entity_resolver import extract_companies_from_text
    return extract_companies_from_text(question)


# --- LLM call helpers -------------------------------------------------------

def _safe_json_loads(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("LLM did not return a JSON object.")
    return obj


def _call_llm_json(*, model: str, system_prompt: str, user: str) -> dict:
    """
    Call OpenAI's `responses` API and parse the output as JSON.
    Token usage is logged when returned by the API.
    """
    client = _get_client()
    with timed("llm.call", model=model) as span:
        response = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            span["input_tokens"] = getattr(usage, "input_tokens", None)
            span["output_tokens"] = getattr(usage, "output_tokens", None)
        text = response.output_text.strip()
        span["output_chars"] = len(text)
    return _safe_json_loads(text)


def _call_llm_text(*, model: str, system_prompt: str, user: str) -> str:
    client = _get_client()
    with timed("llm.call", model=model) as span:
        response = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            span["input_tokens"] = getattr(usage, "input_tokens", None)
            span["output_tokens"] = getattr(usage, "output_tokens", None)
        text = response.output_text.strip()
    return text


# --- Public entry points ----------------------------------------------------

def parse_multi_metric_intent(question: str) -> MultiMetricIntent:
    """
    Return a validated MultiMetricIntent. Cached by question string.
    """
    cache_key = stable_key("intent", question.lower().strip())
    if FEATURES.enable_llm_intent_cache:
        cached = LLM_INTENT_CACHE.get(cache_key)
        if cached is not None:
            log_event("llm.intent.cache_hit", question=question)
            return cached  # type: ignore[return-value]

    system_prompt = _INTENT_SYSTEM_PROMPT
    raw = _call_llm_json(model=OPENAI_MODEL_INTENT, system_prompt=system_prompt, user=question)

    try:
        intent = MultiMetricIntent.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Intent parse failed: {exc}") from exc

    if not intent.metrics:
        raise ValueError("No supported metrics parsed from question.")

    if FEATURES.enable_llm_intent_cache:
        LLM_INTENT_CACHE.set(cache_key, intent)

    return intent


def generate_analysis_plan_with_llm(
    question: str, schema_context: Optional[str] = None
) -> AnalysisPlan:
    """
    Final-tier planner. Returns a validated AnalysisPlan. Retries once on
    validation failure with a stricter nudge.
    """
    if schema_context is None:
        schema_context = get_schema_context()

    system_prompt = f"""
You are a financial analytics planner.

Your job is to convert a user question into:
1. valid Snowflake SQL
2. a mapping of raw output columns to user-friendly display names
3. a short list of insight themes

{schema_context}

Rules:
- Return JSON only
- Include keys: sql, display_columns, insight_focus
- Use descriptive output column aliases in SQL whenever possible
- display_columns maps raw dataframe column names to friendly names
- insight_focus should be 2 to 5 short business themes
- If the question mentions specific companies, every named company must appear in the SQL filter
"""

    last_error: Optional[Exception] = None
    for attempt in range(1 + LLM_MAX_RETRIES):
        try:
            raw = _call_llm_json(
                model=OPENAI_MODEL_SMART,
                system_prompt=system_prompt,
                user=question,
            )
            plan = AnalysisPlan.model_validate(raw)

            sql = plan.sql
            while sql.endswith("]"):
                sql = sql[:-1].rstrip()
            plan = plan.model_copy(update={"sql": sql})

            validate_generated_sql(plan.sql)
            validate_sql_matches_question(plan.sql, question)
            return plan

        except (ValidationError, ValueError) as exc:
            last_error = exc
            log_event(
                "llm.plan.invalid",
                level="WARN",
                attempt=attempt,
                error=str(exc),
            )
            system_prompt = system_prompt + (
                "\nThe previous response was rejected. "
                "Return valid JSON with a valid Snowflake SQL statement, "
                "and ensure every requested company appears in the SQL filter."
            )

    assert last_error is not None
    raise last_error


def generate_insight_summary(
    df: pd.DataFrame,
    question: str,
    mode: str,
    *,
    insight_focus: Optional[List[str]] = None,
    sample_rows: int,
) -> tuple[str, bool]:
    """
    Returns (summary, was_sampled). When `was_sampled` is True, the caller
    should tell the user the narration reflects only the top `sample_rows`.
    """
    if df is None or df.empty:
        return "No data returned.", False

    total_rows = len(df)
    was_sampled = total_rows > sample_rows
    preview_df = df.head(sample_rows)

    summary_stats = {}
    numeric_cols = preview_df.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols:
        summary_stats[col] = {
            "min": float(preview_df[col].min()),
            "max": float(preview_df[col].max()),
            "mean": float(preview_df[col].mean()),
        }

    focus_text = ", ".join(insight_focus or [])
    preview = preview_df.to_dict(orient="records")

    sampling_note = (
        f"NOTE: the result has {total_rows} rows; you only see the top {sample_rows}."
        if was_sampled else
        f"The result has exactly {total_rows} rows."
    )

    prompt = f"""
You are a financial analyst summarizing SEC filing analysis results.

User question: {question}
Analysis mode: {mode}
Suggested insight focus: {focus_text}

{sampling_note}

Data preview (top rows):
{preview}

Summary statistics across preview:
{summary_stats}

Write:
1. 3 to 5 concise key insights grounded in the numbers above
2. Any anomaly or outlier worth noting
3. A plain-English takeaway

Rules:
- Use only the data shown
- Do not invent values or companies not in the preview
- Do not mention JSON, Python, or code
- Keep it readable and concise
"""

    from config import OPENAI_MODEL_INSIGHT

    text = _call_llm_text(
        model=OPENAI_MODEL_INSIGHT,
        system_prompt="You are a concise, numerate financial analyst.",
        user=prompt,
    )
    return text, was_sampled


# --- Intent parser system prompt (kept at bottom to keep top of file scannable) --

_INTENT_SYSTEM_PROMPT = """
You are a financial analytics intent parser.

Convert the user's question into structured JSON matching this schema:
{
  "multi_metric": bool,
  "metrics": [str, ...],
  "conditions": { metric_name: "high"|"low" },
  "form_scope": "annual" | "quarterly",
  "limit": int,
  "company_filter": [str, ...] | null,
  "output_columns": [str, ...] | null,
  "insight_focus": [str, ...]
}

Supported metric names:
- revenue, gross_profit, net_income
- current_ratio, gross_margin, net_margin
- debt_to_assets, roe
- revenue_growth, net_income_growth
- summary (expands to revenue + gross_profit + net_income + margins)

Interpretation rules:
- "profitability" -> "net_margin"
- "profit change" -> "net_income_growth"
- "sales" -> "revenue"
- "strong" -> "high"; "weak" -> "low"
- "low debt" -> metric "debt_to_assets" with condition "low"
- "high returns" -> metric "roe" with condition "high"
- "financially strong" -> metrics [roe, net_margin, current_ratio, debt_to_assets]
  with conditions {roe: high, net_margin: high, current_ratio: high, debt_to_assets: low}
- "summary" / "financial summary" -> metrics ["summary"]

Form scope:
- annual / 10-K -> "annual"; quarterly / 10-Q -> "quarterly"; default "annual"

Company filter:
- Return canonical SEC names when possible. Examples:
  Apple -> "APPLE INC"; Amazon -> "AMAZON COM INC";
  Meta / Facebook -> "META PLATFORMS INC"; Netflix -> "NETFLIX INC";
  Alphabet / Google -> "ALPHABET INC".

Return JSON only. No prose.
"""
