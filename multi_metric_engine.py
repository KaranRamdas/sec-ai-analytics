"""
Multi-metric engine: runs the deterministic metric templates for each metric
identified by the intent parser, joins the results, and applies condition
filters.

Changes vs. the original:
    - accepts a validated Pydantic `MultiMetricIntent` (no more dict digging)
    - thresholds pulled from config.py (tunable without code change)
    - entity resolution delegated to entity_resolver
    - per-metric dataset calls benefit from the shared query cache
    - structured logging shows which metrics ran, row counts at each step
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
from sqlalchemy.engine import Engine

from config import METRIC_THRESHOLDS
from entity_resolver import normalize_company_name, resolve_companies
from llm_analyst import parse_multi_metric_intent
from logger import get_logger, timed
from metrics_engine import get_metric_dataset
from schemas import MultiMetricIntent, SUPPORTED_METRICS

log = get_logger(__name__)


SUMMARY_BUNDLES = {
    "summary": ["revenue", "gross_profit", "net_income", "gross_margin", "net_margin"],
    "financial summary": ["revenue", "gross_profit", "net_income", "gross_margin", "net_margin"],
    "profitability": ["gross_margin", "net_margin", "net_income"],
    "growth": ["revenue_growth", "net_income_growth"],
    "returns": ["roe"],
    "liquidity": ["current_ratio"],
}

METRIC_VALUE_COLUMN = {
    "revenue": "metric_value",
    "gross_profit": "metric_value",
    "net_income": "metric_value",
    "current_ratio": "current_ratio",
    "gross_margin": "gross_margin",
    "net_margin": "net_margin",
    "debt_to_assets": "debt_to_assets",
    "roe": "roe",
    "revenue_growth": "revenue_growth",
    "net_income_growth": "net_income_growth",
}


# --- Helpers ----------------------------------------------------------------

def expand_summary_bundles(metrics: List[str]) -> List[str]:
    out: List[str] = []
    for m in metrics:
        if m in SUMMARY_BUNDLES:
            out.extend(SUMMARY_BUNDLES[m])
        else:
            out.append(m)
    # preserve order, drop dupes
    seen: List[str] = []
    for m in out:
        if m not in seen and m in SUPPORTED_METRICS:
            seen.append(m)
    return seen


def _apply_condition(df: pd.DataFrame, metric: str, condition: str) -> pd.DataFrame:
    col = metric
    if col not in df.columns or df.empty:
        return df

    series = df[col].dropna()
    if series.empty:
        return df.iloc[0:0].copy()

    thresholds = METRIC_THRESHOLDS.get(metric)
    if thresholds is not None:
        if condition == "high" and thresholds.high is not None:
            return df[df[col] >= thresholds.high].copy()
        if condition == "low" and thresholds.low is not None:
            return df[df[col] <= thresholds.low].copy()

    # Fallback: quartile-based. Useful for metrics we haven't hard-coded.
    q = series.quantile(0.75 if condition == "high" else 0.25)
    cmp = series.ge if condition == "high" else series.le
    return df[cmp(q)].copy()


def _prepare_metric_df(metric: str, df: pd.DataFrame) -> pd.DataFrame:
    value_col = METRIC_VALUE_COLUMN[metric]

    required = ["cik", "name"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for metric {metric}: {missing}")
    if value_col not in df.columns:
        raise ValueError(f"Value column '{value_col}' missing for metric '{metric}'")

    keep = [c for c in ["cik", "name", "form", "fy", "fp", "period", "filed", value_col] if c in df.columns]
    out = df[keep].copy()

    dedupe_subset = [c for c in ["cik", "form"] if c in out.columns] or ["cik"]
    sort_cols = [c for c in ["period", "filed"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=False)
    out = out.drop_duplicates(subset=dedupe_subset, keep="first").copy()
    out = out.rename(columns={value_col: metric})
    return out


def _apply_company_filter(df: pd.DataFrame, company_filter: List[str] | None) -> pd.DataFrame:
    if not company_filter or "name" not in df.columns:
        return df
    targets = {normalize_company_name(x) for x in company_filter}
    names = df["name"].fillna("").apply(normalize_company_name)
    return df[names.isin(targets)].copy()


def _join_metric_frames(
    metric_frames: List[Tuple[str, pd.DataFrame]],
    join_type: str,
) -> pd.DataFrame:
    base_metric, merged = metric_frames[0]
    base_cols = [c for c in ["cik", "name", "form", "fy", "fp", "period", "filed", base_metric] if c in merged.columns]
    merged = merged[base_cols].copy()

    for metric, df_next in metric_frames[1:]:
        join_cols = [c for c in ["cik", "name", "form"] if c in merged.columns and c in df_next.columns]
        if "cik" not in join_cols:
            raise ValueError("Cannot join metric datasets without cik.")
        next_cols = [c for c in join_cols + [metric] if c in df_next.columns]
        merged = merged.merge(df_next[next_cols].copy(), on=join_cols, how=join_type)
    return merged


def _apply_output_columns(df: pd.DataFrame, output_columns: List[str] | None) -> pd.DataFrame:
    if not output_columns:
        return df
    keep = [c for c in output_columns if c in df.columns]
    if not keep:
        return df
    required = [c for c in ["cik", "name"] if c in df.columns and c not in keep]
    final_cols = list(dict.fromkeys(required + keep))
    return df[final_cols].copy()


# --- Public entry ------------------------------------------------------------

def run_multi_metric_analysis(question: str, engine: Engine) -> Dict:
    intent: MultiMetricIntent = parse_multi_metric_intent(question)

    # Expand summary bundles and clamp to supported vocabulary
    expanded = expand_summary_bundles(intent.metrics)
    if not expanded:
        raise ValueError("No supported metrics parsed from question.")

    conditions = {k: v for k, v in intent.conditions.items() if k in expanded}

    # Double-check company filter against our resolver and warn on unresolved
    unresolved: List[str] = []
    company_filter = intent.company_filter
    if company_filter:
        resolved, unresolved = resolve_companies(company_filter)
        if resolved:
            company_filter = resolved

    with timed("tier.multi_metric", metrics=expanded, form_scope=intent.form_scope) as span:
        metric_frames: List[Tuple[str, pd.DataFrame]] = []
        for metric in expanded:
            df = get_metric_dataset(
                metric=metric,
                engine=engine,
                form_scope=intent.form_scope,
                limit=None,
            )
            df = _apply_company_filter(df, company_filter)
            if df.empty:
                continue
            prepared = _prepare_metric_df(metric, df)
            if prepared.empty:
                continue
            metric_frames.append((metric, prepared))

        span["metrics_with_data"] = [m for m, _ in metric_frames]

        if not metric_frames:
            raise ValueError("No valid datasets generated. Check metric parsing or filters.")

        if len(metric_frames) == 1:
            metric, single_df = metric_frames[0]
            if metric in conditions:
                single_df = _apply_condition(single_df, metric, conditions[metric])
            ascending = conditions.get(metric) == "low"
            single_df = single_df.sort_values(metric, ascending=ascending).head(intent.limit)
            single_df = _apply_output_columns(single_df, intent.output_columns)
            result = {
                "mode": "single_metric_fallback",
                "intent": intent.model_dump(),
                "metric": metric,
                "df": single_df.reset_index(drop=True),
                "unresolved_companies": unresolved,
            }
            span["row_count"] = len(single_df)
            return result

        join_type = "left" if not conditions else "inner"
        merged = _join_metric_frames(metric_frames, join_type=join_type)
        for metric, condition in conditions.items():
            if metric in METRIC_VALUE_COLUMN:
                merged = _apply_condition(merged, metric, condition)

        if merged.empty:
            raise ValueError("No rows remained after applying multi-metric conditions.")

        sort_metric = expanded[0]
        if sort_metric not in merged.columns:
            raise ValueError(f"Sort column '{sort_metric}' not found in merged dataframe.")
        ascending = conditions.get(sort_metric) == "low"
        merged = merged.sort_values(sort_metric, ascending=ascending).head(intent.limit)
        merged = _apply_output_columns(merged, intent.output_columns)
        span["row_count"] = len(merged)

    return {
        "mode": "multi_metric",
        "intent": intent.model_dump(),
        "metrics": expanded,
        "df": merged.reset_index(drop=True),
        "unresolved_companies": unresolved,
    }
