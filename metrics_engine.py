"""
Deterministic metric engine — hand-written SQL templates per metric.

Why this module matters:
    These templates encode the domain rules that make SEC financial data
    trustworthy (XBRL tag priority, instant vs. flow, form consistency,
    materiality floors, latest-filing selection). The LLM tier only runs when
    no template applies.

Changes vs. the original:
    - thresholds and materiality floors pulled from config.py
    - entity resolution delegated to entity_resolver (no hard-coded map here)
    - structured logging on every execution path
    - results of deterministic queries can be cached (question+scope -> df)
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
from sqlalchemy.engine import Engine

from cache import QUERY_RESULT_CACHE, stable_key
from config import FEATURES, METRIC_MIN_ABS_USD
from db_runner import run_sql_to_df
from entity_resolver import extract_companies_from_text, normalize_company_name
from logger import get_logger, log_event, timed

log = get_logger(__name__)


METRICS = {
    "revenue": {
        "label": "Revenue",
        "tags_priority": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ],
        "uom": "USD",
        "statement_type": "flow",
    },
    "gross_profit": {
        "label": "Gross Profit",
        "tags_priority": ["GrossProfit"],
        "uom": "USD",
        "statement_type": "flow",
    },
    "net_income": {
        "label": "Net Income",
        "tags_priority": ["NetIncomeLoss", "ProfitLoss"],
        "uom": "USD",
        "statement_type": "flow",
    },
    "current_assets": {
        "label": "Current Assets",
        "tags_priority": ["AssetsCurrent"],
        "uom": "USD",
        "statement_type": "instant",
    },
    "current_liabilities": {
        "label": "Current Liabilities",
        "tags_priority": ["LiabilitiesCurrent"],
        "uom": "USD",
        "statement_type": "instant",
    },
    "total_assets": {
        "label": "Total Assets",
        "tags_priority": ["Assets"],
        "uom": "USD",
        "statement_type": "instant",
    },
    "total_liabilities": {
        "label": "Total Liabilities",
        "tags_priority": ["Liabilities"],
        "uom": "USD",
        "statement_type": "instant",
    },
    "stockholders_equity": {
        "label": "Stockholders Equity",
        "tags_priority": [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ],
        "uom": "USD",
        "statement_type": "instant",
    },
}

METRIC_SYNONYMS = {
    "revenue growth": "revenue_growth",
    "sales growth": "revenue_growth",
    "net income growth": "net_income_growth",
    "profit growth": "net_income_growth",
    "gross margin": "gross_margin",
    "net margin": "net_margin",
    "profit margin": "net_margin",
    "current ratio": "current_ratio",
    "debt to assets": "debt_to_assets",
    "return on equity": "roe",
    "stockholders equity": "stockholders_equity",
    "current liabilities": "current_liabilities",
    "current assets": "current_assets",
    "total liabilities": "total_liabilities",
    "total assets": "total_assets",
    "gross profit": "gross_profit",
    "net income": "net_income",
    "top line": "revenue",
    "sales": "revenue",
    "revenue": "revenue",
    "profit": "net_income",
    "assets": "total_assets",
    "liabilities": "total_liabilities",
    "equity": "stockholders_equity",
    "roe": "roe",
}

VALUE_COLUMN_MAP = {
    "revenue": "metric_value",
    "gross_profit": "metric_value",
    "net_income": "metric_value",
    "current_assets": "metric_value",
    "current_liabilities": "metric_value",
    "total_assets": "metric_value",
    "total_liabilities": "metric_value",
    "stockholders_equity": "metric_value",
    "current_ratio": "current_ratio",
    "gross_margin": "gross_margin",
    "net_margin": "net_margin",
    "debt_to_assets": "debt_to_assets",
    "roe": "roe",
    "revenue_growth": "revenue_growth",
    "net_income_growth": "net_income_growth",
}


# --- Question parsing ------------------------------------------------------

def resolve_metric(user_text: str) -> Optional[str]:
    q = user_text.lower().strip()
    for phrase in sorted(METRIC_SYNONYMS.keys(), key=len, reverse=True):
        if phrase in q:
            return METRIC_SYNONYMS[phrase]
    return None


def extract_limit(user_text: str, default: int = 10) -> int:
    q = user_text.lower()
    words = q.split()
    keywords = ("top", "bottom", "lowest", "smallest", "highest", "largest")
    for i, word in enumerate(words):
        if word in keywords and i + 1 < len(words):
            try:
                return int(words[i + 1])
            except ValueError:
                pass
    return default


def resolve_sort_order(query: str) -> str:
    q = query.lower()
    if any(word in q for word in ("bottom", "lowest", "smallest", "worst")):
        return "ASC"
    return "DESC"


def resolve_form_scope(user_text: str) -> str:
    q = user_text.lower()
    if any(word in q for word in ("annual", "yearly", "10-k", "10k")):
        return "annual"
    if any(word in q for word in ("quarterly", "quarter", "10-q", "10q")):
        return "quarterly"
    return "annual"


def apply_company_filter(df: pd.DataFrame, company_filter: Optional[list[str]]) -> pd.DataFrame:
    if not company_filter or "name" not in df.columns:
        return df
    targets = {normalize_company_name(x) for x in company_filter}
    names = df["name"].fillna("").apply(normalize_company_name)
    return df[names.isin(targets)].copy()


# --- SQL helpers -----------------------------------------------------------

def _form_filter(form_scope: str) -> str:
    if form_scope == "quarterly":
        return "form = '10-Q'"
    return "form IN ('10-K', '20-F')"


def _tag_case_expression(tags_priority: list[str]) -> str:
    return " ".join(f"WHEN '{tag}' THEN {i}" for i, tag in enumerate(tags_priority, start=1))


def _limit_clause(limit: Optional[int]) -> str:
    return f"LIMIT {limit}" if limit is not None else ""


def _statement_filters(metric_name: str) -> Tuple[str, str]:
    metric = METRICS[metric_name]
    if metric["statement_type"] == "instant":
        return "n.qtrs = 0", "AND n.ddate = s.period"
    return "n.qtrs > 0", ""


def _latest_sub_cte(form_scope: str) -> str:
    return f"""
    latest_sub AS (
        SELECT
            adsh, cik, name, form, fy, fp, period, filed,
            ROW_NUMBER() OVER (
                PARTITION BY cik
                ORDER BY period DESC, filed DESC
            ) AS rn
        FROM RAW.sub_clean
        WHERE {_form_filter(form_scope)}
          AND form NOT LIKE '%/A'
    )
    """


def _min_abs(metric_name: str) -> float:
    return METRIC_MIN_ABS_USD.get(metric_name, 1_000_000)


# --- SQL builders ---------------------------------------------------------

def build_base_metric_sql(metric_name: str, limit: Optional[int], order: str, form_scope: str) -> str:
    metric = METRICS[metric_name]
    tags = "', '".join(metric["tags_priority"])
    case_expr = _tag_case_expression(metric["tags_priority"])
    qtrs_filter, ddate_filter = _statement_filters(metric_name)
    min_abs = _min_abs(metric_name)

    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    metric_candidates AS (
        SELECT
            s.adsh, s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
            n.tag, n.value,
            ROW_NUMBER() OVER (
                PARTITION BY s.adsh
                ORDER BY CASE n.tag
                    {case_expr}
                    ELSE 999
                END, ABS(n.value) DESC
            ) AS tag_rank
        FROM latest_sub s
        JOIN RAW.num_clean n ON s.adsh = n.adsh
        WHERE s.rn = 1
          AND n.tag IN ('{tags}')
          AND n.uom = '{metric["uom"]}'
          AND {qtrs_filter}
          {ddate_filter}
          AND n.value IS NOT NULL
          AND ABS(n.value) >= {min_abs}
    )
    SELECT cik, name, form, fy, fp, period, filed, tag, value AS metric_value
    FROM metric_candidates
    WHERE tag_rank = 1
    ORDER BY metric_value {order}
    {_limit_clause(limit)}
    """


def build_current_ratio_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    current_assets AS (
        SELECT n.adsh, n.value AS current_assets
        FROM RAW.num_clean n
        JOIN latest_sub s ON n.adsh = s.adsh
        WHERE s.rn = 1
          AND n.tag = 'AssetsCurrent' AND n.uom = 'USD'
          AND n.qtrs = 0 AND n.ddate = s.period
          AND n.value >= {_min_abs("current_assets")}
    ),
    current_liabilities AS (
        SELECT n.adsh, n.value AS current_liabilities
        FROM RAW.num_clean n
        JOIN latest_sub s ON n.adsh = s.adsh
        WHERE s.rn = 1
          AND n.tag = 'LiabilitiesCurrent' AND n.uom = 'USD'
          AND n.qtrs = 0 AND n.ddate = s.period
          AND n.value >= {_min_abs("current_liabilities")}
    )
    SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
           a.current_assets, l.current_liabilities,
           a.current_assets / NULLIF(l.current_liabilities, 0) AS current_ratio
    FROM latest_sub s
    JOIN current_assets a ON s.adsh = a.adsh
    JOIN current_liabilities l ON s.adsh = l.adsh
    WHERE s.rn = 1
      AND a.current_assets / NULLIF(l.current_liabilities, 0) BETWEEN 0.2 AND 10
    ORDER BY current_ratio {order}
    {_limit_clause(limit)}
    """


def build_gross_margin_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    revenue AS (
        SELECT adsh, revenue FROM (
            SELECT s.adsh, n.value AS revenue,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.adsh
                     ORDER BY CASE n.tag
                        WHEN 'RevenueFromContractWithCustomerExcludingAssessedTax' THEN 1
                        WHEN 'Revenues' THEN 2
                        WHEN 'SalesRevenueNet' THEN 3
                        ELSE 999
                     END, ABS(n.value) DESC
                   ) AS rn
            FROM latest_sub s
            JOIN RAW.num_clean n ON s.adsh = n.adsh
            WHERE s.rn = 1
              AND n.tag IN (
                'RevenueFromContractWithCustomerExcludingAssessedTax',
                'Revenues', 'SalesRevenueNet')
              AND n.uom = 'USD' AND n.qtrs > 0
              AND n.value >= {_min_abs("revenue")}
        ) x WHERE rn = 1
    ),
    gross_profit AS (
        SELECT n.adsh, n.value AS gross_profit
        FROM RAW.num_clean n
        JOIN latest_sub s ON n.adsh = s.adsh
        WHERE s.rn = 1
          AND n.tag = 'GrossProfit' AND n.uom = 'USD'
          AND n.qtrs > 0 AND n.value IS NOT NULL
    )
    SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
           g.gross_profit, r.revenue,
           g.gross_profit / NULLIF(r.revenue, 0) AS gross_margin
    FROM latest_sub s
    JOIN revenue r ON s.adsh = r.adsh
    JOIN gross_profit g ON s.adsh = g.adsh
    WHERE s.rn = 1
      AND g.gross_profit / NULLIF(r.revenue, 0) BETWEEN -1 AND 1
    ORDER BY gross_margin {order}
    {_limit_clause(limit)}
    """


def build_net_margin_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    revenue AS (
        SELECT adsh, revenue FROM (
            SELECT s.adsh, n.value AS revenue,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.adsh
                     ORDER BY CASE n.tag
                        WHEN 'RevenueFromContractWithCustomerExcludingAssessedTax' THEN 1
                        WHEN 'Revenues' THEN 2
                        WHEN 'SalesRevenueNet' THEN 3
                        ELSE 999
                     END, ABS(n.value) DESC
                   ) AS rn
            FROM latest_sub s
            JOIN RAW.num_clean n ON s.adsh = n.adsh
            WHERE s.rn = 1
              AND n.tag IN (
                'RevenueFromContractWithCustomerExcludingAssessedTax',
                'Revenues', 'SalesRevenueNet')
              AND n.uom = 'USD' AND n.qtrs > 0
              AND n.value >= {_min_abs("revenue")}
        ) x WHERE rn = 1
    ),
    net_income AS (
        SELECT adsh, net_income FROM (
            SELECT s.adsh, n.value AS net_income,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.adsh
                     ORDER BY CASE n.tag
                        WHEN 'NetIncomeLoss' THEN 1
                        WHEN 'ProfitLoss' THEN 2
                        ELSE 999
                     END, ABS(n.value) DESC
                   ) AS rn
            FROM latest_sub s
            JOIN RAW.num_clean n ON s.adsh = n.adsh
            WHERE s.rn = 1
              AND n.tag IN ('NetIncomeLoss', 'ProfitLoss')
              AND n.uom = 'USD' AND n.qtrs > 0
              AND n.value IS NOT NULL
        ) x WHERE rn = 1
    )
    SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
           n.net_income, r.revenue,
           n.net_income / NULLIF(r.revenue, 0) AS net_margin
    FROM latest_sub s
    JOIN revenue r ON s.adsh = r.adsh
    JOIN net_income n ON s.adsh = n.adsh
    WHERE s.rn = 1
      AND n.net_income / NULLIF(r.revenue, 0) BETWEEN -1 AND 1
    ORDER BY net_margin {order}
    {_limit_clause(limit)}
    """


def build_debt_to_assets_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    assets AS (
        SELECT n.adsh, n.value AS total_assets
        FROM RAW.num_clean n
        JOIN latest_sub s ON n.adsh = s.adsh
        WHERE s.rn = 1 AND n.tag = 'Assets' AND n.uom = 'USD'
          AND n.qtrs = 0 AND n.ddate = s.period
          AND n.value >= {_min_abs("total_assets")}
    ),
    liabilities AS (
        SELECT n.adsh, n.value AS total_liabilities
        FROM RAW.num_clean n
        JOIN latest_sub s ON n.adsh = s.adsh
        WHERE s.rn = 1 AND n.tag = 'Liabilities' AND n.uom = 'USD'
          AND n.qtrs = 0 AND n.ddate = s.period
          AND n.value >= {_min_abs("total_liabilities")}
    )
    SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
           l.total_liabilities, a.total_assets,
           l.total_liabilities / NULLIF(a.total_assets, 0) AS debt_to_assets
    FROM latest_sub s
    JOIN assets a ON s.adsh = a.adsh
    JOIN liabilities l ON s.adsh = l.adsh
    WHERE s.rn = 1
      AND l.total_liabilities / NULLIF(a.total_assets, 0) BETWEEN 0 AND 5
    ORDER BY debt_to_assets {order}
    {_limit_clause(limit)}
    """


def build_roe_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    return f"""
    WITH
    {_latest_sub_cte(form_scope)},
    net_income AS (
        SELECT adsh, net_income FROM (
            SELECT s.adsh, n.value AS net_income,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.adsh
                     ORDER BY CASE n.tag
                        WHEN 'NetIncomeLoss' THEN 1
                        WHEN 'ProfitLoss' THEN 2
                        ELSE 999
                     END, ABS(n.value) DESC
                   ) AS rn
            FROM latest_sub s
            JOIN RAW.num_clean n ON s.adsh = n.adsh
            WHERE s.rn = 1
              AND n.tag IN ('NetIncomeLoss', 'ProfitLoss')
              AND n.uom = 'USD' AND n.qtrs > 0 AND n.value IS NOT NULL
        ) x WHERE rn = 1
    ),
    equity AS (
        SELECT adsh, equity FROM (
            SELECT s.adsh, n.value AS equity,
                   ROW_NUMBER() OVER (
                     PARTITION BY s.adsh
                     ORDER BY CASE n.tag
                        WHEN 'StockholdersEquity' THEN 1
                        WHEN 'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest' THEN 2
                        ELSE 999
                     END, ABS(n.value) DESC
                   ) AS rn
            FROM latest_sub s
            JOIN RAW.num_clean n ON s.adsh = n.adsh
            WHERE s.rn = 1
              AND n.tag IN (
                'StockholdersEquity',
                'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest')
              AND n.uom = 'USD' AND n.qtrs = 0 AND n.ddate = s.period
              AND ABS(n.value) >= {_min_abs("stockholders_equity")}
        ) x WHERE rn = 1
    )
    SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
           n.net_income, e.equity,
           n.net_income / NULLIF(e.equity, 0) AS roe
    FROM latest_sub s
    JOIN net_income n ON s.adsh = n.adsh
    JOIN equity e ON s.adsh = e.adsh
    WHERE s.rn = 1
      AND n.net_income / NULLIF(e.equity, 0) BETWEEN -5 AND 5
    ORDER BY roe {order}
    {_limit_clause(limit)}
    """


def build_revenue_growth_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    form_filter = _form_filter(form_scope)
    return f"""
    WITH revenue_candidates AS (
        SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
               n.value AS revenue,
               ROW_NUMBER() OVER (
                 PARTITION BY s.cik, s.period, s.form
                 ORDER BY CASE n.tag
                    WHEN 'RevenueFromContractWithCustomerExcludingAssessedTax' THEN 1
                    WHEN 'Revenues' THEN 2
                    WHEN 'SalesRevenueNet' THEN 3
                    ELSE 999
                 END, ABS(n.value) DESC
               ) AS metric_rn
        FROM RAW.sub_clean s
        JOIN RAW.num_clean n ON s.adsh = n.adsh
        WHERE {form_filter} AND s.form NOT LIKE '%/A'
          AND n.tag IN (
            'RevenueFromContractWithCustomerExcludingAssessedTax',
            'Revenues', 'SalesRevenueNet')
          AND n.uom = 'USD' AND n.qtrs > 0
          AND n.value >= {_min_abs("revenue")}
    ),
    revenue_data AS (
        SELECT cik, name, form, fy, fp, period, filed, revenue,
               ROW_NUMBER() OVER (
                 PARTITION BY cik, form
                 ORDER BY period DESC, filed DESC
               ) AS rn
        FROM revenue_candidates WHERE metric_rn = 1
    )
    SELECT curr.cik, curr.name, curr.form, curr.fy, curr.fp,
           curr.period AS current_period, curr.filed,
           curr.revenue AS current_revenue,
           prev.period AS prior_period,
           prev.revenue AS prior_revenue,
           (curr.revenue - prev.revenue) / NULLIF(prev.revenue, 0) AS revenue_growth
    FROM revenue_data curr
    JOIN revenue_data prev
      ON curr.cik = prev.cik AND curr.form = prev.form
     AND curr.rn = 1 AND prev.rn = 2
    WHERE prev.revenue >= {_min_abs("revenue")}
      AND (curr.revenue - prev.revenue) / NULLIF(prev.revenue, 0) BETWEEN -1 AND 10
    ORDER BY revenue_growth {order}, current_revenue {order}
    {_limit_clause(limit)}
    """


def build_net_income_growth_sql(limit: Optional[int], order: str, form_scope: str) -> str:
    form_filter = _form_filter(form_scope)
    return f"""
    WITH net_income_candidates AS (
        SELECT s.cik, s.name, s.form, s.fy, s.fp, s.period, s.filed,
               n.value AS net_income,
               ROW_NUMBER() OVER (
                 PARTITION BY s.cik, s.period, s.form
                 ORDER BY CASE n.tag
                    WHEN 'NetIncomeLoss' THEN 1
                    WHEN 'ProfitLoss' THEN 2
                    ELSE 999
                 END, ABS(n.value) DESC
               ) AS metric_rn
        FROM RAW.sub_clean s
        JOIN RAW.num_clean n ON s.adsh = n.adsh
        WHERE {form_filter} AND s.form NOT LIKE '%/A'
          AND n.tag IN ('NetIncomeLoss', 'ProfitLoss')
          AND n.uom = 'USD' AND n.qtrs > 0 AND n.value IS NOT NULL
    ),
    net_income_data AS (
        SELECT cik, name, form, fy, fp, period, filed, net_income,
               ROW_NUMBER() OVER (
                 PARTITION BY cik, form
                 ORDER BY period DESC, filed DESC
               ) AS rn
        FROM net_income_candidates WHERE metric_rn = 1
    )
    SELECT curr.cik, curr.name, curr.form, curr.fy, curr.fp,
           curr.period AS current_period, curr.filed,
           curr.net_income AS current_net_income,
           prev.period AS prior_period,
           prev.net_income AS prior_net_income,
           (curr.net_income - prev.net_income) / NULLIF(ABS(prev.net_income), 0) AS net_income_growth
    FROM net_income_data curr
    JOIN net_income_data prev
      ON curr.cik = prev.cik AND curr.form = prev.form
     AND curr.rn = 1 AND prev.rn = 2
    WHERE ABS(prev.net_income) >= {_min_abs("net_income")}
      AND (curr.net_income - prev.net_income) / NULLIF(ABS(prev.net_income), 0) BETWEEN -10 AND 10
    ORDER BY net_income_growth {order}, ABS(current_net_income) {order}
    {_limit_clause(limit)}
    """


def get_metric_sql(metric: str, limit: Optional[int], order: str, form_scope: str) -> str:
    if metric in METRICS:
        return build_base_metric_sql(metric, limit, order, form_scope)
    if metric == "current_ratio":
        return build_current_ratio_sql(limit, order, form_scope)
    if metric == "gross_margin":
        return build_gross_margin_sql(limit, order, form_scope)
    if metric == "net_margin":
        return build_net_margin_sql(limit, order, form_scope)
    if metric == "debt_to_assets":
        return build_debt_to_assets_sql(limit, order, form_scope)
    if metric == "roe":
        return build_roe_sql(limit, order, form_scope)
    if metric == "revenue_growth":
        return build_revenue_growth_sql(limit, order, form_scope)
    if metric == "net_income_growth":
        return build_net_income_growth_sql(limit, order, form_scope)
    raise ValueError(f"Metric '{metric}' not implemented")


def validate_df(df: pd.DataFrame, metric: str) -> None:
    if df.empty:
        raise ValueError(f"No data returned for metric: {metric}")
    if "cik" not in df.columns or "name" not in df.columns:
        raise ValueError(f"Missing key identifier columns for metric: {metric}")


# --- Public API ------------------------------------------------------------

def get_metric_dataset(
    metric: str,
    engine: Engine,
    form_scope: str = "annual",
    limit: Optional[int] = None,
) -> pd.DataFrame:
    cache_key = stable_key("metric_dataset", metric, form_scope, limit)
    if FEATURES.enable_query_cache:
        cached = QUERY_RESULT_CACHE.get(cache_key)
        if cached is not None:
            log_event("query.cache_hit", metric=metric, form_scope=form_scope)
            return cached.copy()  # type: ignore[return-value]

    sql = get_metric_sql(metric=metric, limit=limit, order="DESC", form_scope=form_scope)
    with timed("metric.dataset", metric=metric, form_scope=form_scope) as span:
        df = run_sql_to_df(sql, engine, label=f"metric:{metric}")
        span["row_count"] = len(df)
    validate_df(df, metric)

    if FEATURES.enable_query_cache:
        QUERY_RESULT_CACHE.set(cache_key, df.copy())
    return df


def get_metric_df(user_text: str, engine: Engine) -> Tuple[str, str, pd.DataFrame]:
    metric = resolve_metric(user_text)
    if metric is None:
        raise ValueError("Metric not recognized")

    limit = extract_limit(user_text, default=10)
    order = resolve_sort_order(user_text)
    form_scope = resolve_form_scope(user_text)
    company_filter = extract_companies_from_text(user_text) or None

    sql = get_metric_sql(metric=metric, limit=None, order=order, form_scope=form_scope)
    with timed("tier.single_metric", metric=metric, form_scope=form_scope) as span:
        df = run_sql_to_df(sql, engine, label=f"tier2:{metric}")
        span["row_count_raw"] = len(df)
    validate_df(df, metric)

    df = apply_company_filter(df, company_filter)
    if df.empty:
        raise ValueError("No rows left after applying company filter.")

    sort_col = VALUE_COLUMN_MAP[metric]
    ascending = order == "ASC"
    df = df.sort_values(sort_col, ascending=ascending).head(limit)
    return metric, sql, df
