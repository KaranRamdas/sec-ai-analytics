from __future__ import annotations

import pandas as pd

from metrics_engine import (
    apply_company_filter,
    extract_limit,
    get_metric_sql,
    resolve_form_scope,
    resolve_metric,
    resolve_sort_order,
)


# --- Question parsing ------------------------------------------------------

def test_resolve_metric_exact():
    assert resolve_metric("top 10 companies by revenue") == "revenue"
    assert resolve_metric("highest net margin") == "net_margin"
    assert resolve_metric("return on equity leaders") == "roe"


def test_resolve_metric_prefers_longer_match():
    # "revenue growth" should beat "revenue"
    assert resolve_metric("bottom revenue growth") == "revenue_growth"


def test_resolve_metric_none():
    assert resolve_metric("tell me a joke") is None


def test_extract_limit():
    assert extract_limit("top 5 companies by revenue") == 5
    assert extract_limit("top 25 companies") == 25
    assert extract_limit("bottom 3 by roe") == 3
    assert extract_limit("just show me revenue", default=7) == 7


def test_resolve_sort_order():
    assert resolve_sort_order("top 10 by revenue") == "DESC"
    assert resolve_sort_order("bottom 10 by revenue") == "ASC"
    assert resolve_sort_order("worst performers") == "ASC"


def test_resolve_form_scope_defaults_annual():
    assert resolve_form_scope("top companies by revenue") == "annual"
    assert resolve_form_scope("quarterly summary") == "quarterly"
    assert resolve_form_scope("10-k filings") == "annual"
    assert resolve_form_scope("10-Q performers") == "quarterly"


# --- SQL generation --------------------------------------------------------

def test_get_metric_sql_contains_form_filter_annual():
    sql = get_metric_sql("revenue", limit=10, order="DESC", form_scope="annual")
    assert "10-K" in sql and "20-F" in sql
    assert "10-Q" not in sql


def test_get_metric_sql_contains_form_filter_quarterly():
    sql = get_metric_sql("revenue", limit=10, order="DESC", form_scope="quarterly")
    assert "10-Q" in sql
    assert "20-F" not in sql


def test_get_metric_sql_is_select_only():
    for metric in (
        "revenue", "current_ratio", "gross_margin", "net_margin",
        "debt_to_assets", "roe", "revenue_growth", "net_income_growth",
    ):
        sql = get_metric_sql(metric, limit=10, order="DESC", form_scope="annual").strip()
        upper = sql.upper().lstrip()
        assert upper.startswith("SELECT") or upper.startswith("WITH"), (
            f"{metric} builder did not produce a SELECT/WITH query"
        )
        for bad in ("INSERT", "UPDATE", "DELETE", "DROP"):
            assert bad not in upper, f"{metric} contains forbidden keyword {bad}"


def test_get_metric_sql_unknown_raises():
    import pytest
    with pytest.raises(ValueError):
        get_metric_sql("not_a_metric", limit=10, order="DESC", form_scope="annual")


# --- Company filter --------------------------------------------------------

def test_apply_company_filter_basic():
    df = pd.DataFrame({
        "cik": [1, 2, 3],
        "name": ["APPLE INC", "MICROSOFT CORP", "AMAZON COM INC"],
        "metric_value": [100, 200, 300],
    })
    filtered = apply_company_filter(df, ["APPLE INC", "AMAZON COM INC"])
    assert set(filtered["name"]) == {"APPLE INC", "AMAZON COM INC"}


def test_apply_company_filter_normalization():
    df = pd.DataFrame({
        "cik": [1, 2],
        "name": ["META PLATFORMS, INC.", "NETFLIX INC"],
        "metric_value": [10, 20],
    })
    filtered = apply_company_filter(df, ["META PLATFORMS INC"])
    assert len(filtered) == 1


def test_apply_company_filter_noop_without_name_column():
    df = pd.DataFrame({"cik": [1, 2], "metric_value": [1, 2]})
    assert apply_company_filter(df, ["APPLE INC"]).equals(df)
