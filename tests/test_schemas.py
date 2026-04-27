from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas import AnalysisPlan, MultiMetricIntent


class TestMultiMetricIntent:
    def test_minimal_valid(self):
        intent = MultiMetricIntent.model_validate({
            "metrics": ["revenue", "net_margin"],
            "conditions": {"net_margin": "high"},
        })
        assert intent.metrics == ["revenue", "net_margin"]
        assert intent.form_scope == "annual"
        assert intent.limit == 10

    def test_limit_clamped_negative(self):
        intent = MultiMetricIntent.model_validate({"limit": -5})
        assert intent.limit == 10

    def test_limit_clamped_huge(self):
        intent = MultiMetricIntent.model_validate({"limit": 10_000_000})
        assert intent.limit == 500

    def test_company_filter_dedupes_and_strips(self):
        intent = MultiMetricIntent.model_validate({
            "company_filter": ["APPLE INC", " apple inc", "APPLE INC"],
        })
        # upper/lowercase left intact — dedup is order-preserving on string equality
        assert intent.company_filter == ["APPLE INC", "apple inc"]

    def test_company_filter_empty_becomes_none(self):
        intent = MultiMetricIntent.model_validate({"company_filter": ["", "   "]})
        assert intent.company_filter is None

    def test_form_scope_invalid_rejected(self):
        with pytest.raises(ValidationError):
            MultiMetricIntent.model_validate({"form_scope": "weekly"})

    def test_condition_invalid_rejected(self):
        with pytest.raises(ValidationError):
            MultiMetricIntent.model_validate({
                "metrics": ["roe"],
                "conditions": {"roe": "maybe"},
            })


class TestAnalysisPlan:
    def test_valid(self):
        plan = AnalysisPlan.model_validate({
            "sql": "SELECT 1",
            "display_columns": {"a": "A"},
            "insight_focus": ["trend"],
        })
        assert plan.sql == "SELECT 1"

    def test_empty_sql_rejected(self):
        with pytest.raises(ValidationError):
            AnalysisPlan.model_validate({"sql": "   "})

    def test_defaults(self):
        plan = AnalysisPlan.model_validate({"sql": "SELECT 1"})
        assert plan.display_columns == {}
        assert plan.insight_focus == []
