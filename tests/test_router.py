from __future__ import annotations

from analysis_router import has_supported_metric_signal, is_complex_question


class TestComplexQuestion:
    def test_plain_metric_is_not_complex(self):
        assert not is_complex_question("top 10 companies by revenue")

    def test_and_triggers_complex(self):
        assert is_complex_question("companies with low debt and high returns")

    def test_summary_triggers_complex(self):
        assert is_complex_question("financial summary for Apple")

    def test_compare_triggers_complex(self):
        assert is_complex_question("compare Apple and Amazon revenue")

    def test_how_did_triggers_complex(self):
        assert is_complex_question("how did Apple perform this year")


class TestSupportedMetricSignal:
    def test_revenue_matches(self):
        assert has_supported_metric_signal("top revenue companies")

    def test_profit_matches(self):
        assert has_supported_metric_signal("highest profit margins")

    def test_unknown_matches_nothing(self):
        assert not has_supported_metric_signal("who is the ceo of apple")

    def test_summary_is_supported_signal(self):
        assert has_supported_metric_signal("financial summary please")
