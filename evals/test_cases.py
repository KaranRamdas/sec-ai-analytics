"""
Gold evaluation set.

Each case declares a question and the assertions we expect to hold over the
result. Assertions are deliberately structural (expected tier, expected
metrics, row-count bounds, required columns) rather than exact-value checks
because SEC data drifts as new filings arrive.

Two layers of eval run off this file:
    1. `test_expected_tier.py` — checks the router's intent classification
       without calling a real DB. Fast. Runs in CI.
    2. `run_evals.py` — an integration harness that exercises the full stack
       against a live Snowflake + OpenAI. Marked `live_db` / `live_llm` so
       it is skipped by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional


Tier = Literal["multi_metric", "single_metric", "llm"]


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expected_tier: Tier
    # Optional structural assertions. Populate the ones that apply.
    expected_metric: Optional[str] = None
    expected_metrics: Optional[List[str]] = None
    expected_form_scope: Optional[Literal["annual", "quarterly"]] = None
    expected_companies: Optional[List[str]] = None
    min_rows: int = 1
    required_columns: List[str] = field(default_factory=list)
    notes: str = ""


CASES: List[EvalCase] = [
    # ---- Tier 2: single-metric ranking -------------------------------------
    EvalCase(
        id="rev_top10",
        question="Top 10 companies by revenue",
        expected_tier="single_metric",
        expected_metric="revenue",
        min_rows=10,
        required_columns=["cik", "name", "metric_value"],
    ),
    EvalCase(
        id="rev_growth_bot10",
        question="Bottom 10 companies by revenue growth",
        expected_tier="single_metric",
        expected_metric="revenue_growth",
        min_rows=10,
        required_columns=["cik", "name", "revenue_growth"],
    ),
    EvalCase(
        id="current_ratio_top",
        question="Top 10 companies by current ratio",
        expected_tier="single_metric",
        expected_metric="current_ratio",
        min_rows=10,
    ),
    EvalCase(
        id="gross_margin_annual",
        question="Top 10 annual gross margin",
        expected_tier="single_metric",
        expected_metric="gross_margin",
        expected_form_scope="annual",
        min_rows=1,
    ),
    EvalCase(
        id="roe_simple",
        question="Highest ROE companies",
        expected_tier="single_metric",
        expected_metric="roe",
    ),
    EvalCase(
        id="debt_bottom",
        question="Companies with the lowest debt to assets",
        expected_tier="single_metric",
        expected_metric="debt_to_assets",
    ),

    # ---- Tier 1: multi-metric ---------------------------------------------
    EvalCase(
        id="low_debt_high_returns",
        question="Companies with low debt and high returns",
        expected_tier="multi_metric",
        expected_metrics=["debt_to_assets", "roe"],
    ),
    EvalCase(
        id="financially_strong",
        question="Which companies are financially strong?",
        expected_tier="multi_metric",
        expected_metrics=["roe", "net_margin", "current_ratio", "debt_to_assets"],
    ),
    EvalCase(
        id="summary_maang_2025",
        question="Quarterly summary for Apple, Amazon, Meta, Netflix, and Alphabet in 2025",
        expected_tier="multi_metric",
        expected_form_scope="quarterly",
        expected_companies=[
            "APPLE INC", "AMAZON COM INC", "META PLATFORMS INC",
            "NETFLIX INC", "ALPHABET INC",
        ],
    ),
    EvalCase(
        id="apple_amazon_compare",
        question="How did Apple and Amazon perform financially in 2025 and what were the key differences?",
        expected_tier="multi_metric",
        expected_companies=["APPLE INC", "AMAZON COM INC"],
    ),
    EvalCase(
        id="strong_balance_sheet",
        question="Companies with strong balance sheets and high profitability",
        expected_tier="multi_metric",
    ),

    # ---- Tier 3: LLM fallback ---------------------------------------------
    EvalCase(
        id="freeform_rnd",
        question="Which companies filed the latest 10-K with unusually long filing lag?",
        expected_tier="llm",
        notes="No structured metric equivalent; should fall through to planner.",
    ),
    EvalCase(
        id="freeform_trends",
        question="Show the monthly count of 10-K filings throughout 2024",
        expected_tier="llm",
    ),

    # ---- Edge cases / regressions -----------------------------------------
    EvalCase(
        id="unknown_company",
        question="Top revenue for ACME ROCKET CORP",
        expected_tier="llm",
        notes="Unknown company should still try to answer via LLM, with warning upstream.",
    ),
    EvalCase(
        id="typo_company",
        question="Revenue for Apple and Amazin in 2025",
        expected_tier="multi_metric",
        expected_companies=["APPLE INC"],
        notes="Amazin (typo) should be flagged unresolved; Apple should still resolve.",
    ),
]
