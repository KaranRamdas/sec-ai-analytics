from __future__ import annotations

from entity_resolver import (
    extract_companies_from_text,
    normalize_company_name,
    resolve_companies,
    resolve_one,
)


def test_resolve_one_by_alias():
    assert resolve_one("apple") == "APPLE INC"
    assert resolve_one("Apple") == "APPLE INC"
    assert resolve_one("facebook") == "META PLATFORMS INC"
    assert resolve_one("google") == "ALPHABET INC"
    assert resolve_one("NVDA") == "NVIDIA CORP"


def test_resolve_one_by_canonical():
    assert resolve_one("APPLE INC") == "APPLE INC"
    assert resolve_one("apple inc") == "APPLE INC"


def test_resolve_one_unknown():
    assert resolve_one("zzzzzz") is None
    assert resolve_one("") is None


def test_resolve_companies_mixed():
    resolved, unresolved = resolve_companies(["Apple", "Amazin", "Meta"])
    assert "APPLE INC" in resolved
    assert "META PLATFORMS INC" in resolved
    assert "Amazin" in unresolved


def test_resolve_companies_preserves_order_no_dupes():
    resolved, _ = resolve_companies(["apple", "APPLE", "Apple Inc."])
    assert resolved == ["APPLE INC"]


def test_extract_companies_from_text_simple():
    text = "how did Apple and Amazon perform"
    found = extract_companies_from_text(text)
    assert "APPLE INC" in found
    assert "AMAZON COM INC" in found


def test_extract_companies_from_text_group():
    text = "quarterly summary for MAANG in 2025"
    found = extract_companies_from_text(text)
    # MAANG expands to a known group, not to partial substring hits
    assert "APPLE INC" in found
    assert "META PLATFORMS INC" in found
    assert "ALPHABET INC" in found


def test_extract_companies_ignores_short_non_word_hits():
    text = "Value investing strategies"
    # 'v' is a Visa ticker alias, but only as a whole word
    found = extract_companies_from_text(text)
    assert "VISA INC" not in found


def test_normalize_company_name():
    assert normalize_company_name("Apple Inc.") == "APPLE INC"
    assert normalize_company_name("META PLATFORMS, INC.") == "META PLATFORMS INC"
    assert normalize_company_name("  alphabet/NEW  ") == "ALPHABET"
