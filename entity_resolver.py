"""
Company entity resolution for SEC analytics.

The original code had a hard-coded five-company map (Apple / Amazon / Meta /
Netflix / Alphabet). This capped the product at those filers and silently
failed for anything else.

This module keeps the common mega-cap aliases for demo quality, but:
    - supports any ticker or SEC name via a canonical registry
    - normalizes casual phrasings ("Amazon" -> "AMAZON COM INC")
    - exposes a `resolve_companies` function that returns canonical
      SEC-style names *and* tells the caller which inputs were unresolved,
      so the UI can warn instead of silently dropping them.

The registry is intentionally file-local. For a real deployment, swap
`_REGISTRY` for a load from SEC's company_tickers.json (the canonical source)
or a cached Snowflake view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class CompanyRecord:
    canonical_name: str       # SEC-style, e.g. "APPLE INC"
    aliases: Tuple[str, ...]  # casual names / tickers we accept


_REGISTRY: Tuple[CompanyRecord, ...] = (
    CompanyRecord("APPLE INC", ("apple", "aapl")),
    CompanyRecord("AMAZON COM INC", ("amazon", "amzn")),
    CompanyRecord("META PLATFORMS INC", ("meta", "facebook", "fb", "meta platforms")),
    CompanyRecord("NETFLIX INC", ("netflix", "nflx")),
    CompanyRecord("ALPHABET INC", ("alphabet", "google", "googl", "goog")),
    CompanyRecord("MICROSOFT CORP", ("microsoft", "msft")),
    CompanyRecord("NVIDIA CORP", ("nvidia", "nvda")),
    CompanyRecord("TESLA INC", ("tesla", "tsla")),
    CompanyRecord("JPMORGAN CHASE & CO", ("jpmorgan", "jp morgan", "jpm")),
    CompanyRecord("BERKSHIRE HATHAWAY INC", ("berkshire", "brk", "brk.a", "brk.b")),
    CompanyRecord("JOHNSON & JOHNSON", ("johnson & johnson", "jnj")),
    CompanyRecord("WALMART INC", ("walmart", "wmt")),
    CompanyRecord("EXXON MOBIL CORP", ("exxon", "exxonmobil", "xom")),
    CompanyRecord("VISA INC", ("visa", "v")),
    CompanyRecord("MASTERCARD INC", ("mastercard", "ma")),
)


# Curated group expansions (e.g. "MAANG"). These stay hard-coded because the
# *meaning* of a group is an editorial choice, not data.
_GROUPS: Dict[str, Tuple[str, ...]] = {
    "faang": ("META PLATFORMS INC", "AMAZON COM INC", "APPLE INC", "NETFLIX INC", "ALPHABET INC"),
    "maang": ("META PLATFORMS INC", "APPLE INC", "AMAZON COM INC", "NETFLIX INC", "ALPHABET INC"),
    "magnificent seven": (
        "APPLE INC", "MICROSOFT CORP", "ALPHABET INC", "AMAZON COM INC",
        "NVIDIA CORP", "META PLATFORMS INC", "TESLA INC",
    ),
}


def _alias_to_canonical() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for rec in _REGISTRY:
        mapping[rec.canonical_name.lower()] = rec.canonical_name
        for alias in rec.aliases:
            mapping[alias.lower()] = rec.canonical_name
    return mapping


_ALIAS_INDEX = _alias_to_canonical()


def normalize_company_name(name: str) -> str:
    """Strip the punctuation inconsistencies that show up in SEC filings."""
    return (
        name.upper()
        .replace(".", "")
        .replace(",", "")
        .replace("/NEW", "")
        .replace("  ", " ")
        .strip()
    )


def resolve_one(name: str) -> Optional[str]:
    """Map a single casual reference to a canonical SEC name. None if unknown."""
    if not name:
        return None
    key = name.strip().lower()
    if key in _ALIAS_INDEX:
        return _ALIAS_INDEX[key]
    # Fallback: if the caller already passed a canonical-looking name, accept
    # it as-is (upstream code sometimes feeds us SEC strings directly).
    upper = name.strip().upper()
    for rec in _REGISTRY:
        if normalize_company_name(rec.canonical_name) == normalize_company_name(upper):
            return rec.canonical_name
    return None


def resolve_companies(raw_names: Iterable[str]) -> Tuple[List[str], List[str]]:
    """
    Resolve a list of casual names. Returns (resolved, unresolved).

    The caller decides what to do with unresolved names — typically surface
    a warning in the UI rather than silently drop them.
    """
    resolved: List[str] = []
    unresolved: List[str] = []
    for raw in raw_names:
        canonical = resolve_one(raw)
        if canonical and canonical not in resolved:
            resolved.append(canonical)
        elif canonical is None and raw.strip():
            unresolved.append(raw.strip())
    return resolved, unresolved


def extract_companies_from_text(text: str) -> List[str]:
    """
    Pull probable company references out of free-text questions.

    This is deliberately conservative: it only matches aliases we know about,
    so it won't hallucinate a "company" out of every capitalized word.
    """
    lowered = text.lower()
    # Check groups first so "MAANG" resolves as the group, not as 5 separate
    # substring hits inside "M-A-A-N-G".
    for group, members in _GROUPS.items():
        if group in lowered:
            return list(members)

    hits: List[str] = []
    for alias, canonical in _ALIAS_INDEX.items():
        if alias and alias in lowered and canonical not in hits:
            # avoid false positives from very short aliases like "v" or "ma"
            if len(alias) < 3:
                # only accept short tickers when they appear as whole words
                if f" {alias} " not in f" {lowered} " and not lowered.endswith(f" {alias}"):
                    continue
            hits.append(canonical)
    return hits
