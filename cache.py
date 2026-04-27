"""
Small in-process cache used for:
    - deterministic SQL results (question -> DataFrame)
    - LLM intent parser outputs (question -> MultiMetricIntent)

A real deployment would replace this with Redis. Keeping it in-process is
fine for a Streamlit demo and keeps dependencies light; the interface below
is Redis-shaped so swapping later is a one-file change.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Generic, Optional, TypeVar

from config import QUERY_CACHE_MAX_ENTRIES, QUERY_CACHE_TTL_SECONDS

T = TypeVar("T")


def stable_key(*parts: Any) -> str:
    """Deterministic cache key from arbitrary parts."""
    joined = "||".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass
class _Entry(Generic[T]):
    value: T
    stored_at: float


class TTLCache(Generic[T]):
    """Thread-safe LRU-ish cache with TTL expiry."""

    def __init__(self, max_entries: int = QUERY_CACHE_MAX_ENTRIES,
                 ttl_seconds: int = QUERY_CACHE_TTL_SECONDS) -> None:
        self._max = max_entries
        self._ttl = ttl_seconds
        self._store: Dict[str, _Entry[T]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[T]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            if time.time() - entry.stored_at > self._ttl:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return entry.value

    def set(self, key: str, value: T) -> None:
        with self._lock:
            if len(self._store) >= self._max:
                # evict oldest (dict insertion order preserves FIFO)
                oldest = next(iter(self._store))
                self._store.pop(oldest, None)
            self._store[key] = _Entry(value=value, stored_at=time.time())

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
            }

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


# Two shared singletons. The LLM cache is separate because intents are cheap
# to store (small dicts) but SQL result sets can be larger.
LLM_INTENT_CACHE: TTLCache = TTLCache()
QUERY_RESULT_CACHE: TTLCache = TTLCache()
