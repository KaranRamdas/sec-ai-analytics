from __future__ import annotations

import time

from cache import TTLCache, stable_key


def test_stable_key_is_deterministic():
    assert stable_key("a", 1, "b") == stable_key("a", 1, "b")
    assert stable_key("a", 1) != stable_key("a", 2)


def test_cache_set_get():
    cache: TTLCache[int] = TTLCache(max_entries=4, ttl_seconds=10)
    cache.set("k", 42)
    assert cache.get("k") == 42
    assert cache.stats()["hits"] == 1


def test_cache_ttl_expiry():
    cache: TTLCache[int] = TTLCache(max_entries=4, ttl_seconds=0)
    cache.set("k", 42)
    time.sleep(0.01)
    assert cache.get("k") is None


def test_cache_eviction_fifo():
    cache: TTLCache[int] = TTLCache(max_entries=2, ttl_seconds=60)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)  # should evict "a"
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_cache_clear():
    cache: TTLCache[int] = TTLCache()
    cache.set("k", 1)
    cache.clear()
    assert cache.get("k") is None
    assert cache.stats()["size"] == 0
