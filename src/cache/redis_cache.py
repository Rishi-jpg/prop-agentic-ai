"""Async response caching backed by Redis (with bounded LRU+TTL in-memory fallback).

Design guarantees:
- **Tenant isolation**: every cache key hashes `(namespace, tenant_id, region, normalized_input)`.
- **Fail-open**: Redis timeouts/errors degrade to cache misses instead of crashing requests.
- **Safety**: only deterministic, completed, non-mutating responses should be cached.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Protocol

_WHITESPACE_RE = re.compile(r"\s+")


class AsyncCacheBackend(Protocol):
    async def get(self, key: str) -> Optional[str]: ...
    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...
    async def delete(self, key: str) -> None: ...
    async def clear(self) -> None: ...


class InMemoryTTLCache:
    """Thread-safe bounded LRU + TTL cache (zero external dependencies)."""

    def __init__(self, max_entries: int = 5000):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.Lock()
        # key -> (value, expires_at_monotonic)
        self._store: OrderedDict[str, tuple[str, float]] = OrderedDict()

    async def get(self, key: str) -> Optional[str]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, expires_at)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    async def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    async def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RedisCache:
    """Async Redis cache adapter with prefix namespacing and fail-open error handling."""

    def __init__(
        self,
        *,
        client: Any = None,
        redis_url: Optional[str] = None,
        key_prefix: str = "propai:cache",
    ):
        self.key_prefix = key_prefix
        self.errors = 0

        if client is not None:
            self._client = client
        elif redis_url is not None:
            import redis.asyncio as aioredis  # Optional dependency

            self._client = aioredis.from_url(redis_url, decode_responses=True)
        else:
            raise ValueError("Provide either `client` or `redis_url`.")

    def _prefixed(self, key: str) -> str:
        return f"{self.key_prefix}:{key}"

    async def get(self, key: str) -> Optional[str]:
        try:
            value = await self._client.get(self._prefixed(key))
            if isinstance(value, bytes):
                return value.decode("utf-8")
            return value
        except Exception:
            self.errors += 1
            return None

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        try:
            await self._client.set(self._prefixed(key), value, ex=ttl_seconds)
        except Exception:
            self.errors += 1

    async def delete(self, key: str) -> None:
        try:
            await self._client.delete(self._prefixed(key))
        except Exception:
            self.errors += 1

    async def clear(self) -> None:
        try:
            pattern = f"{self.key_prefix}:*"
            cursor = 0
            while True:
                cursor, keys = await self._client.scan(
                    cursor=cursor, match=pattern, count=200
                )
                if keys:
                    await self._client.delete(*keys)
                if cursor == 0:
                    break
        except Exception:
            self.errors += 1


def normalize_cache_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def build_cache_key(
    *,
    namespace: str,
    tenant_id: str,
    compliance_region: str,
    user_input: str,
) -> str:
    normalized = normalize_cache_text(user_input)
    raw = f"{namespace}|{tenant_id}|{compliance_region.upper()}|{normalized}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{namespace}:{tenant_id}:{digest}"


class ResponseCache:
    """High-level tenant-isolated response cache used by AgentHarness."""

    def __init__(
        self,
        backend: Optional[AsyncCacheBackend] = None,
        default_ttl_seconds: int = 300,
        namespace: str = "harness_resp",
    ):
        self.backend: AsyncCacheBackend = backend or InMemoryTTLCache()
        self.default_ttl_seconds = default_ttl_seconds
        self.namespace = namespace
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_env(
        cls,
        default_ttl_seconds: int = 300,
        namespace: str = "harness_resp",
        max_memory_entries: int = 5000,
    ) -> "ResponseCache":
        """Use Redis when `REDIS_URL` is configured and `redis` is installed; else LRU/TTL."""
        redis_url = os.getenv("REDIS_URL")
        if redis_url:
            try:
                backend: AsyncCacheBackend = RedisCache(redis_url=redis_url)
                return cls(
                    backend=backend,
                    default_ttl_seconds=default_ttl_seconds,
                    namespace=namespace,
                )
            except ImportError:
                pass
        return cls(
            backend=InMemoryTTLCache(max_entries=max_memory_entries),
            default_ttl_seconds=default_ttl_seconds,
            namespace=namespace,
        )

    def make_key(
        self, *, tenant_id: str, compliance_region: str, user_input: str
    ) -> str:
        return build_cache_key(
            namespace=self.namespace,
            tenant_id=tenant_id,
            compliance_region=compliance_region,
            user_input=user_input,
        )

    async def get(
        self, *, tenant_id: str, compliance_region: str, user_input: str
    ) -> Optional[str]:
        key = self.make_key(
            tenant_id=tenant_id,
            compliance_region=compliance_region,
            user_input=user_input,
        )
        value = await self.backend.get(key)
        if value is not None:
            self.hits += 1
        else:
            self.misses += 1
        return value

    async def set(
        self,
        *,
        tenant_id: str,
        compliance_region: str,
        user_input: str,
        payload_json: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        key = self.make_key(
            tenant_id=tenant_id,
            compliance_region=compliance_region,
            user_input=user_input,
        )
        await self.backend.set(
            key,
            payload_json,
            ttl_seconds=self.default_ttl_seconds if ttl_seconds is None else ttl_seconds,
        )
