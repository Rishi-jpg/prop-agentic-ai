"""Thread- and async-safe per-tenant sliding-window rate limiter."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Protocol

from pydantic import BaseModel


class RateLimitResult(BaseModel):
    allowed: bool
    tenant_id: str
    remaining: int
    retry_after_seconds: float = 0.0


class RateLimiterProtocol(Protocol):
    """Drop-in contract for in-memory or distributed (Redis) rate limiters."""

    def allow(self, tenant_id: str) -> RateLimitResult: ...


class TenantRateLimiter:
    """In-memory sliding-window rate limiter keyed by `tenant_id`.

    Uses a monotonic clock so wall-clock adjustments cannot break windows.
    For multi-worker/distributed deployments, swap this with a Redis Lua
    sliding-window or token-bucket implementation behind the same `allow()` API.
    """

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        max_tenants: int = 10_000,
    ):
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_tenants = max_tenants
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _evict_expired(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _prune_inactive_tenants(self, cutoff: float) -> None:
        expired_keys = [
            tid
            for tid, bucket in self._buckets.items()
            if not bucket or bucket[-1] <= cutoff
        ]
        for tid in expired_keys:
            self._buckets.pop(tid, None)

        # If still over cap, evict the tenant with the oldest most-recent request.
        if len(self._buckets) >= self.max_tenants:
            oldest_tid = min(
                self._buckets,
                key=lambda tid: self._buckets[tid][-1] if self._buckets[tid] else 0.0,
            )
            self._buckets.pop(oldest_tid, None)

    def allow(self, tenant_id: str) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets.get(tenant_id)
            if bucket is None:
                if len(self._buckets) >= self.max_tenants:
                    self._prune_inactive_tenants(cutoff)
                bucket = deque()
                self._buckets[tenant_id] = bucket
            else:
                self._evict_expired(bucket, cutoff)

            if len(bucket) >= self.max_requests:
                retry_after = max(0.0, self.window_seconds - (now - bucket[0]))
                return RateLimitResult(
                    allowed=False,
                    tenant_id=tenant_id,
                    remaining=0,
                    retry_after_seconds=round(retry_after, 3),
                )

            bucket.append(now)
            remaining = self.max_requests - len(bucket)
            return RateLimitResult(
                allowed=True,
                tenant_id=tenant_id,
                remaining=remaining,
                retry_after_seconds=0.0,
            )
