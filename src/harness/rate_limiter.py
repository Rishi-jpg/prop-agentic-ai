"""Thread- and async-safe per-tenant rate limiters (sliding window & token bucket).

Includes:
- `RateLimiterProtocol`: shared drop-in contract.
- `TenantRateLimiter`: in-memory sliding-window limiter.
- `TokenBucketRateLimiter`: in-memory token bucket (supports burst + steady refill + variable cost).
- `RedisTokenBucketRateLimiter`: atomic Lua-script distributed token bucket for multi-worker scale.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Optional, Protocol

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
    """In-memory sliding-window rate limiter keyed by `tenant_id`."""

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


class TokenBucketRateLimiter:
    """In-memory per-tenant token bucket limiter using a monotonic clock.

    - `capacity`: max burst tokens a tenant can spend immediately.
    - `refill_rate`: tokens replenished per second (steady-state throughput).
    - Supports variable `cost` per call (e.g., heavier requests consume more tokens).
    """

    def __init__(
        self,
        capacity: int = 20,
        refill_rate: float = 5.0,
        max_tenants: int = 10_000,
    ):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be > 0")
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1")

        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.max_tenants = max_tenants
        self._lock = threading.Lock()
        # tenant_id -> (current_tokens, last_refill_monotonic)
        self._buckets: dict[str, tuple[float, float]] = {}

    def _evict_oldest_tenant(self) -> None:
        oldest_tid = min(self._buckets, key=lambda tid: self._buckets[tid][1])
        self._buckets.pop(oldest_tid, None)

    def allow(self, tenant_id: str, cost: float = 1.0) -> RateLimitResult:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        if cost > self.capacity:
            return RateLimitResult(
                allowed=False,
                tenant_id=tenant_id,
                remaining=0,
                retry_after_seconds=round((cost - self.capacity) / self.refill_rate, 3),
            )

        now = time.monotonic()
        with self._lock:
            state = self._buckets.get(tenant_id)
            if state is None:
                if len(self._buckets) >= self.max_tenants:
                    self._evict_oldest_tenant()
                tokens = self.capacity
                last_ts = now
            else:
                tokens, last_ts = state
                elapsed = max(0.0, now - last_ts)
                tokens = min(self.capacity, tokens + elapsed * self.refill_rate)
                last_ts = now

            if tokens < cost:
                retry_after = (cost - tokens) / self.refill_rate
                self._buckets[tenant_id] = (tokens, last_ts)
                return RateLimitResult(
                    allowed=False,
                    tenant_id=tenant_id,
                    remaining=int(tokens),
                    retry_after_seconds=round(retry_after, 3),
                )

            tokens -= cost
            self._buckets[tenant_id] = (tokens, last_ts)
            return RateLimitResult(
                allowed=True,
                tenant_id=tenant_id,
                remaining=int(tokens),
                retry_after_seconds=0.0,
            )


# Atomic single-roundtrip Redis Lua token bucket script.
_REDIS_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil or last_ts == nil then
    tokens = capacity
    last_ts = now
else
    local elapsed = math.max(0, now - last_ts)
    tokens = math.min(capacity, tokens + elapsed * refill_rate)
    last_ts = now
end

if tokens < cost then
    redis.call('HMSET', key, 'tokens', tokens, 'ts', last_ts)
    redis.call('EXPIRE', key, ttl)
    local retry_after = (cost - tokens) / refill_rate
    return {0, math.floor(tokens), tostring(retry_after)}
end

tokens = tokens - cost
redis.call('HMSET', key, 'tokens', tokens, 'ts', last_ts)
redis.call('EXPIRE', key, ttl)
return {1, math.floor(tokens), '0'}
"""


class RedisTokenBucketRateLimiter:
    """Distributed atomic token bucket backed by Redis Lua script.

    Accepts a sync `redis.Redis` client (or `redis_url` when `redis` is installed).
    Fail-open by default if Redis is transiently unreachable so cache/limiter
    blips never cause full outages.
    """

    def __init__(
        self,
        *,
        capacity: int = 20,
        refill_rate: float = 5.0,
        client: Any = None,
        redis_url: Optional[str] = None,
        key_prefix: str = "rl:tb",
        fail_open: bool = True,
    ):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be > 0")

        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.key_prefix = key_prefix
        self.fail_open = fail_open
        self._ttl_seconds = max(60, int((capacity / refill_rate) * 2) + 1)

        if client is not None:
            self._client = client
        elif redis_url is not None:
            import redis  # Optional dependency

            self._client = redis.from_url(redis_url, decode_responses=True)
        else:
            raise ValueError("Provide either `client` or `redis_url`.")

    def allow(self, tenant_id: str, cost: float = 1.0) -> RateLimitResult:
        key = f"{self.key_prefix}:{tenant_id}"
        now = time.time()
        try:
            res = self._client.eval(
                _REDIS_TOKEN_BUCKET_LUA,
                1,
                key,
                self.capacity,
                self.refill_rate,
                now,
                cost,
                self._ttl_seconds,
            )
            allowed = bool(int(res[0]))
            remaining = int(res[1])
            retry_after = round(float(res[2]), 3)
            return RateLimitResult(
                allowed=allowed,
                tenant_id=tenant_id,
                remaining=remaining,
                retry_after_seconds=retry_after,
            )
        except Exception:
            if self.fail_open:
                return RateLimitResult(
                    allowed=True,
                    tenant_id=tenant_id,
                    remaining=int(self.capacity),
                    retry_after_seconds=0.0,
                )
            raise
