"""Observability: non-blocking tracing (bounded buffer + async Langfuse exporter) and runtime metrics."""

from __future__ import annotations

import atexit
import os
import queue
import threading
from collections import Counter, deque
from typing import Any, Optional

from pydantic import BaseModel, Field

try:
    from langfuse import Langfuse
except ImportError:
    Langfuse = None


class TraceRecord(BaseModel):
    name: str
    input: str
    output: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 3)


class RuntimeMetrics:
    """Lightweight, thread-safe in-process metrics (Prometheus/OTel-ready shape).

    Tracks semaphore queue wait time, retries, timeouts, errors, tokens, and
    request status counts using bounded rolling windows (zero unbounded growth).
    """

    def __init__(self, max_samples: int = 2000):
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_by_status: Counter[str] = Counter()
        self.tokens_total = 0
        self.retries_total = 0
        self.timeouts_total = 0
        self.errors_total = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.sla_breaches_total = 0
        self.hallucination_flagged_total = 0
        self._hallucination_risks: deque[float] = deque(maxlen=max_samples)
        self._queue_wait_ms: dict[str, deque[float]] = {
            "llm": deque(maxlen=max_samples),
            "tool": deque(maxlen=max_samples),
            "request": deque(maxlen=max_samples),
        }
        self._latency_ms: deque[float] = deque(maxlen=max_samples)

    def record_queue_wait(self, pool: str, wait_ms: float) -> None:
        with self._lock:
            buf = self._queue_wait_ms.setdefault(pool, deque(maxlen=2000))
            buf.append(wait_ms)

    def record_retry(self, count: int = 1) -> None:
        with self._lock:
            self.retries_total += count

    def record_timeout(self, count: int = 1) -> None:
        with self._lock:
            self.timeouts_total += count

    def record_error(self, count: int = 1) -> None:
        with self._lock:
            self.errors_total += count

    def record_cache(self, hit: bool) -> None:
        with self._lock:
            if hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1

    def record_sla_breach(self, count: int = 1) -> None:
        with self._lock:
            self.sla_breaches_total += count

    def record_hallucination(self, risk: float, flagged: bool) -> None:
        with self._lock:
            self._hallucination_risks.append(risk)
            if flagged:
                self.hallucination_flagged_total += 1

    def record_request(self, status: str, latency_ms: float, total_tokens: int) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_by_status[status] += 1
            self.tokens_total += total_tokens
            self._latency_ms.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = list(self._latency_ms)
            risks = list(self._hallucination_risks)
            total_cache = self.cache_hits + self.cache_misses
            waits = {
                pool: {
                    "p50_ms": _percentile(list(buf), 50),
                    "p95_ms": _percentile(list(buf), 95),
                    "count": len(buf),
                }
                for pool, buf in self._queue_wait_ms.items()
            }
            return {
                "requests_total": self.requests_total,
                "requests_by_status": dict(self.requests_by_status),
                "tokens_total": self.tokens_total,
                "retries_total": self.retries_total,
                "timeouts_total": self.timeouts_total,
                "errors_total": self.errors_total,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_hit_rate": round(self.cache_hits / total_cache, 4) if total_cache else 0.0,
                "sla_breaches_total": self.sla_breaches_total,
                "hallucination_flagged_total": self.hallucination_flagged_total,
                "hallucination_risk_avg": round(sum(risks) / len(risks), 4) if risks else 0.0,
                "hallucination_risk_p95": _percentile(risks, 95),
                "latency_p50_ms": _percentile(lat, 50),
                "latency_p95_ms": _percentile(lat, 95),
                "latency_p99_ms": _percentile(lat, 99),
                "queue_wait": waits,
            }


class AgentTracer:
    """Observability wrapper with bounded local ring buffer and async Langfuse export.

    - `local_traces` is a bounded `deque(maxlen=max_local_traces)` to prevent memory leaks.
    - When Langfuse is enabled, traces are queued to a daemon background thread so
      network calls and `flush()` never block the asyncio event loop.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        max_local_traces: int = 1000,
        export_queue_size: int = 1000,
    ):
        has_keys = bool(
            os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
        )
        self.enabled = has_keys if enabled is None else (enabled and has_keys)
        self.client = Langfuse() if (self.enabled and Langfuse is not None) else None
        self.local_traces: deque[TraceRecord] = deque(maxlen=max_local_traces)
        self.dropped_exports = 0

        self._export_queue: Optional[queue.Queue[Optional[TraceRecord]]] = None
        self._worker: Optional[threading.Thread] = None
        if self.client is not None:
            self._export_queue = queue.Queue(maxsize=export_queue_size)
            self._worker = threading.Thread(
                target=self._export_loop,
                name="langfuse-trace-exporter",
                daemon=True,
            )
            self._worker.start()
            atexit.register(self.close)

    def _export_loop(self) -> None:
        assert self._export_queue is not None and self.client is not None
        while True:
            item = self._export_queue.get()
            try:
                if item is None:
                    self.client.flush()
                    return
                trace = self.client.trace(
                    name=item.name,
                    input=item.input,
                    output=item.output,
                    metadata=item.metadata,
                )
                for score_name, value in item.scores.items():
                    trace.score(name=score_name, value=value)
            except Exception:
                # Never crash the exporter thread or impact serving requests.
                pass
            finally:
                self._export_queue.task_done()

    def log_execution(
        self,
        name: str,
        user_input: str,
        response: str,
        metadata: dict[str, Any],
        scores: Optional[dict[str, float]] = None,
    ) -> TraceRecord:
        record = TraceRecord(
            name=name,
            input=user_input,
            output=response,
            metadata=metadata,
            scores=scores or {},
        )
        self.local_traces.append(record)

        if self._export_queue is not None:
            try:
                self._export_queue.put_nowait(record)
            except queue.Full:
                self.dropped_exports += 1

        return record

    def flush(self, timeout: float = 5.0) -> None:
        if self.client is not None and self._export_queue is not None:
            self._export_queue.join()
            self.client.flush()

    def close(self) -> None:
        if self._export_queue is not None and self._worker is not None:
            if self._worker.is_alive():
                try:
                    self._export_queue.put_nowait(None)
                except queue.Full:
                    pass
                self._worker.join(timeout=2.0)
            self._worker = None
            self._export_queue = None
