"""Async concurrency, timeout, and bounded-retry primitives for I/O-bound agent workloads.

Why asyncio (and not multiprocessing) here:
- LLM API calls, database queries, and MCP tool calls are predominantly I/O-bound.
- Semaphores bound in-flight I/O so bursts (e.g., 100+ concurrent user requests)
  cannot exhaust rate limits, connection pools, or server memory.
- Per-call timeouts and bounded retries with exponential backoff + jitter prevent
  indefinite hangs and thundering-herd retries on transient failures.
- For future CPU-intensive tasks (e.g., PDF parsing, OCR, local embeddings),
  offload that specific work to a `concurrent.futures.ProcessPoolExecutor`.
"""

from __future__ import annotations

import asyncio
import atexit
import random
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Optional, TypeVar
from weakref import WeakKeyDictionary

from pydantic import BaseModel, Field, ValidationError

T = TypeVar("T")

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_ERROR_CODES = {
    "ThrottlingException",
    "Throttling",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ServiceUnavailable",
    "ModelTimeoutException",
    "InternalServerException",
    "RequestTimeout",
    "ProvisionedThroughputExceededException",
}


class AsyncExecutionConfig(BaseModel):
    """Tuning knobs for bounded concurrency, timeouts, and retries."""

    max_llm_concurrency: int = Field(default=10, ge=1)
    max_tool_concurrency: int = Field(default=20, ge=1)
    llm_timeout_seconds: float = Field(default=15.0, gt=0)
    tool_timeout_seconds: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    retry_base_delay_seconds: float = Field(default=0.25, ge=0)
    retry_max_delay_seconds: float = Field(default=2.0, ge=0)
    retry_jitter: float = Field(default=0.1, ge=0, le=1.0)


class LoopSafeSemaphore:
    """Provides one shared `asyncio.Semaphore` per running event loop.

    All concurrent tasks on the same server loop (e.g., FastAPI handling 100+
    concurrent requests) share the exact same semaphore instance, while reusing
    agents across distinct test event loops never raises cross-loop errors.
    """

    def __init__(
        self,
        limit: int,
        semaphore: Optional[asyncio.Semaphore] = None,
    ):
        if limit < 1:
            raise ValueError("Semaphore limit must be >= 1")
        self.limit = limit
        self._explicit = semaphore
        self._by_loop: WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = WeakKeyDictionary()

    def get(self) -> asyncio.Semaphore:
        if self._explicit is not None:
            return self._explicit
        loop = asyncio.get_running_loop()
        sem = self._by_loop.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self.limit)
            self._by_loop[loop] = sem
        return sem


class AsyncConcurrencyLimiter:
    """Shared semaphore pools for LLM API calls and MCP tool executions."""

    def __init__(
        self,
        config: Optional[AsyncExecutionConfig] = None,
        *,
        llm_semaphore: Optional[asyncio.Semaphore] = None,
        tool_semaphore: Optional[asyncio.Semaphore] = None,
    ):
        self.config = config or AsyncExecutionConfig()
        self._llm_sem = LoopSafeSemaphore(
            limit=self.config.max_llm_concurrency,
            semaphore=llm_semaphore,
        )
        self._tool_sem = LoopSafeSemaphore(
            limit=self.config.max_tool_concurrency,
            semaphore=tool_semaphore,
        )

    @property
    def llm_semaphore(self) -> asyncio.Semaphore:
        return self._llm_sem.get()

    @property
    def tool_semaphore(self) -> asyncio.Semaphore:
        return self._tool_sem.get()


def is_transient_error(exc: BaseException) -> bool:
    """Return True only for errors that are safe to retry with backoff."""
    if isinstance(
        exc,
        (
            asyncio.CancelledError,
            KeyboardInterrupt,
            SystemExit,
            ValueError,
            TypeError,
            KeyError,
            ValidationError,
        ),
    ):
        return False

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    # Support botocore ClientError and HTTP client exceptions without hard imports.
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error_code = response.get("Error", {}).get("Code")
        if error_code in _RETRYABLE_ERROR_CODES:
            return True
        status_code = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status_code in _RETRYABLE_STATUS_CODES:
            return True

    http_status = getattr(exc, "status_code", None)
    if http_status in _RETRYABLE_STATUS_CODES:
        return True

    return False


async def run_with_resilience(
    operation: Callable[[], Awaitable[T]],
    *,
    semaphore: asyncio.Semaphore,
    timeout_seconds: float,
    max_retries: int = 2,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 2.0,
    jitter: float = 0.1,
    retry_if: Callable[[BaseException], bool] = is_transient_error,
    metrics: Any = None,
    pool_name: str = "io",
) -> T:
    """Execute an async I/O operation with semaphore bounding, timeout, and retries.

    Design details:
    - The semaphore is acquired per attempt and released *before* backoff sleep,
      so retrying tasks never hog concurrency slots while waiting.
    - `asyncio.wait_for` runs *inside* the semaphore so queued requests do not
      burn their per-call timeout waiting for a slot (outer harness timeouts
      still bound end-to-end wait time).
    - `asyncio.CancelledError` is never swallowed or retried.
    """
    last_error: Optional[BaseException] = None

    for attempt in range(max_retries + 1):
        wait_start = time.perf_counter()
        try:
            async with semaphore:
                if metrics is not None:
                    metrics.record_queue_wait(
                        pool_name, (time.perf_counter() - wait_start) * 1000
                    )
                return await asyncio.wait_for(operation(), timeout=timeout_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_error = exc
            if metrics is not None:
                if isinstance(exc, TimeoutError):
                    metrics.record_timeout()
                else:
                    metrics.record_error()

            if attempt >= max_retries or not retry_if(exc):
                raise

            if metrics is not None:
                metrics.record_retry()

            delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            if jitter > 0 and delay > 0:
                delay += random.uniform(0.0, delay * jitter)
            if delay > 0:
                await asyncio.sleep(delay)

    assert last_error is not None
    raise last_error


_PROCESS_POOL_LOCK = threading.Lock()
_PROCESS_POOL: Optional[ProcessPoolExecutor] = None
_PROCESS_POOL_WORKERS: Optional[int] = None


def _get_process_pool(max_workers: Optional[int] = None) -> ProcessPoolExecutor:
    global _PROCESS_POOL, _PROCESS_POOL_WORKERS
    with _PROCESS_POOL_LOCK:
        if _PROCESS_POOL is None or (
            max_workers is not None and _PROCESS_POOL_WORKERS != max_workers
        ):
            if _PROCESS_POOL is not None:
                _PROCESS_POOL.shutdown(wait=False, cancel_futures=False)
            _PROCESS_POOL = ProcessPoolExecutor(max_workers=max_workers)
            _PROCESS_POOL_WORKERS = max_workers
        return _PROCESS_POOL


def shutdown_process_pool(wait: bool = True) -> None:
    """Cleanly terminate the shared CPU process pool."""
    global _PROCESS_POOL, _PROCESS_POOL_WORKERS
    with _PROCESS_POOL_LOCK:
        if _PROCESS_POOL is not None:
            _PROCESS_POOL.shutdown(wait=wait, cancel_futures=not wait)
            _PROCESS_POOL = None
            _PROCESS_POOL_WORKERS = None


atexit.register(shutdown_process_pool, False)


def _noop_warmup() -> bool:
    """Top-level picklable no-op to pre-spawn worker processes at startup."""
    return True


async def warmup_process_pool(
    max_workers: Optional[int] = None,
    timeout_seconds: float = 15.0,
) -> None:
    """Pre-warm the CPU process pool during app startup to avoid cold-spawn latency."""
    await run_cpu_bound(
        _noop_warmup,
        max_workers=max_workers,
        timeout_seconds=timeout_seconds,
    )


async def run_hedged_request(
    operation: Callable[[], Awaitable[T]],
    *,
    hedge_delay_seconds: float,
    timeout_seconds: float,
    semaphore: Optional[asyncio.Semaphore] = None,
    metrics: Any = None,
    pool_name: str = "llm_hedge",
) -> T:
    """Reduce p95/p99 tail latency for **idempotent read-only** calls via hedging.

    Launches the primary request; if it has not completed within `hedge_delay_seconds`,
    fires one backup attempt, returns the first successful result, and cancels the loser.
    Never use this for mutating/non-idempotent writes.
    """
    if hedge_delay_seconds <= 0:
        raise ValueError("hedge_delay_seconds must be > 0")

    async def _attempt() -> T:
        if semaphore is None:
            return await asyncio.wait_for(operation(), timeout=timeout_seconds)
        wait_start = time.perf_counter()
        async with semaphore:
            if metrics is not None:
                metrics.record_queue_wait(
                    pool_name, (time.perf_counter() - wait_start) * 1000
                )
            return await asyncio.wait_for(operation(), timeout=timeout_seconds)

    primary = asyncio.create_task(_attempt())
    done, _ = await asyncio.wait({primary}, timeout=hedge_delay_seconds)
    if primary in done:
        return primary.result()

    backup = asyncio.create_task(_attempt())
    pending: set[asyncio.Task[T]] = {primary, backup}
    first_error: Optional[BaseException] = None

    try:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is None:
                    result = task.result()
                    for remaining in pending:
                        remaining.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    return result
                if first_error is None:
                    first_error = exc
    except asyncio.CancelledError:
        primary.cancel()
        backup.cancel()
        await asyncio.gather(primary, backup, return_exceptions=True)
        raise

    assert first_error is not None
    raise first_error


async def run_cpu_bound(
    func: Callable[..., T],
    *args: Any,
    max_workers: Optional[int] = None,
    timeout_seconds: float = 30.0,
    **kwargs: Any,
) -> T:
    """Offload a CPU-intensive, top-level picklable callable to a ProcessPoolExecutor.

    Use this for heavy CPU tasks (e.g., PDF parsing, OCR, local embeddings) so
    the asyncio event loop stays responsive for concurrent I/O requests.
    Note: `func`, `args`, and `kwargs` must be picklable (required on Windows spawn).
    """
    loop = asyncio.get_running_loop()
    pool = _get_process_pool(max_workers=max_workers)
    target = partial(func, *args, **kwargs) if kwargs else partial(func, *args)
    return await asyncio.wait_for(
        loop.run_in_executor(pool, target),
        timeout=timeout_seconds,
    )
