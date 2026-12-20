import asyncio
import json
import time
from typing import Any, Optional

import pytest
from fastmcp import FastMCP

from src.agents.base_agent import MCPAgent
from src.agents.concurrency import AsyncExecutionConfig, run_with_resilience
from src.agents.supervisor import SupervisorOrchestrator
from src.harness.agent_harness import AgentHarness, ExecutionStatus
from src.llm.base import LLMProvider, LLMResponse, Message, ToolCall


class TrackingAsyncLLM(LLMProvider):
    """Async mock LLM that tracks concurrency, supports delays, and injects failures."""

    def __init__(self, handler):
        self.handler = handler
        self.active = 0
        self.peak = 0
        self.calls = 0

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            return await self.handler(messages, system_prompt, tools)
        finally:
            self.active -= 1


@pytest.mark.asyncio
async def test_100_concurrent_requests_bounded_by_llm_semaphore():
    async def handler(messages, system_prompt, tools):
        await asyncio.sleep(0.015)
        if "Supervisor Router" in system_prompt:
            return LLMResponse(content=json.dumps({"route": "policy", "reasoning": "FAQ"}))
        return LLMResponse(content=f"ECHO:{messages[-1].content}")

    llm = TrackingAsyncLLM(handler)
    cfg = AsyncExecutionConfig(
        max_llm_concurrency=8,
        max_tool_concurrency=10,
        llm_timeout_seconds=2.0,
        max_retries=1,
    )
    orchestrator = SupervisorOrchestrator(llm=llm, concurrency_config=cfg)
    harness = AgentHarness(
        orchestrator=orchestrator,
        timeout_seconds=10.0,
        max_concurrent_requests=25,
    )

    # Launch 100 concurrent user requests against a single shared orchestrator & harness
    requests = [f"user-{i}: what are quiet hours?" for i in range(100)]
    results = await asyncio.gather(*(harness.execute(req) for req in requests))

    assert len(results) == 100
    assert all(r.status == ExecutionStatus.COMPLETED for r in results)
    assert llm.peak <= cfg.max_llm_concurrency
    assert llm.peak >= 2
    # Verify strict per-user response isolation (zero cross-user leakage)
    for req, res in zip(requests, results):
        assert res.response == f"ECHO:{req}"


@pytest.mark.asyncio
async def test_multiple_tool_calls_run_concurrently_and_preserve_order():
    tool_mcp = FastMCP("ConcurrencyTestTools")
    active = 0
    peak = 0

    @tool_mcp.tool()
    async def delayed_echo(label: str, delay: float) -> dict:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(delay)
            return {"label": label}
        finally:
            active -= 1

    async def handler(messages, system_prompt, tools):
        if messages[-1].role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="t1", name="delayed_echo", arguments={"label": "first", "delay": 0.12}),
                    ToolCall(id="t2", name="delayed_echo", arguments={"label": "second", "delay": 0.06}),
                    ToolCall(id="t3", name="delayed_echo", arguments={"label": "third", "delay": 0.02}),
                ]
            )
        tool_msgs = [m.tool_call_id for m in messages if m.role == "tool"]
        return LLMResponse(content=",".join(tool_msgs))

    cfg = AsyncExecutionConfig(
        max_llm_concurrency=2,
        max_tool_concurrency=2,
        tool_timeout_seconds=2.0,
        max_retries=0,
    )
    agent = MCPAgent(
        name="tool_agent",
        system_prompt="test",
        llm=TrackingAsyncLLM(handler),
        mcp_server=tool_mcp,
        concurrency_config=cfg,
    )

    start = time.perf_counter()
    res = await agent.run("Run all three tools")
    elapsed = time.perf_counter() - start

    assert res.response == "t1,t2,t3"
    assert [tc["output"]["label"] for tc in res.tool_calls_made] == ["first", "second", "third"]
    # Bounded by max_tool_concurrency=2, yet genuinely concurrent
    assert peak == 2
    assert elapsed < 0.19  # Sequential would take >= 0.20s


@pytest.mark.asyncio
async def test_bounded_retries_recover_from_transient_error():
    attempts = 0

    async def handler(messages, system_prompt, tools):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"Transient failure #{attempts}")
        return LLMResponse(content="recovered")

    cfg = AsyncExecutionConfig(
        max_retries=2,
        retry_base_delay_seconds=0.01,
        retry_max_delay_seconds=0.02,
        retry_jitter=0.0,
    )
    agent = MCPAgent(
        name="retry_agent",
        system_prompt="test",
        llm=TrackingAsyncLLM(handler),
        concurrency_config=cfg,
    )

    res = await agent.run("hello")
    assert res.response == "recovered"
    assert attempts == 3


@pytest.mark.asyncio
async def test_non_retryable_error_fails_fast():
    attempts = 0

    async def handler(messages, system_prompt, tools):
        nonlocal attempts
        attempts += 1
        raise ValueError("Bad request payload")

    cfg = AsyncExecutionConfig(max_retries=3, retry_base_delay_seconds=0.01)
    agent = MCPAgent(
        name="fail_fast_agent",
        system_prompt="test",
        llm=TrackingAsyncLLM(handler),
        concurrency_config=cfg,
    )

    with pytest.raises(ValueError, match="Bad request payload"):
        await agent.run("hello")
    assert attempts == 1


@pytest.mark.asyncio
async def test_llm_timeout_respects_max_retries():
    attempts = 0

    async def handler(messages, system_prompt, tools):
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(1.0)
        return LLMResponse(content="never")

    cfg = AsyncExecutionConfig(
        llm_timeout_seconds=0.05,
        max_retries=1,
        retry_base_delay_seconds=0.01,
        retry_jitter=0.0,
    )
    agent = MCPAgent(
        name="timeout_agent",
        system_prompt="test",
        llm=TrackingAsyncLLM(handler),
        concurrency_config=cfg,
    )

    with pytest.raises(TimeoutError):
        await agent.run("hello")
    assert attempts == 2


@pytest.mark.asyncio
async def test_tool_timeout_returns_structured_error_to_llm():
    slow_mcp = FastMCP("SlowToolServer")

    @slow_mcp.tool()
    async def hang_forever() -> dict:
        await asyncio.sleep(2.0)
        return {"ok": True}

    async def handler(messages, system_prompt, tools):
        if messages[-1].role == "user":
            return LLMResponse(
                tool_calls=[ToolCall(id="slow_1", name="hang_forever", arguments={})]
            )
        payload = json.loads(messages[-1].content)
        assert payload["status"] == "timeout"
        return LLMResponse(content="Tool timed out safely")

    cfg = AsyncExecutionConfig(
        tool_timeout_seconds=0.05,
        max_retries=0,
    )
    agent = MCPAgent(
        name="slow_tool_agent",
        system_prompt="test",
        llm=TrackingAsyncLLM(handler),
        mcp_server=slow_mcp,
        concurrency_config=cfg,
    )

    res = await agent.run("Call slow tool")
    assert res.response == "Tool timed out safely"
    assert res.tool_calls_made[0]["output"]["status"] == "timeout"


@pytest.mark.asyncio
async def test_semaphore_released_during_retry_backoff():
    sem = asyncio.Semaphore(1)
    events: list[str] = []
    flaky_calls = 0

    async def flaky_op():
        nonlocal flaky_calls
        flaky_calls += 1
        events.append(f"flaky_{flaky_calls}")
        if flaky_calls == 1:
            raise ConnectionError("retry me")
        return "flaky_ok"

    async def fast_op():
        await asyncio.sleep(0.01)
        events.append("fast_ran")
        return "fast_ok"

    flaky_task = asyncio.create_task(
        run_with_resilience(
            flaky_op,
            semaphore=sem,
            timeout_seconds=1.0,
            max_retries=1,
            base_delay_seconds=0.1,
            jitter=0.0,
        )
    )
    await asyncio.sleep(0.01)
    fast_task = asyncio.create_task(
        run_with_resilience(
            fast_op,
            semaphore=sem,
            timeout_seconds=1.0,
            max_retries=0,
        )
    )

    results = await asyncio.gather(flaky_task, fast_task)
    assert results == ["flaky_ok", "fast_ok"]
    # fast_op must execute while flaky_op is sleeping in backoff
    assert events == ["flaky_1", "fast_ran", "flaky_2"]


@pytest.mark.asyncio
async def test_history_is_never_mutated_across_concurrent_runs():
    shared_history = [Message(role="user", content="initial")]

    async def handler(messages, system_prompt, tools):
        await asyncio.sleep(0.01)
        assert len(messages) == 2
        return LLMResponse(content=messages[-1].content)

    agent = MCPAgent(name="iso_agent", system_prompt="test", llm=TrackingAsyncLLM(handler))
    results = await asyncio.gather(
        *(agent.run(f"req-{i}", history=shared_history) for i in range(20))
    )

    assert len(shared_history) == 1
    assert [r.response for r in results] == [f"req-{i}" for i in range(20)]


@pytest.mark.asyncio
async def test_harness_admission_semaphore_and_timeout():
    active = 0
    peak = 0

    async def handler(messages, system_prompt, tools):
        nonlocal active, peak
        if "Supervisor Router" in system_prompt:
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.03)
                return LLMResponse(content=json.dumps({"route": "policy", "reasoning": "FAQ"}))
            finally:
                active -= 1
        return LLMResponse(content="ok")

    orchestrator = SupervisorOrchestrator(llm=TrackingAsyncLLM(handler))
    harness = AgentHarness(
        orchestrator=orchestrator,
        max_concurrent_requests=4,
        timeout_seconds=5.0,
    )

    results = await asyncio.gather(*(harness.execute(f"q{i}") for i in range(16)))
    assert all(r.status == ExecutionStatus.COMPLETED for r in results)
    assert peak <= 4

    # Verify outer timeout still returns TIMEOUT even if an LLM call stalls
    async def hanging_handler(messages, system_prompt, tools):
        await asyncio.sleep(2.0)
        return LLMResponse(content="never")

    slow_harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(
            llm=TrackingAsyncLLM(hanging_handler),
            concurrency_config=AsyncExecutionConfig(llm_timeout_seconds=5.0, max_retries=0),
        ),
        timeout_seconds=0.05,
    )
    timeout_res = await slow_harness.execute("Are pets allowed?")
    assert timeout_res.status == ExecutionStatus.TIMEOUT
    assert any("CIRCUIT_BREAKER_TIMEOUT" in e for e in timeout_res.audit_events)
