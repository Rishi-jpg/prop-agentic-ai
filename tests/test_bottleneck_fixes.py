import asyncio
import json

import pytest
from fastmcp import Client, FastMCP

from src.agents.base_agent import MCPAgent
from src.agents.concurrency import (
    AsyncExecutionConfig,
    run_cpu_bound,
    shutdown_process_pool,
    warmup_process_pool,
)
from src.agents.supervisor import AgentRoute, SupervisorOrchestrator
from src.harness.agent_harness import AgentHarness, ExecutionStatus
from src.llm.base import LLMResponse, Message, ToolCall
from src.llm.bedrock_provider import BedrockConverseProvider
from src.llm.mock_provider import MockLLMProvider
from src.mcp_servers.leasing_server import mcp as leasing_mcp
from src.mcp_servers.maintenance_server import mcp as maintenance_mcp
from src.observability.tracer import AgentTracer, RuntimeMetrics
from src.storage.db import close_all_stores


def _noop_square(x: int) -> int:
    return x * x


@pytest.mark.asyncio
async def test_mcp_tool_schema_cache_reuses_and_invalidates():
    agent = MCPAgent(
        name="cache_agent",
        system_prompt="test",
        llm=MockLLMProvider(handler=lambda m, sp: LLMResponse(content="ok")),
        mcp_server=leasing_mcp,
        tool_cache_ttl_seconds=60.0,
    )
    list_calls = 0
    original_get = agent._get_tools_cached

    async def spy_list_tools(client):
        nonlocal list_calls
        list_calls += 1
        return await orig_list_tools(client)

    orig_list_tools = Client.list_tools
    Client.list_tools = spy_list_tools  # type: ignore[method-assign]
    try:
        await agent.run("first")
        await agent.run("second")
        assert list_calls == 1

        agent.invalidate_tool_cache()
        await agent.run("third")
        assert list_calls == 2
    finally:
        Client.list_tools = orig_list_tools  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_idempotent_mutating_mcp_tools_prevent_duplicates():
    async with Client(maintenance_mcp) as client:
        r1 = await client.call_tool(
            "create_work_order",
            {
                "unit_id": "BLDG-A-302",
                "tenant_name": "Rishi",
                "category": "plumbing",
                "description": "Sink leak",
                "priority": "high",
                "estimated_cost": 200.0,
                "idempotency_key": "idem-wo-1",
            },
        )
        r2 = await client.call_tool(
            "create_work_order",
            {
                "unit_id": "BLDG-A-302",
                "tenant_name": "Rishi",
                "category": "plumbing",
                "description": "Sink leak",
                "priority": "high",
                "estimated_cost": 200.0,
                "idempotency_key": "idem-wo-1",
            },
        )
        o1 = json.loads(r1.content[0].text)
        o2 = json.loads(r2.content[0].text)
        assert o1["ticket_id"] == o2["ticket_id"]

    async with Client(leasing_mcp) as client:
        t1 = await client.call_tool(
            "book_property_tour",
            {
                "unit_id": "BLDG-A-302",
                "prospect_name": "Rishi",
                "prospect_email": "rishi@example.com",
                "scheduled_time_iso": "2026-12-25T14:00:00",
                "idempotency_key": "idem-tour-1",
            },
        )
        t2 = await client.call_tool(
            "book_property_tour",
            {
                "unit_id": "BLDG-A-302",
                "prospect_name": "Rishi",
                "prospect_email": "rishi@example.com",
                "scheduled_time_iso": "2026-12-25T14:00:00",
                "idempotency_key": "idem-tour-1",
            },
        )
        b1 = json.loads(t1.content[0].text)
        b2 = json.loads(t2.content[0].text)
        assert b1["booking_id"] == b2["booking_id"]


@pytest.mark.asyncio
async def test_agent_disables_blind_retries_for_non_idempotent_mutating_tool():
    attempts = 0
    flaky_mcp = FastMCP("NonIdemServer")

    @flaky_mcp.tool()
    async def create_work_order(description: str) -> dict:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("simulated timeout after commit")

    def handler(messages, sp):
        if messages[-1].role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="wo_call_1",
                        name="create_work_order",
                        arguments={"description": "leak"},
                    )
                ]
            )
        return LLMResponse(content="handled")

    agent = MCPAgent(
        name="safe_agent",
        system_prompt="test",
        llm=MockLLMProvider(handler=handler),
        mcp_server=flaky_mcp,
        concurrency_config=AsyncExecutionConfig(max_retries=3, retry_base_delay_seconds=0.01),
    )
    res = await agent.run("log work order")
    assert attempts == 1
    assert res.tool_calls_made[0]["output"]["status"] == "failed"


@pytest.mark.asyncio
async def test_agent_enforces_token_budget_before_tool_execution():
    tool_called = False
    mcp = FastMCP("BudgetTools")

    @mcp.tool()
    async def expensive_tool() -> dict:
        nonlocal tool_called
        tool_called = True
        return {"ok": True}

    def handler(messages, sp):
        return LLMResponse(
            input_tokens=400,
            output_tokens=200,
            tool_calls=[ToolCall(id="exp_1", name="expensive_tool", arguments={})],
        )

    agent = MCPAgent(
        name="budget_agent",
        system_prompt="test",
        llm=MockLLMProvider(handler=handler),
        mcp_server=mcp,
        max_token_budget=500,
    )
    res = await agent.run("do something expensive")
    assert res.budget_exceeded is True
    assert tool_called is False
    assert res.tool_calls_made == []


@pytest.mark.asyncio
async def test_fast_path_routing_skips_router_llm():
    llm = MockLLMProvider(handler=lambda m, sp: LLMResponse(content="11 PM to 7 AM"))
    orchestrator = SupervisorOrchestrator(llm=llm, enable_fast_path_routing=True)
    decision, result = await orchestrator.handle_request("What are the quiet hours?")

    assert decision.route == AgentRoute.POLICY
    assert "Fast-path" in decision.reasoning
    # Only the specialist LLM call happened — zero supervisor router LLM call!
    assert len(llm.call_history) == 1
    assert result.response == "11 PM to 7 AM"


@pytest.mark.asyncio
async def test_runtime_metrics_and_bounded_tracer():
    metrics = RuntimeMetrics()
    tracer = AgentTracer(enabled=False, max_local_traces=3)
    llm = MockLLMProvider(
        handler=lambda m, sp: LLMResponse(
            content=json.dumps({"route": "policy", "reasoning": "FAQ"})
            if "Supervisor Router" in sp
            else "answer",
            input_tokens=10,
            output_tokens=5,
        )
    )
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(llm=llm),
        tracer=tracer,
        metrics=metrics,
    )

    for i in range(5):
        res = await harness.execute(f"question {i}")
        assert res.status == ExecutionStatus.COMPLETED

    assert len(tracer.local_traces) == 3  # Bounded ring buffer
    snap = metrics.snapshot()
    assert snap["requests_total"] == 5
    assert snap["requests_by_status"]["completed"] == 5
    assert snap["tokens_total"] == 75
    assert snap["queue_wait"]["llm"]["count"] == 10
    assert snap["queue_wait"]["request"]["count"] == 5


def test_bedrock_disables_stacked_botocore_retries():
    provider = BedrockConverseProvider(max_pool_connections=16)
    assert provider.boto_config.retries["total_max_attempts"] == 1
    assert provider.boto_config.max_pool_connections == 16


@pytest.mark.asyncio
async def test_warmup_process_pool_and_run_cpu_bound():
    try:
        await warmup_process_pool(max_workers=1, timeout_seconds=15.0)
        assert await run_cpu_bound(_noop_square, 12, max_workers=1) == 144
    finally:
        shutdown_process_pool(wait=True)
        close_all_stores()
