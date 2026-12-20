import asyncio
import json

import pytest
from fastmcp import Client

from src.agents.concurrency import run_cpu_bound, shutdown_process_pool
from src.agents.supervisor import SupervisorOrchestrator
from src.harness.agent_harness import AgentHarness, ExecutionStatus
from src.harness.rate_limiter import TenantRateLimiter
from src.llm.base import LLMResponse, Message, ToolCall
from src.llm.mock_provider import MockLLMProvider
from src.mcp_servers.leasing_server import mcp as leasing_mcp
from src.mcp_servers.maintenance_server import mcp as maintenance_mcp
from src.storage.db import ApprovalStatus, HITLApprovalQueue, SQLiteStore


def _sum_of_squares(n: int) -> int:
    """Top-level picklable CPU-bound helper for ProcessPoolExecutor testing."""
    return sum(i * i for i in range(n))


@pytest.mark.asyncio
async def test_mcp_servers_persist_to_sqlite_across_store_instances(isolated_sqlite_db):
    async with Client(leasing_mcp) as client:
        booking_res = await client.call_tool(
            "book_property_tour",
            {
                "unit_id": "BLDG-A-302",
                "prospect_name": "Rishi",
                "prospect_email": "rishi@example.com",
                "scheduled_time_iso": "2026-12-25T14:00:00",
            },
        )
        booking = json.loads(booking_res.content[0].text)
        assert booking["booking_id"].startswith("TOUR-")

    async with Client(maintenance_mcp) as client:
        wo_res = await client.call_tool(
            "create_work_order",
            {
                "unit_id": "BLDG-A-302",
                "tenant_name": "Rishi",
                "category": "plumbing",
                "description": "Burst pipe",
                "priority": "emergency",
                "estimated_cost": 800.0,
            },
        )
        order = json.loads(wo_res.content[0].text)
        assert order["ticket_id"].startswith("WO-")

    # Open a brand-new SQLiteStore pointing at the same file (simulates server restart)
    reopened = SQLiteStore(isolated_sqlite_db)
    assert reopened.get_unit("BLDG-A-302") is not None
    assert reopened.get_tour(booking["booking_id"]).prospect_name == "Rishi"
    assert reopened.get_work_order(order["ticket_id"]).requires_human_approval is True


@pytest.mark.asyncio
async def test_hitl_approval_queue_persists_and_prevents_double_decision(isolated_sqlite_db):
    def mock_handler(messages: list[Message], system_prompt: str) -> LLMResponse:
        if "Supervisor Router" in system_prompt:
            return LLMResponse(
                content=json.dumps({"route": "maintenance", "reasoning": "Emergency"})
            )
        if messages[-1].role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_hitl_db",
                        name="create_work_order",
                        arguments={
                            "unit_id": "BLDG-A-302",
                            "tenant_name": "Rishi",
                            "category": "plumbing",
                            "description": "Main pipe burst",
                            "priority": "emergency",
                            "estimated_cost": 950.0,
                        },
                    )
                ]
            )
        return LLMResponse(content="Work order logged and escalated.")

    queue = HITLApprovalQueue(SQLiteStore(isolated_sqlite_db))
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(llm=MockLLMProvider(handler=mock_handler)),
        hitl_queue=queue,
    )

    res = await harness.execute("Main pipe burst in BLDG-A-302!", tenant_id="tenant-alpha")
    assert res.status == ExecutionStatus.PENDING_APPROVAL
    approval_id = res.approval_payload["approval_id"]
    assert res.approval_payload["status"] == "pending"
    assert f"HITL_QUEUED:{approval_id}" in res.audit_events

    pending = queue.list_pending(tenant_id="tenant-alpha")
    assert len(pending) == 1
    assert pending[0].approval_id == approval_id

    approved = queue.decide(
        approval_id,
        ApprovalStatus.APPROVED,
        reviewer="ops-manager",
        note="Dispatch plumber immediately",
    )
    assert approved.status == ApprovalStatus.APPROVED
    assert approved.reviewer == "ops-manager"
    assert queue.list_pending(tenant_id="tenant-alpha") == []

    # Second concurrent/duplicate decision must fail atomically
    with pytest.raises(ValueError, match="already decided"):
        queue.decide(approval_id, ApprovalStatus.REJECTED, reviewer="other-manager")


@pytest.mark.asyncio
async def test_per_tenant_rate_limiter_isolates_tenants_and_blocks_in_harness():
    limiter = TenantRateLimiter(max_requests=2, window_seconds=0.2)
    llm = MockLLMProvider(
        handler=lambda msgs, sp: LLMResponse(
            content=json.dumps({"route": "policy", "reasoning": "FAQ"})
            if "Supervisor Router" in sp
            else "Quiet hours are 11 PM to 7 AM."
        )
    )
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(llm=llm),
        rate_limiter=limiter,
    )

    r1 = await harness.execute("Quiet hours?", tenant_id="tenant-a")
    r2 = await harness.execute("Pet fee?", tenant_id="tenant-a")
    r3 = await harness.execute("Late fee?", tenant_id="tenant-a")
    r_other = await harness.execute("Quiet hours?", tenant_id="tenant-b")

    assert r1.status == ExecutionStatus.COMPLETED
    assert r2.status == ExecutionStatus.COMPLETED
    assert r3.status == ExecutionStatus.RATE_LIMITED
    assert any("RATE_LIMITED:tenant-a" in e for e in r3.audit_events)
    # Tenant B is completely unaffected by Tenant A hitting its limit
    assert r_other.status == ExecutionStatus.COMPLETED
    # Rate-limited request never invoked the LLM
    assert len(llm.call_history) == 6

    # After window expires, Tenant A can send requests again
    await asyncio.sleep(0.22)
    r4 = await harness.execute("Deposit?", tenant_id="tenant-a")
    assert r4.status == ExecutionStatus.COMPLETED


@pytest.mark.asyncio
async def test_run_cpu_bound_offloads_to_process_pool():
    try:
        result = await run_cpu_bound(_sum_of_squares, 1000, max_workers=1, timeout_seconds=10.0)
        assert result == sum(i * i for i in range(1000))
    finally:
        shutdown_process_pool(wait=True)
