import asyncio
import time
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field

from src.agents.concurrency import LoopSafeSemaphore
from src.agents.supervisor import AgentRoute, SupervisorOrchestrator
from src.harness.guardrails import check_input_guardrails, redact_output_pii
from src.harness.rate_limiter import RateLimiterProtocol
from src.llm.base import Message
from src.observability.tracer import AgentTracer, RuntimeMetrics
from src.storage.db import HITLApprovalQueue


class ExecutionStatus(str, Enum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    RATE_LIMITED = "rate_limited"
    PENDING_APPROVAL = "pending_approval"
    TIMEOUT = "timeout"


class HarnessResponse(BaseModel):
    status: ExecutionStatus
    response: str
    route: Optional[AgentRoute] = None
    agent_name: Optional[str] = None
    requires_human_approval: bool = False
    approval_payload: Optional[dict[str, Any]] = None
    tool_calls_made: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens: int = 0
    latency_ms: float = 0.0
    audit_events: list[str] = Field(default_factory=list)


class AgentHarness:
    """Deterministic production wrapper around the Multi-Agent Orchestrator."""

    def __init__(
        self,
        orchestrator: SupervisorOrchestrator,
        compliance_region: str = "IN",
        timeout_seconds: float = 20.0,
        max_token_budget: int = 8000,
        tracer: Optional[AgentTracer] = None,
        max_concurrent_requests: int = 50,
        request_semaphore: Optional[asyncio.Semaphore] = None,
        rate_limiter: Optional[RateLimiterProtocol] = None,
        hitl_queue: Optional[HITLApprovalQueue] = None,
        metrics: Optional[RuntimeMetrics] = None,
    ):
        self.orchestrator = orchestrator
        self.compliance_region = compliance_region
        self.timeout_seconds = timeout_seconds
        self.max_token_budget = max_token_budget
        self.tracer = tracer
        self.max_concurrent_requests = max_concurrent_requests
        self._request_sem = LoopSafeSemaphore(
            limit=max_concurrent_requests,
            semaphore=request_semaphore,
        )
        self.rate_limiter = rate_limiter
        self.hitl_queue = hitl_queue or HITLApprovalQueue()
        self.metrics = metrics or RuntimeMetrics()
        self.orchestrator.attach_metrics(self.metrics)

    def _record_trace(
        self,
        user_input: str,
        result: HarnessResponse,
        tenant_id: str = "default",
    ) -> HarnessResponse:
        """Record metrics and send execution metadata to tracer if configured."""
        self.metrics.record_request(
            status=result.status.value,
            latency_ms=result.latency_ms,
            total_tokens=result.total_tokens,
        )
        if self.tracer:
            self.tracer.log_execution(
                name="property_agent_execution",
                user_input=user_input,
                response=result.response,
                metadata={
                    "tenant_id": tenant_id,
                    "status": result.status.value,
                    "route": result.route.value if result.route else None,
                    "agent_name": result.agent_name,
                    "requires_human_approval": result.requires_human_approval,
                    "tool_calls": [tc["tool"] for tc in result.tool_calls_made],
                    "total_tokens": result.total_tokens,
                    "latency_ms": result.latency_ms,
                    "audit_events": result.audit_events,
                },
            )
        return result

    async def execute(
        self,
        user_input: str,
        history: Optional[list[Message]] = None,
        tenant_id: str = "default",
    ) -> HarnessResponse:
        start = time.perf_counter()
        audit_events: list[str] = []

        # 0. Per-Tenant Rate Limit Gate
        if self.rate_limiter is not None:
            rate = self.rate_limiter.allow(tenant_id)
            if not rate.allowed:
                audit_events.append(
                    f"RATE_LIMITED:{tenant_id}:retry_after={rate.retry_after_seconds}s"
                )
                return self._record_trace(
                    user_input,
                    HarnessResponse(
                        status=ExecutionStatus.RATE_LIMITED,
                        response=(
                            f"Too many requests for tenant '{tenant_id}'. "
                            f"Please retry in {rate.retry_after_seconds}s."
                        ),
                        latency_ms=round((time.perf_counter() - start) * 1000, 2),
                        audit_events=audit_events,
                    ),
                    tenant_id=tenant_id,
                )

        # 1. Input Guardrail Gate
        guard = check_input_guardrails(user_input, compliance_region=self.compliance_region)
        if not guard.allowed:
            audit_events.append(f"INPUT_BLOCKED: {guard.reason}")
            return self._record_trace(
                user_input,
                HarnessResponse(
                    status=ExecutionStatus.BLOCKED,
                    response=f"I cannot process this request. ({guard.reason})",
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                    audit_events=audit_events,
                ),
                tenant_id=tenant_id,
            )
        audit_events.append("INPUT_GUARDRAIL_PASSED")

        # 2. Execute Orchestrator with Admission Semaphore + Timeout Circuit Breaker
        async def _bounded_handle():
            wait_start = time.perf_counter()
            async with self._request_sem.get():
                self.metrics.record_queue_wait(
                    "request", (time.perf_counter() - wait_start) * 1000
                )
                return await self.orchestrator.handle_request(
                    user_input=user_input,
                    history=history,
                    max_token_budget=self.max_token_budget,
                )

        try:
            decision, result = await asyncio.wait_for(
                _bounded_handle(),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            audit_events.append(f"CIRCUIT_BREAKER_TIMEOUT: >{self.timeout_seconds}s")
            return self._record_trace(
                user_input,
                HarnessResponse(
                    status=ExecutionStatus.TIMEOUT,
                    response="The request took too long to process. Please try again or contact support.",
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                    audit_events=audit_events,
                ),
                tenant_id=tenant_id,
            )

        audit_events.append(f"ROUTED_TO:{decision.route.value}")

        # 3. Token Budget Audit
        if result.total_tokens > self.max_token_budget:
            audit_events.append(
                f"TOKEN_BUDGET_EXCEEDED:{result.total_tokens}/{self.max_token_budget}"
            )

        # 4. Deterministic HITL Approval Gate (inspects MCP tool outputs & persists to queue)
        approval_payload = None
        for tc in result.tool_calls_made:
            output = tc.get("output")
            if isinstance(output, dict) and output.get("requires_human_approval") is True:
                ticket_id = output.get("ticket_id") or "UNKNOWN"
                estimated_cost = float(output.get("estimated_cost") or 0.0)
                priority = str(output.get("priority") or "high")
                record = await asyncio.to_thread(
                    self.hitl_queue.enqueue,
                    ticket_id=ticket_id,
                    tool=tc["tool"],
                    estimated_cost=estimated_cost,
                    priority=priority,
                    tenant_id=tenant_id,
                )
                approval_payload = {
                    "approval_id": record.approval_id,
                    "tool": tc["tool"],
                    "ticket_id": ticket_id,
                    "estimated_cost": estimated_cost,
                    "priority": priority,
                    "status": record.status.value,
                }
                audit_events.append(f"HITL_TRIGGERED:{ticket_id}")
                audit_events.append(f"HITL_QUEUED:{record.approval_id}")
                break

        # 5. Output PII Redaction
        safe_response = redact_output_pii(result.response)
        if safe_response != result.response:
            audit_events.append("OUTPUT_PII_REDACTED")

        status = (
            ExecutionStatus.PENDING_APPROVAL
            if approval_payload
            else ExecutionStatus.COMPLETED
        )

        return self._record_trace(
            user_input,
            HarnessResponse(
                status=status,
                response=safe_response,
                route=decision.route,
                agent_name=result.agent_name,
                requires_human_approval=approval_payload is not None,
                approval_payload=approval_payload,
                tool_calls_made=result.tool_calls_made,
                total_tokens=result.total_tokens,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                audit_events=audit_events,
            ),
            tenant_id=tenant_id,
        )