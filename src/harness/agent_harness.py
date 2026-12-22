import asyncio
import time
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field

from src.agents.concurrency import LoopSafeSemaphore
from src.agents.supervisor import AgentRoute, SupervisorOrchestrator
from src.cache.redis_cache import ResponseCache
from src.harness.guardrails import check_input_guardrails, redact_output_pii
from src.harness.rate_limiter import RateLimiterProtocol
from src.llm.base import Message
from src.observability.hallucination import HallucinationMonitor, HallucinationReport
from src.observability.tracer import AgentTracer, RuntimeMetrics
from src.storage.db import HITLApprovalQueue

_NON_CACHEABLE_TOOLS = frozenset({"book_property_tour", "create_work_order"})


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
    retrieved_docs: list[dict[str, Any]] = Field(default_factory=list)
    hallucination_report: Optional[HallucinationReport] = None
    cache_hit: bool = False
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
        response_cache: Optional[ResponseCache] = None,
        cache_ttl_seconds: Optional[int] = None,
        hallucination_monitor: Optional[HallucinationMonitor] = None,
        latency_slo_ms: Optional[float] = None,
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
        self.response_cache = response_cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self.hallucination_monitor = hallucination_monitor
        self.latency_slo_ms = latency_slo_ms
        self.orchestrator.attach_metrics(self.metrics)

    def _record_trace(
        self,
        user_input: str,
        result: HarnessResponse,
        tenant_id: str = "default",
    ) -> HarnessResponse:
        """Record metrics, SLO breaches, and send execution metadata to tracer."""
        if self.latency_slo_ms is not None and result.latency_ms > self.latency_slo_ms:
            self.metrics.record_sla_breach()
            result.audit_events.append(
                f"SLA_BREACH:{result.latency_ms}ms>{self.latency_slo_ms}ms"
            )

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
                    "cache_hit": result.cache_hit,
                    "tool_calls": [tc["tool"] for tc in result.tool_calls_made],
                    "retrieved_doc_ids": [d.get("doc_id") for d in result.retrieved_docs],
                    "hallucination_risk": (
                        result.hallucination_report.hallucination_risk
                        if result.hallucination_report
                        else None
                    ),
                    "hallucination_flagged": (
                        result.hallucination_report.flagged
                        if result.hallucination_report
                        else False
                    ),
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

        # 0. Per-Tenant Rate Limit Gate (sliding window or token bucket)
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

        # 1.5 Tenant-Isolated Cache Lookup (only for single-turn requests without history)
        cache_eligible = self.response_cache is not None and not history
        if cache_eligible and self.response_cache is not None:
            cached_json = await self.response_cache.get(
                tenant_id=tenant_id,
                compliance_region=self.compliance_region,
                user_input=user_input,
            )
            if cached_json is not None:
                self.metrics.record_cache(hit=True)
                cached_resp = HarnessResponse.model_validate_json(cached_json)
                cached_resp.cache_hit = True
                cached_resp.total_tokens = 0
                cached_resp.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                cached_resp.audit_events = [*audit_events, "CACHE_HIT"]
                return self._record_trace(user_input, cached_resp, tenant_id=tenant_id)
            self.metrics.record_cache(hit=False)
            audit_events.append("CACHE_MISS")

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

        # 5.5 Hallucination / Groundedness Monitor
        hallucination_report: Optional[HallucinationReport] = None
        if self.hallucination_monitor is not None:
            specialist = self.orchestrator.agents.get(decision.route)
            extra_evidence = (
                [specialist.system_prompt]
                if (specialist is not None and specialist.mcp_server is None and not result.retrieved_docs)
                else None
            )
            hallucination_report = self.hallucination_monitor.evaluate(
                response=safe_response,
                tool_calls_made=result.tool_calls_made,
                retrieved_docs=result.retrieved_docs,
                extra_evidence=extra_evidence,
            )
            self.metrics.record_hallucination(
                risk=hallucination_report.hallucination_risk,
                flagged=hallucination_report.flagged,
            )
            if hallucination_report.flagged:
                audit_events.append(
                    f"HALLUCINATION_FLAGGED:risk={hallucination_report.hallucination_risk}"
                )

        status = (
            ExecutionStatus.PENDING_APPROVAL
            if approval_payload
            else ExecutionStatus.COMPLETED
        )

        response = HarnessResponse(
            status=status,
            response=safe_response,
            route=decision.route,
            agent_name=result.agent_name,
            requires_human_approval=approval_payload is not None,
            approval_payload=approval_payload,
            tool_calls_made=result.tool_calls_made,
            retrieved_docs=result.retrieved_docs,
            hallucination_report=hallucination_report,
            cache_hit=False,
            total_tokens=result.total_tokens,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            audit_events=audit_events,
        )

        # 5.75 Store safe, non-mutating, non-flagged responses in Redis / LRU cache
        used_mutating_tool = any(
            tc.get("tool") in _NON_CACHEABLE_TOOLS for tc in result.tool_calls_made
        )
        is_flagged = bool(hallucination_report and hallucination_report.flagged)
        if (
            cache_eligible
            and self.response_cache is not None
            and status == ExecutionStatus.COMPLETED
            and not used_mutating_tool
            and not is_flagged
        ):
            await self.response_cache.set(
                tenant_id=tenant_id,
                compliance_region=self.compliance_region,
                user_input=user_input,
                payload_json=response.model_dump_json(),
                ttl_seconds=self.cache_ttl_seconds,
            )

        return self._record_trace(user_input, response, tenant_id=tenant_id)
