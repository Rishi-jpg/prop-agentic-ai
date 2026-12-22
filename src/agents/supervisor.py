import json
import re
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field, ValidationError

from src.agents.base_agent import AgentResult, MCPAgent
from src.agents.concurrency import (
    AsyncConcurrencyLimiter,
    AsyncExecutionConfig,
    run_hedged_request,
    run_with_resilience,
)
from src.agents.specialists import (
    create_leasing_agent,
    create_maintenance_agent,
    create_policy_agent,
)
from src.llm.base import LLMProvider, Message
from src.rag.hybrid_rag import HybridRAG

class AgentRoute(str, Enum):
    LEASING = "leasing"
    MAINTENANCE = "maintenance"
    POLICY = "policy"

class RouteDecision(BaseModel):
    route: AgentRoute = Field(..., description="Target specialist agent")
    reasoning: str = Field(..., description="Brief explanation for routing choice")


SUPERVISOR_PROMPT = """You are the Supervisor Router for DLF Rose Property Management.
Classify the user's request and respond ONLY with valid JSON matching this schema:
{"route": "leasing" | "maintenance" | "policy", "reasoning": "<short reason>"}

Routing Rules:
- "leasing": Searching apartments, rent prices, pet/couple-friendly units, income qualification, booking tours.
- "maintenance": Broken appliances, leaks, HVAC, plumbing, electrical issues, work order status.
- "policy": Lease terms, security deposits, late fees, pet fees, quiet hours.
"""


_FAST_ROUTE_PATTERNS: tuple[tuple[AgentRoute, re.Pattern[str]], ...] = (
    (
        AgentRoute.MAINTENANCE,
        re.compile(r"\b(burst pipe|water leak|broken|hvac|plumbing|electrical|work order|ac not working|no heat)\b"),
    ),
    (
        AgentRoute.POLICY,
        re.compile(r"\b(quiet hours|late fee|security deposit|pet fee|pet policy|lease term|rent due date)\b"),
    ),
    (
        AgentRoute.LEASING,
        re.compile(r"\b(book(?: a)? tour|available units?|income qualification|3x rent)\b"),
    ),
)


class SupervisorOrchestrator:
    """Routes incoming requests to specialized MCP agents with shared concurrency limits."""

    def __init__(
        self,
        llm: LLMProvider,
        concurrency_config: Optional[AsyncExecutionConfig] = None,
        limiter: Optional[AsyncConcurrencyLimiter] = None,
        enable_fast_path_routing: bool = False,
        metrics: Any = None,
        rag: Optional[HybridRAG] = None,
        route_hedge_delay_seconds: Optional[float] = None,
    ):
        self.llm = llm
        self.limiter = limiter or AsyncConcurrencyLimiter(config=concurrency_config)
        self.concurrency_config = self.limiter.config
        self.enable_fast_path_routing = enable_fast_path_routing
        self.metrics = metrics
        self.route_hedge_delay_seconds = route_hedge_delay_seconds
        self.agents: dict[AgentRoute, MCPAgent] = {
            AgentRoute.LEASING: create_leasing_agent(llm, limiter=self.limiter, metrics=metrics),
            AgentRoute.MAINTENANCE: create_maintenance_agent(llm, limiter=self.limiter, metrics=metrics),
            AgentRoute.POLICY: create_policy_agent(llm, limiter=self.limiter, metrics=metrics, rag=rag),
        }

    def attach_metrics(self, metrics: Any) -> None:
        """Attach a shared RuntimeMetrics collector to the router and all specialists."""
        self.metrics = metrics
        for agent in self.agents.values():
            agent.metrics = metrics

    def _try_fast_route(self, user_input: str) -> Optional[RouteDecision]:
        """Deterministic zero-LLM-call route match for unambiguous intents."""
        lowered = user_input.lower()
        matches = [
            route for route, pattern in _FAST_ROUTE_PATTERNS if pattern.search(lowered)
        ]
        # Only fast-route when exactly one domain matches unambiguously.
        if len(matches) == 1:
            return RouteDecision(
                route=matches[0],
                reasoning="Fast-path deterministic intent match",
            )
        return None

    async def route(self, user_input: str) -> RouteDecision:
        if self.enable_fast_path_routing:
            fast = self._try_fast_route(user_input)
            if fast is not None:
                return fast

        cfg = self.concurrency_config

        def _invoke_router():
            return self.llm.generate(
                messages=[Message(role="user", content=user_input)],
                system_prompt=SUPERVISOR_PROMPT,
                temperature=0.0,
            )

        if self.route_hedge_delay_seconds is not None:
            resp = await run_hedged_request(
                _invoke_router,
                hedge_delay_seconds=self.route_hedge_delay_seconds,
                timeout_seconds=cfg.llm_timeout_seconds,
                semaphore=self.limiter.llm_semaphore,
                metrics=self.metrics,
                pool_name="llm",
            )
        else:
            resp = await run_with_resilience(
                _invoke_router,
                semaphore=self.limiter.llm_semaphore,
                timeout_seconds=cfg.llm_timeout_seconds,
                max_retries=cfg.max_retries,
                base_delay_seconds=cfg.retry_base_delay_seconds,
                max_delay_seconds=cfg.retry_max_delay_seconds,
                jitter=cfg.retry_jitter,
                metrics=self.metrics,
                pool_name="llm",
            )
        try:
            data = json.loads(resp.content)
            return RouteDecision(**data)
        except (json.JSONDecodeError, ValidationError):
            # Safe fallback to policy agent if routing JSON is malformed
            return RouteDecision(route=AgentRoute.POLICY, reasoning="Fallback due to invalid router JSON")

    async def handle_request(
        self,
        user_input: str,
        history: Optional[list[Message]] = None,
        max_token_budget: Optional[int] = None,
    ) -> tuple[RouteDecision, AgentResult]:
        decision = await self.route(user_input)
        specialist = self.agents[decision.route]
        result = await specialist.run(
            user_input=user_input,
            history=history,
            max_token_budget=max_token_budget,
        )
        return decision, result