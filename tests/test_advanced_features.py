import asyncio
import json
from typing import Any, Optional

import pytest

from src.agents.concurrency import run_hedged_request
from src.agents.specialists import create_policy_agent
from src.agents.supervisor import SupervisorOrchestrator
from src.cache.redis_cache import InMemoryTTLCache, RedisCache, ResponseCache
from src.harness.agent_harness import AgentHarness, ExecutionStatus
from src.harness.rate_limiter import (
    RedisTokenBucketRateLimiter,
    TokenBucketRateLimiter,
)
from src.llm.base import LLMProvider, LLMResponse, Message, ToolCall
from src.llm.mock_provider import MockLLMProvider
from src.observability.hallucination import HallucinationMonitor
from src.observability.tracer import RuntimeMetrics
from src.rag.hybrid_rag import HybridRAG, chunk_document, create_default_policy_rag


# --- 1. Token Bucket Rate Limiting ---


@pytest.mark.asyncio
async def test_token_bucket_burst_refill_cost_and_isolation():
    tb = TokenBucketRateLimiter(capacity=3, refill_rate=10.0)

    assert tb.allow("t1").allowed is True
    assert tb.allow("t1", cost=2.0).allowed is True
    blocked = tb.allow("t1")
    assert blocked.allowed is False
    assert blocked.retry_after_seconds > 0

    # Other tenant is unaffected
    assert tb.allow("t2").allowed is True

    # Wait for refill (~1.5 tokens at 10 tokens/sec)
    await asyncio.sleep(0.16)
    assert tb.allow("t1").allowed is True


def test_redis_token_bucket_lua_and_fail_open():
    class FakeSyncRedis:
        def __init__(self, fail: bool = False):
            self.fail = fail
            self.calls = 0

        def eval(self, script, numkeys, *args):
            self.calls += 1
            if self.fail:
                raise ConnectionError("redis down")
            return [1, 4, "0"] if self.calls == 1 else [0, 0, "0.2"]

    fake = FakeSyncRedis()
    limiter = RedisTokenBucketRateLimiter(capacity=5, refill_rate=5.0, client=fake)
    assert limiter.allow("tenant-1").allowed is True
    res2 = limiter.allow("tenant-1")
    assert res2.allowed is False
    assert res2.retry_after_seconds == 0.2

    # Fail-open when Redis is unreachable
    broken = RedisTokenBucketRateLimiter(
        capacity=5, refill_rate=5.0, client=FakeSyncRedis(fail=True), fail_open=True
    )
    assert broken.allow("tenant-1").allowed is True


# --- 2. p95 Tail Latency Hedging & SLO Tracking ---


@pytest.mark.asyncio
async def test_hedged_request_cuts_tail_latency_and_cancels_slow_primary():
    call_count = 0
    primary_cancelled = False

    async def flaky_latency_op():
        nonlocal call_count, primary_cancelled
        call_count += 1
        my_id = call_count
        if my_id == 1:
            try:
                await asyncio.sleep(2.0)
                return "slow"
            except asyncio.CancelledError:
                primary_cancelled = True
                raise
        await asyncio.sleep(0.01)
        return "fast_backup"

    result = await run_hedged_request(
        flaky_latency_op,
        hedge_delay_seconds=0.05,
        timeout_seconds=1.0,
    )
    assert result == "fast_backup"
    assert call_count == 2
    assert primary_cancelled is True


@pytest.mark.asyncio
async def test_harness_records_latency_slo_breach_and_p99():
    class SlowLLM(LLMProvider):
        async def generate(
            self,
            messages: list[Message],
            system_prompt: str,
            tools: Optional[list[dict[str, Any]]] = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            await asyncio.sleep(0.04)
            if "Supervisor Router" in system_prompt:
                return LLMResponse(content=json.dumps({"route": "policy", "reasoning": "FAQ"}))
            return LLMResponse(content="Quiet hours are 11:00 PM to 7:00 AM.")

    metrics = RuntimeMetrics()
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(llm=SlowLLM(), enable_fast_path_routing=True),
        metrics=metrics,
        latency_slo_ms=10.0,
    )
    res = await harness.execute("What are quiet hours?")
    assert res.status == ExecutionStatus.COMPLETED
    assert any(e.startswith("SLA_BREACH:") for e in res.audit_events)
    snap = metrics.snapshot()
    assert snap["sla_breaches_total"] == 1
    assert snap["latency_p99_ms"] > 10.0


# --- 3. Redis Caching & Tenant-Isolated Response Cache ---


@pytest.mark.asyncio
async def test_in_memory_ttl_and_lru_eviction():
    cache = InMemoryTTLCache(max_entries=2)
    await cache.set("k1", "v1", ttl_seconds=10)
    await cache.set("k2", "v2", ttl_seconds=10)
    # Touch k1 so k2 becomes least-recently-used
    assert await cache.get("k1") == "v1"
    await cache.set("k3", "v3", ttl_seconds=10)
    assert await cache.get("k2") is None
    assert await cache.get("k1") == "v1"
    assert await cache.get("k3") == "v3"


@pytest.mark.asyncio
async def test_redis_cache_adapter_prefix_and_fail_open():
    class FakeAsyncRedis:
        def __init__(self, fail: bool = False):
            self.fail = fail
            self.data: dict[str, tuple[str, int]] = {}

        async def get(self, key: str):
            if self.fail:
                raise ConnectionError("redis down")
            item = self.data.get(key)
            return item[0] if item else None

        async def set(self, key: str, value: str, ex: int):
            if self.fail:
                raise ConnectionError("redis down")
            self.data[key] = (value, ex)

        async def delete(self, *keys: str):
            for k in keys:
                self.data.pop(k, None)

        async def scan(self, cursor=0, match="*", count=200):
            return 0, list(self.data.keys())

    fake = FakeAsyncRedis()
    rc = RedisCache(client=fake, key_prefix="test")
    await rc.set("abc", "hello", ttl_seconds=60)
    assert "test:abc" in fake.data
    assert fake.data["test:abc"][1] == 60
    assert await rc.get("abc") == "hello"
    await rc.delete("abc")
    assert await rc.get("abc") is None

    broken = RedisCache(client=FakeAsyncRedis(fail=True), key_prefix="test")
    assert await broken.get("abc") is None
    assert broken.errors == 1


@pytest.mark.asyncio
async def test_harness_response_cache_hits_and_isolates_tenants():
    calls = 0

    def handler(messages, sp):
        nonlocal calls
        calls += 1
        if "Supervisor Router" in sp:
            return LLMResponse(content=json.dumps({"route": "policy", "reasoning": "FAQ"}))
        return LLMResponse(content="Quiet hours are 11:00 PM to 7:00 AM daily.")

    cache = ResponseCache(backend=InMemoryTTLCache(), default_ttl_seconds=60)
    metrics = RuntimeMetrics()
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(
            llm=MockLLMProvider(handler=handler),
            enable_fast_path_routing=True,
        ),
        response_cache=cache,
        metrics=metrics,
    )

    r1 = await harness.execute("What are quiet hours?", tenant_id="tenant-a")
    r2 = await harness.execute("  what are   quiet hours? ", tenant_id="tenant-a")
    r3 = await harness.execute("What are quiet hours?", tenant_id="tenant-b")

    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert r2.total_tokens == 0
    assert "CACHE_HIT" in r2.audit_events
    # Different tenant MUST miss cache (no cross-tenant leakage)
    assert r3.cache_hit is False
    assert calls == 2  # fast-path policy agent called once for tenant-a and once for tenant-b
    assert metrics.snapshot()["cache_hit_rate"] == pytest.approx(1 / 3, abs=0.01)


@pytest.mark.asyncio
async def test_harness_never_caches_mutating_tools():
    calls = 0

    def handler(messages, sp):
        nonlocal calls
        calls += 1
        if messages[-1].role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"wo_{calls}",
                        name="create_work_order",
                        arguments={
                            "unit_id": "BLDG-A-302",
                            "tenant_name": "Rishi",
                            "category": "plumbing",
                            "description": "Minor drip",
                            "priority": "low",
                            "estimated_cost": 100.0,
                        },
                    )
                ]
            )
        return LLMResponse(content="Work order logged.")

    cache = ResponseCache(backend=InMemoryTTLCache(), default_ttl_seconds=60)
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(
            llm=MockLLMProvider(handler=handler),
            enable_fast_path_routing=True,
        ),
        response_cache=cache,
    )

    r1 = await harness.execute("Please log a work order for plumbing leak", tenant_id="t1")
    r2 = await harness.execute("Please log a work order for plumbing leak", tenant_id="t1")
    assert r1.cache_hit is False
    assert r2.cache_hit is False
    assert r1.tool_calls_made[0]["output"]["ticket_id"] != r2.tool_calls_made[0]["output"]["ticket_id"]


# --- 4. Hallucination Monitor ---


def test_hallucination_monitor_catches_fabricated_ids_and_amounts():
    flagged_events = []
    monitor = HallucinationMonitor(
        risk_threshold=0.4,
        on_flag=lambda rep: flagged_events.append(rep),
    )

    evidence_tools = [
        {
            "tool": "search_available_units",
            "output": [{"unit_id": "BLDG-A-302", "monthly_rent": 2450.0, "pet_friendly": True}],
        }
    ]
    good = monitor.evaluate(
        response="Unit BLDG-A-302 is available for $2,450 per month and is pet-friendly.",
        tool_calls_made=evidence_tools,
    )
    assert good.flagged is False
    assert good.hallucination_risk < 0.4

    bad = monitor.evaluate(
        response="Unit BLDG-Z-999 is available for $9,999 per month with free parking.",
        tool_calls_made=evidence_tools,
    )
    assert bad.flagged is True
    assert "ID:BLDG-Z-999" in bad.unsupported_claims
    assert "AMOUNT:$9,999" in bad.unsupported_claims
    assert len(flagged_events) == 1


@pytest.mark.asyncio
async def test_harness_flags_hallucination_and_skips_caching():
    def bad_handler(messages, sp):
        return LLMResponse(
            content="Unit BLDG-FAKE-777 has a pet fee of Rs 99999 per month."
        )

    cache = ResponseCache(backend=InMemoryTTLCache(), default_ttl_seconds=60)
    metrics = RuntimeMetrics()
    harness = AgentHarness(
        orchestrator=SupervisorOrchestrator(
            llm=MockLLMProvider(handler=bad_handler),
            enable_fast_path_routing=True,
        ),
        response_cache=cache,
        hallucination_monitor=HallucinationMonitor(risk_threshold=0.4),
        metrics=metrics,
    )

    res = await harness.execute("What is the pet policy fee?", tenant_id="t1")
    assert res.hallucination_report is not None
    assert res.hallucination_report.flagged is True
    assert any(e.startswith("HALLUCINATION_FLAGGED:") for e in res.audit_events)
    assert metrics.snapshot()["hallucination_flagged_total"] == 1
    # Hallucinated responses must NOT be cached
    assert await cache.get(
        tenant_id="t1", compliance_region="IN", user_input="What is the pet policy fee?"
    ) is None


# --- 5. RAG with Hybrid Search ---


def test_chunk_document_and_hybrid_rag_rrf_ranking():
    long_text = " ".join([f"clause{i} rent payment policy rule" for i in range(60)])
    chunks = chunk_document(doc_id="lease", title="Lease", text=long_text, chunk_size=120, overlap=25)
    assert len(chunks) > 2
    assert all(len(c.content) <= 120 for c in chunks)

    rag = create_default_policy_rag()
    pet_hits = rag.search("pet-friendly dog fee monthly", top_k=2)
    assert pet_hits[0].chunk.doc_id == "pet_policy"
    assert pet_hits[0].bm25_score > 0
    assert pet_hits[0].vector_score > 0
    assert pet_hits[0].rrf_score > 0

    quiet_hits = rag.search("noise at midnight quiet hours", top_k=2)
    assert quiet_hits[0].chunk.doc_id == "quiet_hours"

    # Metadata filtering restricts results cleanly
    filtered = rag.search(
        "fee",
        top_k=2,
        filter_fn=lambda chunk: chunk.metadata.get("category") == "billing",
    )
    assert len(filtered) == 1
    assert filtered[0].chunk.doc_id == "rent_late_fees"


@pytest.mark.asyncio
async def test_policy_agent_uses_hybrid_rag_and_grounds_hallucination_monitor():
    captured_prompts: list[str] = []

    def handler(messages, sp):
        captured_prompts.append(sp)
        return LLMResponse(
            content="Max 2 pets are allowed with a Rs 5000 fee and Rs 1000 monthly pet rent."
        )

    agent = create_policy_agent(llm=MockLLMProvider(handler=handler))
    res = await agent.run("What is the pet policy and pet fee?")

    assert "<retrieved_context>" in captured_prompts[0]
    assert any(d["doc_id"] == "pet_policy" for d in res.retrieved_docs)

    report = HallucinationMonitor().evaluate(
        response=res.response,
        retrieved_docs=res.retrieved_docs,
    )
    assert report.flagged is False
    assert report.faithfulness_score >= 0.8
