import asyncio
import json
import time
from typing import Any, Optional
from fastmcp import Client, FastMCP
from pydantic import BaseModel, Field

from src.agents.concurrency import (
    AsyncConcurrencyLimiter,
    AsyncExecutionConfig,
    run_with_resilience,
)
from src.llm.base import LLMProvider, LLMResponse, Message, ToolCall

_MUTATING_TOOLS = frozenset({"book_property_tour", "create_work_order"})


class AgentResult(BaseModel):
    agent_name: str
    response: str
    tool_calls_made: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_docs: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens: int = 0
    budget_exceeded: bool = False


def _mcp_to_bedrock_tools(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convert FastMCP tool definitions into Amazon Bedrock Converse toolSpec format."""
    bedrock_tools = []
    for tool in mcp_tools:
        bedrock_tools.append({
            "toolSpec": {
                "name": tool.name,
                "description": tool.description or f"Execute {tool.name}",
                "inputSchema": {"json": tool.input_schema},
            }
        })
    return bedrock_tools


def _tool_accepts_idempotency_key(mcp_tools: list[Any]) -> dict[str, bool]:
    """Inspect MCP tool schemas to know which tools accept `idempotency_key`."""
    mapping: dict[str, bool] = {}
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or {}
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        mapping[tool.name] = "idempotency_key" in props
    return mapping


def _extract_tool_output(result: Any) -> str:
    """Safely extract text output from a FastMCP tool result."""
    content = getattr(result, "content", None)
    if not content:
        return "{}"
    first_block = content[0]
    text = getattr(first_block, "text", None)
    if text is not None:
        return text
    return json.dumps(str(first_block))


def _parse_tool_output(tool_output: str) -> Any:
    """Parse tool output JSON for structured logging, falling back to raw text."""
    try:
        return json.loads(tool_output)
    except (json.JSONDecodeError, TypeError):
        return tool_output


class MCPAgent:
    """
    An AI agent that communicates with an LLM and executes MCP tools concurrently.

    Reliability & performance guarantees:
    - All mutable conversation/tool state is local to `run()` (safe for concurrent requests).
    - LLM API calls and MCP tool calls are bounded by shared `asyncio.Semaphore` pools.
    - Every external I/O call uses per-call timeouts and bounded retries with backoff.
    - Multiple tool calls emitted in a single LLM turn run concurrently via `asyncio.gather`
      while preserving original order in `tool_calls_made` and conversation history.
    - Tool schemas are cached with a TTL to skip repeated `list_tools()` roundtrips.
    - Mutating tools auto-attach `idempotency_key=tool_call.id` when supported by schema;
      otherwise blind retries are disabled to avoid duplicate side effects.
    - Mid-loop `max_token_budget` enforcement stops execution before overspending.
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        llm: LLMProvider,
        mcp_server: Optional[FastMCP] = None,
        max_steps: int = 5,
        concurrency_config: Optional[AsyncExecutionConfig] = None,
        limiter: Optional[AsyncConcurrencyLimiter] = None,
        tool_cache_ttl_seconds: float = 60.0,
        max_token_budget: Optional[int] = None,
        metrics: Any = None,
        rag: Any = None,
        rag_top_k: int = 3,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm
        self.mcp_server = mcp_server
        self.max_steps = max_steps
        self.limiter = limiter or AsyncConcurrencyLimiter(config=concurrency_config)
        self.concurrency_config = self.limiter.config
        self.tool_cache_ttl_seconds = tool_cache_ttl_seconds
        self.max_token_budget = max_token_budget
        self.metrics = metrics
        self.rag = rag
        self.rag_top_k = rag_top_k

        self._cached_llm_tools: Optional[list[dict[str, Any]]] = None
        self._cached_idempotency_support: dict[str, bool] = {}
        self._tool_cache_expires_at: float = 0.0

    def _retrieve_context(
        self, user_input: str
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve grounded hybrid-RAG chunks into a per-run system prompt."""
        if self.rag is None:
            return self.system_prompt, []
        hits = self.rag.search(user_input, top_k=self.rag_top_k)
        if not hits:
            return self.system_prompt, []
        context_block = self.rag.format_context(hits)
        retrieved_docs = [
            {
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "content": h.chunk.content,
                "bm25_score": h.bm25_score,
                "vector_score": h.vector_score,
                "rrf_score": h.rrf_score,
            }
            for h in hits
        ]
        prompt = f"{self.system_prompt}\n\n{context_block}"
        return prompt, retrieved_docs

    def invalidate_tool_cache(self) -> None:
        """Force the next `run()` to re-fetch MCP tool schemas."""
        self._cached_llm_tools = None
        self._cached_idempotency_support = {}
        self._tool_cache_expires_at = 0.0

    async def _call_llm(
        self,
        messages: list[Message],
        tools: Optional[list[dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        cfg = self.concurrency_config
        effective_prompt = (
            self.system_prompt if system_prompt is None else system_prompt
        )
        return await run_with_resilience(
            lambda: self.llm.generate(
                messages=messages,
                system_prompt=effective_prompt,
                tools=tools,
            ),
            semaphore=self.limiter.llm_semaphore,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.max_retries,
            base_delay_seconds=cfg.retry_base_delay_seconds,
            max_delay_seconds=cfg.retry_max_delay_seconds,
            jitter=cfg.retry_jitter,
            metrics=self.metrics,
            pool_name="llm",
        )

    async def _get_tools_cached(
        self, client: Client
    ) -> tuple[list[dict[str, Any]], dict[str, bool]]:
        now = time.monotonic()
        if (
            self.tool_cache_ttl_seconds > 0
            and self._cached_llm_tools is not None
            and now < self._tool_cache_expires_at
        ):
            return self._cached_llm_tools, self._cached_idempotency_support

        cfg = self.concurrency_config
        available_tools = await run_with_resilience(
            client.list_tools,
            semaphore=self.limiter.tool_semaphore,
            timeout_seconds=cfg.tool_timeout_seconds,
            max_retries=cfg.max_retries,
            base_delay_seconds=cfg.retry_base_delay_seconds,
            max_delay_seconds=cfg.retry_max_delay_seconds,
            jitter=cfg.retry_jitter,
            metrics=self.metrics,
            pool_name="tool",
        )
        llm_tools = _mcp_to_bedrock_tools(available_tools)
        idempotency_support = _tool_accepts_idempotency_key(available_tools)

        if self.tool_cache_ttl_seconds > 0:
            self._cached_llm_tools = llm_tools
            self._cached_idempotency_support = idempotency_support
            self._tool_cache_expires_at = now + self.tool_cache_ttl_seconds

        return llm_tools, idempotency_support

    async def _execute_tool_call(
        self,
        client: Client,
        tool_call: ToolCall,
        idempotency_support: dict[str, bool],
    ) -> tuple[dict[str, Any], Message]:
        cfg = self.concurrency_config
        args = dict(tool_call.arguments)
        is_mutating = tool_call.name in _MUTATING_TOOLS
        has_idempotency_key = "idempotency_key" in args and args["idempotency_key"]

        # Auto-attach idempotency_key for mutating tools that declare it in their schema.
        if (
            is_mutating
            and not has_idempotency_key
            and idempotency_support.get(tool_call.name, False)
        ):
            args["idempotency_key"] = tool_call.id
            has_idempotency_key = True

        # Never blindly retry non-idempotent mutating tools on transient timeouts.
        effective_retries = (
            0 if (is_mutating and not has_idempotency_key) else cfg.max_retries
        )

        try:
            result = await run_with_resilience(
                lambda: client.call_tool(tool_call.name, args),
                semaphore=self.limiter.tool_semaphore,
                timeout_seconds=cfg.tool_timeout_seconds,
                max_retries=effective_retries,
                base_delay_seconds=cfg.retry_base_delay_seconds,
                max_delay_seconds=cfg.retry_max_delay_seconds,
                jitter=cfg.retry_jitter,
                metrics=self.metrics,
                pool_name="tool",
            )
            tool_output = _extract_tool_output(result)
            parsed_output = _parse_tool_output(tool_output)
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            parsed_output = {
                "error": f"Tool '{tool_call.name}' timed out after {cfg.tool_timeout_seconds}s.",
                "tool": tool_call.name,
                "status": "timeout",
            }
            tool_output = json.dumps(parsed_output)
        except Exception as exc:
            parsed_output = {
                "error": f"Tool '{tool_call.name}' failed: {exc}",
                "tool": tool_call.name,
                "status": "failed",
            }
            tool_output = json.dumps(parsed_output)

        tool_record = {
            "tool": tool_call.name,
            "arguments": args,
            "output": parsed_output,
        }
        tool_message = Message(
            role="tool",
            content=tool_output,
            tool_call_id=tool_call.id,
        )
        return tool_record, tool_message

    async def run(
        self,
        user_input: str,
        history: Optional[list[Message]] = None,
        max_token_budget: Optional[int] = None,
    ) -> AgentResult:
        # Deep-copy incoming history so concurrent requests never share mutable state.
        messages = [msg.model_copy(deep=True) for msg in history] if history else []
        messages.append(Message(role="user", content=user_input))

        budget = self.max_token_budget if max_token_budget is None else max_token_budget
        total_tokens = 0
        tool_calls: list[dict[str, Any]] = []
        effective_prompt, retrieved_docs = self._retrieve_context(user_input)

        # Agent has no MCP Server
        if self.mcp_server is None:
            response = await self._call_llm(
                messages=messages, system_prompt=effective_prompt
            )
            total_tokens = response.input_tokens + response.output_tokens
            return AgentResult(
                agent_name=self.name,
                response=response.content,
                retrieved_docs=retrieved_docs,
                total_tokens=total_tokens,
                budget_exceeded=(budget is not None and total_tokens > budget),
            )

        # Isolated MCP client session per run to avoid cross-request state sharing
        async with Client(self.mcp_server) as client:
            llm_tools, idempotency_support = await self._get_tools_cached(client)

            for _ in range(self.max_steps):
                if budget is not None and total_tokens >= budget:
                    return AgentResult(
                        agent_name=self.name,
                        response=(
                            "Stopped early because the token budget for this request "
                            "was reached. Please narrow your question and try again."
                        ),
                        tool_calls_made=tool_calls,
                        retrieved_docs=retrieved_docs,
                        total_tokens=total_tokens,
                        budget_exceeded=True,
                    )

                response = await self._call_llm(
                    messages=messages,
                    tools=llm_tools,
                    system_prompt=effective_prompt,
                )
                total_tokens += response.input_tokens + response.output_tokens

                if not response.tool_calls:
                    return AgentResult(
                        agent_name=self.name,
                        response=response.content,
                        tool_calls_made=tool_calls,
                        retrieved_docs=retrieved_docs,
                        total_tokens=total_tokens,
                        budget_exceeded=(budget is not None and total_tokens > budget),
                    )

                # Stop before executing more tool calls if this turn already breached budget.
                if budget is not None and total_tokens > budget:
                    return AgentResult(
                        agent_name=self.name,
                        response=(
                            "Stopped before executing additional tools because the "
                            "token budget for this request was exceeded."
                        ),
                        tool_calls_made=tool_calls,
                        retrieved_docs=retrieved_docs,
                        total_tokens=total_tokens,
                        budget_exceeded=True,
                    )

                messages.append(
                    Message(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )

                # Execute independent tool calls concurrently under tool_semaphore.
                # `asyncio.gather` preserves the exact order of `response.tool_calls`.
                tool_results = await asyncio.gather(
                    *(
                        self._execute_tool_call(client, tool_call, idempotency_support)
                        for tool_call in response.tool_calls
                    )
                )

                for tool_record, tool_message in tool_results:
                    tool_calls.append(tool_record)
                    messages.append(tool_message)

        return AgentResult(
            agent_name=self.name,
            response=(
                "I couldn't complete the request "
                "within the allowed tool execution steps."
            ),
            tool_calls_made=tool_calls,
            retrieved_docs=retrieved_docs,
            total_tokens=total_tokens,
            budget_exceeded=(budget is not None and total_tokens > budget),
        )
