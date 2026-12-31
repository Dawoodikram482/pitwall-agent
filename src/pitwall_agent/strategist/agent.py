"""The strategist: ask a question, get an answer with every tool call behind it."""

from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date
from typing import Any, cast

from agent_core import LLMGateway, Tracing, get_logger

from pitwall_agent.config import Settings
from pitwall_agent.domain.tool_calls import ToolSpec
from pitwall_agent.mcp_client import connect
from pitwall_agent.strategist.catalog import ToolCatalog
from pitwall_agent.strategist.graph import ChatModel, Limits, State, StrategistGraph, ToolServer
from pitwall_agent.strategist.models import ClaimSpec, StrategistAnswer
from pitwall_agent.strategist.sessions import SessionResolver

log = get_logger(__name__)


class TracedTools:
    """A tool server whose every call is a Langfuse tool span (arguments in, result out).

    Wraps the server rather than the graph, so the session resolver's calls are traced too.
    A tool error marks its span as an error and is raised as before.
    """

    def __init__(self, server: ToolServer, tracing: Tracing) -> None:
        self._server = server
        self._tracing = tracing

    async def tool_specs(self) -> list[ToolSpec]:
        """The tools on offer."""
        return await self._server.tool_specs()

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # noqa: ANN401 - JSON result
        """Call a tool inside a span named after it."""
        with self._tracing.span(name, as_type="tool", input=arguments) as span:
            result = await self._server.call(name, arguments)
            span.update(output=result)
            return result


class Strategist:
    """Answers strategy questions by planning, gathering data through MCP and analysing it.

    The tool catalog is read from the server on the first question and kept; the graph is
    built once with it. With ``resolve_sessions`` (the default), race names in a question
    are matched to session keys in code before planning (:mod:`.sessions`). With
    ``tracing``, each question is one Langfuse span (``strategist``) holding its model and
    tool calls.
    """

    def __init__(
        self,
        llm: ChatModel,
        server: ToolServer,
        *,
        limits: Limits | None = None,
        today: date | None = None,
        resolve_sessions: bool = True,
        tracing: Tracing | None = None,
        pool: Sequence[str] = (),
        server_name: str = "",
    ) -> None:
        self.pool = list(pool)
        """The LLM pool, as ``provider:model`` entries in order (for the eval's record)."""
        self.server_name = server_name
        """The Pit Wall MCP server's name and version."""
        self._tracing = tracing or Tracing(enabled=False)
        self._llm = llm
        self._server = server
        self._limits = limits or Limits()
        self._today = today or date.today()
        self._resolver = SessionResolver(server) if resolve_sessions else None
        self._graph: StrategistGraph | None = None

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        """Answer ``question``; ``claims`` are values to also return separately, by name.

        Raises:
            agent_core.llm.LLMError: When no provider answers, or a reply never fits its schema.
        """
        with self._tracing.span("strategist", as_type="agent", input=question) as span:
            answer = await self._ask(question, claims)
            span.update(
                output={"text": answer.text, "claims": answer.claims},
                metadata={
                    "rounds": answer.rounds,
                    "tool_calls": len(answer.tool_calls),
                    "stopped": answer.stopped,
                    "grounded": answer.grounded,
                    "revisions": answer.revisions,
                },
            )
            return answer

    async def _ask(self, question: str, claims: Sequence[ClaimSpec]) -> StrategistAnswer:
        graph = await self._compiled()
        initial: State = {"question": question, "claims": list(claims)}
        # plan; gather + analyse per round; answer + verify per attempt; analyse per revision; slack
        limits = self._limits
        steps = 2 + 2 * limits.max_rounds + 3 * (limits.max_revisions + 1) + 4
        # ainvoke is typed as returning a plain dict; it is the graph's output state.
        state = cast(State, await graph.graph.ainvoke(initial, {"recursion_limit": steps}))
        draft = state["draft"]
        answer = StrategistAnswer(
            question=question,
            text=draft.text,
            claims=dict(draft.claims),
            approach=state.get("approach", ""),
            findings=state.get("findings", []),
            tool_calls=state.get("tool_calls", []),
            rounds=state.get("rounds", 0),
            stopped=state.get("stopped", "answered"),
            ungrounded=state.get("ungrounded", []),
            revisions=state.get("revisions", 0),
            resolved=state.get("resolved", []),
            llm_steps=state.get("llm_steps", []),
        )
        log.info(
            "strategist answered",
            rounds=answer.rounds,
            tool_calls=len(answer.tool_calls),
            failed_calls=sum(not c.ok for c in answer.tool_calls),
            llm_calls=len(answer.llm_steps),
            tokens=answer.tokens,
            cached_prompt_tokens=answer.cached_prompt_tokens,
            stopped=answer.stopped,
            grounded=answer.grounded,
            revisions=answer.revisions,
            resolved=len(answer.resolved),
        )
        return answer

    async def _compiled(self) -> StrategistGraph:
        if self._graph is None:
            catalog = ToolCatalog(await self._server.tool_specs())
            self._graph = StrategistGraph(
                self._llm, self._server, catalog, self._limits, self._today, resolver=self._resolver
            )
        return self._graph


def limits_from(settings: Settings) -> Limits:
    """The strategist's limits as configured."""
    return Limits(
        max_rounds=settings.strategist_max_rounds,
        max_tool_calls=settings.strategist_max_tool_calls,
        result_chars=settings.strategist_result_chars,
        context_chars=settings.strategist_context_chars,
        max_revisions=settings.strategist_max_revisions,
        reasoning_effort=None
        if settings.strategist_reasoning_effort == "default"
        else settings.strategist_reasoning_effort,
    )


@asynccontextmanager
async def open_strategist(settings: Settings, tracing: Tracing | None = None) -> AsyncIterator[Strategist]:
    """A strategist on the configured LLM providers and Pit Wall server; closes both after."""
    async with AsyncExitStack() as stack:
        llm = await stack.enter_async_context(LLMGateway.from_settings(settings, tracing=tracing))
        server = await stack.enter_async_context(connect(settings))
        log.info("strategist ready", pool=llm.pool, server=server.server)
        tools: ToolServer = TracedTools(server, tracing) if tracing is not None else server
        yield Strategist(
            llm,
            tools,
            limits=limits_from(settings),
            resolve_sessions=settings.strategist_resolve_sessions,
            tracing=tracing,
            pool=llm.pool,
            server_name=server.server,
        )
