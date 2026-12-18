"""The strategist as a LangGraph state machine: plan, gather, analyse, answer, verify.

::

    START -> plan -> gather -> analyse -> answer -> verify -> END     (the usual path)

    plan    --(no calls needed)----------------------> answer
    analyse --(more data needed)---------------------> gather
    verify  --(ungrounded, data budget left)---------> analyse
    verify  --(ungrounded, no data budget left)------> answer
    verify  --(grounded, or out of revisions)--------> END

- **plan** asks the model for an approach and the first tool calls.
- **gather** makes the calls through MCP. Invalid calls (unknown tool, missing argument) and
  repeats are not sent; server errors are recorded. Both are shown to the model, which can
  correct them in the next round.
- **analyse** asks the model what the results show and whether more data is needed.
- **answer** writes the answer and the requested claims from the findings and the results.
- **verify** checks every number in the answer and its claims against the data the agent
  had (:mod:`pitwall_agent.grounding`, the same rules as the evals' grounding score). It
  costs no model call. An ungrounded number sends the run back for revision: to analyse,
  which may fetch the missing data, or straight to answer when no data budget is left.
  After ``max_revisions`` the answer is returned with its ungrounded numbers listed.

Limits on rounds and tool calls stop a model that never decides it has enough. The model
never calls tools itself: it returns JSON plans, so any OpenAI-compatible provider works,
including ones without native tool calling, and every call is checked before it is made.
"""

import operator
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Protocol, TypedDict

import anyio
from agent_core import get_logger
from agent_core.llm import AllProvidersFailedError, ChatMessage, JsonChatResult
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from pitwall_agent import grounding
from pitwall_agent.domain.tool_calls import ToolCall, ToolSpec
from pitwall_agent.mcp_client import ToolCallError
from pitwall_agent.strategist import compact, prompts
from pitwall_agent.strategist.catalog import ToolCatalog
from pitwall_agent.strategist.models import Analysis, ClaimSpec, Draft, LLMStep, Plan, PlannedCall

log = get_logger(__name__)


class ChatModel(Protocol):
    """What the strategist needs from an LLM: JSON answers validated against a schema.

    agent-core's ``LLMGateway`` is one (Groq, then Gemini); tests use a scripted fake.
    """

    async def chat_json[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
    ) -> JsonChatResult[T]:
        """Ask for a reply that validates against ``schema``."""
        ...


class ToolServer(Protocol):
    """What the strategist needs from the Pit Wall MCP server (``PitWall`` is one)."""

    async def tool_specs(self) -> list[ToolSpec]:
        """The tools on offer."""
        ...

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # noqa: ANN401 - JSON result
        """Call a tool; raises ``ToolCallError`` when the tool reports an error."""
        ...


@dataclass(frozen=True)
class Limits:
    """How far the strategist may go for one question.

    Attributes:
        max_rounds: Rounds of tool calls (gather, then analyse) before it must answer.
        max_tool_calls: Tool calls over the whole question, including failed ones.
        result_chars: Most characters of one tool result shown to the model.
        context_chars: Most characters of all results together in one prompt; each result
            gets an equal share when the total would be larger.
        llm_retries: Extra tries of a model call when every provider was rate limited or
            failing. Free tiers limit tokens per minute, so a short wait usually clears it.
        llm_retry_wait_s: Wait before the first extra try; doubles for each further one.
        max_revisions: Times an answer with ungrounded numbers is sent back for revision.
    """

    max_rounds: int = 4
    max_tool_calls: int = 12
    result_chars: int = 6_000
    context_chars: int = 30_000
    llm_retries: int = 2
    llm_retry_wait_s: float = 20.0
    max_revisions: int = 2


class State(TypedDict, total=False):
    """Everything the graph knows about one question."""

    question: str
    claims: list[ClaimSpec]
    approach: str
    pending: list[PlannedCall]
    calls: Annotated[list[PlannedCall], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]
    findings: list[str]
    rounds: int
    enough: bool
    stopped: str
    draft: Draft
    llm_steps: Annotated[list[LLMStep], operator.add]
    revisions: int
    ungrounded: list[str]
    previous: str
    revise: bool


Route = Literal["gather", "answer"]
Revision = Literal["analyse", "answer", "__end__"]


class StrategistGraph:
    """Builds and holds the compiled graph for one model, one tool server and one catalog."""

    def __init__(
        self,
        llm: ChatModel,
        server: ToolServer,
        catalog: ToolCatalog,
        limits: Limits,
        today: date,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._llm = llm
        self._sleep = sleep
        self._server = server
        self._catalog = catalog
        self._limits = limits
        self._system = ChatMessage(role="system", content=prompts.system(catalog.render(), today))
        self.graph = self._build()

    def _build(self) -> CompiledStateGraph[State, None, State, State]:
        builder: StateGraph[State, None, State, State] = StateGraph(State)
        builder.add_node("plan", self._plan)
        builder.add_node("gather", self._gather)
        builder.add_node("analyse", self._analyse)
        builder.add_node("answer", self._answer)
        builder.add_node("verify", self._verify)
        builder.add_edge(START, "plan")
        builder.add_conditional_edges("plan", self._after_plan, ["gather", "answer"])
        builder.add_edge("gather", "analyse")
        builder.add_conditional_edges("analyse", self._after_analyse, ["gather", "answer"])
        builder.add_edge("answer", "verify")
        builder.add_conditional_edges("verify", self._after_verify, ["analyse", "answer", END])
        return builder.compile()

    # --- nodes ---------------------------------------------------------------------------------

    async def _plan(self, state: State) -> State:
        prompt = prompts.plan(state["question"], state.get("claims", []), self._limits.max_tool_calls)
        plan, step = await self._ask("plan", prompt, Plan)
        return {"approach": plan.approach, "pending": list(plan.calls), "llm_steps": [step]}

    async def _gather(self, state: State) -> State:
        done = {call.key() for call in state.get("calls", [])}
        budget = self._limits.max_tool_calls - len(state.get("tool_calls", []))
        calls: list[PlannedCall] = []
        records: list[ToolCall] = []
        for planned in state.get("pending", []):
            if planned.key() in done or budget <= 0:
                continue
            done.add(planned.key())
            budget -= 1
            calls.append(planned)
            records.append(await self._call(planned))
        return {"calls": calls, "tool_calls": records, "pending": [], "rounds": state.get("rounds", 0) + 1}

    async def _analyse(self, state: State) -> State:
        calls_left = self._limits.max_tool_calls - len(state.get("tool_calls", []))
        prompt = prompts.analyse(
            state["question"],
            state.get("approach", ""),
            self._results(state),
            state.get("rounds", 0),
            self._limits.max_rounds,
            calls_left,
            ungrounded=self._feedback(state),
        )
        analysis, step = await self._ask("analyse", prompt, Analysis)
        return {
            "findings": list(analysis.findings),
            "enough": analysis.enough,
            "pending": [] if analysis.enough else list(analysis.calls),
            "llm_steps": [step],
        }

    async def _answer(self, state: State) -> State:
        claims = state.get("claims", [])
        prompt = prompts.answer(
            state["question"],
            state.get("findings", []),
            self._results(state),
            claims,
            ungrounded=self._feedback(state),
            previous=state.get("previous", "") if self._feedback(state) else "",
        )
        draft, step = await self._ask("answer", prompt, Draft)
        if claims:  # exactly the requested keys: missing ones are null, extra ones dropped
            draft = draft.model_copy(update={"claims": {c.name: draft.claims.get(c.name) for c in claims}})
        stopped = self._stop_reason(state) if state.get("rounds") else None
        return {"draft": draft, "stopped": stopped or "answered", "llm_steps": [step]}

    async def _verify(self, state: State) -> State:
        """Check every number in the draft; no model call."""
        draft = state["draft"]
        checked = grounding.check(
            draft.text, state.get("tool_calls", []), question=state["question"], claims=draft.claims
        )
        update: State = {"ungrounded": checked.ungrounded_raw, "revise": False}
        if checked.grounded:
            return update
        revisions = state.get("revisions", 0)
        if revisions < self._limits.max_revisions:
            log.info(
                "answer sent back for revision", revision=revisions + 1, ungrounded=checked.ungrounded_raw
            )
            return {
                **update,
                "revise": True,
                "revisions": revisions + 1,
                "previous": draft.text,
                "enough": False,
                "pending": [],
            }
        log.warning("answer has ungrounded numbers", revisions=revisions, ungrounded=checked.ungrounded_raw)
        return update

    # --- routing -------------------------------------------------------------------------------

    def _after_verify(self, state: State) -> Revision:
        """End when grounded or out of revisions; else revise, with new data if any budget is left."""
        if not state.get("revise"):
            return "__end__"  # langgraph's END, as the literal the route type names
        data_left = (
            state.get("rounds", 0) < self._limits.max_rounds
            and len(state.get("tool_calls", [])) < self._limits.max_tool_calls
        )
        return "analyse" if data_left else "answer"

    def _after_plan(self, state: State) -> Route:
        return "gather" if state.get("pending") else "answer"

    def _after_analyse(self, state: State) -> Route:
        return "answer" if self._stop_reason(state) else "gather"

    def _stop_reason(self, state: State) -> str | None:
        if state.get("enough"):
            return "answered"
        if state.get("rounds", 0) >= self._limits.max_rounds:
            return "round limit"
        if len(state.get("tool_calls", [])) >= self._limits.max_tool_calls:
            return "tool-call limit"
        done = {call.key() for call in state.get("calls", [])}
        if not [call for call in state.get("pending", []) if call.key() not in done]:
            return "no new calls"
        return None

    # --- helpers -------------------------------------------------------------------------------

    async def _ask[T: BaseModel](self, step: str, prompt: str, schema: type[T]) -> tuple[T, LLMStep]:
        messages = [self._system, ChatMessage(role="user", content=prompt)]
        reply = await self._chat(step, messages, schema)
        result = reply.result
        record = LLMStep(
            step=step,
            provider=result.provider,
            model=result.model,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            latency_ms=result.latency_ms,
            cached=result.cached,
        )
        return reply.data, record

    async def _chat[T: BaseModel](
        self, step: str, messages: list[ChatMessage], schema: type[T]
    ) -> JsonChatResult[T]:
        """One model call; waits and tries again while every provider is rate limited or failing."""
        wait = self._limits.llm_retry_wait_s
        for retry in range(1, self._limits.llm_retries + 1):
            try:
                return await self._llm.chat_json(messages, schema, temperature=0.0)
            except AllProvidersFailedError as error:
                reasons = [str(failure) for failure in error.failures]
                log.warning("llm unavailable, waiting", step=step, retry=retry, wait_s=wait, reasons=reasons)
                await self._sleep(wait)
                wait *= 2
        return await self._llm.chat_json(messages, schema, temperature=0.0)

    async def _call(self, planned: PlannedCall) -> ToolCall:
        problem = self._catalog.problem(planned)
        if problem is not None:
            return ToolCall(name=planned.tool, arguments=planned.arguments, error=f"not sent: {problem}")
        try:
            result = await self._server.call(planned.tool, planned.arguments)
        except ToolCallError as error:
            return ToolCall(name=planned.tool, arguments=planned.arguments, error=str(error))
        return ToolCall(name=planned.tool, arguments=planned.arguments, result=result)

    def _feedback(self, state: State) -> list[str]:
        """The previous draft's ungrounded numbers, while a revision is under way."""
        return state.get("ungrounded", []) if state.get("previous") else []

    def _results(self, state: State) -> str:
        calls = state.get("calls", [])
        records = state.get("tool_calls", [])
        if not records:
            return ""
        share = min(self._limits.result_chars, self._limits.context_chars // len(records))
        bodies = [compact.render(r.result, share) if r.ok else f"ERROR: {r.error}" for r in records]
        return prompts.results_block(list(zip(calls, bodies, strict=True)))
