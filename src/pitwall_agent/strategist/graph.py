"""The strategist as a LangGraph state machine: resolve, plan, gather, analyse, answer, verify.

::

    START -> resolve -> plan -> gather -> analyse -> verify -> END     (the usual path)

    plan    --(no calls needed)----------------------> answer
    analyse --(more data needed)---------------------> gather
    analyse --(enough, but wrote no answer)----------> answer
    verify  --(ungrounded, data budget left)---------> analyse
    verify  --(ungrounded, no data budget left)------> answer
    verify  --(grounded, or out of revisions)--------> END

- **resolve** (code, no model call) matches race names and years in the question to session
  keys, using pitwall-mcp's own session list. Only an unambiguous match is used; it is
  added as a list_sessions result the model can see. No match, no hint: the model finds the
  race itself.
- **plan** asks the model for an approach and the first tool calls.
- **gather** makes the calls through MCP. Invalid calls (unknown tool, missing argument) and
  repeats are not sent; server errors are recorded. Both are shown to the model, which can
  correct them in the next round.
- **analyse** asks the model what the results show and whether more data is needed. When
  the data is enough, it writes the answer in the same reply, which saves a model call.
- **answer** writes the answer when analyse did not (no data needed, a limit hit, or a
  revision without data budget). Its system prompt leaves out the tool catalog.
- **verify** checks every number in the answer and its claims against the data the agent
  had (:mod:`pitwall_agent.grounding`, the same rules as the evals' grounding score). It
  costs no model call. An ungrounded number sends the run back for revision: to analyse,
  which may fetch the missing data, or straight to answer when no data budget is left.
  After ``max_revisions`` the answer is returned with its ungrounded numbers listed.

Plan and analyse run at low reasoning effort (``Limits.reasoning_effort``): reasoning
tokens count towards free-tier limits. Rate limits are the gateway's job (agent-core's
model pool and its timed waits). The model never calls tools itself: it returns JSON
plans, so any OpenAI-compatible provider works, and every call is checked before it is made.
"""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Protocol, TypedDict

from agent_core import get_logger
from agent_core.llm import ChatMessage, JsonChatResult
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from pitwall_agent import grounding
from pitwall_agent.domain.tool_calls import ToolCall, ToolSpec
from pitwall_agent.mcp_client import ToolCallError
from pitwall_agent.strategist import claim_types, compact, prompts
from pitwall_agent.strategist.catalog import ToolCatalog
from pitwall_agent.strategist.models import Analysis, ClaimSpec, Draft, LLMStep, Plan, PlannedCall
from pitwall_agent.strategist.sessions import SessionResolver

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
        **options: Any,  # noqa: ANN401 - provider options such as reasoning_effort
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
        max_revisions: Times an answer with ungrounded numbers is sent back for revision.
        reasoning_effort: Sent as ``reasoning_effort`` with the plan and analyse steps
            (gpt-oss and Gemini accept low, medium, high); None sends nothing.
    """

    max_rounds: int = 4
    max_tool_calls: int = 12
    result_chars: int = 6_000
    context_chars: int = 30_000
    max_revisions: int = 2
    reasoning_effort: str | None = "low"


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
    claim_problems: list[str]
    previous: str
    revise: bool
    resolved: list[str]
    drafted: bool


Route = Literal["gather", "answer"]
AfterAnalyse = Literal["gather", "answer", "verify"]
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
        resolver: SessionResolver | None = None,
    ) -> None:
        self._llm = llm
        self._server = server
        self._catalog = catalog
        self._limits = limits
        self._resolver = resolver
        self._system = ChatMessage(role="system", content=prompts.system(catalog.render(), today))
        self._answer_system = ChatMessage(role="system", content=prompts.answer_system(today))
        self.graph = self._build()

    def _build(self) -> CompiledStateGraph[State, None, State, State]:
        builder: StateGraph[State, None, State, State] = StateGraph(State)
        builder.add_node("resolve", self._resolve)
        builder.add_node("plan", self._plan)
        builder.add_node("gather", self._gather)
        builder.add_node("analyse", self._analyse)
        builder.add_node("answer", self._answer)
        builder.add_node("verify", self._verify)
        builder.add_edge(START, "resolve")
        builder.add_edge("resolve", "plan")
        builder.add_conditional_edges("plan", self._after_plan, ["gather", "answer"])
        builder.add_edge("gather", "analyse")
        builder.add_conditional_edges("analyse", self._after_analyse, ["gather", "answer", "verify"])
        builder.add_edge("answer", "verify")
        builder.add_conditional_edges("verify", self._after_verify, ["analyse", "answer", END])
        return builder.compile()

    # --- nodes ---------------------------------------------------------------------------------

    async def _resolve(self, state: State) -> State:
        """Match race names in the question to sessions; no model call."""
        if self._resolver is None:
            return {}
        found = await self._resolver.resolve(state["question"])
        if found is None:
            return {}
        return {"calls": found.calls, "tool_calls": found.records, "resolved": found.labels}

    async def _plan(self, state: State) -> State:
        prompt = prompts.plan(
            state["question"],
            state.get("claims", []),
            self._limits.max_tool_calls,
            resolved=state.get("resolved", []),
            results=self._results(state),
        )
        plan, step = await self._ask("plan", prompt, Plan, reasoning=True)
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
            claims=state.get("claims", []),
            previous=state.get("previous", "") if self._revising(state) else "",
            claim_problems=self._claim_feedback(state),
        )
        analysis, step = await self._ask("analyse", prompt, Analysis, reasoning=True)
        update: State = {
            "findings": list(analysis.findings),
            "enough": analysis.enough,
            "pending": [] if analysis.enough else list(analysis.calls),
            "llm_steps": [step],
            "drafted": False,
        }
        if analysis.enough and analysis.text:  # the answer came with the analysis: one call saved
            draft = self._with_claims(Draft(text=analysis.text, claims=analysis.claims), state)
            update |= {"draft": draft, "drafted": True, "stopped": "answered"}
        return update

    async def _answer(self, state: State) -> State:
        claims = state.get("claims", [])
        prompt = prompts.answer(
            state["question"],
            state.get("findings", []),
            self._results(state),
            claims,
            ungrounded=self._feedback(state),
            previous=state.get("previous", "") if self._revising(state) else "",
            claim_problems=self._claim_feedback(state),
        )
        draft, step = await self._ask("answer", prompt, Draft, system=self._answer_system)
        draft = self._with_claims(draft, state)
        stopped = self._stop_reason(state) if state.get("rounds") else None
        return {"draft": draft, "stopped": stopped or "answered", "llm_steps": [step]}

    async def _verify(self, state: State) -> State:
        """Check every number in the draft; no model call."""
        draft = state["draft"]
        claims, problems = claim_types.check(
            draft.claims, [(c.name, c.type) for c in state.get("claims", [])]
        )
        draft = draft.model_copy(update={"claims": claims})
        checked = grounding.check(
            draft.text, state.get("tool_calls", []), question=state["question"], claims=draft.claims
        )
        update: State = {
            "draft": draft,
            "ungrounded": checked.ungrounded_raw,
            "claim_problems": problems,
            "revise": False,
        }
        if checked.grounded and not problems:
            return update
        revisions = state.get("revisions", 0)
        if revisions < self._limits.max_revisions:
            log.info(
                "answer sent back for revision",
                revision=revisions + 1,
                ungrounded=checked.ungrounded_raw,
                claim_problems=problems,
            )
            return {
                **update,
                "revise": True,
                "revisions": revisions + 1,
                "previous": draft.text,
                "enough": False,
                "pending": [],
            }
        log.warning(
            "answer kept with problems",
            revisions=revisions,
            ungrounded=checked.ungrounded_raw,
            claim_problems=problems,
        )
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

    def _after_analyse(self, state: State) -> AfterAnalyse:
        if state.get("drafted"):
            return "verify"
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

    async def _ask[T: BaseModel](
        self,
        step: str,
        prompt: str,
        schema: type[T],
        *,
        reasoning: bool = False,
        system: ChatMessage | None = None,
    ) -> tuple[T, LLMStep]:
        messages = [system or self._system, ChatMessage(role="user", content=prompt)]
        options: dict[str, Any] = {}
        if reasoning and self._limits.reasoning_effort:
            options["reasoning_effort"] = self._limits.reasoning_effort
        reply = await self._llm.chat_json(
            messages, schema, temperature=0.0, name=f"strategist.{step}", **options
        )
        result = reply.result
        record = LLMStep(
            step=step,
            provider=result.provider,
            model=result.model,
            prompt_tokens=result.usage.prompt_tokens,
            cached_prompt_tokens=result.usage.cached_prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            latency_ms=result.latency_ms,
            cached=result.cached,
        )
        return reply.data, record

    def _with_claims(self, draft: Draft, state: State) -> Draft:
        """Exactly the requested claim keys: missing ones are null, extra ones dropped."""
        claims = state.get("claims", [])
        if not claims:
            return draft
        return draft.model_copy(update={"claims": {c.name: draft.claims.get(c.name) for c in claims}})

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

    def _claim_feedback(self, state: State) -> list[str]:
        """The previous draft's claims of the wrong kind, while a revision is under way."""
        return state.get("claim_problems", []) if state.get("previous") else []

    def _revising(self, state: State) -> bool:
        return bool(self._feedback(state) or self._claim_feedback(state))

    def _results(self, state: State) -> str:
        calls = state.get("calls", [])
        records = state.get("tool_calls", [])
        if not records:
            return ""
        share = min(self._limits.result_chars, self._limits.context_chars // len(records))
        bodies = [compact.render(r.result, share) if r.ok else f"ERROR: {r.error}" for r in records]
        return prompts.results_block(list(zip(calls, bodies, strict=True)))
