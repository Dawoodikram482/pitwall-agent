"""Pit Wall behind the agent contract: its card, and run requests answered by the strategist.

A supervisor finds Pit Wall at ``GET /.well-known/agent-card.json`` and calls it with
``POST /v1/run`` (agent-core's contract). Two skills:

- ``strategy.ask``: the input is the question; ``data.claims`` optionally names values to
  return separately; the result's ``data`` carries the claims, the grounding check and the
  tool calls behind the answer.
- ``race.debrief`` (PW-19): ``data`` names the race (session key, meeting name, year); the
  output is the debrief in Markdown and ``data`` says how each section was checked. n8n
  calls it after each race; the ingest service stores the draft.
"""

from collections.abc import Awaitable
from typing import Any

from agent_core.contract import AgentCard, AgentError, AgentProvider, AgentSkill, RunRequest, RunResult
from agent_core.llm import AllProvidersFailedError, LLMError, NoProvidersConfiguredError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pitwall_agent import __version__
from pitwall_agent.debrief import Debrief, Debriefer, RaceRef
from pitwall_agent.domain.ports import Asks
from pitwall_agent.mcp_client import ServerUnavailableError
from pitwall_agent.strategist.models import ClaimSpec, StrategistAnswer

SKILL_ID = "strategy.ask"
DEBRIEF_SKILL_ID = "race.debrief"
REPOSITORY = "https://github.com/Dawoodikram482/pitwall-agent"


class AskInput(BaseModel):
    """``RunRequest.data`` for ``strategy.ask``."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimSpec] = Field(
        default_factory=list, description="Values to return separately in data.claims, by name."
    )
    include_tool_results: bool = Field(
        default=False, description="Return every tool call's full result (large) in data.tool_calls."
    )


CARD = AgentCard(
    name="pitwall",
    description=(
        "Pit Wall, an AI Formula 1 race strategist. Answers questions about races from 2023 "
        "onwards with data from its own MCP tools: results, tyre strategies, pit stops and "
        "their cost, safety cars, pace and gaps, and what-if strategies through a fitted race "
        "model. Every number in an answer is checked against the data behind it."
    ),
    version=__version__,
    provider=AgentProvider(organization="Agent Avenger Project", url=REPOSITORY),
    documentation_url=f"{REPOSITORY}#readme",
    skills=[
        AgentSkill(
            id=SKILL_ID,
            name="Ask the race strategist",
            description=(
                "Answer one question about an F1 race (2023 onwards) in plain English: who won, "
                "strategies, pit stops, neutralisations, pace, or what a different strategy would "
                "have done. Not for news, rumours, or races not yet run."
            ),
            tags=["formula-1", "race-strategy", "motorsport", "what-if"],
            examples=[
                "Would Leclerc have beaten Verstappen in Singapore 2026 on a one-stop?",
                "What did a pit stop under the VSC cost in Singapore 2026?",
                "Which compounds did Norris use in Monza 2026, and when did he stop?",
            ],
            input_schema=AskInput.model_json_schema(),
        ),
        AgentSkill(
            id=DEBRIEF_SKILL_ID,
            name="Write a race debrief",
            description=(
                "Write a short Markdown debrief of one finished race: result, tyre strategies and "
                "pit stops, safety cars and key moments, pace. Each section is answered from the "
                "race data and checked like any answer; sections with unchecked numbers are flagged. "
                "Takes a minute or two."
            ),
            tags=["formula-1", "race-debrief", "report"],
            examples=["2026 Qatar Grand Prix"],
            input_schema=RaceRef.model_json_schema(),
        ),
    ],
)


CONNECTING = "Pit Wall is still connecting to its tools."
STOPPED = "Pit Wall is shutting down."


class PitWallAgent:
    """The Pit Wall strategist as a contract ``Agent``.

    The card needs no connection. The strategist is attached once the service has
    connected to the LLM providers and pitwall-mcp; until then, or if that failed, runs
    fail as ``not_ready`` with the reason.
    """

    def __init__(self, strategist: Asks | None = None) -> None:
        self._strategist = strategist
        self._reason = CONNECTING

    @property
    def ready(self) -> bool:
        """True when a strategist is attached."""
        return self._strategist is not None

    @property
    def not_ready_reason(self) -> str | None:
        """Why runs cannot be served right now, or None when they can."""
        return None if self.ready else self._reason

    def attach(self, strategist: Asks | None, *, reason: str = STOPPED) -> None:
        """Use ``strategist`` for runs; ``None`` detaches it, with ``reason`` for callers."""
        self._strategist = strategist
        self._reason = reason

    def card(self) -> AgentCard:
        """Pit Wall's card."""
        return CARD

    async def run(self, request: RunRequest) -> RunResult:
        """Answer a question, or write a debrief, with the strategist."""
        if self._strategist is None:
            raise AgentError("not_ready", self._reason, retryable=True)
        if request.skill == DEBRIEF_SKILL_ID:
            race = _parse(RaceRef, request)
            debrief = await _llm_errors(Debriefer(self._strategist).write(race))
            return RunResult.completed(request, debrief.markdown, debrief_data(debrief))
        options = _parse(AskInput, request)
        answer = await _llm_errors(self._strategist.ask(request.input, options.claims))
        return RunResult.completed(request, answer.text, result_data(answer, options.include_tool_results))


def _parse[M: BaseModel](model: type[M], request: RunRequest) -> M:
    """``request.data`` as ``model``, or a 400 that says what is wrong."""
    try:
        return model.model_validate(request.data)
    except ValidationError as error:
        raise AgentError(
            "invalid_input", f"Invalid data for {request.skill}: {error}", status_code=400
        ) from error


async def _llm_errors[T](work: Awaitable[T]) -> T:
    """Await ``work``, turning LLM and data-server failures into contract errors with stable codes."""
    try:
        return await work
    except ServerUnavailableError as error:
        raise AgentError(
            "mcp_unavailable", f"{error}. Retry when pitwall-mcp is back.", retryable=True
        ) from error
    except NoProvidersConfiguredError as error:
        raise AgentError("llm_not_configured", "No LLM provider has a key.") from error
    except AllProvidersFailedError as error:
        wait = error.retry_after_s
        hint = f" Retry in {wait:.0f} s." if wait is not None else ""
        raise AgentError("llm_unavailable", f"{error}{hint}", retryable=True) from error
    except LLMError as error:
        raise AgentError("llm_error", str(error)) from error


def debrief_data(debrief: Debrief) -> dict[str, Any]:
    """``RunResult.data`` for a debrief: the race, each section's check, and the cost."""
    return {
        "race": debrief.race.model_dump(),
        "title": f"{debrief.race.title}: race debrief",
        "grounded": debrief.grounded,
        "sections": [
            s.model_dump(include={"id", "title", "grounded", "ungrounded", "tool_calls"})
            for s in debrief.sections
        ],
        "written_on": debrief.written_on.isoformat(),
        "llm": {"calls": sum(s.llm_calls for s in debrief.sections), "tokens": debrief.tokens},
    }


def result_data(answer: StrategistAnswer, include_tool_results: bool) -> dict[str, Any]:
    """``RunResult.data`` for an answer: claims, the grounding check and how it was reached."""
    calls: list[dict[str, Any]] = []
    for call in answer.tool_calls:
        entry: dict[str, Any] = {
            "name": call.name,
            "arguments": call.arguments,
            "ok": call.ok,
            "error": call.error,
        }
        if include_tool_results:
            entry["result"] = call.result
        calls.append(entry)
    return {
        "claims": answer.claims,
        "grounded": answer.grounded,
        "ungrounded": answer.ungrounded,
        "revisions": answer.revisions,
        "resolved": answer.resolved,
        "findings": answer.findings,
        "tool_calls": calls,
        "rounds": answer.rounds,
        "stopped": answer.stopped,
        "llm": {
            "calls": len(answer.llm_steps),
            "tokens": answer.tokens,
            "models": sorted({f"{s.provider}/{s.model}" for s in answer.llm_steps}),
        },
    }
