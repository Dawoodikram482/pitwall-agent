"""Pit Wall behind the agent contract."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx
import pytest
from agent_core.contract import AgentClient, AgentError, RunRequest
from agent_core.llm import AllProvidersFailedError, LLMError, NoProvidersConfiguredError
from agent_core.llm.errors import ProviderFailure
from fastapi.testclient import TestClient

from pitwall_agent import __version__
from pitwall_agent.api.app import create_app
from pitwall_agent.contract import CARD, SKILL_ID, PitWallAgent
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.mcp_client import ServerUnavailableError
from pitwall_agent.strategist.models import ClaimSpec, LLMStep, StrategistAnswer

pytestmark = pytest.mark.anyio

ANSWER = StrategistAnswer(
    question="Who won Singapore?",
    text="VER won from pole.",
    claims={"winner": "VER"},
    findings=["VER P1 from grid 1"],
    tool_calls=[
        ToolCall(name="get_results", arguments={"session_key": 11388}, result={"winner": "VER"}),
        ToolCall(name="lap_chart", error="not sent: unknown tool"),
    ],
    rounds=1,
    llm_steps=[
        LLMStep(step="plan", provider="groq", model="gpt-oss", prompt_tokens=90, completion_tokens=10)
    ],
)


class FakeStrategist:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.asked: list[tuple[str, list[ClaimSpec]]] = []

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        self.asked.append((question, list(claims)))
        if self.error:
            raise self.error
        return ANSWER


def request(text: str = "Who won Singapore?", **data: object) -> RunRequest:
    return RunRequest(skill=SKILL_ID, input=text, data=data, request_id="req-1")


# --- the agent ------------------------------------------------------------------------------------


def test_the_card_describes_both_skills_with_their_input_schemas() -> None:
    assert CARD.name == "pitwall"
    assert CARD.version == __version__
    ask, debrief = CARD.skills
    assert ask.id == "strategy.ask"
    assert len(ask.examples) == 3
    assert ask.input_schema is not None
    assert set(ask.input_schema["properties"]) == {"claims", "include_tool_results"}
    assert debrief.id == "race.debrief"
    assert debrief.input_schema is not None
    assert set(debrief.input_schema["required"]) == {"session_key", "meeting_name", "year"}
    assert PitWallAgent().card() is CARD


async def test_a_run_returns_the_answer_with_its_evidence() -> None:
    strategist = FakeStrategist()
    agent = PitWallAgent(strategist)

    result = await agent.run(request(claims=[{"name": "winner", "description": "Winner's code"}]))

    assert strategist.asked == [
        ("Who won Singapore?", [ClaimSpec(name="winner", description="Winner's code")])
    ]
    assert result.status == "completed"
    assert result.output == "VER won from pole."
    assert result.data["claims"] == {"winner": "VER"}
    assert result.data["grounded"] is True
    assert result.data["ungrounded"] == []
    assert result.data["findings"] == ["VER P1 from grid 1"]
    assert result.data["tool_calls"] == [
        {"name": "get_results", "arguments": {"session_key": 11388}, "ok": True, "error": None},
        {"name": "lap_chart", "arguments": {}, "ok": False, "error": "not sent: unknown tool"},
    ]
    assert result.data["llm"] == {"calls": 1, "tokens": 100, "models": ["groq/gpt-oss"]}


async def test_tool_results_only_on_request() -> None:
    result = await PitWallAgent(FakeStrategist()).run(request(include_tool_results=True))

    assert result.data["tool_calls"][0]["result"] == {"winner": "VER"}


async def test_without_a_strategist_runs_are_not_ready() -> None:
    with pytest.raises(AgentError) as caught:
        await PitWallAgent().run(request())

    assert (caught.value.code, caught.value.retryable, caught.value.status_code) == ("not_ready", True, 503)


async def test_invalid_data_is_a_bad_request() -> None:
    with pytest.raises(AgentError) as caught:
        await PitWallAgent(FakeStrategist()).run(request(claim=[]))

    assert (caught.value.code, caught.value.status_code) == ("invalid_input", 400)


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (AllProvidersFailedError([]), "llm_unavailable", True),
        (NoProvidersConfiguredError("none"), "llm_not_configured", False),
        (LLMError("bad reply"), "llm_error", False),
        (
            ServerUnavailableError("pitwall-mcp at http://mcp:8000/mcp did not answer"),
            "mcp_unavailable",
            True,
        ),
    ],
)
async def test_llm_failures_have_named_codes(error: Exception, code: str, retryable: bool) -> None:
    with pytest.raises(AgentError) as caught:
        await PitWallAgent(FakeStrategist(error)).run(request())

    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    assert caught.value.status_code == (503 if retryable else 500)


# --- over HTTP ------------------------------------------------------------------------------------


def test_the_card_is_served_at_the_well_known_path() -> None:
    client = TestClient(create_app(public_url="https://pitwall.example.run.app"))

    card = client.get("/.well-known/agent-card.json").json()

    assert card["name"] == "pitwall"
    assert card["supportedInterfaces"][0]["url"] == "https://pitwall.example.run.app"
    assert card["skills"][0]["id"] == "strategy.ask"


def test_runs_over_http() -> None:
    client = TestClient(create_app(agent=PitWallAgent(FakeStrategist())))

    done = client.post("/v1/run", json={"skill": "strategy.ask", "input": "Who won Singapore?"})
    unknown = client.post("/v1/run", json={"skill": "lap.chart", "input": "x"})
    bad = client.post("/v1/run", json={"skill": "strategy.ask", "input": "x", "data": {"claims": "winner"}})

    assert done.status_code == 200
    assert done.json()["output"] == "VER won from pole."
    assert done.json()["agent"] == f"pitwall/{__version__}"
    assert unknown.status_code == 404
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_input"


def test_the_strategist_is_connected_for_the_apps_lifetime() -> None:
    strategist = FakeStrategist()
    agent = PitWallAgent()
    events: list[str] = []

    @asynccontextmanager
    async def connect() -> AsyncIterator[FakeStrategist]:
        events.append("open")
        yield strategist
        events.append("close")

    with TestClient(create_app(agent=agent, connect=connect)) as client:
        response = client.post("/v1/run", json={"skill": "strategy.ask", "input": "Who won?"})
        assert events == ["open"]

    assert response.json()["status"] == "completed"
    assert events == ["open", "close"]
    not_ready = TestClient(create_app(agent=agent)).post(
        "/v1/run", json={"skill": "strategy.ask", "input": "x"}
    )
    assert not_ready.status_code == 503  # detached at shutdown


async def test_a_supervisor_can_discover_and_call_pit_wall() -> None:
    app = create_app(agent=PitWallAgent(FakeStrategist()))
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pitwall.test")

    async with AgentClient("http://pitwall.test", http=http) as pitwall:
        card = await pitwall.card()
        result = await pitwall.run(RunRequest(skill=card.skills[0].id, input="Who won Singapore?"))

    assert result.status == "completed"
    assert result.output == "VER won from pole."
    await http.aclose()


# --- liveness and readiness -----------------------------------------------------------------------


class FailingConnection:
    """A strategist connection that fails as it opens."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def __aenter__(self) -> FakeStrategist:
        raise self.error

    async def __aexit__(self, *exc: object) -> None:
        return None


def test_a_failed_connection_still_starts_the_service() -> None:
    error = NoProvidersConfiguredError("No LLM provider has an API key.")

    with TestClient(create_app(connect=lambda: FailingConnection(error))) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        card = client.get("/.well-known/agent-card.json")
        run = client.post("/v1/run", json={"skill": "strategy.ask", "input": "Who won?"})

    assert health.status_code == 200
    assert card.status_code == 200
    assert ready.status_code == 503
    assert ready.json() == {
        "status": "not_ready",
        "reason": "Pit Wall could not connect: No LLM provider has an API key.",
    }
    assert run.status_code == 503
    assert run.json()["error"] == {
        "code": "not_ready",
        "message": "Pit Wall could not connect: No LLM provider has an API key.",
        "retryable": True,
    }


def test_errors_inside_task_groups_are_unwrapped_for_the_reason() -> None:
    error = ExceptionGroup("task group", [RuntimeError("pitwall-mcp did not answer")])

    with TestClient(create_app(connect=lambda: FailingConnection(error))) as client:
        reason = client.get("/ready").json()["reason"]

    assert reason == "Pit Wall could not connect: pitwall-mcp did not answer"


def test_ready_once_connected_and_not_after_shutdown() -> None:
    agent = PitWallAgent()

    @asynccontextmanager
    async def connect() -> AsyncIterator[FakeStrategist]:
        yield FakeStrategist()

    assert TestClient(create_app(agent=agent)).get("/ready").json() == {
        "status": "not_ready",
        "reason": "Pit Wall is still connecting to its tools.",
    }
    with TestClient(create_app(agent=agent, connect=connect)) as client:
        assert client.get("/ready").json() == {"status": "ready", "reason": None}
    assert agent.not_ready_reason == "Pit Wall is shutting down."


async def test_a_rate_limit_says_when_to_retry() -> None:
    error = AllProvidersFailedError([ProviderFailure("groq:openai/gpt-oss-120b", "rate limited", 1, 42.4)])

    with pytest.raises(AgentError) as caught:
        await PitWallAgent(FakeStrategist(error)).run(request())

    assert caught.value.retryable
    assert caught.value.message.endswith("Retry in 42 s.")
