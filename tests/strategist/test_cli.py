import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from agent_core.llm import AllProvidersFailedError, NoProvidersConfiguredError

from pitwall_agent.config import Settings
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.mcp_client import ServerStartError
from pitwall_agent.strategist import __main__ as cli
from pitwall_agent.strategist.models import ClaimSpec, LLMStep, StrategistAnswer

ANSWER = StrategistAnswer(
    question="Who won Singapore?",
    text="VER won from pole.",
    claims={"winner": "VER"},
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

    async def ask(self, question: str, claims: list[ClaimSpec]) -> StrategistAnswer:
        self.asked.append((question, claims))
        if self.error:
            raise self.error
        return ANSWER


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeStrategist:
    strategist = FakeStrategist()

    @asynccontextmanager
    async def open_strategist(settings: Settings, tracing: Any = None) -> AsyncIterator[FakeStrategist]:
        yield strategist

    monkeypatch.setattr(cli, "open_strategist", open_strategist)
    monkeypatch.setattr(cli, "bootstrap", lambda cls: (Settings(_env_file=None), None))
    return strategist


def test_prints_the_answer_and_how_it_was_reached(
    fake: FakeStrategist, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["Who", "won", "Singapore?", "--claim", "winner=Winner's code"])

    out = capsys.readouterr().out
    assert code == 0
    assert fake.asked == [("Who won Singapore?", [ClaimSpec(name="winner", description="Winner's code")])]
    assert out.splitlines()[0] == "VER won from pole."
    assert "  winner: VER" in out
    assert "  tool  get_results(session_key=11388)" in out
    assert "  tool  lap_chart()  -> failed: not sent: unknown tool" in out
    assert "  model groq/gpt-oss; 1 calls, 100 tokens; 1 rounds; stopped: answered" in out


def test_json_output_has_everything(fake: FakeStrategist, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--json", "Who won Singapore?"]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["claims"] == {"winner": "VER"}
    assert data["tool_calls"][0]["result"] == {"winner": "VER"}


def test_render_without_claims_or_steps() -> None:
    text = cli.render(StrategistAnswer(question="q", text="Hello."))

    assert text.splitlines() == [
        "Hello.",
        "",
        "  check every number traced to a tool result",
        "  model -; 0 calls, 0 tokens; 0 rounds; stopped: answered",
    ]


def test_render_flags_unverified_numbers_and_revisions() -> None:
    text = cli.render(StrategistAnswer(question="q", text="About 44 laps.", ungrounded=["44"], revisions=2))

    assert "  check NOT VERIFIED: 44 not found in the tool results" in text
    assert "  check revised 2 time(s) for ungrounded numbers" in text


@pytest.mark.parametrize("raw", ["winner", "=code", "winner=  "])
def test_a_malformed_claim_is_an_error(
    raw: str, fake: FakeStrategist, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--claim", raw, "Who won?"]) == 1
    assert "--claim must look like name=description" in capsys.readouterr().err
    assert fake.asked == []


def test_no_llm_key_says_which_to_set(fake: FakeStrategist, capsys: pytest.CaptureFixture[str]) -> None:
    fake.error = NoProvidersConfiguredError("none")

    assert cli.main(["Who won?"]) == 2
    assert "set GROQ_API_KEY or GEMINI_API_KEY" in capsys.readouterr().err


def test_a_failing_model_is_reported(fake: FakeStrategist, capsys: pytest.CaptureFixture[str]) -> None:
    fake.error = AllProvidersFailedError([])

    assert cli.main(["Who won?"]) == 1
    assert capsys.readouterr().err.startswith("error: ")


def test_errors_inside_task_groups_are_reported_plainly(
    fake: FakeStrategist, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.error = ExceptionGroup("task group", [AllProvidersFailedError([])])

    assert cli.main(["Who won?"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: All LLM providers failed")
    assert "Traceback" not in err


def test_a_server_that_does_not_start_is_reported(
    fake: FakeStrategist, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.error = ServerStartError("pitwall-mcp did not answer")

    assert cli.main(["Who won?"]) == 1
    assert capsys.readouterr().err == "error: pitwall-mcp did not answer\n"
