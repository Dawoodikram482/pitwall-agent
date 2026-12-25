"""The post-race debrief: four grounded questions, assembled into Markdown."""

from collections.abc import Sequence
from datetime import date

import pytest
from agent_core.contract import AgentError, RunRequest
from agent_core.llm import AllProvidersFailedError
from fastapi.testclient import TestClient

from pitwall_agent.api.app import create_app
from pitwall_agent.contract import DEBRIEF_SKILL_ID, PitWallAgent
from pitwall_agent.debrief import SECTIONS, Debriefer, RaceRef, render
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.strategist.models import ClaimSpec, LLMStep, StrategistAnswer

pytestmark = pytest.mark.anyio

QATAR = RaceRef(session_key=9970, meeting_name="Qatar Grand Prix", year=2026, meeting_key=1305)


def answer(question: str, text: str, *, ungrounded: Sequence[str] = ()) -> StrategistAnswer:
    return StrategistAnswer(
        question=question,
        text=text,
        tool_calls=[ToolCall(name="get_results", arguments={"session_key": 9970}, result={})],
        ungrounded=list(ungrounded),
        llm_steps=[
            LLMStep(
                step="plan", provider="groq", model="gpt-oss-120b", prompt_tokens=40, completion_tokens=10
            )
        ],
    )


class ScriptedStrategist:
    """Answers each section from a script, and records the questions."""

    def __init__(self, *, unchecked: str | None = None, fail_on: str | None = None) -> None:
        self.questions: list[str] = []
        self.unchecked = unchecked
        self.fail_on = fail_on

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        self.questions.append(question)
        section = next(s for s in SECTIONS if s.ask(QATAR) == question)
        if section.id == self.fail_on:
            raise AllProvidersFailedError([])
        ungrounded = ["3.2"] if section.id == self.unchecked else []
        return answer(question, f"Answer for {section.title}.", ungrounded=ungrounded)


async def test_each_section_is_one_question_naming_the_race_and_its_session() -> None:
    strategist = ScriptedStrategist()

    debrief = await Debriefer(strategist).write(QATAR, today=date(2026, 11, 30))

    assert len(strategist.questions) == 4
    assert all("the 2026 Qatar Grand Prix (race session_key 9970)" in q for q in strategist.questions)
    assert [s.id for s in debrief.sections] == ["result", "strategy", "neutralisations", "pace"]
    assert debrief.grounded
    assert debrief.tokens == 200


async def test_the_markdown_has_a_title_every_section_and_how_it_was_made() -> None:
    debrief = await Debriefer(ScriptedStrategist()).write(QATAR, today=date(2026, 11, 30))
    md = debrief.markdown

    assert md.startswith("# 2026 Qatar Grand Prix: race debrief\n")
    assert "_Draft written by Pit Wall on 2026-11-30 from race session 9970." in md
    for title in ("## Result", "## Strategy and pit stops", "## Safety cars and key moments", "## Pace"):
        assert title in md
    assert "Answer for Pace." in md
    assert (
        "4 questions to the strategist, 4 tool calls, 4 model calls (200 tokens) on groq/gpt-oss-120b." in md
    )
    assert "Every section passed the grounding check._" in md
    assert "Check before publishing" not in md


async def test_a_section_with_unchecked_numbers_is_flagged() -> None:
    debrief = await Debriefer(ScriptedStrategist(unchecked="strategy")).write(QATAR, today=date(2026, 11, 30))

    assert not debrief.grounded
    assert "> **Check before publishing:** these numbers were not found in the data: 3.2." in debrief.markdown
    assert "Sections to check: Strategy and pit stops._" in debrief.markdown


async def test_a_failing_section_fails_the_whole_debrief() -> None:
    with pytest.raises(AllProvidersFailedError):
        await Debriefer(ScriptedStrategist(fail_on="pace")).write(QATAR)


def test_render_without_models() -> None:
    md = render(QATAR, [], written_on=date(2026, 11, 30), models=[])

    assert "0 questions to the strategist" in md
    assert "on no model" in md


def debrief_request(**data: object) -> RunRequest:
    fields: dict[str, object] = {"session_key": 9970, "meeting_name": "Qatar Grand Prix", "year": 2026}
    return RunRequest(
        skill=DEBRIEF_SKILL_ID, input="2026 Qatar Grand Prix", data=fields | data, request_id="d-1"
    )


async def test_the_skill_returns_the_markdown_and_each_sections_check() -> None:
    result = await PitWallAgent(ScriptedStrategist(unchecked="result")).run(debrief_request(meeting_key=1305))

    assert result.status == "completed"
    assert result.output.startswith("# 2026 Qatar Grand Prix: race debrief")
    assert result.data["race"] == QATAR.model_dump()
    assert result.data["title"] == "2026 Qatar Grand Prix: race debrief"
    assert result.data["grounded"] is False
    assert result.data["sections"][0] == {
        "id": "result",
        "title": "Result",
        "grounded": False,
        "ungrounded": ["3.2"],
        "tool_calls": 1,
    }
    assert result.data["llm"] == {"calls": 4, "tokens": 200}


async def test_the_skill_refuses_an_incomplete_race_and_reports_rate_limits() -> None:
    with pytest.raises(AgentError) as bad:
        await PitWallAgent(ScriptedStrategist()).run(
            RunRequest(skill=DEBRIEF_SKILL_ID, input="Qatar", data={"meeting_name": "Qatar Grand Prix"})
        )
    with pytest.raises(AgentError) as limited:
        await PitWallAgent(ScriptedStrategist(fail_on="result")).run(debrief_request())

    assert (bad.value.code, bad.value.status_code) == ("invalid_input", 400)
    assert "race.debrief" in bad.value.message
    assert (limited.value.code, limited.value.retryable) == ("llm_unavailable", True)


def test_the_skill_over_http() -> None:
    client = TestClient(create_app(agent=PitWallAgent(ScriptedStrategist())))

    response = client.post(
        "/v1/run",
        json={
            "skill": "race.debrief",
            "input": "2026 Qatar Grand Prix",
            "data": {"session_key": 9970, "meeting_name": "Qatar Grand Prix", "year": 2026},
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert "## Safety cars and key moments" in body["output"]
