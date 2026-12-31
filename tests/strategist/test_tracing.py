"""The strategist's Langfuse traces: one span per question, every tool call inside it."""

from datetime import date

import pytest

from pitwall_agent.mcp_client import ToolCallError
from pitwall_agent.strategist import Limits, Strategist
from pitwall_agent.strategist.agent import TracedTools
from pitwall_agent.strategist.models import Analysis, Draft, Plan, PlannedCall
from tests.langfuse_collector import collector
from tests.strategist.fakes import FakeServer, ScriptedLLM

pytestmark = pytest.mark.anyio

FIND = PlannedCall(tool="list_sessions", arguments={"year": 2026, "event": "Singapore"})
RESULTS = PlannedCall(tool="get_results", arguments={"session_key": 11388})


async def test_tool_calls_are_spans_inside_the_question_through_the_graph() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="Find the race, then the results.", calls=[FIND, RESULTS]),
            Analysis(findings=["VER won"], enough=True, text="Verstappen won.", claims={}),
        ]
    )
    with collector() as (seen, tracing):
        server = TracedTools(FakeServer(fail={"get_results": "session not loaded"}), tracing)
        agent = Strategist(
            llm, server, limits=Limits(), today=date(2026, 12, 30), resolve_sessions=False, tracing=tracing
        )
        with tracing.span("eval q01", tags=["eval"], session_id="eval-r2"):
            answer = await agent.ask("Who won Singapore 2026?")

    assert answer.text == "Verstappen won."
    question, strategist = seen.named("eval q01"), seen.named("strategist")
    assert strategist["parent"] == question["id"]
    assert strategist["type"] == "agent"
    found, results = seen.named("list_sessions"), seen.named("get_results")
    assert found["parent"] == results["parent"] == strategist["id"], "tool spans sit inside the question"
    assert (found["type"], found["level"]) == ("tool", None)
    assert results["level"] == "ERROR", "a tool error marks its span"
    assert {s["trace"] for s in seen.spans} == {question["trace"]}
    assert {s["session"] for s in seen.spans} == {"eval-r2"}


async def test_traced_tools_pass_specs_and_errors_through() -> None:
    with collector() as (_, tracing):
        server = TracedTools(FakeServer(fail={"get_results": "boom"}), tracing)
        assert (await server.tool_specs())[0].name == "list_sessions"
        with pytest.raises(ToolCallError, match="boom"):
            await server.call("get_results", {"session_key": 1})


async def test_model_steps_carry_prompt_cache_hits() -> None:
    llm = ScriptedLLM([Plan(approach="Nothing to fetch.", calls=[]), Draft(text="No data.", claims={})])
    answer = await Strategist(llm, FakeServer(), resolve_sessions=False).ask("Hello?")

    assert [s.cached_prompt_tokens for s in answer.llm_steps] == [60, 60]
    assert answer.cached_prompt_tokens == 120
