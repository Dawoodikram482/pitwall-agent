"""The strategist graph, with a scripted model and an in-memory server."""

from datetime import date
from typing import Any

import pytest
from agent_core.llm import AllProvidersFailedError
from agent_core.llm.errors import ProviderFailure

from pitwall_agent.strategist import ClaimSpec, Limits, Strategist
from pitwall_agent.strategist.models import Analysis, Draft, Plan, PlannedCall
from tests.strategist.fakes import FakeServer, ScriptedLLM

pytestmark = pytest.mark.anyio

FIND = PlannedCall(tool="list_sessions", arguments={"year": 2026, "event": "Singapore"})
RESULTS = PlannedCall(tool="get_results", arguments={"session_key": 11388})
ONE_STOP = [{"compound": "SOFT", "laps": 28}, {"compound": "MEDIUM", "laps": 34}]
SIMULATE = PlannedCall(
    tool="simulate_strategy", arguments={"session_key": 11388, "driver": "LEC", "stints": ONE_STOP}
)
QUESTION = "Would Leclerc have beaten Verstappen in Singapore on a one-stop?"
CLAIMS = [
    ClaimSpec(name="plan_faster", description="True if faster"),
    ClaimSpec(name="delta_s", description="Delta"),
]


def strategist(llm: ScriptedLLM, server: FakeServer | None = None, **limits: Any) -> Strategist:
    limits.setdefault("llm_retry_wait_s", 0)
    return Strategist(llm, server or FakeServer(), limits=Limits(**limits), today=date(2026, 12, 16))


RATE_LIMITED = AllProvidersFailedError([ProviderFailure("groq", "rate limited (HTTP 429)", 1)])


async def test_plans_gathers_over_rounds_and_answers() -> None:
    server = FakeServer()
    llm = ScriptedLLM(
        [
            Plan(approach="Find the race, then simulate.", calls=[FIND]),
            Analysis(findings=["Singapore is 11388"], enough=False, calls=[SIMULATE]),
            Analysis(findings=["delta_s 1.734, P2"], enough=True),
            Draft(
                text="No: 1.734 s slower, still P2.", claims={"plan_faster": False, "delta_s": 1.734, "x": 1}
            ),
        ]
    )

    answer = await strategist(llm, server).ask(QUESTION, CLAIMS)

    assert answer.text == "No: 1.734 s slower, still P2."
    assert answer.claims == {"plan_faster": False, "delta_s": 1.734}  # extra key dropped
    assert answer.approach == "Find the race, then simulate."
    assert answer.findings == ["delta_s 1.734, P2"]
    assert [c.name for c in answer.tool_calls] == ["list_sessions", "simulate_strategy"]
    assert answer.tool_calls[1].result["delta_s"] == 1.734
    assert answer.rounds == 2
    assert answer.stopped == "answered"
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse", "analyse", "answer"]
    assert answer.tokens == 4 * 120
    assert server.calls == [("list_sessions", FIND.arguments), ("simulate_strategy", SIMULATE.arguments)]

    plan, first, second, final = llm.prompts
    assert "plan_faster: True if faster" in plan
    assert "round 1 of 4" in first
    assert "11388 | 2026 | Singapore Grand Prix | Race | loaded" in first
    assert "[2] simulate_strategy(session_key=11388, driver='LEC'" in second
    assert "delta_s: 1.734" in final
    assert "exactly these keys:\n- plan_faster: True if faster\n- delta_s: Delta" in final
    assert "Today is 2026-12-16" in llm.systems[0]
    assert "### simulate_strategy" in llm.systems[0]


async def test_a_question_without_data_goes_straight_to_the_answer() -> None:
    llm = ScriptedLLM([Plan(approach="No data needed."), Draft(text="I answer F1 strategy questions.")])

    answer = await strategist(llm).ask("What can you do?")

    assert answer.tool_calls == []
    assert answer.rounds == 0
    assert answer.stopped == "answered"
    assert answer.claims == {}
    assert "(no tool calls were made)" in llm.prompts[-1]
    assert 'Set "claims" to {}.' in llm.prompts[-1]


async def test_missing_claims_become_null() -> None:
    llm = ScriptedLLM([Plan(approach="-"), Draft(text="Not sure.", claims={"delta_s": 1.7})])

    answer = await strategist(llm).ask(QUESTION, CLAIMS)

    assert answer.claims == {"plan_faster": None, "delta_s": 1.7}


async def test_invalid_and_failing_calls_are_recorded_and_shown_to_the_model() -> None:
    server = FakeServer(fail={"get_results": "There is no session 999."})
    bad = PlannedCall(tool="get_results", arguments={"session": 999})
    failing = PlannedCall(tool="get_results", arguments={"session_key": 999})
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[bad, failing]),
            Analysis(enough=True),
            Draft(text="That session does not exist."),
        ]
    )

    answer = await strategist(llm, server).ask("Who won session 999?")

    not_sent, failed = answer.tool_calls
    assert not_sent.error is not None
    assert not_sent.error.startswith("not sent: missing required argument(s) session_key")
    assert failed.error == "There is no session 999."
    assert not failed.ok
    assert failed.result is None
    assert server.calls == [("get_results", {"session_key": 999})]  # the invalid call never left
    assert "ERROR: not sent: missing required" in llm.prompts[1]
    assert "ERROR: There is no session 999." in llm.prompts[1]


async def test_a_call_is_never_made_twice() -> None:
    server = FakeServer()
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[RESULTS, RESULTS]),
            Analysis(enough=False, calls=[RESULTS, FIND]),
            Analysis(enough=True),
            Draft(text="VER won."),
        ]
    )

    answer = await strategist(llm, server).ask("Who won?")

    assert [c.name for c in answer.tool_calls] == ["get_results", "list_sessions"]
    assert len(server.calls) == 2


async def test_only_repeats_left_means_stop_gathering() -> None:
    llm = ScriptedLLM(
        [Plan(approach="-", calls=[RESULTS]), Analysis(enough=False, calls=[RESULTS]), Draft(text="VER won.")]
    )

    answer = await strategist(llm).ask("Who won?")

    assert answer.stopped == "no new calls"
    assert answer.rounds == 1


async def test_the_round_limit_forces_an_answer() -> None:
    keys = iter(range(1, 100))

    def more(_: str) -> Analysis:
        return Analysis(
            enough=False, calls=[PlannedCall(tool="get_results", arguments={"session_key": next(keys)})]
        )

    llm = ScriptedLLM([Plan(approach="-", calls=[RESULTS]), more, more, Draft(text="Partial answer.")])

    answer = await strategist(llm, max_rounds=2).ask("Who won everything?")

    assert answer.stopped == "round limit"
    assert answer.rounds == 2
    assert "This was the last round" not in llm.prompts[1]
    assert "This was the last round" in llm.prompts[2]


async def test_the_tool_call_limit_caps_calls_and_forces_an_answer() -> None:
    calls = [PlannedCall(tool="get_results", arguments={"session_key": n}) for n in range(1, 6)]
    llm = ScriptedLLM(
        [Plan(approach="-", calls=calls), Analysis(enough=False, calls=[FIND]), Draft(text="Done.")]
    )

    answer = await strategist(llm, max_tool_calls=3).ask("Who won all five?")

    assert len(answer.tool_calls) == 3
    assert answer.stopped == "tool-call limit"
    assert "This was the last round" in llm.prompts[1]


async def test_results_share_the_context_budget() -> None:
    llm = ScriptedLLM([Plan(approach="-", calls=[RESULTS, FIND]), Analysis(enough=True), Draft(text="VER.")])

    await strategist(llm, context_chars=120, result_chars=10_000).ask("Who won?")

    assert "more lines not shown" in llm.prompts[1]


async def test_the_catalog_is_read_once() -> None:
    server = FakeServer()
    llm = ScriptedLLM([Plan(approach="-"), Draft(text="a"), Plan(approach="-"), Draft(text="b")])
    agent = strategist(llm, server)

    await agent.ask("one")
    await agent.ask("two")

    assert server.spec_requests == 1


async def test_a_rate_limited_step_waits_and_tries_again() -> None:
    llm = ScriptedLLM([RATE_LIMITED, RATE_LIMITED, Plan(approach="-"), Draft(text="VER won.")])

    answer = await strategist(llm).ask("Who won?")

    assert answer.text == "VER won."
    assert [s.step for s in answer.llm_steps] == ["plan", "answer"]


async def test_waits_double_between_tries() -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    from pitwall_agent.strategist.catalog import ToolCatalog
    from pitwall_agent.strategist.graph import StrategistGraph
    from tests.strategist.fakes import SPECS

    llm = ScriptedLLM([RATE_LIMITED, RATE_LIMITED, Plan(approach="-"), Draft(text="ok")])
    graph = StrategistGraph(
        llm, FakeServer(), ToolCatalog(SPECS), Limits(llm_retry_wait_s=5), date(2026, 12, 16), sleep=sleep
    )

    await graph.graph.ainvoke({"question": "q", "claims": []})

    assert waits == [5, 10]


async def test_model_failures_reach_the_caller_after_the_retries() -> None:
    llm = ScriptedLLM([RATE_LIMITED, RATE_LIMITED, RATE_LIMITED])

    with pytest.raises(AllProvidersFailedError):
        await strategist(llm, llm_retries=2).ask("Who won?")
    assert llm.replies == []
