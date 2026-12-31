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


def strategist(
    llm: ScriptedLLM, server: FakeServer | None = None, *, resolve: bool = False, **limits: Any
) -> Strategist:
    return Strategist(
        llm,
        server or FakeServer(),
        limits=Limits(**limits),
        today=date(2026, 12, 16),
        resolve_sessions=resolve,
    )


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
    assert "11388 | 2026 | Singapore Grand Prix | Race | Singapore | Singapore | loaded" in first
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

    answer = await strategist(llm, max_revisions=0).ask(QUESTION, CLAIMS)

    assert answer.claims == {"plan_faster": None, "delta_s": 1.7}
    assert answer.ungrounded == ["delta_s=1.7"]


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


async def test_model_failures_reach_the_caller() -> None:
    llm = ScriptedLLM([RATE_LIMITED])

    with pytest.raises(AllProvidersFailedError):
        await strategist(llm).ask("Who won?")
    assert llm.replies == []  # no retry here: the gateway waits for rate limits


# --- the grounding verifier ---------------------------------------------------------------------


async def test_a_grounded_answer_is_returned_as_is() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[SIMULATE]),
            Analysis(enough=True),
            Draft(text="No: 1.7 s slower over 28 laps of softs, still P2.", claims={"delta_s": 1.734}),
        ]
    )

    answer = await strategist(llm).ask(QUESTION + " Softs for 28 laps.", CLAIMS)

    assert answer.grounded
    assert answer.revisions == 0
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse", "answer"]


async def test_an_ungrounded_answer_goes_back_to_gather_the_missing_data() -> None:
    server = FakeServer()
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[FIND]),
            Analysis(enough=True),
            Draft(text="Leclerc finished 9.5 s behind."),  # nothing fetched says 9.5
            Analysis(enough=False, calls=[RESULTS]),
            Analysis(enough=True),
            Draft(text="Leclerc finished 9.501 s behind."),
        ]
    )

    answer = await strategist(llm, server).ask("How far behind was Leclerc in Singapore?")

    assert answer.text == "Leclerc finished 9.501 s behind."
    assert answer.grounded
    assert answer.revisions == 1
    assert [c.name for c in answer.tool_calls] == ["list_sessions", "get_results"]
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse", "answer", "analyse", "analyse", "answer"]
    revise_analyse, final_answer = llm.prompts[3], llm.prompts[5]
    assert "these numbers are not in any tool result: 9.5. If a tool can provide them" in revise_analyse
    assert "Your previous answer:\nLeclerc finished 9.5 s behind." in final_answer
    assert "Rewrite the answer" in final_answer
    assert "rejected" not in llm.prompts[1]  # no feedback before the first answer


async def test_without_data_budget_the_revision_goes_straight_to_answer() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[RESULTS]),
            Analysis(enough=True),
            Draft(text="He won by 12.3 s."),
            Draft(text="He won by 9.501 s."),
        ]
    )

    answer = await strategist(llm, max_tool_calls=1).ask("By how much did VER win?")

    assert answer.grounded
    assert answer.revisions == 1
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse", "answer", "answer"]
    assert "not in any tool result: 12.3" in llm.prompts[-1]


async def test_after_the_last_revision_the_ungrounded_numbers_are_reported() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="No data needed."),
            Draft(text="About 42 laps."),
            Analysis(enough=True),  # revision 1: no data to add
            Draft(text="About 43 laps."),
            Analysis(enough=True),  # revision 2
            Draft(text="About 44 laps.", claims={"laps": 44}),
        ]
    )

    answer = await strategist(llm, max_revisions=2).ask("How long is a stint?")

    assert answer.text == "About 44 laps."
    assert answer.ungrounded == ["44", "laps=44"]
    assert not answer.grounded
    assert answer.revisions == 2
    assert llm.replies == []


async def test_ungrounded_claims_are_revised_too() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[SIMULATE]),
            Analysis(enough=True),
            Draft(text="No.", claims={"plan_faster": False, "delta_s": 1.8}),
            Analysis(enough=True),
            Draft(text="No.", claims={"plan_faster": False, "delta_s": 1.734}),
        ]
    )

    answer = await strategist(llm).ask(QUESTION, CLAIMS)

    assert answer.claims["delta_s"] == 1.734
    assert answer.revisions == 1
    assert "delta_s=1.8" in llm.prompts[3]


async def test_an_answer_repeating_the_same_text_still_stops() -> None:
    llm = ScriptedLLM([Plan(approach="-"), Draft(text="7 s."), Draft(text="7 s."), Draft(text="7 s.")])

    answer = await strategist(llm, max_tool_calls=0).ask("How long is a pit stop?")

    assert answer.revisions == 2
    assert answer.ungrounded == ["7"]


# --- token diet: answers in analyse, reasoning effort, the answer prompt, the resolver -----------


async def test_analyse_can_answer_and_skip_the_answer_step() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[SIMULATE]),
            Analysis(enough=True, text="No: 1.7 s slower, still P2.", claims={"delta_s": 1.734, "extra": 1}),
        ]
    )

    answer = await strategist(llm).ask(QUESTION, CLAIMS)

    assert answer.text == "No: 1.7 s slower, still P2."
    assert answer.claims == {"plan_faster": None, "delta_s": 1.734}
    assert answer.grounded
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse"]
    assert 'When enough is true, also write the answer in "text"' in llm.prompts[1]
    assert "exactly these keys:\n- plan_faster" in llm.prompts[1]


async def test_an_ungrounded_answer_from_analyse_is_revised_through_analyse() -> None:
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[SIMULATE]),
            Analysis(enough=True, text="About 1.9 s slower."),
            Analysis(enough=True, text="1.734 s slower."),
        ]
    )

    answer = await strategist(llm).ask(QUESTION)

    assert answer.text == "1.734 s slower."
    assert answer.revisions == 1
    assert [s.step for s in answer.llm_steps] == ["plan", "analyse", "analyse"]
    assert "Your previous answer:\nAbout 1.9 s slower." in llm.prompts[2]


async def test_plan_and_analyse_reason_at_low_effort_and_answer_does_not() -> None:
    llm = ScriptedLLM([Plan(approach="-", calls=[RESULTS]), Analysis(enough=True), Draft(text="VER won.")])

    await strategist(llm).ask("Who won?")

    assert llm.options == [
        {"reasoning_effort": "low", "name": "strategist.plan"},
        {"reasoning_effort": "low", "name": "strategist.analyse"},
        {"name": "strategist.answer"},
    ], "each call is named after its step, for its trace"


async def test_no_reasoning_effort_sends_none() -> None:
    llm = ScriptedLLM([Plan(approach="-"), Draft(text="Hi.")])

    await strategist(llm, reasoning_effort=None).ask("Hello?")

    assert llm.options == [{"name": "strategist.plan"}, {"name": "strategist.answer"}]


async def test_the_answer_step_has_the_rules_but_not_the_tool_catalog() -> None:
    llm = ScriptedLLM([Plan(approach="-"), Draft(text="Hi.")])

    await strategist(llm).ask("Hello?")

    plan_system, answer_system = llm.systems
    assert "### simulate_strategy" in plan_system
    assert "### " not in answer_system
    assert "Never calculate a number yourself" in answer_system
    assert "Tools:" in plan_system
    assert "Tools:" not in answer_system


async def test_a_resolved_race_is_handed_to_the_plan() -> None:
    server = FakeServer()
    llm = ScriptedLLM([Plan(approach="-", calls=[RESULTS]), Analysis(enough=True, text="VER won from P1.")])

    answer = await strategist(llm, server, resolve=True).ask("Who won Singapore 2026?")

    assert answer.resolved == ["2026 Singapore Grand Prix Race = session_key 11388 (loaded)"]
    assert server.calls[0] == ("list_sessions", {"year": 2026, "session_name": "Race", "limit": 50})
    assert [c.name for c in answer.tool_calls] == ["list_sessions", "get_results"]
    assert answer.rounds == 1  # the lookup is not a round
    assert "Already looked up for you (from the question): 2026 Singapore Grand Prix Race" in llm.prompts[0]
    assert "11388 | 2026 | Singapore Grand Prix" in llm.prompts[0]


async def test_without_a_match_the_plan_gets_no_hint() -> None:
    llm = ScriptedLLM([Plan(approach="-", calls=[FIND]), Analysis(enough=True, text="VER won.")])

    answer = await strategist(llm, resolve=True).ask("Who won Singapore?")  # no season named

    assert answer.resolved == []
    assert "Already looked up" not in llm.prompts[0]
