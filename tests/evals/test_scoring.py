"""Scoring answers on correctness, tool use and grounding."""

import pytest

from pitwall_agent.evals.answer_key import load_key, load_questions
from pitwall_agent.evals.report import by_category, render, summarise
from pitwall_agent.evals.schema import AgentAnswer, Fact, ToolCall
from pitwall_agent.evals.scoring import matches, numbers_in, numbers_in_text, score, score_all

QUESTIONS = load_questions()
KEY = load_key()
Q31 = QUESTIONS.question("q31")
SIM_RESULT = {
    "delta_s": 1.734,
    "estimated_position": 2,
    "verdict": "The plan is 1.7 s slower than what LEC did.",
}


def answer(text: str, claims: dict[str, object], tools: list[str] | None = None) -> AgentAnswer:
    calls = [ToolCall(name=t, arguments={}, result=SIM_RESULT) for t in (tools or ["simulate_strategy"])]
    return AgentAnswer(question_id="q31", text=text, claims=claims, tool_calls=calls)


def test_a_correct_grounded_answer_scores_full_marks() -> None:
    result = score(
        Q31,
        KEY.answers["q31"],
        answer(
            "No. In 2026 the one-stop is 1.7 s slower (1.734 s), so Leclerc still finishes P2.",
            {"plan_faster": False, "delta_s": 1.7, "estimated_position": "P2"},
        ),
    )

    assert result.passed
    assert (result.correctness, result.tool_use, result.grounding) == (1.0, 1.0, 1.0)


def test_wrong_facts_missing_tools_and_invented_numbers_are_caught() -> None:
    result = score(
        Q31,
        KEY.answers["q31"],
        answer("Yes, he would win by 3.2 s.", {"plan_faster": True, "delta_s": -3.2}, tools=["get_results"]),
    )

    assert not result.passed
    assert result.correctness == 0.0  # wrong sign, wrong delta, no position
    assert result.tool_use == 0.0
    assert result.missing_tools == ["simulate_strategy"]
    assert result.ungrounded == ["3.2"]
    assert result.grounding == 0.0


def test_unanswered_questions_score_zero() -> None:
    scores = score_all(QUESTIONS, KEY, [])

    assert len(scores) == 40
    assert all(s.correctness == 0 and s.tool_use == 0 for s in scores)
    assert all(s.grounding == 1.0 for s in scores)  # no numbers, nothing invented


def fact(kind: str = "exact", tolerance: float = 0.0) -> Fact:
    return Fact.model_validate(
        {"name": "a", "description": "", "tool": "get_results", "arguments": {}, "path": "x", "kind": kind,
         "tolerance": tolerance}
    )  # fmt: skip


@pytest.mark.parametrize(
    ("fact_", "expected", "claimed", "result"),
    [
        (fact(), "VER", " ver ", True),
        (fact(), 2, "P2", True),
        (fact(), 2, 2.0, True),
        (fact(), False, "no", True),
        (fact(), True, "yes", True),
        (fact(), 1, None, False),
        (fact("number", 0.5), 24.18, "24.5 s", True),
        (fact("number", 0.5), 24.18, 25.0, False),
        (fact("number"), 12.0, True, False),
        (fact("number"), 12.0, "none", False),
        (fact("number"), 12.0, [12], False),
        (fact("list"), ["SOFT", "MEDIUM"], ["soft", "medium"], True),
        (fact("list"), ["SOFT", "MEDIUM"], ["MEDIUM", "SOFT"], False),
        (fact("list"), ["SOFT"], "SOFT", False),
    ],
)
def test_matching(fact_: Fact, expected: object, claimed: object, result: bool) -> None:
    assert matches(fact_, expected, claimed) is result


def test_numbers_in_text_reads_lap_times_and_ignores_years() -> None:
    found = numbers_in_text("In 2026 his best was 1:35.202 on lap 41, 0.07 s quicker; gap -9.5 s.")

    assert [(raw, round(value, 3), decimals) for raw, value, decimals in found] == [
        ("1:35.202", 95.202, 3),
        ("41", 41.0, 0),
        ("0.07", 0.07, 2),
        ("-9.5", -9.5, 1),
    ]


def test_numbers_in_tool_results_include_strings() -> None:
    assert numbers_in({"a": 1, "b": [2.5, "lap 7"], "c": True, "d": None, "e": object()}) == [1.0, 2.5, 7.0]


def test_grounding_accepts_rounding_and_magnitude() -> None:
    call = ToolCall(name="gap_history", result={"gap_to_reference_s": -9.501, "best_lap_s": 95.202})
    good = AgentAnswer(question_id="q30", text="He led by 9.5 s; best lap 1:35.2.", tool_calls=[call])
    bad = AgentAnswer(question_id="q30", text="He led by 9.7 s.", tool_calls=[call])
    question = QUESTIONS.question("q30")

    assert score(question, KEY.answers["q30"], good).grounding == 1.0
    assert score(question, KEY.answers["q30"], bad).ungrounded == ["9.7"]


def test_report() -> None:
    scores = score_all(
        QUESTIONS,
        KEY,
        [
            answer(
                "Still P2, 1.734 s slower.", {"plan_faster": False, "delta_s": 1.73, "estimated_position": 2}
            )
        ],
    )

    overall = summarise(scores)
    categories = by_category(scores)
    text = render(scores, "Strategy eval")

    assert (overall.questions, overall.passed) == (40, 1)
    assert categories["what_if"].passed == 1
    assert text.startswith("# Strategy eval")
    assert "| All | 40 | 1 |" in text
    assert "- **q01**: winner: expected 'VER', got None" in text
    assert summarise([]).correctness == 0.0
