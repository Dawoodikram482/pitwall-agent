"""The committed questions file and answer key are valid and complete."""

from collections import Counter

import pytest
from pydantic import ValidationError

from pitwall_agent.evals.answer_key import load_key, load_questions
from pitwall_agent.evals.schema import Fact, Question, QuestionSet

QUESTIONS = load_questions()
KEY = load_key()


def test_forty_questions_across_every_category() -> None:
    categories = Counter(q.category for q in QUESTIONS.questions)

    assert len(QUESTIONS.questions) == 40
    assert set(categories) == {"results", "strategy", "pit_stops", "neutralisations", "pace", "what_if"}
    assert categories["what_if"] == 10
    assert len({q.session_key for q in QUESTIONS.questions}) >= 15  # many different races


def test_the_answer_key_matches_the_questions() -> None:
    assert KEY.question_set == QUESTIONS.name
    assert KEY.question_set_version == QUESTIONS.version
    for question in QUESTIONS.questions:
        assert set(KEY.answers[question.id]) == {f.name for f in question.facts}, question.id
        assert all(v is not None for v in KEY.answers[question.id].values())


def test_every_what_if_plan_covers_the_race_distance() -> None:
    distances = {
        q.session_key: sum(s["laps"] for s in q.facts[0].arguments["stints"])
        for q in QUESTIONS.questions
        if q.category == "what_if"
    }
    for question in (q for q in QUESTIONS.questions if q.category == "what_if"):
        for fact in question.facts:
            assert sum(s["laps"] for s in fact.arguments["stints"]) == distances[question.session_key]


def test_known_answers_from_the_data() -> None:
    assert KEY.answers["q01"] == {"winner": "VER", "winner_grid": 1}
    assert KEY.answers["q07"]["compounds"] == ["SOFT", "MEDIUM"]
    assert KEY.answers["q31"]["estimated_position"] == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tool": "sql"}, "unknown tool"),
        ({"tolerance": 0.5}, "tolerance only applies"),
        ({"name": "Bad Name"}, "String should match pattern"),
    ],
)
def test_invalid_facts_are_rejected(change: dict[str, object], message: str) -> None:
    fact = {"name": "x", "description": "x", "tool": "get_results", "arguments": {}, "path": "a"} | change
    with pytest.raises(ValidationError, match=message):
        Fact.model_validate(fact)


def test_invalid_questions_are_rejected() -> None:
    fact = {"name": "x", "description": "x", "tool": "get_results", "arguments": {}, "path": "a"}
    base = {
        "id": "q01", "category": "results", "difficulty": "easy", "race": "r", "session_key": 1,
        "question": "?", "facts": [fact], "expected_tools": ["get_results"],
    }  # fmt: skip
    with pytest.raises(ValidationError, match="fact names must be unique"):
        Question.model_validate(base | {"facts": [fact, fact]})
    with pytest.raises(ValidationError, match="unknown expected tools"):
        Question.model_validate(base | {"expected_tools": ["get_results", "nope"]})
    with pytest.raises(ValidationError, match="not in expected_tools"):
        Question.model_validate(base | {"expected_tools": ["pit_loss"]})
    with pytest.raises(ValidationError, match="question ids must be unique"):
        QuestionSet.model_validate({"name": "n", "version": 1, "description": "d", "questions": [base, base]})
    assert (
        QuestionSet.model_validate({"name": "n", "version": 1, "description": "d", "questions": [base]})
        .question("q01")
        .id
        == "q01"
    )
