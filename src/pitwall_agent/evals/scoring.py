"""Score an agent's answer: correctness, tool use and grounding.

- **Correctness**: the share of the question's facts the answer states correctly (exact,
  within tolerance for numbers, or the same list in order). A question passes when every
  fact is correct.
- **Tool use**: the share of the question's expected tools the agent called.
- **Grounding**: the share of numbers in the answer's text found in what the agent had: its
  tool results, its call arguments and the question (to the precision written; lap times
  like 1:35.202 count as seconds; years are ignored). The rules live in
  :mod:`pitwall_agent.grounding`, which the strategist's verify step uses too.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from pitwall_agent import grounding
from pitwall_agent.evals.schema import AgentAnswer, AnswerKey, Fact, Question, QuestionSet


@dataclass(frozen=True)
class FactScore:
    """One fact: what was expected, what was claimed, and whether it matched."""

    name: str
    expected: Any
    claimed: Any
    correct: bool


@dataclass(frozen=True)
class Score:
    """The score of one answer."""

    question_id: str
    category: str
    correctness: float
    tool_use: float
    grounding: float
    facts: list[FactScore] = field(default_factory=list)
    missing_tools: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Every fact correct."""
        return self.correctness == 1.0


def score(question: Question, expected: dict[str, Any], answer: AgentAnswer) -> Score:
    """Score ``answer`` against the expected facts of ``question``."""
    facts = [
        FactScore(
            f.name,
            expected[f.name],
            answer.claims.get(f.name),
            matches(f, expected[f.name], answer.claims.get(f.name)),
        )
        for f in question.facts
    ]
    called = {call.name for call in answer.tool_calls}
    missing = [tool for tool in question.expected_tools if tool not in called]
    checked = grounding.check(answer.text, answer.tool_calls, question=question.question)
    return Score(
        question_id=question.id,
        category=question.category,
        correctness=sum(f.correct for f in facts) / len(facts),
        tool_use=1 - len(missing) / len(question.expected_tools),
        grounding=checked.score,
        facts=facts,
        missing_tools=missing,
        ungrounded=checked.ungrounded_raw,
    )


def score_all(questions: QuestionSet, key: AnswerKey, answers: list[AgentAnswer]) -> list[Score]:
    """Score every answer; questions without an answer score zero."""
    by_id = {a.question_id: a for a in answers}
    return [
        score(q, key.answers[q.id], by_id.get(q.id) or AgentAnswer(question_id=q.id, text=""))
        for q in questions.questions
    ]


# --- matching ------------------------------------------------------------------------------------


def matches(fact: Fact, expected: Any, claimed: Any) -> bool:  # noqa: ANN401
    """Whether a claimed value matches the expected one under the fact's kind."""
    if claimed is None:
        return False
    if fact.kind == "number":
        number = _as_number(claimed)
        return number is not None and abs(number - float(expected)) <= fact.tolerance + 1e-9
    if fact.kind == "list":
        return isinstance(claimed, list) and [_norm(c) for c in claimed] == [_norm(e) for e in expected]
    return bool(_norm(claimed) == _norm(expected))


def _norm(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        if text in ("TRUE", "YES"):
            return True
        if text in ("FALSE", "NO"):
            return False
        if re.fullmatch(r"P?\d+", text):
            return int(text.lstrip("P"))
        return text
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _as_number(value: Any) -> float | None:  # noqa: ANN401
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        found = grounding.numbers_in_text(value)
        return found[0].value if found else None
    return None
