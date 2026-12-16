"""Score an agent's answer: correctness, tool use and grounding.

- **Correctness**: the share of the question's facts the answer states correctly (exact,
  within tolerance for numbers, or the same list in order). A question passes when every
  fact is correct.
- **Tool use**: the share of the question's expected tools the agent called.
- **Grounding**: the share of numbers in the answer's text that appear in a tool result it
  received (to the precision written; lap times like 1:35.202 count as seconds). Years are
  ignored. A grounded answer quotes data; an ungrounded one invents or derives numbers.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any

from pitwall_agent.evals.schema import AgentAnswer, AnswerKey, Fact, Question, QuestionSet

_LAP_TIME = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2}(?:\.\d+)?)(?!\d)(?!\.\d)")
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.]*\d)")
_YEAR = range(1950, 2101)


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
    numbers = numbers_in_text(answer.text)
    available = [n for call in answer.tool_calls for n in numbers_in(call.result)]
    ungrounded = [raw for raw, value, decimals in numbers if not _grounded(value, decimals, available)]
    return Score(
        question_id=question.id,
        category=question.category,
        correctness=sum(f.correct for f in facts) / len(facts),
        tool_use=1 - len(missing) / len(question.expected_tools),
        grounding=1 - len(ungrounded) / len(numbers) if numbers else 1.0,
        facts=facts,
        missing_tools=missing,
        ungrounded=ungrounded,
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
        found = numbers_in_text(value)
        return found[0][1] if found else None
    return None


# --- grounding -----------------------------------------------------------------------------------


def numbers_in_text(text: str) -> list[tuple[str, float, int]]:
    """Numbers written in ``text``: (as written, value, decimals). Lap times become seconds."""
    found: list[tuple[str, float, int]] = []
    for match in _LAP_TIME.finditer(text):
        seconds = int(match[1]) * 60 + float(match[2])
        found.append((match[0], seconds, _decimals(match[2])))
    remaining = _LAP_TIME.sub(" ", text)
    for match in _NUMBER.finditer(remaining):
        raw = match[0]
        value = float(raw)
        if "." not in raw and value.is_integer() and int(value) in _YEAR:
            continue
        found.append((raw, value, _decimals(raw)))
    return found


def numbers_in(data: Any) -> list[float]:  # noqa: ANN401
    """Every number in a tool result, including numbers inside its strings."""
    if isinstance(data, bool) or data is None:
        return []
    if isinstance(data, int | float):
        return [float(data)]
    if isinstance(data, str):
        return [value for _, value, _ in numbers_in_text(data)]
    if isinstance(data, dict):
        return [n for v in data.values() for n in numbers_in(v)]
    if isinstance(data, list):
        return [n for v in data for n in numbers_in(v)]
    return []


def _decimals(raw: str) -> int:
    return len(raw.split(".", 1)[1]) if "." in raw else 0


def _grounded(value: float, decimals: int, available: list[float]) -> bool:
    """Matches a tool number at the precision written, also as a magnitude (a gap of -9.5 is 9.5 s)."""
    tolerance = 0.5 * 10**-decimals + 1e-9
    return any(abs(abs(value) - abs(n)) <= tolerance for n in available if math.isfinite(n))
