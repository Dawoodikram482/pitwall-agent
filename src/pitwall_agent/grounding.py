"""Grounding: does every number an answer states come from data the agent actually had?

One definition, used twice: the strategist's verify step checks a draft before it is
returned, and the evals' grounding score measures the final answer. Both must agree, or
the agent would pass its own check and still lose points.

A number is **grounded** when it matches, at the precision it is written, a number in

- a tool result the agent received (including numbers inside result strings),
- the arguments of a tool call the agent made (the plan it simulated, the lap it asked for),
- or the question itself (the user's "28 laps").

"At the precision written" means 24.2 matches 24.182 (rounded to one decimal), but 24.3
does not. Signs are ignored, so a gap of -9.5 s may be written as 9.5 s. Lap times such as
1:35.202 are read as seconds, and years (1950 to 2100 without decimals) are not checked.
Everything else, including numbers the model calculated itself, is ungrounded.
"""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pitwall_agent.domain.tool_calls import ToolCall

_LAP_TIME = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2}(?:\.\d+)?)(?!\d)(?!\.\d)")
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.]*\d)")
_YEAR = range(1950, 2101)


@dataclass(frozen=True)
class WrittenNumber:
    """A number as the answer states it.

    Attributes:
        raw: As written ("1:35.202", "24.2"), prefixed with the claim's name for claims.
        value: Its value; lap times in seconds.
        decimals: Digits after the point, which set the tolerance of the match.
    """

    raw: str
    value: float
    decimals: int


@dataclass(frozen=True)
class Grounding:
    """The result of a grounding check."""

    checked: list[WrittenNumber] = field(default_factory=list)
    ungrounded: list[WrittenNumber] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        """True when every number checked was found."""
        return not self.ungrounded

    @property
    def score(self) -> float:
        """Share of checked numbers that were found; 1.0 when there were none."""
        return 1 - len(self.ungrounded) / len(self.checked) if self.checked else 1.0

    @property
    def ungrounded_raw(self) -> list[str]:
        """The ungrounded numbers as written."""
        return [n.raw for n in self.ungrounded]


def check(
    text: str,
    tool_calls: Iterable[ToolCall],
    *,
    question: str = "",
    claims: Mapping[str, Any] | None = None,
) -> Grounding:
    """Check the numbers in ``text`` (and in ``claims``, when given) against the sources."""
    available = sources(tool_calls, question)
    written = numbers_in_text(text) + numbers_in_claims(claims or {})
    missing = [n for n in written if not is_grounded(n, available)]
    return Grounding(checked=written, ungrounded=missing)


def sources(tool_calls: Iterable[ToolCall], question: str = "") -> list[float]:
    """Every number the agent had: results, call arguments and the question."""
    found = [n for call in tool_calls for n in numbers_in(call.result) + numbers_in(call.arguments)]
    return found + [n.value for n in numbers_in_text(question)]


def is_grounded(number: WrittenNumber, available: Sequence[float]) -> bool:
    """Whether ``number`` matches one of ``available`` at the precision it is written."""
    tolerance = 0.5 * 10**-number.decimals + 1e-9
    return any(abs(abs(number.value) - abs(n)) <= tolerance for n in available if math.isfinite(n))


def numbers_in_text(text: str) -> list[WrittenNumber]:
    """Numbers written in ``text``. Lap times become seconds; years are skipped."""
    found: list[WrittenNumber] = []
    for match in _LAP_TIME.finditer(text):
        seconds = int(match[1]) * 60 + float(match[2])
        found.append(WrittenNumber(match[0], seconds, _decimals(match[2])))
    remaining = _LAP_TIME.sub(" ", text)
    for match in _NUMBER.finditer(remaining):
        raw = match[0]
        value = float(raw)
        if "." not in raw and value.is_integer() and int(value) in _YEAR:
            continue
        found.append(WrittenNumber(raw, value, _decimals(raw)))
    return found


def numbers_in_claims(claims: Mapping[str, Any]) -> list[WrittenNumber]:
    """Numbers stated as claim values (booleans are not numbers), labelled ``name=value``."""
    found: list[WrittenNumber] = []
    for name, value in claims.items():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item):
                continue
            raw = repr(item)
            year = isinstance(item, int) and item in _YEAR
            if not year:
                found.append(WrittenNumber(f"{name}={raw}", float(item), _decimals(raw)))
    return found


def numbers_in(data: Any) -> list[float]:  # noqa: ANN401 - any JSON value
    """Every number in a JSON value, including numbers inside its strings."""
    if isinstance(data, bool) or data is None:
        return []
    if isinstance(data, int | float):
        return [float(data)]
    if isinstance(data, str):
        return [n.value for n in numbers_in_text(data)]
    if isinstance(data, dict):
        return [n for v in data.values() for n in numbers_in(v)]
    if isinstance(data, list):
        return [n for v in data for n in numbers_in(v)]
    return []


def _decimals(raw: str) -> int:
    if "e" in raw.lower():  # repr of a very small or large float; compare at full precision
        return 12
    return len(raw.split(".", 1)[1]) if "." in raw else 0
