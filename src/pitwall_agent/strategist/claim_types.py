"""Typed claims: a caller says what kind of value each claim is, and the agent keeps to it.

The answer's claims are what callers (the evals, the debrief, an API client) read instead of
the prose, so a claim of the wrong kind is a wrong answer even when the text is right: a
finishing position given as ``"HAM"``. Values that only differ in form are corrected in
code (``"4"`` to ``4``, ``"true"`` to ``True``); values that cannot be the requested kind are
reported, and the answer goes back for revision like one with an ungrounded number.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

ClaimType = Literal["integer", "number", "text", "list", "boolean"]

_BOOLEANS = {"true": True, "yes": True, "false": False, "no": False}


def coerce(value: Any, kind: ClaimType) -> tuple[Any, bool]:  # noqa: ANN401 - claims are JSON values
    """The value as ``kind``, and whether it fits; ``None`` (the data does not say) always fits."""
    if value is None:
        return None, True
    if kind == "integer":
        return _integer(value)
    if kind == "number":
        return _number(value)
    if kind == "boolean":
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str) and value.strip().lower() in _BOOLEANS:
            return _BOOLEANS[value.strip().lower()], True
        return value, False
    if kind == "list":
        return value, isinstance(value, list)
    if isinstance(value, (list, dict)):
        return value, False
    return (value if isinstance(value, str) else str(value)), True


def _integer(value: Any) -> tuple[Any, bool]:  # noqa: ANN401
    if isinstance(value, bool):
        return value, False
    if isinstance(value, int):
        return value, True
    if isinstance(value, float) and value.is_integer():
        return int(value), True
    if isinstance(value, str):
        text = value.strip().removeprefix("P").removesuffix(".0")
        if text.lstrip("-").isdigit():
            return int(text), True
    return value, False


def _number(value: Any) -> tuple[Any, bool]:  # noqa: ANN401
    if isinstance(value, bool):
        return value, False
    if isinstance(value, (int, float)):
        return value, True
    if isinstance(value, str):
        try:
            return float(value.strip()), True
        except ValueError:
            return value, False
    return value, False


def check(
    claims: Mapping[str, Any], kinds: Sequence[tuple[str, ClaimType | None]]
) -> tuple[dict[str, Any], list[str]]:
    """Claims with harmless differences corrected, and a line per claim of the wrong kind."""
    fixed = dict(claims)
    problems: list[str] = []
    for name, kind in kinds:
        if kind is None or name not in fixed:
            continue
        value, fits = coerce(fixed[name], kind)
        fixed[name] = value
        if not fits:
            problems.append(
                f"{name} must be {'an' if kind == 'integer' else 'a'} {kind}, not {fixed[name]!r}"
            )
    return fixed, problems


def kind_of(value: Any) -> ClaimType | None:  # noqa: ANN401
    """The claim type that fits a known value (for the evals, from the answer key)."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, str):
        return "text"
    return None
