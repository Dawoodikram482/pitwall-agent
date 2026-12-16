"""A small path language into tool results.

Segments are separated by dots. A segment is a field name, optionally followed by one
selector in brackets:

- ``[0]``, ``[-1]``: an item by position;
- ``[*]``: every item (the rest of the path applies to each);
- ``[driver=VER]``: the first item whose field equals the value (numbers compare as numbers);
- ``[?status=DNF]``: every item whose field equals the value (a list, e.g. to count).

Examples: ``results[position=1].driver``, ``drivers[driver=LEC].pit_stops[*].lap``,
``stops_measured.green``.
"""

import re
from typing import Any

_SEGMENT = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<selector>[^\]]+)\])?$")


class PathError(LookupError):
    """The path does not exist in the data. The message names the failing segment."""


def resolve(data: Any, path: str) -> Any:  # noqa: ANN401 - tool results are JSON
    """The value at ``path`` in ``data``."""
    return _walk(data, path.split("."), path)


def _walk(data: Any, segments: list[str], path: str) -> Any:  # noqa: ANN401
    if not segments:
        return data
    match = _SEGMENT.match(segments[0])
    if match is None:
        raise PathError(f"bad segment {segments[0]!r} in {path!r}")
    name, selector = match["name"], match["selector"]
    if not isinstance(data, dict) or name not in data:
        raise PathError(f"no field {name!r} at {segments[0]!r} in {path!r}")
    value = data[name]
    if selector is None:
        return _walk(value, segments[1:], path)
    if not isinstance(value, list):
        raise PathError(f"{name!r} is not a list in {path!r}")
    if selector == "*":
        return [_walk(item, segments[1:], path) for item in value]
    if re.fullmatch(r"-?\d+", selector):
        index = int(selector)
        if not -len(value) <= index < len(value):
            raise PathError(f"index {index} out of range for {name!r} ({len(value)} items) in {path!r}")
        return _walk(value[index], segments[1:], path)
    every = selector.startswith("?")
    key, _, wanted = selector.removeprefix("?").partition("=")
    if every:
        return [
            _walk(item, segments[1:], path)
            for item in value
            if isinstance(item, dict) and _equal(item.get(key), wanted)
        ]
    for item in value:
        if isinstance(item, dict) and _equal(item.get(key), wanted):
            return _walk(item, segments[1:], path)
    raise PathError(f"no item with {key}={wanted} in {name!r} in {path!r}")


def _equal(actual: Any, wanted: str) -> bool:  # noqa: ANN401
    if isinstance(actual, bool) or actual is None:
        return str(actual).lower() == wanted.lower()
    if isinstance(actual, int | float):
        try:
            return float(actual) == float(wanted)
        except ValueError:
            return False
    return str(actual).upper() == wanted.upper()


def apply(value: Any, transform: str | None) -> Any:  # noqa: ANN401
    """Apply a fact's transform: ``len``, ``max``, ``min`` or ``negative`` (value < 0)."""
    if transform is None:
        return value
    if transform == "len":
        return len(value)
    if transform == "max":
        return max(value)
    if transform == "min":
        return min(value)
    if transform == "negative":
        return value < 0
    raise ValueError(f"unknown transform {transform!r}")
