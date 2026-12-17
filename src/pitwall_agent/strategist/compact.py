"""Render tool results compactly for the model, without changing a single number.

Pit Wall results are JSON with long lists of same-shaped rows (laps, stints, drivers).
Written as JSON, every row repeats every key; written as a table, the keys appear once.
That cuts the prompt by roughly half to two thirds, which matters on free tiers with small
token-per-minute limits. Values are written exactly as the tool returned them, so a number
the model quotes from the table is a number the grounding check finds in the real result.

The full result is always kept in the :class:`ToolCall`; only the prompt sees this view.
"""

import json
from typing import Any

SESSION_KEYS = ("session_key", "year", "event", "session_name")


def render(result: Any, budget: int) -> str:  # noqa: ANN401 - any JSON value
    """The result as compact text of at most about ``budget`` characters.

    Lines beyond the budget are dropped and replaced by a note saying how many, so the model
    knows the view is partial and can ask for narrower data.
    """
    lines = _lines(result, "")
    out: list[str] = []
    used = 0
    for index, line in enumerate(lines):
        if out and used + len(line) + 1 > budget:
            out.append(
                f"... {len(lines) - index} more lines not shown; ask for narrower data "
                "(one driver, fewer laps)."
            )
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def _lines(value: Any, prefix: str) -> list[str]:  # noqa: ANN401
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            label = f"{prefix}{key}"
            if key == "session" and isinstance(item, dict):
                lines.append(f"{label}: {_session(item)}")
            elif _is_table(item):
                lines.extend(_table(label, item))
            elif isinstance(item, dict) and item and not _flat(item):
                lines.extend(_lines(item, f"{label}."))
            elif isinstance(item, dict) and item:
                lines.append(f"{label}: " + ", ".join(f"{k}={_scalar(v)}" for k, v in item.items()))
            else:
                lines.append(f"{label}: {_scalar(item)}")
        return lines
    if _is_table(value):
        return _table(prefix.rstrip(".") or "rows", value)
    return [f"{prefix.rstrip('.') or 'result'}: {_scalar(value)}"] if prefix else [_scalar(value)]


def _session(session: dict[str, Any]) -> str:
    """One line for the session block every result repeats."""
    return " ".join(str(session[k]) for k in SESSION_KEYS if session.get(k) is not None)


def _is_table(value: Any) -> bool:  # noqa: ANN401
    return isinstance(value, list) and bool(value) and all(isinstance(row, dict) for row in value)


def _flat(value: dict[str, Any]) -> bool:
    return all(not isinstance(v, dict | list) for v in value.values())


def _table(label: str, rows: list[dict[str, Any]]) -> list[str]:
    """A header naming the columns once, then one line per row.

    A column holding lists of objects (a driver's stints) is written as ``name[a,b,c]`` in
    the header and ``1,SOFT,32; 2,MEDIUM,30`` in the cell: nested keys also appear once.
    """
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    nested = {c: _nested_keys(rows, c) for c in columns}
    names = [f"{c}[{','.join(nested[c])}]" if nested[c] else c for c in columns]
    header = f"{label} ({len(rows)} rows): " + " | ".join(names)
    return [header, *(" | ".join(_cell(row.get(c), nested[c]) for c in columns) for row in rows)]


def _nested_keys(rows: list[dict[str, Any]], column: str) -> list[str]:
    keys: list[str] = []
    for row in rows:
        value = row.get(column)
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            if value is not None:
                return []
            continue
        for item in value:
            keys.extend(k for k in item if k not in keys)
    return keys


def _cell(value: Any, keys: list[str]) -> str:  # noqa: ANN401
    if keys and isinstance(value, list):
        return "; ".join(",".join(_scalar(item.get(k)) for k in keys) for item in value) or "-"
    return _scalar(value)


def _scalar(value: Any) -> str:  # noqa: ANN401
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
