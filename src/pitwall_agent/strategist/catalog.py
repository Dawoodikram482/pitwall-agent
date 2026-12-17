"""The tools the model may call, as the MCP server describes them.

The catalog is built from the server's own tool list, so a new tool or argument in
pitwall-mcp reaches the agent's prompt without a change here. It also checks each planned
call before it is sent: a wrong tool name or a missing argument becomes an error the model
sees and can fix in the next round, instead of a wasted request.
"""

from typing import Any

from pitwall_agent.domain.tool_calls import ToolSpec
from pitwall_agent.strategist.models import PlannedCall


class ToolCatalog:
    """The server's tools: rendered for the prompt, and used to check planned calls."""

    def __init__(self, specs: list[ToolSpec]) -> None:
        self._specs = {spec.name: spec for spec in specs}

    @property
    def names(self) -> list[str]:
        """Tool names, in the server's order."""
        return list(self._specs)

    def render(self) -> str:
        """Every tool with its arguments, for the system prompt."""
        return "\n\n".join(_render(spec) for spec in self._specs.values())

    def problem(self, call: PlannedCall) -> str | None:
        """Why the call cannot be made as planned, or None when it looks valid."""
        spec = self._specs.get(call.tool)
        if spec is None:
            return f"unknown tool {call.tool!r}; the tools are: {', '.join(self._specs)}"
        properties: dict[str, Any] = spec.input_schema.get("properties", {})
        missing = [name for name in spec.input_schema.get("required", []) if name not in call.arguments]
        unknown = [name for name in call.arguments if name not in properties]
        problems = []
        if missing:
            problems.append(f"missing required argument(s) {', '.join(missing)}")
        if unknown:
            takes = ", ".join(properties)
            problems.append(f"unknown argument(s) {', '.join(unknown)}; {call.tool} takes {takes}")
        return "; ".join(problems) or None


def _render(spec: ToolSpec) -> str:
    defs: dict[str, Any] = spec.input_schema.get("$defs", {})
    lines = [f"### {spec.name}", " ".join(spec.description.split())]
    lines.extend(_arguments(spec.input_schema, defs, indent=""))
    return "\n".join(lines)


def _arguments(schema: dict[str, Any], defs: dict[str, Any], indent: str) -> list[str]:
    """One line per argument; the fields of an object argument are listed under it."""
    required = set(schema.get("required", []))
    lines = []
    for name, prop in schema.get("properties", {}).items():
        flag = "required" if name in required else "optional"
        description = " ".join(str(prop.get("description", "")).split())
        lines.append(f"{indent}- {name} ({_type(prop, defs)}, {flag}): {description}".rstrip(": "))
        nested = _object(prop, defs)
        if nested is not None:
            lines.extend(_arguments(nested, defs, indent + "  "))
    return lines


def _object(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any] | None:
    """The object schema inside an argument (directly, or as the items of an array), if any."""
    target = schema.get("items", schema) if schema.get("type") == "array" else schema
    target = _resolve(target, defs)
    return target if "properties" in target else None


def _resolve(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        resolved: dict[str, Any] = defs.get(ref.removeprefix("#/$defs/"), {})
        return resolved
    return schema


def _type(schema: dict[str, Any], defs: dict[str, Any]) -> str:
    """A short type name from a JSON Schema: integer, string, array of object, ..."""
    schema = _resolve(schema, defs)
    if "anyOf" in schema:
        kinds = [_type(option, defs) for option in schema["anyOf"] if option.get("type") != "null"]
        return " or ".join(kinds) or "null"
    if "enum" in schema:
        return " | ".join(str(value) for value in schema["enum"])
    kind = str(schema.get("type", "object"))
    if kind == "array":
        return f"array of {_type(schema.get('items', {}), defs)}"
    return kind
