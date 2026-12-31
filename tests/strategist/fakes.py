"""A scripted model and an in-memory tool server for strategist tests."""

from collections.abc import Callable, Sequence
from typing import Any

from agent_core.llm import ChatMessage, ChatResult, JsonChatResult, TokenUsage
from pydantic import BaseModel

from pitwall_agent.domain.tool_calls import ToolSpec
from pitwall_agent.mcp_client import ToolCallError

SESSION = {"session_key": 11388, "year": 2026, "event": "Singapore Grand Prix", "session_name": "Race"}

SPECS = [
    ToolSpec(
        name="list_sessions",
        description="Find sessions and their session_key.",
        input_schema={
            "type": "object",
            "properties": {
                "year": {"anyOf": [{"type": "integer"}, {"type": "null"}], "description": "Season."},
                "event": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "Event name."},
            },
        },
    ),
    ToolSpec(
        name="get_results",
        description="Final classification.",
        input_schema={
            "type": "object",
            "properties": {"session_key": {"type": "integer", "description": "Session id."}},
            "required": ["session_key"],
        },
    ),
    ToolSpec(
        name="simulate_strategy",
        description="Simulate a strategy.",
        input_schema={
            "type": "object",
            "properties": {
                "session_key": {"type": "integer"},
                "driver": {"type": "string"},
                "stints": {"type": "array", "items": {"$ref": "#/$defs/StintInput"}},
            },
            "required": ["session_key", "driver", "stints"],
            "$defs": {
                "StintInput": {
                    "type": "object",
                    "properties": {
                        "compound": {"type": "string", "enum": ["SOFT", "MEDIUM", "HARD"]},
                        "laps": {"type": "integer"},
                    },
                    "required": ["compound", "laps"],
                }
            },
        },
    ),
]

RESULTS: dict[str, Any] = {
    "list_sessions": {
        "sessions": [{**SESSION, "country": "Singapore", "circuit": "Singapore", "load_status": "loaded"}],
        "truncated": False,
    },
    "get_results": {
        "session": SESSION,
        "results": [
            {"position": 1, "driver": "VER", "grid_position": 1, "gap_to_winner_s": None},
            {"position": 2, "driver": "LEC", "grid_position": 2, "gap_to_winner_s": 9.501},
        ],
    },
    "simulate_strategy": {"session": SESSION, "driver": "LEC", "delta_s": 1.734, "estimated_position": 2},
}


class FakeServer:
    """Answers from ``RESULTS``; ``fail`` maps a tool to the error it raises."""

    def __init__(self, fail: dict[str, str] | None = None) -> None:
        self.fail = fail or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.spec_requests = 0

    async def tool_specs(self) -> list[ToolSpec]:
        self.spec_requests += 1
        return SPECS

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if name in self.fail:
            raise ToolCallError(self.fail[name])
        return RESULTS[name]


Reply = BaseModel | Callable[[str], BaseModel] | Exception


class ScriptedLLM:
    """Returns the scripted replies in order; a callable reply gets the prompt first."""

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.options: list[dict[str, Any]] = []

    async def chat_json[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        **options: Any,
    ) -> JsonChatResult[T]:
        self.options.append(options)
        self.systems.append(messages[0].content)
        self.prompts.append(messages[-1].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        data = reply if isinstance(reply, BaseModel) else reply(messages[-1].content)
        assert isinstance(data, schema), f"script gave {type(data).__name__}, step wanted {schema.__name__}"
        usage = TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cached_prompt_tokens=60)
        result = ChatResult(
            text="{}", provider="groq", model="gpt-oss", usage=usage, latency_ms=5.0, attempts=1
        )
        return JsonChatResult(data=data, result=result)
