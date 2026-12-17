"""A tool call and its result: what the agent saw, recorded for the answer and the evals."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    """A tool call the agent made, with the structured result it got back (or the error)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = Field(default=None, description="The server's or the agent's error, if it failed.")

    @property
    def ok(self) -> bool:
        """True when the call returned a result."""
        return self.error is None


class ToolSpec(BaseModel):
    """A tool the server offers: its name, description and JSON Schema for arguments."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
