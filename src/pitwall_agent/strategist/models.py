"""What the strategist asks the model for at each step, and what it returns."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.strategist.claim_types import ClaimType


class Model(BaseModel):
    """Immutable; unknown fields from the model are ignored rather than fatal."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class ClaimSpec(Model):
    """A value the caller wants stated separately from the text (the evals ask for these)."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str
    type: ClaimType | None = Field(
        default=None,
        description="The kind of value wanted; an answer whose claim cannot be it is sent back for revision.",
    )


class PlannedCall(Model):
    """A tool call the model wants made."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    why: str = Field(default="", description="One short line: what this call is for.")

    def key(self) -> str:
        """Identity of the call, so the same call is never made twice."""
        call = ToolCall(name=self.tool, arguments=self.arguments)
        return call.model_dump_json(include={"name", "arguments"})


class Plan(Model):
    """Step 1: how to answer, and the first tool calls."""

    approach: str = Field(description="Two or three sentences: what data answers the question and how.")
    calls: list[PlannedCall] = Field(default_factory=list, description="Tool calls to make now; [] if none.")


class Analysis(Model):
    """After each round of tool calls: what the data shows, and whether more is needed."""

    findings: list[str] = Field(
        default_factory=list,
        description="Facts from the results that answer the question, each with its exact numbers.",
    )
    enough: bool = Field(description="True when the results so far answer the whole question.")
    calls: list[PlannedCall] = Field(
        default_factory=list, description="Further tool calls when enough is false; [] otherwise."
    )
    text: str | None = Field(
        default=None, description="When enough is true: the answer for the user, as in the answer step."
    )
    claims: dict[str, Any] = Field(
        default_factory=dict, description="When enough is true: requested claim name -> value."
    )


class Draft(Model):
    """The final answer."""

    text: str = Field(description="The answer for the user, quoting tool numbers exactly as returned.")
    claims: dict[str, Any] = Field(
        default_factory=dict, description="Requested claim name -> value (null when the data does not say)."
    )


class LLMStep(Model):
    """One model call: which step, who answered, and what it cost."""

    step: str
    provider: str
    model: str
    prompt_tokens: int = 0
    cached_prompt_tokens: int = Field(
        default=0, description="Prompt tokens the provider served from its prompt cache."
    )
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = Field(
        default=False, description="Answered from the local response cache, not the provider."
    )


class StrategistAnswer(Model):
    """The strategist's answer with everything needed to check it."""

    question: str
    text: str
    claims: dict[str, Any] = Field(default_factory=dict)
    approach: str = ""
    findings: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    rounds: int = Field(default=0, description="Rounds of tool calls made.")
    stopped: str = Field(default="answered", description="answered, or why the agent stopped gathering.")
    ungrounded: list[str] = Field(
        default_factory=list,
        description="Numbers stated that no tool result, argument or the question holds.",
    )
    revisions: int = Field(default=0, description="Times the answer was sent back for ungrounded numbers.")
    resolved: list[str] = Field(
        default_factory=list, description="Sessions matched in code from the question, before planning."
    )
    llm_steps: list[LLMStep] = Field(default_factory=list)

    @property
    def grounded(self) -> bool:
        """True when every number in the text and the claims was found in the agent's data."""
        return not self.ungrounded

    @property
    def tokens(self) -> int:
        """Prompt plus completion tokens over every model call."""
        return sum(s.prompt_tokens + s.completion_tokens for s in self.llm_steps)

    @property
    def cached_prompt_tokens(self) -> int:
        """Prompt tokens served from the provider's prompt cache, over every model call."""
        return sum(s.cached_prompt_tokens for s in self.llm_steps)
