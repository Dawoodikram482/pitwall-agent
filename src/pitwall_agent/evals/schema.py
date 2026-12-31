"""The shape of eval questions, answer keys and agent answers."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.strategist.claim_types import kind_of
from pitwall_agent.strategist.models import ClaimSpec

__all__ = [
    "SQL_TOOL",
    "TOOLS",
    "AgentAnswer",
    "AnswerKey",
    "Fact",
    "Question",
    "QuestionSet",
    "ToolCall",
    "claim_specs",
]

Category = Literal["results", "strategy", "pit_stops", "neutralisations", "pace", "what_if"]
Kind = Literal["exact", "number", "list"]
Transform = Literal["len", "max", "min", "negative"]

TOOLS = (
    "list_sessions",
    "get_results",
    "get_stints",
    "gap_history",
    "compare_drivers",
    "pit_loss",
    "simulate_strategy",
)
"""The tools the answer key is computed with; questions name these as expected tools."""

SQL_TOOL = "ask_sql"
"""The text-to-SQL tool (PW-26). It can stand in for the tools above: see :mod:`.scoring`."""


class Model(BaseModel):
    """Immutable, strict: unknown fields in a questions file are mistakes."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Fact(Model):
    """One thing a correct answer states, and where its true value comes from."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="The claim key the agent answers with.")
    description: str = Field(description="What the fact is, as shown to the agent.")
    tool: str
    arguments: dict[str, Any]
    path: str = Field(description='Path into the tool result, e.g. "results[position=1].driver".')
    transform: Transform | None = None
    kind: Kind = "exact"
    tolerance: float = Field(default=0.0, ge=0, description="Allowed absolute difference for numbers.")

    @model_validator(mode="after")
    def _known_tool(self) -> "Fact":
        if self.tool not in TOOLS:
            raise ValueError(f"unknown tool {self.tool!r}; known: {', '.join(TOOLS)}")
        if self.tolerance and self.kind != "number":
            raise ValueError("tolerance only applies to kind 'number'")
        return self


class Question(Model):
    """A strategy question about a real race."""

    id: str = Field(pattern=r"^q\d{2}$")
    category: Category
    difficulty: Literal["easy", "medium", "hard"]
    race: str = Field(description='Human label, e.g. "2026 Singapore Grand Prix".')
    session_key: int
    question: str
    facts: list[Fact] = Field(min_length=1)
    expected_tools: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "Question":
        names = [f.name for f in self.facts]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.id}: fact names must be unique")
        unknown = set(self.expected_tools) - set(TOOLS)
        if unknown:
            raise ValueError(f"{self.id}: unknown expected tools {sorted(unknown)}")
        missing = {f.tool for f in self.facts} - set(self.expected_tools)
        if missing:
            raise ValueError(f"{self.id}: facts use tools not in expected_tools: {sorted(missing)}")
        return self


def claim_specs(question: "Question", expected: dict[str, Any]) -> list[ClaimSpec]:
    """The claims to ask the agent for, each typed like its answer-key value."""
    return [
        ClaimSpec(name=f.name, description=f.description, type=kind_of(expected.get(f.name)))
        for f in question.facts
    ]


class QuestionSet(Model):
    """A versioned set of questions; the version changes whenever a question changes."""

    name: str
    version: int
    description: str
    questions: list[Question]

    @model_validator(mode="after")
    def _unique_ids(self) -> "QuestionSet":
        ids = [q.id for q in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question ids must be unique")
        return self

    def question(self, question_id: str) -> Question:
        """The question with this id."""
        return next(q for q in self.questions if q.id == question_id)


class AnswerKey(Model):
    """The expected value of every fact, computed by calling the Pit Wall tools."""

    question_set: str
    question_set_version: int
    generated: str
    server: str = Field(description="Name and version of the MCP server the key was computed with.")
    answers: dict[str, dict[str, Any]] = Field(description="question id -> fact name -> expected value.")


class AgentAnswer(Model):
    """What the agent returned for one question."""

    question_id: str
    text: str = Field(description="The answer as the user reads it.")
    claims: dict[str, Any] = Field(default_factory=dict, description="Fact name -> value the agent states.")
    tool_calls: list[ToolCall] = Field(default_factory=list)
