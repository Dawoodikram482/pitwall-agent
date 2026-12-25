"""The post-race debrief (PW-19): a short Markdown report written from the race data.

A debrief is four questions to the strategist, one per section, each answered through the
usual plan, tools, analyse and grounding steps, so every number in it was checked against
the data like any other answer. Asking section by section keeps each prompt small (the
free models' limits) and lets one section be flagged without losing the rest. The text is
assembled in code; the model never writes the headings or the summary of how it was made.

The debrief is a draft: the ingest service stores it (``debriefs``) and a person reviews it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from pitwall_agent.domain.ports import Asks
from pitwall_agent.strategist.models import StrategistAnswer


class RaceRef(BaseModel):
    """Which race to debrief, as the scheduler names it."""

    model_config = ConfigDict(extra="forbid")

    session_key: int = Field(gt=0, description="OpenF1 key of the race session.")
    meeting_name: str = Field(min_length=3, description="e.g. Qatar Grand Prix")
    year: int = Field(ge=2023, le=2100)
    meeting_key: int | None = Field(default=None, description="OpenF1 meeting key, if known.")

    @property
    def title(self) -> str:
        """e.g. 2026 Qatar Grand Prix."""
        return f"{self.year} {self.meeting_name}"


@dataclass(frozen=True)
class Section:
    """One part of the debrief and the question that writes it."""

    id: str
    title: str
    question: str

    def ask(self, race: RaceRef) -> str:
        """The question for this race, with its session key so no lookup is needed."""
        where = f"the {race.title} (race session_key {race.session_key})"
        return self.question.format(race=where)


SECTIONS: tuple[Section, ...] = (
    Section(
        "result",
        "Result",
        "Who won {race}, and by how much? Give the podium with the gaps to the winner, "
        "who started on pole, and who gained the most places from the grid.",
    ),
    Section(
        "strategy",
        "Strategy and pit stops",
        "What tyre strategies did the top three use in {race}: compounds, stint lengths and "
        "the laps they pitted on? Which strategy worked best, and why?",
    ),
    Section(
        "neutralisations",
        "Safety cars and key moments",
        "Were there safety cars, virtual safety cars or red flags in {race}? On which laps, "
        "and who gained or lost by pitting under them? Say so plainly if there were none.",
    ),
    Section(
        "pace",
        "Pace",
        "Who set the fastest lap in {race}, and how did the race pace of the winner compare "
        "with the driver in second place?",
    ),
)


class SectionResult(BaseModel):
    """How one section was written."""

    id: str
    title: str
    question: str
    text: str
    grounded: bool
    ungrounded: list[str]
    tool_calls: int
    llm_calls: int
    tokens: int


class Debrief(BaseModel):
    """A written debrief: the Markdown and how it was made."""

    race: RaceRef
    markdown: str
    sections: list[SectionResult]
    written_on: date

    @property
    def grounded(self) -> bool:
        """True when every section's numbers were all found in the data."""
        return all(section.grounded for section in self.sections)

    @property
    def tokens(self) -> int:
        """Tokens over every model call of every section."""
        return sum(section.tokens for section in self.sections)


class Debriefer:
    """Writes debriefs with a strategist."""

    def __init__(self, strategist: Asks, *, sections: Sequence[Section] = SECTIONS) -> None:
        """Ask ``strategist`` one question per section."""
        self._strategist = strategist
        self._sections = tuple(sections)

    async def write(self, race: RaceRef, *, today: date | None = None) -> Debrief:
        """Write the debrief of ``race``, one section after another.

        Raises:
            agent_core.llm.LLMError: When a section cannot be answered; nothing partial is
                returned, so the caller can retry the whole debrief later.
        """
        results: list[SectionResult] = []
        models: set[str] = set()
        for section in self._sections:
            answer = await self._strategist.ask(section.ask(race), [])
            models |= {f"{step.provider}/{step.model}" for step in answer.llm_steps}
            results.append(_result(section, answer))
        written_on = today or date.today()
        return Debrief(
            race=race,
            markdown=render(race, results, written_on=written_on, models=sorted(models)),
            sections=results,
            written_on=written_on,
        )


def _result(section: Section, answer: StrategistAnswer) -> SectionResult:
    return SectionResult(
        id=section.id,
        title=section.title,
        question=answer.question,
        text=answer.text.strip(),
        grounded=answer.grounded,
        ungrounded=list(answer.ungrounded),
        tool_calls=len(answer.tool_calls),
        llm_calls=len(answer.llm_steps),
        tokens=answer.tokens,
    )


def render(
    race: RaceRef, sections: Sequence[SectionResult], *, written_on: date, models: Sequence[str]
) -> str:
    """The debrief as Markdown: a title, one part per section, and how it was made."""
    lines = [
        f"# {race.title}: race debrief",
        "",
        f"_Draft written by Pit Wall on {written_on.isoformat()} from race session {race.session_key}. "
        "Every number was checked against the race data, except where a section says otherwise._",
    ]
    for section in sections:
        lines += ["", f"## {section.title}", "", section.text]
        if not section.grounded:
            unchecked = ", ".join(section.ungrounded)
            lines += [
                "",
                f"> **Check before publishing:** these numbers were not found in the data: {unchecked}.",
            ]
    tool_calls = sum(s.tool_calls for s in sections)
    llm_calls = sum(s.llm_calls for s in sections)
    tokens = sum(s.tokens for s in sections)
    unchecked_sections = [s.title for s in sections if not s.grounded]
    lines += [
        "",
        "---",
        "",
        f"_How this was written: {len(sections)} questions to the strategist, {tool_calls} tool calls, "
        f"{llm_calls} model calls ({tokens} tokens) on {', '.join(models) or 'no model'}. "
        + (
            f"Sections to check: {', '.join(unchecked_sections)}._"
            if unchecked_sections
            else "Every section passed the grounding check._"
        ),
    ]
    return "\n".join(lines) + "\n"
