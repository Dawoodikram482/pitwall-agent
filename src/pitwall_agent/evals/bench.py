"""Run the strategist on a few eval questions and report quality, tokens and time.

A quick before-and-after check for a change to the agent (PW-34's token diet), on the
real models and the real data::

    uv run poe bench                      # five questions, one per kind
    uv run poe bench --only q01,q31,q34   # chosen questions
    uv run poe bench --output bench.json  # also keep every answer

The full evaluation (all 40 questions, with Langfuse traces and a report) is ``poe eval``
(:mod:`.run`); this uses the same questions, answer key and scoring.
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol

import anyio
from agent_core import SettingsError, Tracing, bootstrap
from agent_core.llm import LLMError, NoProvidersConfiguredError

from pitwall_agent.config import Settings
from pitwall_agent.evals.answer_key import ANSWERS, QUESTIONS, load_key, load_questions
from pitwall_agent.evals.schema import AgentAnswer, AnswerKey, Question, QuestionSet
from pitwall_agent.evals.scoring import score
from pitwall_agent.mcp_client import ServerStartError, first_error
from pitwall_agent.strategist import ClaimSpec, StrategistAnswer, open_strategist

DEFAULT_QUESTIONS = ("q01", "q07", "q16", "q26", "q31")
"""One question per kind: results, strategy, pit stops, pace, what-if."""


class Answers(Protocol):
    """What the benchmark needs: the strategist's ``ask``."""

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        """Answer a question."""
        ...


@dataclass
class Run:
    """One question's outcome."""

    question_id: str
    category: str
    seconds: float
    correctness: float = 0.0
    tool_use: float = 0.0
    grounding: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    revisions: int = 0
    resolved: int = 0
    models: list[str] = field(default_factory=list)
    error: str | None = None
    text: str = ""

    @property
    def tokens(self) -> int:
        """Prompt plus completion tokens."""
        return self.prompt_tokens + self.completion_tokens


def run_of(question: Question, expected: dict[str, object], answer: StrategistAnswer, seconds: float) -> Run:
    """Score an answer and collect its usage."""
    scored = score(
        question,
        expected,
        AgentAnswer(
            question_id=question.id, text=answer.text, claims=answer.claims, tool_calls=answer.tool_calls
        ),
    )
    return Run(
        question_id=question.id,
        category=question.category,
        seconds=round(seconds, 2),
        correctness=scored.correctness,
        tool_use=scored.tool_use,
        grounding=scored.grounding,
        llm_calls=len(answer.llm_steps),
        prompt_tokens=sum(s.prompt_tokens for s in answer.llm_steps),
        cached_prompt_tokens=answer.cached_prompt_tokens,
        completion_tokens=sum(s.completion_tokens for s in answer.llm_steps),
        revisions=answer.revisions,
        resolved=len(answer.resolved),
        models=sorted({f"{s.provider}/{s.model}" for s in answer.llm_steps}),
        text=answer.text,
    )


async def bench(strategist: Answers, questions: Sequence[Question], key: AnswerKey) -> list[Run]:
    """Ask each question in turn; a failed question is recorded, not fatal."""
    runs = []
    for question in questions:
        claims = [ClaimSpec(name=f.name, description=f.description) for f in question.facts]
        started = time.perf_counter()
        try:
            answer = await strategist.ask(question.question, claims)
        except LLMError as error:
            elapsed = round(time.perf_counter() - started, 2)
            runs.append(Run(question.id, question.category, elapsed, error=str(error).splitlines()[0]))
            continue
        runs.append(run_of(question, key.answers[question.id], answer, time.perf_counter() - started))
    return runs


def render(runs: Sequence[Run]) -> str:
    """A Markdown table, one row per question, then the means."""
    lines = [
        "| Question | Kind | Correct | Tools | Grounded | LLM calls | Tokens | Cached | Seconds | Models |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        if r.error:
            lines.append(f"| {r.question_id} | {r.category} | failed: {r.error} | | | | | | {r.seconds} | |")
            continue
        lines.append(
            f"| {r.question_id} | {r.category} | {r.correctness:.2f} | {r.tool_use:.2f} | {r.grounding:.2f} "
            f"| {r.llm_calls} | {r.tokens} | {r.cached_prompt_tokens} | {r.seconds} | {', '.join(r.models)} |"
        )
    done = [r for r in runs if not r.error]
    if done:
        n = len(done)
        lines.append(
            f"| **mean** ({n} answered) | | {sum(r.correctness for r in done) / n:.2f} "
            f"| {sum(r.tool_use for r in done) / n:.2f} | {sum(r.grounding for r in done) / n:.2f} "
            f"| {sum(r.llm_calls for r in done) / n:.1f} | {sum(r.tokens for r in done) / n:.0f} "
            f"| {sum(r.cached_prompt_tokens for r in done) / n:.0f} "
            f"| {sum(r.seconds for r in done) / n:.1f} | |"
        )
    return "\n".join(lines)


def select(questions: QuestionSet, only: str | None) -> list[Question]:
    """The questions to run: ``--only`` ids, else the default five."""
    ids = [part.strip() for part in only.split(",") if part.strip()] if only else list(DEFAULT_QUESTIONS)
    by_id = {q.id: q for q in questions.questions}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise KeyError(f"unknown question id(s): {', '.join(unknown)}")
    return [by_id[i] for i in ids]


async def _main(
    settings: Settings, tracing: Tracing | None, questions: list[Question], key: AnswerKey
) -> list[Run]:
    async with open_strategist(settings, tracing) as strategist:
        return await bench(strategist, questions, key)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark; returns the exit code."""
    parser = argparse.ArgumentParser(prog="poe bench", description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="Comma-separated question ids (default: q01,q07,q16,q26,q31).")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--key", type=Path, default=ANSWERS)
    parser.add_argument("--output", type=Path, help="Also write every run as JSON.")
    args = parser.parse_args(argv)
    try:
        questions = select(load_questions(args.questions), args.only)
        key = load_key(args.key)
        settings, tracing = bootstrap(Settings)
        try:
            runs = anyio.run(partial(_main, settings, tracing, questions, key))
        except BaseExceptionGroup as group:
            raise first_error(group) from group
    except NoProvidersConfiguredError:
        print("error: no LLM provider has a key; set GROQ_API_KEY or GEMINI_API_KEY in .env", file=sys.stderr)
        return 2
    except (KeyError, SettingsError, ServerStartError, LLMError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(render(runs))
    if args.output:
        args.output.write_text(json.dumps([asdict(r) for r in runs], indent=2) + "\n", encoding="utf-8")
    return 0 if any(not r.error for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
