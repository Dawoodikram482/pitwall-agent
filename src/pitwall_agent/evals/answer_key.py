"""Build the answer key by calling the Pit Wall tools named in each question's facts.

    uv run python -m pitwall_agent.evals.answer_key            # evals/strategy -> answers.json

The server is started with ``PITWALL_MCP_COMMAND`` (default: the published pitwall-f1-mcp via
uvx) or reached at ``PITWALL_MCP_URL``; it reads ``DATABASE_URL`` from the environment. A
fact whose path does not resolve stops the build: a question that cannot be answered from the
data is a broken question.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pitwall_agent.evals.paths import PathError, apply, resolve
from pitwall_agent.evals.schema import AnswerKey, QuestionSet

ROOT = Path(__file__).resolve().parents[3]
QUESTIONS = ROOT / "evals" / "strategy" / "questions.yaml"
ANSWERS = ROOT / "evals" / "strategy" / "answers.json"

ToolCaller = Callable[[str, dict[str, Any]], Awaitable[Any]]


class AnswerKeyError(ValueError):
    """A fact could not be computed; the message names the question, fact and reason."""


def load_questions(path: Path = QUESTIONS) -> QuestionSet:
    """Read and validate a questions file."""
    return QuestionSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_key(path: Path = ANSWERS) -> AnswerKey:
    """Read an answer key."""
    return AnswerKey.model_validate_json(path.read_text(encoding="utf-8"))


async def build(questions: QuestionSet, call: ToolCaller, server: str) -> AnswerKey:
    """Compute every fact. Identical tool calls are made once."""
    cache: dict[str, Any] = {}
    answers: dict[str, dict[str, Any]] = {}
    for question in questions.questions:
        values: dict[str, Any] = {}
        for fact in question.facts:
            signature = json.dumps([fact.tool, fact.arguments], sort_keys=True)
            if signature not in cache:
                try:
                    cache[signature] = await call(fact.tool, fact.arguments)
                except Exception as exc:
                    raise AnswerKeyError(f"{question.id}.{fact.name}: {fact.tool} failed: {exc}") from exc
            try:
                values[fact.name] = apply(resolve(cache[signature], fact.path), fact.transform)
            except (PathError, TypeError, ValueError) as exc:
                raise AnswerKeyError(f"{question.id}.{fact.name}: {exc}") from exc
            if values[fact.name] is None:
                raise AnswerKeyError(f"{question.id}.{fact.name}: the data has no value (None)")
        answers[question.id] = values
    return AnswerKey(
        question_set=questions.name,
        question_set_version=questions.version,
        generated=datetime.now(UTC).strftime("%Y-%m-%d"),
        server=server,
        answers=answers,
    )


def write(key: AnswerKey, path: Path = ANSWERS) -> None:
    """Write the key with stable formatting, so a regenerated key diffs cleanly."""
    path.write_text(
        json.dumps(key.model_dump(), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


async def _build_with_server(questions: QuestionSet) -> AnswerKey:
    from pitwall_agent.config import get_settings
    from pitwall_agent.mcp_client import connect

    async with connect(get_settings()) as pitwall:
        return await build(questions, pitwall.call, pitwall.server)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: build the key from a questions file."""
    parser = argparse.ArgumentParser(
        prog="python -m pitwall_agent.evals.answer_key", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--output", type=Path, default=ANSWERS)
    args = parser.parse_args(argv)
    from pitwall_agent.mcp_client import ServerStartError, first_error

    questions = load_questions(args.questions)
    try:
        try:
            key = asyncio.run(_build_with_server(questions))
        except BaseExceptionGroup as group:  # the MCP client's task groups wrap errors
            raise first_error(group) from group
    except (AnswerKeyError, ServerStartError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write(key, args.output)
    facts = sum(len(v) for v in key.answers.values())
    print(
        f"{len(key.answers)} questions, {facts} facts, computed with {key.server} -> {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
