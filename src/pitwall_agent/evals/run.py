"""The full evaluation: every question, traced in Langfuse, resumable across days.

::

    uv run poe eval --run r2              # start the run, or carry on where it stopped
    uv run poe eval --run r2 --limit 10   # at most ten more questions now
    uv run poe eval --run r2 --report     # rebuild the report only, no model calls

Questions are asked one at a time, in order. Each answer is appended to
``evals/strategy/runs/<run>/answers.jsonl`` the moment it is scored, so a run can stop at
any point and lose nothing. When the free LLM quota runs out (every provider rate limited
for longer than ``--max-wait``), the run stops cleanly, says when the quota resets, and the
same command carries on from the next question.

Every question is one Langfuse trace (``eval q01``) with the strategist's model and tool
calls inside it, tagged with the run and the question's kind, and four scores: passed,
correctness, grounding and tool use. The report (``report.md`` next to the answers) is
rebuilt after every sitting.

The local response cache is turned off for the run: every answer comes from the provider,
so latency and token counts are real. The run uses one model: the first entry of
``LLM_PROVIDERS`` (``--providers`` names another pool), so a quota running out stops the run
instead of silently switching models. Resuming with a different pool, question set or
answer key is refused (start a new run name instead).
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import anyio
from agent_core import LLMSettings, SettingsError, Tracing, bootstrap, get_logger
from agent_core import __version__ as agent_core_version
from agent_core.llm import AllProvidersFailedError, LLMError, NoProvidersConfiguredError
from agent_core.observability.tracing import Span
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pitwall_agent import __version__
from pitwall_agent.config import Settings
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.evals.answer_key import ANSWERS, QUESTIONS, ROOT, load_key, load_questions
from pitwall_agent.evals.report import render_run
from pitwall_agent.evals.schema import AgentAnswer, AnswerKey, Question, QuestionSet
from pitwall_agent.evals.scoring import Score, score
from pitwall_agent.mcp_client import ServerStartError, first_error
from pitwall_agent.strategist import ClaimSpec, StrategistAnswer, limits_from, open_strategist
from pitwall_agent.strategist.models import LLMStep

log = get_logger(__name__)

RUNS = ROOT / "evals" / "strategy" / "runs"
QUOTA_STOP = 3
"""Exit code when the run stopped because the LLM quota ran out; run it again later."""
MAX_SHORT_WAITS = 3
"""Times one question may wait out a short rate limit before the run stops."""


class Answers(Protocol):
    """What the run needs from the strategist."""

    pool: list[str]
    server_name: str

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        """Answer a question."""
        ...


class Model(BaseModel):
    """Strict: a run's files are only written by this module."""

    model_config = ConfigDict(extra="forbid")


class Record(Model):
    """One question's outcome, as appended to ``answers.jsonl``."""

    question_id: str
    category: str
    difficulty: str
    finished: str = Field(description="When the answer was scored (UTC, ISO 8601).")
    seconds: float
    error: str | None = Field(default=None, description="Why the agent gave no answer, if it failed.")
    text: str = ""
    claims: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    llm_steps: list[LLMStep] = Field(default_factory=list)
    rounds: int = 0
    revisions: int = 0
    stopped: str = ""
    trace_id: str | None = None
    trace_url: str | None = None

    def answer(self) -> AgentAnswer:
        """The answer as the scorer takes it."""
        return AgentAnswer(
            question_id=self.question_id, text=self.text, claims=self.claims, tool_calls=self.tool_calls
        )


class Sitting(Model):
    """One invocation of the run: when it started, what it did and why it stopped."""

    started: str
    answered: int = 0
    stopped: str = "running"


class RunInfo(Model):
    """What a run was made with, kept in ``run.json`` so results can be traced back."""

    run: str
    question_set: str
    question_set_version: int
    answer_key_generated: str
    pitwall_agent: str
    agent_core: str
    server: str
    pool: list[str]
    limits: dict[str, Any]
    tracing: bool
    sittings: list[Sitting] = Field(default_factory=list)

    def differences(self, other: "RunInfo") -> list[str]:
        """What would make a resumed run inconsistent: the setup the scores depend on."""
        fields = ("question_set", "question_set_version", "answer_key_generated", "pool", "limits")
        return [
            f"{name}: {getattr(self, name)!r} -> {getattr(other, name)!r}"
            for name in fields
            if getattr(self, name) != getattr(other, name)
        ]


class RunMismatchError(RuntimeError):
    """The run was started with another setup; resuming would mix results."""


class TracingRejectedError(RuntimeError):
    """Langfuse refused the configured keys, so the run's traces would be lost."""


def check_tracing(tracing: Tracing) -> None:
    """Make sure Langfuse accepts the keys before any quota is spent.

    Raises:
        TracingRejectedError: The keys or the host are wrong.
    """
    if tracing.client is None:
        return
    try:
        accepted = tracing.client.auth_check()
    except Exception as error:
        reason = str(getattr(error, "body", None) or error).splitlines()[0][:200]
        accepted = False
    else:
        reason = "the client is not set up"
    if not accepted:
        raise TracingRejectedError(
            f"Langfuse rejected the keys ({reason}). Check LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
            "in .env, and that LANGFUSE_BASE_URL is your project's region (EU: https://cloud.langfuse.com, "
            "US: https://us.cloud.langfuse.com). Or remove the keys to run without traces."
        )


def trace_url(span: Span) -> str | None:
    """The trace's link, or None if Langfuse cannot give one; never fails the question."""
    try:
        return span.url
    except Exception as error:
        log.warning("no trace link", error=type(error).__name__)
        return None


class Store:
    """A run's folder: ``run.json``, ``answers.jsonl`` and ``report.md``."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.info_path = folder / "run.json"
        self.answers_path = folder / "answers.jsonl"
        self.report_path = folder / "report.md"

    def info(self) -> RunInfo | None:
        """The run's setup, or None for a new run."""
        if not self.info_path.exists():
            return None
        return RunInfo.model_validate_json(self.info_path.read_text(encoding="utf-8"))

    def save_info(self, info: RunInfo) -> None:
        """Write ``run.json``."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.info_path.write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def records(self) -> dict[str, Record]:
        """The latest record per question; a line torn by a crash mid-write is skipped."""
        if not self.answers_path.exists():
            return {}
        latest: dict[str, Record] = {}
        for number, line in enumerate(self.answers_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = Record.model_validate_json(line)
            except ValueError:
                log.warning("skipped an unreadable answer line", line=number, file=str(self.answers_path))
                continue
            latest[record.question_id] = record
        return latest

    def append(self, record: Record) -> None:
        """Add one record, written and flushed at once."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.answers_path.open("a", encoding="utf-8") as file:
            file.write(record.model_dump_json() + "\n")
            file.flush()


@dataclass(frozen=True)
class Outcome:
    """How a sitting ended."""

    answered: int
    stopped: str = "finished"
    retry_after_s: float | None = None


def quota_wait(error: LLMError) -> float | None:
    """Seconds until the quota resets, when every provider is rate limited; None otherwise.

    A rate limit with no reset time given counts as a long one (the run stops).
    """
    if not isinstance(error, AllProvidersFailedError) or not error.failures:
        return None
    if not all(f.reason.startswith("rate limited") for f in error.failures):
        return None
    return error.retry_after_s if error.retry_after_s is not None else float("inf")


def to_do(
    questions: Sequence[Question], records: dict[str, Record], *, retry_failed: bool = False
) -> list[Question]:
    """Questions still to ask: never answered, or failed when ``retry_failed``."""
    return [q for q in questions if q.id not in records or (retry_failed and records[q.id].error is not None)]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _comment(scored: Score) -> str | None:
    wrong = [f"{f.name}: expected {f.expected!r}, got {f.claimed!r}" for f in scored.facts if not f.correct]
    return "; ".join(wrong) or None


async def ask_one(
    strategist: Answers,
    tracing: Tracing,
    question: Question,
    expected: dict[str, Any],
    run: str,
    clock: Callable[[], float] = time.perf_counter,
) -> Record:
    """Ask one question inside its own trace, score it and attach the scores.

    Raises:
        LLMError: Only when every provider is rate limited (see :func:`quota_wait`); any other
            model failure is recorded as a failed answer.
    """
    claims = [ClaimSpec(name=f.name, description=f.description) for f in question.facts]
    metadata = {"run": run, "question": question.id, "difficulty": question.difficulty, "race": question.race}
    started = clock()
    with tracing.span(
        f"eval {question.id}",
        as_type="chain",
        input=question.question,
        metadata=metadata,
        tags=["eval", f"run:{run}", question.category, question.difficulty],
        session_id=f"eval-{run}",
    ) as span:
        base = {
            "question_id": question.id,
            "category": question.category,
            "difficulty": question.difficulty,
            "trace_id": span.trace_id,
            "trace_url": trace_url(span),
        }
        try:
            answer = await strategist.ask(question.question, claims)
        except LLMError as error:
            if quota_wait(error) is not None:
                span.update(metadata={**metadata, "outcome": "rate limited; asked again later"})
                raise
            message = str(error).splitlines()[0]
            span.update(level="ERROR", status_message=message)
            for name in ("passed", "correctness"):
                span.score(name, 0.0, comment=f"no answer: {message}")
            return Record(**base, finished=_now(), seconds=round(clock() - started, 2), error=message)
        record = Record(
            **base,
            finished=_now(),
            seconds=round(clock() - started, 2),
            text=answer.text,
            claims=answer.claims,
            tool_calls=answer.tool_calls,
            llm_steps=answer.llm_steps,
            rounds=answer.rounds,
            revisions=answer.revisions,
            stopped=answer.stopped,
        )
        scored = score(question, expected, record.answer())
        span.update(output={"text": answer.text, "claims": answer.claims})
        span.score("passed", 1.0 if scored.passed else 0.0)
        span.score("correctness", scored.correctness, comment=_comment(scored))
        span.score("grounding", scored.grounding, comment=", ".join(scored.ungrounded) or None)
        missing = ", ".join(f"missing {t}" for t in scored.missing_tools)
        via = ", ".join(f"{t} via ask_sql" for t in scored.via_sql)
        span.score("tool_use", scored.tool_use, comment="; ".join(p for p in (missing, via) if p) or None)
        return record


async def evaluate(
    strategist: Answers,
    tracing: Tracing,
    questions: Sequence[Question],
    key: AnswerKey,
    store: Store,
    *,
    run: str,
    max_wait_s: float = 120.0,
    sleep: Callable[[float], Any] = anyio.sleep,
    progress: Callable[[Question, Record], None] = lambda q, r: None,
) -> Outcome:
    """Ask ``questions`` in order, appending each record; stop cleanly when the quota is out."""
    answered = 0
    for question in questions:
        waits = 0
        while True:
            try:
                record = await ask_one(strategist, tracing, question, key.answers[question.id], run)
                break
            except LLMError as error:
                wait = quota_wait(error)
                if wait is None:  # pragma: no cover - ask_one records every other model failure
                    raise
                if wait > max_wait_s or waits >= MAX_SHORT_WAITS:
                    tracing.flush()
                    return Outcome(answered, "quota", wait)
                waits += 1
                log.warning(
                    "every provider is rate limited; waiting", wait_s=round(wait, 1), question=question.id
                )
                await sleep(wait + 1)
        store.append(record)
        answered += 1
        progress(question, record)
    return Outcome(answered)


# --- the command ---------------------------------------------------------------------------------


def _line(question: Question, record: Record, expected: dict[str, Any]) -> str:
    if record.error:
        return f"{question.id} {question.category:<15} FAILED  {record.seconds:6.1f} s  {record.error}"
    scored = score(question, expected, record.answer())
    prompt = sum(s.prompt_tokens for s in record.llm_steps)
    cached = sum(s.cached_prompt_tokens for s in record.llm_steps)
    tokens = prompt + sum(s.completion_tokens for s in record.llm_steps)
    verdict = "pass" if scored.passed else "fail"
    link = f"  {record.trace_url}" if record.trace_url else ""
    return (
        f"{question.id} {question.category:<15} {verdict}  {scored.correctness:.2f}  "
        f"{record.seconds:6.1f} s  {tokens:,} tokens ({cached:,} cached){link}"
    )


def _wait_text(seconds: float | None) -> str:
    if seconds is None or seconds == float("inf"):
        return "the provider did not say when it resets (Groq's daily limits reset over 24 hours)"
    hours, rest = divmod(int(seconds), 3600)
    return (
        f"it resets in about {hours} h {rest // 60} min"
        if hours
        else f"it resets in about {rest // 60 + 1} min"
    )


def _select(questions: QuestionSet, only: str | None) -> list[Question]:
    if not only:
        return list(questions.questions)
    ids = [part.strip() for part in only.split(",") if part.strip()]
    by_id = {q.id: q for q in questions.questions}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise KeyError(f"unknown question id(s): {', '.join(unknown)}")
    return [by_id[i] for i in ids]


def eval_pool(configured: Sequence[str], providers: str | None) -> list[str]:
    """The run's LLM pool: ``--providers`` when given, else the first configured entry only.

    Raises:
        SettingsError: For an unknown provider in ``providers``.
    """
    if providers is None:
        return list(configured[:1])
    try:
        return LLMSettings(llm_providers=providers).llm_providers
    except ValidationError as error:
        reason = str(error.errors()[0]["msg"]).removeprefix("Value error, ")
        raise SettingsError(f"--providers: {reason}") from error


def write_report(store: Store, questions: QuestionSet, key: AnswerKey) -> None:
    """Rebuild ``report.md`` from the run's records."""
    info = store.info()
    if info is None:
        raise FileNotFoundError(f"no run in {store.folder}")
    store.report_path.write_text(render_run(info, questions, key, store.records()), encoding="utf-8")


async def _sitting(
    settings: Settings, tracing: Tracing, args: argparse.Namespace, questions: QuestionSet, key: AnswerKey
) -> Outcome:
    store = Store(args.runs / args.run)
    async with open_strategist(settings, tracing) as strategist:
        current = RunInfo(
            run=args.run,
            question_set=questions.name,
            question_set_version=questions.version,
            answer_key_generated=key.generated,
            pitwall_agent=__version__,
            agent_core=agent_core_version,
            server=strategist.server_name,
            pool=strategist.pool,
            limits=asdict(limits_from(settings)),
            tracing=tracing.enabled,
        )
        saved = store.info()
        if saved is not None:
            changed = saved.differences(current)
            if changed:
                raise RunMismatchError(
                    f"run {args.run!r} was started with another setup ({'; '.join(changed)}); "
                    "start a new run name to change it"
                )
            # A sitting still marked running ended without saying why (a crash, Ctrl+C).
            sittings = [
                s.model_copy(update={"stopped": "interrupted"}) if s.stopped == "running" else s
                for s in saved.sittings
            ]
            current = current.model_copy(update={"sittings": sittings})
        records = store.records()
        pending = to_do(_select(questions, args.only), records, retry_failed=args.retry_failed)
        if args.limit is not None:
            pending = pending[: args.limit]
        if saved is not None and not pending:
            print(f"Run {args.run}: nothing left to ask.")
            return Outcome(0)
        sitting = Sitting(started=_now())
        current.sittings.append(sitting)
        store.save_info(current)
        print(
            f"Run {args.run}: {len(records)} of {len(questions.questions)} answered, "
            f"asking {len(pending)} now."
        )

        def progress(question: Question, record: Record) -> None:
            print(_line(question, record, key.answers[question.id]), flush=True)

        try:
            outcome = await evaluate(
                strategist,
                tracing,
                pending,
                key,
                store,
                run=args.run,
                max_wait_s=args.max_wait,
                progress=progress,
            )
        finally:
            tracing.flush()
        current.sittings[-1] = sitting.model_copy(
            update={"answered": len(store.records()) - len(records), "stopped": outcome.stopped}
        )
        store.save_info(current)
        return outcome


def main(argv: Sequence[str] | None = None) -> int:
    """Run (or resume) the evaluation; returns the exit code."""
    parser = argparse.ArgumentParser(prog="poe eval", description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="The run's name, e.g. r2; the same name resumes it.")
    parser.add_argument("--limit", type=int, help="Ask at most this many questions now.")
    parser.add_argument("--only", help="Comma-separated question ids, e.g. q01,q07.")
    parser.add_argument("--retry-failed", action="store_true", help="Ask again questions that failed.")
    parser.add_argument("--report", action="store_true", help="Only rebuild the report; no model calls.")
    parser.add_argument(
        "--max-wait",
        type=float,
        default=120.0,
        help="Longest rate-limit wait (s) before stopping (default 120).",
    )
    parser.add_argument(
        "--providers",
        help="LLM pool for the run, as in LLM_PROVIDERS (default: the first entry of LLM_PROVIDERS only).",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--key", type=Path, default=ANSWERS)
    parser.add_argument("--runs", type=Path, default=RUNS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    store = Store(args.runs / args.run)
    try:
        questions = load_questions(args.questions)
        key = load_key(args.key)
        if args.report:
            write_report(store, questions, key)
            print(f"Report: {store.report_path}")
            return 0
        settings, tracing = bootstrap(Settings)
        check_tracing(tracing)
        pool = eval_pool(settings.llm_providers, args.providers)
        settings = settings.model_copy(update={"llm_cache": "off", "llm_providers": pool})
        print(f"Models: {', '.join(pool)}")
        try:
            outcome = anyio.run(partial(_sitting, settings, tracing, args, questions, key))
        except BaseExceptionGroup as group:
            raise first_error(group) from group
        finally:
            tracing.shutdown()
    except NoProvidersConfiguredError:
        print("error: no LLM provider has a key; set GROQ_API_KEY or GEMINI_API_KEY in .env", file=sys.stderr)
        return 2
    except (
        KeyError,
        SettingsError,
        ServerStartError,
        RunMismatchError,
        TracingRejectedError,
        FileNotFoundError,
        LLMError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    write_report(store, questions, key)
    answered = len(store.records())
    total = len(questions.questions)
    print(f"\nAnswered {answered} of {total}. Report: {store.report_path}")
    if outcome.stopped == "quota":
        print(
            f"Stopped: every LLM provider is rate limited; {_wait_text(outcome.retry_after_s)}. "
            f"Run the same command again then: uv run poe eval --run {args.run}"
        )
        return QUOTA_STOP
    return 0


if __name__ == "__main__":
    sys.exit(main())
