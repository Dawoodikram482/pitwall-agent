"""The full eval run: resumable records, quota stops, traces with scores, and the report."""

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from agent_core import SettingsError, Tracing
from agent_core.llm import AllProvidersFailedError, InvalidJSONResponseError
from agent_core.llm.errors import ProviderFailure
from agent_core.observability.tracing import Span

from pitwall_agent.config import Settings
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.evals import run
from pitwall_agent.evals.answer_key import load_key, load_questions
from pitwall_agent.evals.report import percentile, render_run, wilson
from pitwall_agent.strategist import limits_from
from pitwall_agent.strategist.models import ClaimSpec, LLMStep, StrategistAnswer
from tests.langfuse_collector import collector

pytestmark = pytest.mark.anyio

QUESTIONS = load_questions()
KEY = load_key()
OFF = Tracing(enabled=False)
POOL = ("groq:openai/gpt-oss-120b",)


def rate_limited(retry_after: float | None) -> AllProvidersFailedError:
    return AllProvidersFailedError(
        [ProviderFailure("groq:gpt-oss-120b", "rate limited (HTTP 429)", 1, retry_after)]
    )


class FakeStrategist:
    """Answers from the key; ``wrong`` ids get a wrong winner; ``script`` raises per call."""

    def __init__(self, *, wrong: Sequence[str] = (), script: Sequence[Exception | None] = ()) -> None:
        self.pool = list(POOL)
        self.server_name = "pitwall-mcp 0.9.0"
        self.wrong = set(wrong)
        self.script = list(script)
        self.asked: list[str] = []

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        q = next(q for q in QUESTIONS.questions if q.question == question)
        self.asked.append(q.id)
        if self.script:
            error = self.script.pop(0)
            if error is not None:
                raise error
        expected = KEY.answers[q.id]
        values = {c.name: ("XXX" if q.id in self.wrong else expected[c.name]) for c in claims}
        step = LLMStep(
            step="plan",
            provider="groq",
            model="gpt-oss",
            prompt_tokens=1000,
            cached_prompt_tokens=800,
            completion_tokens=100,
        )
        call = ToolCall(name=q.expected_tools[0], arguments={"session_key": q.session_key}, result={"ok": 1})
        return StrategistAnswer(
            question=question, text="Answer.", claims=values, tool_calls=[call], llm_steps=[step]
        )


def questions(ids: str) -> list[Any]:
    return [QUESTIONS.question(i) for i in ids.split(",")]


def info(**changes: Any) -> run.RunInfo:
    base = run.RunInfo(
        run="t",
        question_set=QUESTIONS.name,
        question_set_version=QUESTIONS.version,
        answer_key_generated=KEY.generated,
        pitwall_agent="0.7.0",
        agent_core="0.7.0",
        server="s",
        pool=["groq:a"],
        limits={"max_rounds": 3},
        tracing=False,
    )
    return base.model_copy(update=changes)


async def test_answers_are_scored_traced_and_appended(tmp_path: Path) -> None:
    store = run.Store(tmp_path)
    with collector() as (seen, tracing):
        outcome = await run.evaluate(
            FakeStrategist(wrong=["q07"]), tracing, questions("q01,q07"), KEY, store, run="r2"
        )

    assert outcome == run.Outcome(answered=2)
    records = store.records()
    assert list(records) == ["q01", "q07"]
    assert records["q01"].llm_steps[0].cached_prompt_tokens == 800
    assert records["q01"].trace_url is not None
    assert records["q01"].trace_url.endswith(records["q01"].trace_id or "?")
    span = seen.named("eval q01")
    assert span["tags"] == ["eval", "run:r2", "results", "easy"] or span["tags"][:3] == [
        "eval",
        "run:r2",
        "results",
    ]
    assert span["session"] == "eval-r2"
    scores = {(s["traceId"], s["name"]): s["value"] for s in seen.scores}
    q01, q07 = records["q01"].trace_id, records["q07"].trace_id
    assert scores[(q01, "passed")] == 1.0
    assert scores[(q01, "tool_use")] == 1.0
    assert scores[(q07, "passed")] == 0.0
    assert scores[(q07, "correctness")] < 1.0


async def test_the_quota_running_out_stops_the_run_and_the_same_command_resumes(tmp_path: Path) -> None:
    store = run.Store(tmp_path)
    first = FakeStrategist(script=[None, rate_limited(5 * 3600.0)])
    outcome = await run.evaluate(first, OFF, questions("q01,q02,q03"), KEY, store, run="r2")

    assert outcome == run.Outcome(answered=1, stopped="quota", retry_after_s=5 * 3600.0)
    assert list(store.records()) == ["q01"], "the rate-limited question is not recorded"

    pending = run.to_do(questions("q01,q02,q03"), store.records())
    second = FakeStrategist()
    outcome = await run.evaluate(second, OFF, pending, KEY, store, run="r2")
    assert second.asked == ["q02", "q03"]
    assert list(store.records()) == ["q01", "q02", "q03"]


async def test_a_short_rate_limit_is_waited_out(tmp_path: Path) -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    strategist = FakeStrategist(script=[rate_limited(40.0)])
    outcome = await run.evaluate(
        strategist, OFF, questions("q01"), KEY, run.Store(tmp_path), run="r", sleep=sleep
    )

    assert outcome.answered == 1
    assert waits == [41.0]
    assert strategist.asked == ["q01", "q01"]


async def test_short_waits_are_bounded_and_unknown_resets_stop(tmp_path: Path) -> None:
    async def sleep(_: float) -> None:
        pass

    many = FakeStrategist(script=[rate_limited(10.0)] * 5)
    outcome = await run.evaluate(many, OFF, questions("q01"), KEY, run.Store(tmp_path), run="r", sleep=sleep)
    assert (outcome.stopped, len(many.asked)) == ("quota", run.MAX_SHORT_WAITS + 1)

    unknown = FakeStrategist(script=[rate_limited(None)])
    outcome = await run.evaluate(unknown, OFF, questions("q01"), KEY, run.Store(tmp_path / "b"), run="r")
    assert outcome == run.Outcome(answered=0, stopped="quota", retry_after_s=float("inf"))


async def test_other_model_failures_are_recorded_as_misses_and_can_be_retried(tmp_path: Path) -> None:
    store = run.Store(tmp_path)
    broken = FakeStrategist(script=[InvalidJSONResponseError("Plan", "not JSON")])
    with collector() as (seen, tracing):
        await run.evaluate(broken, tracing, questions("q01,q02"), KEY, store, run="r")

    assert store.records()["q01"].error is not None
    assert seen.named("eval q01")["level"] == "ERROR"
    assert run.to_do(questions("q01,q02"), store.records()) == []
    assert [q.id for q in run.to_do(questions("q01,q02"), store.records(), retry_failed=True)] == ["q01"]
    await run.evaluate(FakeStrategist(), OFF, questions("q01"), KEY, store, run="r")
    assert store.records()["q01"].error is None, "the latest record wins"


def test_a_line_torn_by_a_crash_is_skipped(tmp_path: Path) -> None:
    store = run.Store(tmp_path)
    store.append(
        run.Record(question_id="q01", category="results", difficulty="easy", finished="x", seconds=1)
    )
    with store.answers_path.open("a", encoding="utf-8") as file:
        file.write('{"question_id": "q02", "categ')

    assert list(store.records()) == ["q01"]


def test_resuming_with_another_model_setup_is_refused() -> None:
    assert info().differences(info(server="other", pitwall_agent="0.7.1")) == []
    changed = info().differences(info(pool=["groq:b"]))
    assert changed == ["pool: ['groq:a'] -> ['groq:b']"]


def test_quota_wait_only_counts_rate_limits_everywhere() -> None:
    mixed = AllProvidersFailedError(
        [
            ProviderFailure("groq", "rate limited (HTTP 429)", 1, 30.0),
            ProviderFailure("gemini", "HTTP 500", 3),
        ]
    )
    assert run.quota_wait(mixed) is None
    assert run.quota_wait(AllProvidersFailedError([])) is None
    assert run.quota_wait(InvalidJSONResponseError("Plan", "x")) is None
    assert run.quota_wait(rate_limited(30.0)) == 30.0


def test_wilson_and_percentiles() -> None:
    low, high = wilson(30, 40)
    assert (round(low, 3), round(high, 3)) == (0.598, 0.858)
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(40, 40)[1] == 1.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([], 0.5) == 0.0


async def test_the_report_has_the_headline_kinds_cost_and_every_miss(tmp_path: Path) -> None:
    store = run.Store(tmp_path)
    broken = FakeStrategist(wrong=["q07"], script=[None, None, InvalidJSONResponseError("Plan", "not JSON")])
    await run.evaluate(broken, OFF, questions("q01,q07,q16"), KEY, store, run="r")
    meta = info(sittings=[run.Sitting(started="2026-12-30T10:00:00+00:00", answered=3, stopped="finished")])

    report = render_run(meta, QUESTIONS, KEY, store.records())

    assert "3 of 40 questions asked" in report
    assert "| Accuracy (every fact right) | 1/3 = 33% (95% CI 6% to 79%) |" in report
    assert "| results | 1 | 1 | 100%" in report
    kinds = [line.split(" | ")[0] for line in report.splitlines() if line.startswith("| ") and " | " in line]
    assert kinds.index("| results") < kinds.index("| strategy") < kinds.index("| pit_stops")
    present = [k for k in ("| easy", "| medium", "| hard") if k in kinds]
    assert [kinds.index(k) for k in present] == sorted(kinds.index(k) for k in present)
    assert len(present) >= 2
    assert "| of which from the provider's prompt cache | 1,600 (80%) |" in report
    assert "**q07** (strategy)" in report
    assert "**q16** (pit_stops): no answer:" in report
    assert "2026-12-30 10:00 UTC, 3 answered (finished)" in report


# --- the command, end to end with fakes ----------------------------------------------------------


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch) -> list[FakeStrategist]:
    """``main`` with the strategist and settings replaced; the list holds each sitting's fake."""
    sittings: list[FakeStrategist] = []
    script: list[Exception | None] = [None, rate_limited(3 * 3600.0 + 120)]

    @asynccontextmanager
    async def fake_open(settings: Settings, tracing: Tracing | None = None) -> AsyncIterator[FakeStrategist]:
        assert settings.llm_cache == "off", "the eval never answers from the local cache"
        assert settings.llm_providers == ["groq:openai/gpt-oss-120b"], "one model for the whole run"
        strategist = FakeStrategist(script=script if not sittings else [])
        sittings.append(strategist)
        yield strategist

    settings = Settings(
        _env_file=None, llm_providers="groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,gemini"
    )
    monkeypatch.setattr(run, "open_strategist", fake_open)
    monkeypatch.setattr(run, "bootstrap", lambda cls: (settings, OFF))
    return sittings


def test_main_stops_on_quota_then_resumes_and_writes_the_report(
    command: list[FakeStrategist], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--run", "r2", "--runs", str(tmp_path), "--only", "q01,q02,q03"]

    assert run.main(args) == run.QUOTA_STOP
    out = capsys.readouterr().out
    assert "q01 results" in out
    assert "it resets in about 3 h 2 min" in out
    assert "uv run poe eval --run r2" in out

    assert run.main(args) == 0
    assert command[1].asked == ["q02", "q03"]
    saved = json.loads((tmp_path / "r2" / "run.json").read_text(encoding="utf-8"))
    assert [(s["answered"], s["stopped"]) for s in saved["sittings"]] == [(1, "quota"), (2, "finished")]
    assert saved["pool"] == list(POOL)
    assert "3 of 40 questions asked" in (tmp_path / "r2" / "report.md").read_text(encoding="utf-8")

    assert run.main(args) == 0, "a finished run has nothing left to ask"
    assert "nothing left to ask" in capsys.readouterr().out
    assert len(json.loads((tmp_path / "r2" / "run.json").read_text(encoding="utf-8"))["sittings"]) == 2
    assert run.main(["--run", "r2", "--runs", str(tmp_path), "--report"]) == 0


def test_a_sitting_that_never_finished_is_marked_interrupted(
    command: list[FakeStrategist], tmp_path: Path
) -> None:
    crashed = run.Sitting(started="2026-12-31T00:22:10+00:00")
    setup = info(run="r2", pool=["groq:openai/gpt-oss-120b"], server="pitwall-mcp 0.9.0", sittings=[crashed])
    run.Store(tmp_path / "r2").save_info(setup.model_copy(update={"limits": asdict(limits_from(Settings()))}))

    run.main(["--run", "r2", "--runs", str(tmp_path), "--only", "q01"])

    saved = json.loads((tmp_path / "r2" / "run.json").read_text(encoding="utf-8"))
    assert saved["sittings"][0]["stopped"] == "interrupted"


def test_main_refuses_a_changed_setup_and_names_unknown_questions(
    command: list[FakeStrategist], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run.Store(tmp_path / "r2").save_info(info(run="r2", pool=["gemini:x"]))

    assert run.main(["--run", "r2", "--runs", str(tmp_path)]) == 1
    assert "started with another setup" in capsys.readouterr().err
    assert run.main(["--run", "r3", "--runs", str(tmp_path), "--only", "q99"]) == 1
    assert "unknown question id(s): q99" in capsys.readouterr().err
    assert run.main(["--run", "none", "--runs", str(tmp_path), "--report"]) == 1


def test_wait_text() -> None:
    assert run._wait_text(None).startswith("the provider did not say")
    assert run._wait_text(90.0) == "it resets in about 2 min"


def test_the_run_uses_one_model_unless_told_otherwise() -> None:
    configured = ["groq:openai/gpt-oss-120b", "gemini"]
    assert run.eval_pool(configured, None) == ["groq:openai/gpt-oss-120b"]
    assert run.eval_pool(configured, "gemini, groq") == ["gemini", "groq"]
    with pytest.raises(SettingsError, match=r"--providers: .*unknown provider"):
        run.eval_pool(configured, "nope")


# --- Langfuse refusing the keys ------------------------------------------------------------------


class RejectingClient:
    """A Langfuse client whose keys are wrong: the auth check and trace links fail."""

    def __init__(self, error: Exception | None = None, accepted: bool = False) -> None:
        self.error = error
        self.accepted = accepted

    def auth_check(self) -> bool:
        if self.error is not None:
            raise self.error
        return self.accepted


class Unauthorized(Exception):  # noqa: N818 - shaped like Langfuse's UnauthorizedError
    body = "Invalid credentials. Confirm that you've configured the correct host."


def test_rejected_keys_stop_the_run_before_any_question(
    command: list[FakeStrategist],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rejected = Tracing(enabled=True, client=RejectingClient(Unauthorized()))  # type: ignore[arg-type]
    settings = Settings(_env_file=None, llm_providers="groq:openai/gpt-oss-120b")
    monkeypatch.setattr(run, "bootstrap", lambda cls: (settings, rejected))

    assert run.main(["--run", "r2", "--runs", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "Langfuse rejected the keys" in error
    assert "Invalid credentials" in error
    assert "https://us.cloud.langfuse.com" in error
    assert command == [], "no strategist was opened, so no quota was spent"


def test_the_auth_check_passes_or_says_why_it_failed() -> None:
    run.check_tracing(OFF)
    run.check_tracing(Tracing(enabled=True, client=RejectingClient(accepted=True)))  # type: ignore[arg-type]
    with pytest.raises(run.TracingRejectedError, match="not set up"):
        run.check_tracing(Tracing(enabled=True, client=RejectingClient()))  # type: ignore[arg-type]


class BrokenLinkSpan(Span):
    @property
    def url(self) -> str | None:
        raise Unauthorized


def test_a_trace_link_that_fails_does_not_fail_the_question() -> None:
    assert run.trace_url(BrokenLinkSpan()) is None
    assert run.trace_url(Span()) is None
