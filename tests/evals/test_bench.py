"""The quick benchmark: scores, usage and failures per question."""

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from agent_core.llm import AllProvidersFailedError, NoProvidersConfiguredError

from pitwall_agent.config import Settings
from pitwall_agent.evals import bench
from pitwall_agent.evals.answer_key import load_key, load_questions
from pitwall_agent.strategist.models import ClaimSpec, LLMStep, StrategistAnswer

pytestmark = pytest.mark.anyio

QUESTIONS = load_questions()
KEY = load_key()


class FakeStrategist:
    """Answers q01 correctly from its key; fails on any question listed in ``fail``."""

    def __init__(self, fail: Sequence[str] = ()) -> None:
        self.fail = set(fail)

    async def ask(self, question: str, claims: Sequence[ClaimSpec] = ()) -> StrategistAnswer:
        q = next(q for q in QUESTIONS.questions if q.question == question)
        if q.id in self.fail:
            raise AllProvidersFailedError([])
        expected = KEY.answers[q.id]
        return StrategistAnswer(
            question=question,
            text="Answer.",
            claims={c.name: expected[c.name] for c in claims},
            resolved=["2026 Singapore Grand Prix Race = session_key 11388 (loaded)"],
            llm_steps=[
                LLMStep(
                    step="plan", provider="groq", model="gpt-oss", prompt_tokens=1000, completion_tokens=100
                ),
                LLMStep(
                    step="analyse",
                    provider="groq",
                    model="gpt-oss",
                    prompt_tokens=2000,
                    completion_tokens=200,
                ),
            ],
        )


async def test_runs_are_scored_with_their_usage() -> None:
    runs = await bench.bench(FakeStrategist(), bench.select(QUESTIONS, "q01"), KEY)

    (run,) = runs
    assert (run.question_id, run.correctness, run.grounding) == ("q01", 1.0, 1.0)
    assert (run.llm_calls, run.prompt_tokens, run.completion_tokens, run.tokens) == (2, 3000, 300, 3300)
    assert run.resolved == 1
    assert run.models == ["groq/gpt-oss"]
    assert run.seconds >= 0


async def test_a_failed_question_is_recorded_and_the_rest_still_run() -> None:
    runs = await bench.bench(FakeStrategist(fail=["q07"]), bench.select(QUESTIONS, "q01,q07"), KEY)

    assert [r.error for r in runs] == [None, "All LLM providers failed:"]
    table = bench.render(runs)
    assert "| q07 | strategy | failed: All LLM providers failed: |" in table
    assert "| **mean** (1 answered) | | 1.00 |" in table


def test_the_default_is_one_question_per_kind() -> None:
    kinds = [q.category for q in bench.select(QUESTIONS, None)]

    assert kinds == ["results", "strategy", "pit_stops", "pace", "what_if"]


def test_unknown_ids_are_named() -> None:
    with pytest.raises(KeyError, match="q99, q98"):
        bench.select(QUESTIONS, "q01, q99,q98")


def test_render_with_every_question_failed() -> None:
    table = bench.render([bench.Run("q01", "results", 1.0, error="boom")])

    assert "mean" not in table


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeStrategist:
    strategist = FakeStrategist()

    @asynccontextmanager
    async def open_strategist(settings: Settings, tracing: Any = None) -> AsyncIterator[FakeStrategist]:
        yield strategist

    monkeypatch.setattr(bench, "open_strategist", open_strategist)
    monkeypatch.setattr(bench, "bootstrap", lambda cls: (Settings(_env_file=None), None))
    return strategist


def test_main_prints_the_table_and_writes_json(
    fake: FakeStrategist, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bench.json"

    assert bench.main(["--only", "q01,q31", "--output", str(out)]) == 0

    assert "| q31 | what_if | 1.00 |" in capsys.readouterr().out
    assert [r["question_id"] for r in json.loads(out.read_text())] == ["q01", "q31"]


def test_main_fails_when_nothing_was_answered(fake: FakeStrategist) -> None:
    fake.fail = {"q01"}

    assert bench.main(["--only", "q01"]) == 1


def test_main_reports_unknown_ids_and_missing_keys(
    fake: FakeStrategist, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main(["--only", "q99"]) == 1
    assert "unknown question id(s): q99" in capsys.readouterr().err

    async def no_keys(*_: Any) -> Any:
        raise ExceptionGroup("group", [NoProvidersConfiguredError("none")])

    monkeypatch.setattr(bench, "_main", no_keys)
    assert bench.main([]) == 2
