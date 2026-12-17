"""Building the answer key from tool calls."""

import json
from pathlib import Path
from typing import Any

import pytest

from pitwall_agent.evals import answer_key
from pitwall_agent.evals.answer_key import AnswerKeyError, build, write
from pitwall_agent.evals.schema import QuestionSet

QUESTIONS = QuestionSet.model_validate(
    {
        "name": "test",
        "version": 3,
        "description": "two questions on one race",
        "questions": [
            {
                "id": "q01",
                "category": "results",
                "difficulty": "easy",
                "race": "r",
                "session_key": 1,
                "question": "Who won?",
                "expected_tools": ["get_results"],
                "facts": [
                    {
                        "name": "winner",
                        "description": "",
                        "tool": "get_results",
                        "arguments": {"session_key": 1},
                        "path": "results[position=1].driver",
                    },
                    {
                        "name": "finishers",
                        "description": "",
                        "tool": "get_results",
                        "arguments": {"session_key": 1},
                        "path": "results",
                        "transform": "len",
                    },
                ],
            },
            {
                "id": "q02",
                "category": "results",
                "difficulty": "easy",
                "race": "r",
                "session_key": 1,
                "question": "Who was second?",
                "expected_tools": ["get_results"],
                "facts": [
                    {
                        "name": "second",
                        "description": "",
                        "tool": "get_results",
                        "arguments": {"session_key": 1},
                        "path": "results[position=2].driver",
                    },
                ],
            },
        ],
    }
)
RESULTS = {"results": [{"position": 1, "driver": "VER"}, {"position": 2, "driver": "LEC"}]}


class FakeServer:
    def __init__(self, result: Any = RESULTS, fail: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.result = result
        self.fail = fail

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if self.fail:
            raise RuntimeError("There is no session 1")
        return self.result


@pytest.mark.anyio
async def test_build_computes_every_fact_and_calls_each_tool_once() -> None:
    server = FakeServer()

    key = await build(QUESTIONS, server.call, "pitwall 9.9.9")

    assert key.answers == {"q01": {"winner": "VER", "finishers": 2}, "q02": {"second": "LEC"}}
    assert (key.question_set, key.question_set_version, key.server) == ("test", 3, "pitwall 9.9.9")
    assert len(server.calls) == 1  # identical calls are cached


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("server", "message"),
    [
        (FakeServer(fail=True), "q01.winner: get_results failed: There is no session 1"),
        (FakeServer(result={"results": []}), "q01.winner: no item with position=1"),
        (
            FakeServer(result={"results": [{"position": 1, "driver": None}, {"position": 2}]}),
            "q01.winner: the data has no value",
        ),
    ],
)
async def test_build_errors_name_the_fact(server: FakeServer, message: str) -> None:
    with pytest.raises(AnswerKeyError, match=message):
        await build(QUESTIONS, server.call, "pitwall")


@pytest.mark.anyio
async def test_written_keys_round_trip(tmp_path: Path) -> None:
    key = await build(QUESTIONS, FakeServer().call, "pitwall")
    path = tmp_path / "answers.json"

    write(key, path)

    assert answer_key.load_key(path) == key
    assert json.loads(path.read_text(encoding="utf-8"))["answers"]["q02"] == {"second": "LEC"}


def test_main_writes_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = tmp_path / "questions.yaml"
    questions.write_text(json.dumps(QUESTIONS.model_dump()), encoding="utf-8")  # JSON is valid YAML
    output = tmp_path / "answers.json"

    async def fake_build(qs: QuestionSet) -> Any:
        return await build(qs, FakeServer().call, "pitwall test")

    monkeypatch.setattr(answer_key, "_build_with_server", fake_build)

    assert answer_key.main(["--questions", str(questions), "--output", str(output)]) == 0
    assert "2 questions, 3 facts, computed with pitwall test" in capsys.readouterr().err
    assert output.exists()


def test_main_reports_a_broken_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = tmp_path / "questions.yaml"
    questions.write_text(json.dumps(QUESTIONS.model_dump()), encoding="utf-8")

    async def failing(qs: QuestionSet) -> Any:
        return await build(qs, FakeServer(result={"results": []}).call, "pitwall")

    monkeypatch.setattr(answer_key, "_build_with_server", failing)

    assert answer_key.main(["--questions", str(questions), "--output", str(tmp_path / "out.json")]) == 1
    assert "error: q01.winner" in capsys.readouterr().err


def test_main_reports_a_server_that_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pitwall_agent.mcp_client import ServerStartError

    questions = tmp_path / "questions.yaml"
    questions.write_text(json.dumps(QUESTIONS.model_dump()), encoding="utf-8")

    async def not_started(qs: QuestionSet) -> Any:
        raise ExceptionGroup("task group", [ServerStartError("pitwall-mcp did not answer")])

    monkeypatch.setattr(answer_key, "_build_with_server", not_started)

    assert answer_key.main(["--questions", str(questions), "--output", str(tmp_path / "out.json")]) == 1
    assert capsys.readouterr().err == "error: pitwall-mcp did not answer\n"
