"""Race names in a question, matched to sessions in code."""

from typing import Any

import pytest

from pitwall_agent.mcp_client import ToolCallError
from pitwall_agent.strategist.sessions import SessionResolver

pytestmark = pytest.mark.anyio


def race(key: int, event: str, country: str, circuit: str, year: int = 2026) -> dict[str, Any]:
    return {
        "session_key": key,
        "year": year,
        "event": event,
        "country": country,
        "circuit": circuit,
        "session_name": "Race",
        "load_status": "loaded",
    }


SEASONS = {
    2026: [
        race(11388, "Singapore Grand Prix", "Singapore", "Singapore"),
        race(11300, "Italian Grand Prix", "Italy", "Monza"),
        race(11201, "Miami Grand Prix", "United States", "Miami"),
        race(11400, "United States Grand Prix", "United States", "Austin"),
        race(11420, "São Paulo Grand Prix", "Brazil", "Interlagos"),
        race(11410, "Mexico City Grand Prix", "Mexico", "Mexico City"),
        race(11100, "Spanish Grand Prix", "Spain", "Madring"),
        race(11110, "Barcelona Grand Prix", "Spain", "Catalunya"),
        race(11120, "Monaco Grand Prix", "Monaco", "Monte Carlo"),
    ],
    2025: [race(9900, "Singapore Grand Prix", "Singapore", "Singapore", year=2025)],
}


class Seasons:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = fail

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        assert name == "list_sessions"
        self.calls.append(arguments)
        if self.fail:
            raise ToolCallError("database is down")
        rows = SEASONS.get(arguments["year"], [])
        return {"sessions": [*rows, {**rows[0], "session_name": "Qualifying"}] if rows else []}


@pytest.mark.parametrize(
    ("question", "keys"),
    [
        ("Who won Singapore 2026?", [11388]),
        ("Who won in Monza in 2026?", [11300]),
        ("What happened at the 2026 Italian GP?", [11300]),
        ("Tyres in São Paulo 2026?", [11420]),
        ("Sao Paulo 2026 strategy", [11420]),
        ("Interlagos, 2026: who pitted first?", [11420]),
        ("The 2026 Mexico City race", [11410]),
        ("Monte-Carlo 2026", [11120]),
        ("Compare Miami and Monaco in 2026", [11201, 11120]),
        ("Singapore 2025 versus 2026", [9900, 11388]),
    ],
)
async def test_named_races_are_resolved(question: str, keys: list[int]) -> None:
    found = await SessionResolver(Seasons()).resolve(question)

    assert found is not None
    assert [r["session_key"] for record in found.records for r in record.result["sessions"]] == keys
    assert len(found.labels) == len(keys)


@pytest.mark.parametrize(
    "question",
    [
        "Who won Singapore?",  # no season: the model decides which
        "Who won the 2026 US race?",  # "United States" fits three races
        "Who won in Spain in 2026?",  # two Spanish races
        "Who won the 2026 Singapore sprint?",  # not a race session
        "Singapore 2026 qualifying: who was on pole?",
        "Who won in Atlantis in 2026?",
        "Who won Singapore 2022?",  # before the data starts
        "Miami, Monaco, Monza and Singapore in 2026",  # more than three
        "What was the pace in the city in 2026?",  # no race named
    ],
)
async def test_unsure_questions_are_left_to_the_model(question: str) -> None:
    assert await SessionResolver(Seasons()).resolve(question) is None


async def test_the_match_is_recorded_as_the_list_sessions_call_it_came_from() -> None:
    found = await SessionResolver(Seasons()).resolve("Singapore 2026 and 2025")

    assert found is not None
    assert [c.arguments for c in found.calls] == [
        {"year": 2025, "session_name": "Race", "limit": 50},
        {"year": 2026, "session_name": "Race", "limit": 50},
    ]
    assert [r.arguments for r in found.records] == [c.arguments for c in found.calls]
    assert found.labels == [
        "2025 Singapore Grand Prix Race = session_key 9900 (loaded)",
        "2026 Singapore Grand Prix Race = session_key 11388 (loaded)",
    ]


async def test_seasons_are_cached_for_an_hour() -> None:
    now = [0.0]
    server = Seasons()
    resolver = SessionResolver(server, clock=lambda: now[0])

    await resolver.resolve("Singapore 2026")
    await resolver.resolve("Monza 2026")
    now[0] = 3601
    await resolver.resolve("Miami 2026")

    assert len(server.calls) == 2


async def test_a_failing_lookup_leaves_it_to_the_model() -> None:
    assert await SessionResolver(Seasons(fail=True)).resolve("Singapore 2026") is None
