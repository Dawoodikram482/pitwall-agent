"""Find the races a question names, in code, before the model plans.

"Singapore 2026" -> session 11388 is a lookup with one right answer, so the model should
not spend a round (and two thousand tokens) on it. But a wrong guess here would enter the
context as a fact, so the resolver only acts when it is sure, and otherwise stays silent
and lets the model call ``list_sessions`` itself:

- The names come from pitwall-mcp's own session list (event, country, circuit), fetched
  once per season and cached, so there is one source of truth and new races need no code.
- The question must name a season (2023 onwards) and must not ask about another session
  type (sprint, qualifying, practice): only races are resolved.
- A name that fits more than one race of that season ("United States": Miami, Austin and
  Las Vegas) is ignored. At most three races are resolved; more is not a lookup any more.

Each match is added to the run as the ``list_sessions`` call it came from (one per
season), with only the matched races as its result, so the model sees it with the other
results and its numbers count as data the agent had.
"""

import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from agent_core import get_logger

from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.mcp_client import ToolCallError
from pitwall_agent.strategist.models import PlannedCall

log = get_logger(__name__)

_SEASON = re.compile(r"\b(20[2-9]\d)\b")
_OTHER_SESSIONS = re.compile(r"\b(sprints?|qualifying|quali|practice|fp[1-3]|shootout)\b", re.IGNORECASE)
_FILLER = {
    "grand", "prix", "gp", "circuit", "street", "international", "internacional", "autodromo",
    "nazionale", "de", "del", "di", "the", "of", "raceway", "speedway", "park",
}  # fmt: skip
MAX_RACES = 3


class CallsTools(Protocol):
    """What the resolver needs from the server."""

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # noqa: ANN401 - JSON result
        """Call a tool."""
        ...


@dataclass(frozen=True)
class Resolved:
    """Races found in a question, as the tool calls the run can show.

    Attributes:
        calls: The ``list_sessions`` calls the races come from, one per season.
        records: The same calls, each with only its matched races as the result.
        labels: One line per race, e.g. ``2026 Singapore Grand Prix Race = session_key 11388``.
    """

    calls: list[PlannedCall]
    records: list[ToolCall]
    labels: list[str]


class SessionResolver:
    """Matches race names in a question against a season's races; caches each season."""

    def __init__(
        self, server: CallsTools, *, ttl_s: float = 3600.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._server = server
        self._ttl = ttl_s
        self._clock = clock
        self._seasons: dict[int, tuple[float, list[dict[str, Any]]]] = {}

    async def resolve(self, question: str) -> Resolved | None:
        """The races the question names unambiguously, or None to let the model look them up."""
        if _OTHER_SESSIONS.search(question):
            return None
        seasons = sorted({int(year) for year in _SEASON.findall(question) if int(year) >= 2023})
        if not seasons:
            return None
        text = f" {_normalise(question)} "
        found = {year: _named_in(text, await self._season(year)) for year in seasons}
        found = {year: races for year, races in found.items() if races}
        matched = [race for races in found.values() for race in races]
        if not matched or len(matched) > MAX_RACES:
            return None
        calls, records = [], []
        for year, races in found.items():
            arguments = season_query(year)
            calls.append(
                PlannedCall(tool="list_sessions", arguments=arguments, why="resolved from the question")
            )
            records.append(ToolCall(name="list_sessions", arguments=arguments, result={"sessions": races}))
        labels = [_label(race) for race in matched]
        log.info("sessions resolved from the question", sessions=labels)
        return Resolved(calls=calls, records=records, labels=labels)

    async def _season(self, year: int) -> list[dict[str, Any]]:
        cached = self._seasons.get(year)
        if cached is not None and self._clock() - cached[0] < self._ttl:
            return cached[1]
        try:
            result = await self._server.call("list_sessions", season_query(year))
        except ToolCallError as error:
            log.warning("session lookup failed", year=year, reason=str(error))
            return []
        races = [
            s for s in result.get("sessions", []) if isinstance(s, dict) and s.get("session_name") == "Race"
        ]
        self._seasons[year] = (self._clock(), races)
        return races


def _label(race: dict[str, Any]) -> str:
    """``2026 Singapore Grand Prix Race = session_key 11388 (loaded)``."""
    key, status = race.get("session_key"), race.get("load_status")
    return f"{race.get('year')} {race.get('event')} Race = session_key {key} ({status})"


def season_query(year: int) -> dict[str, Any]:
    """The list_sessions arguments for one season's races."""
    return {"year": year, "session_name": "Race", "limit": 50}


def _named_in(text: str, races: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Races whose names appear in ``text``, using only names that fit one race."""
    owners: dict[str, set[int]] = {}
    for index, race in enumerate(races):
        for name in _names(race):
            owners.setdefault(name, set()).add(index)
    hits = {next(iter(who)) for name, who in owners.items() if len(who) == 1 and f" {name} " in text}
    return [races[i] for i in sorted(hits)]


def _names(race: dict[str, Any]) -> set[str]:
    """What people call a race: its event, country and circuit, without filler words."""
    names: set[str] = set()
    for field in ("event", "country", "circuit"):
        value = race.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        words = [w for w in _normalise(value).split() if w not in _FILLER]
        if words:  # whole names only: a single word of a longer name ("city") is too loose
            names.add(" ".join(words))
    return names


def _normalise(text: str) -> str:
    """Lower case, no accents, punctuation as spaces: "São Paulo" -> "sao paulo"."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", plain.lower()).split())
