"""Ports: interfaces the domain needs from the outside world.

Adapters implement these, so services can be tested with fakes and
external systems can be swapped without touching business logic.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pitwall_agent.strategist.models import ClaimSpec, StrategistAnswer


class Clock(Protocol):
    """Source of the current time."""

    def now(self) -> datetime:
        """Return the current time as a timezone-aware datetime."""
        ...


class Asks(Protocol):
    """What the contract and the debrief need from the strategist (``Strategist`` is one)."""

    async def ask(self, question: str, claims: Sequence["ClaimSpec"]) -> "StrategistAnswer":
        """Answer a question."""
        ...
