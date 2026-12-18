"""FastAPI application factory."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from agent_core.contract.http import contract_router
from fastapi import FastAPI

from pitwall_agent import __version__
from pitwall_agent.adapters.clock import SystemClock
from pitwall_agent.contract import Asks, PitWallAgent
from pitwall_agent.domain.health import HealthStatus
from pitwall_agent.services.health import HealthService

Connect = Callable[[], AbstractAsyncContextManager[Asks]]
"""Opens the strategist for the service's lifetime (LLM gateway plus MCP connection)."""


def create_app(
    health_service: HealthService | None = None,
    *,
    agent: PitWallAgent | None = None,
    connect: Connect | None = None,
    public_url: str | None = None,
) -> FastAPI:
    """Build the FastAPI app: ``/health`` and the agent contract.

    Args:
        health_service: Service behind ``GET /health``. Tests pass one with a fake clock;
            by default it uses the system clock and the package version.
        agent: The contract agent. By default a new :class:`PitWallAgent`.
        connect: Opens the strategist at startup and closes it at shutdown. Without it the
            agent keeps whatever strategist it has (tests attach a fake); runs fail as
            ``not_ready`` if it has none. :func:`serve_app` passes the real one.
        public_url: The URL the card advertises (``PUBLIC_URL``); by default the request's.
    """
    service = health_service or HealthService(SystemClock(), __version__)
    pitwall = agent or PitWallAgent()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if connect is None:
            yield
            return
        async with connect() as strategist:  # fails startup if the tools or LLMs are unreachable
            pitwall.attach(strategist)
            try:
                yield
            finally:
                pitwall.attach(None)

    app = FastAPI(title="pitwall-agent", version=__version__, lifespan=lifespan)
    app.include_router(contract_router(pitwall, public_url=public_url))

    @app.get("/health", tags=["ops"])
    def health() -> HealthStatus:
        """Report that the service is up, with its version and uptime."""
        return service.check()

    return app


def serve_app() -> FastAPI:
    """The app as the service runs it: settings, logging and tracing, and the real strategist."""
    from agent_core import bootstrap

    from pitwall_agent.config import Settings
    from pitwall_agent.strategist import open_strategist

    settings, tracing = bootstrap(Settings)
    return create_app(connect=lambda: open_strategist(settings, tracing), public_url=settings.public_url)
