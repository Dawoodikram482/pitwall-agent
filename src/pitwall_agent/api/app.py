"""FastAPI application factory."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager

from agent_core import get_logger
from agent_core.contract.http import contract_router
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pitwall_agent import __version__
from pitwall_agent.adapters.clock import SystemClock
from pitwall_agent.contract import PitWallAgent
from pitwall_agent.domain.health import HealthStatus
from pitwall_agent.domain.ports import Asks
from pitwall_agent.mcp_client import first_error
from pitwall_agent.services.health import HealthService

log = get_logger(__name__)

Connect = Callable[[], AbstractAsyncContextManager[Asks]]
"""Opens the strategist for the service's lifetime (LLM gateway plus MCP connection)."""


class Readiness(BaseModel):
    """``GET /ready``: whether runs can be served, and if not, why."""

    status: str
    reason: str | None = None


def create_app(
    health_service: HealthService | None = None,
    *,
    agent: PitWallAgent | None = None,
    connect: Connect | None = None,
    public_url: str | None = None,
) -> FastAPI:
    """Build the FastAPI app: ``/health``, ``/ready`` and the agent contract.

    ``/health`` is liveness: the process is up. ``/ready`` is readiness: the strategist is
    connected and runs can be served. If connecting fails at startup (no LLM key,
    pitwall-mcp not starting), the service still starts; ``/ready`` and every run answer
    503 with the reason, and the error is logged. The card is always served.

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
        async with AsyncExitStack() as stack:
            try:
                strategist = await stack.enter_async_context(connect())
            except Exception as error:  # the service still starts; /ready says why it cannot answer
                cause = first_error(error)
                reason = f"Pit Wall could not connect: {cause}"
                log.error("strategist unavailable", error_type=type(cause).__name__, reason=str(cause))
                pitwall.attach(None, reason=reason)
            else:
                log.info("strategist attached")
                pitwall.attach(strategist)
            try:
                yield
            finally:
                pitwall.attach(None)

    app = FastAPI(title="pitwall-agent", version=__version__, lifespan=lifespan)
    app.include_router(contract_router(pitwall, public_url=public_url))

    @app.get("/health", tags=["ops"])
    def health() -> HealthStatus:
        """Liveness: the service is up, with its version and uptime."""
        return service.check()

    @app.get("/ready", tags=["ops"], response_model=Readiness, responses={503: {"model": Readiness}})
    def ready() -> JSONResponse:
        """Readiness: 200 when runs can be served, 503 with the reason when not."""
        reason = pitwall.not_ready_reason
        body = Readiness(status="ready") if reason is None else Readiness(status="not_ready", reason=reason)
        return JSONResponse(body.model_dump(), status_code=200 if reason is None else 503)

    return app


def serve_app() -> FastAPI:
    """The app as the service runs it: settings, logging and tracing, and the real strategist."""
    from agent_core import bootstrap

    from pitwall_agent.config import Settings
    from pitwall_agent.strategist import open_strategist

    settings, tracing = bootstrap(Settings)
    return create_app(connect=lambda: open_strategist(settings, tracing), public_url=settings.public_url)
