"""A connection to the Pit Wall MCP server, over stdio or streamable HTTP.

The agent (PW-17) and the eval answer key use the same client, so they see the same tools.

Over stdio the agent starts the server and keeps one session for as long as it runs. Over
HTTP the server runs on its own and can restart (a new container, a deploy); a session kept
from before is then unknown to it ("Session not found"). So over HTTP every operation opens
its own short session: the handshake costs a few milliseconds on a local network, and a
restarted server is simply used again.
"""

import json
import os
import shlex
import tempfile
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, TextIO, cast

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from pitwall_agent.config import Settings
from pitwall_agent.domain.tool_calls import ToolSpec

FORWARDED_ENV = (
    "DATABASE_URL",
    "MAX_LAPS_PER_CALL",
    "STATEMENT_TIMEOUT_MS",
    "LOG_LEVEL",
    "LOG_FORMAT",
    "UV_CACHE_DIR",
    "UV_PYTHON",
)
"""Variables passed to a stdio server; the SDK passes only a safe minimum (PATH, HOME, ...)."""


QUOTE_HINT = (
    "In .env, a value that starts with a quote ends at the closing quote, so "
    'PITWALL_MCP_COMMAND="C:/.../uv.exe" run ... keeps only the uv.exe path. Start the value '
    'without a quote: PITWALL_MCP_COMMAND=uv run --directory "C:/path/to/pitwall-mcp" pitwall-mcp'
)
STDERR_TAIL = 15
"""Lines of the server's last error output shown when it fails to start."""


class ServerStartError(RuntimeError):
    """The server could not be started or reached; the message says what to check."""


class ToolCallError(RuntimeError):
    """The server answered a tool call with an error; the message is the server's text."""


class ServerUnavailableError(RuntimeError):
    """The server stopped answering while the agent was running; worth retrying later."""


class PitWall:
    """An initialised MCP session with the Pit Wall server."""

    def __init__(self, session: ClientSession, server: str) -> None:
        self._session = session
        self.server = server
        """Name and version the server reported, e.g. "pitwall 0.5.0"."""

    async def tools(self) -> list[str]:
        """Names of the tools the server offers."""
        return [spec.name for spec in await self.tool_specs()]

    async def tool_specs(self) -> list[ToolSpec]:
        """The tools the server offers, with descriptions and argument schemas."""
        listed = (await self._session.list_tools()).tools
        return [
            ToolSpec(name=t.name, description=t.description or "", input_schema=t.input_schema)
            for t in listed
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # noqa: ANN401 - JSON result
        """Call a tool and return its structured result; raises ``ToolCallError`` on a tool error."""
        return _result(name, await self._session.call_tool(name, arguments))


class HttpPitWall:
    """The Pit Wall server over streamable HTTP, with a new session for every operation.

    Same interface as :class:`PitWall`. Raises :class:`ServerUnavailableError` when the server
    cannot be reached; a tool's own error is still a :class:`ToolCallError`.
    """

    def __init__(self, url: str, server: str) -> None:
        self._url = url
        self.server = server
        """Name and version the server reported when the agent connected."""

    async def tools(self) -> list[str]:
        """Names of the tools the server offers."""
        return [spec.name for spec in await self.tool_specs()]

    async def tool_specs(self) -> list[ToolSpec]:
        """The tools the server offers, with descriptions and argument schemas."""
        async with self._session() as session:
            listed = (await session.list_tools()).tools
        return [
            ToolSpec(name=t.name, description=t.description or "", input_schema=t.input_schema)
            for t in listed
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # noqa: ANN401 - JSON result
        """Call a tool and return its structured result; raises ``ToolCallError`` on a tool error."""
        async with self._session() as session:
            result = await session.call_tool(name, arguments)
        return _result(name, result)

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[ClientSession]:
        """A fresh, initialised session, closed when the operation is done."""
        answered = False
        try:
            async with (
                streamable_http_client(self._url) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                answered = True
                yield session
        except BaseException as error:
            if answered or isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            cause = first_error(error)
            raise ServerUnavailableError(
                f"pitwall-mcp at {self._url} did not answer ({type(cause).__name__}: {cause})"
            ) from error


def _result(name: str, result: Any) -> Any:  # noqa: ANN401 - the SDK's CallToolResult, JSON out
    """A tool's structured result, or its JSON text; ``ToolCallError`` when it reports an error."""
    text = " ".join(getattr(c, "text", "") for c in result.content).strip()
    if result.is_error:
        raise ToolCallError(text or f"{name} failed")
    if result.structured_content is not None:
        return result.structured_content
    try:  # a server without output schemas: the result is JSON text, or plain text
        return json.loads(text)
    except ValueError:
        return text


@asynccontextmanager
async def connect(settings: Settings) -> AsyncIterator[PitWall | HttpPitWall]:
    """Connect to the server named in ``settings``: the HTTP URL if set, otherwise the command.

    Over HTTP this checks once that the server answers, then hands out an
    :class:`HttpPitWall`, which opens a session per operation.

    A stdio server's error output goes to a temporary file, not the terminal. When the
    server stops before it answers, :class:`ServerStartError` quotes the end of it.

    Raises:
        ServerStartError: The server did not start, or the URL could not be reached.
    """
    if settings.pitwall_mcp_url:
        url = settings.pitwall_mcp_url
        try:
            server = await _server_name(url)
        except ServerUnavailableError as error:
            raise ServerStartError(f"{error}; PITWALL_MCP_URL={url}.") from error
        yield HttpPitWall(url, server)
        return
    started = False
    target = "PITWALL_MCP_COMMAND"
    errlog: TextIO | None = None
    try:
        async with AsyncExitStack() as stack:
            command, *args = split_command(settings.pitwall_mcp_command, windows=os.name == "nt")
            target = f"PITWALL_MCP_COMMAND parsed as {[command, *args]}"
            env = {k: v for k in FORWARDED_ENV if (v := os.environ.get(k)) is not None}
            params = StdioServerParameters(command=command, args=args, env=env)
            errlog = stack.enter_context(_error_log())
            read, write = await stack.enter_async_context(stdio_client(params, errlog=errlog))
            session = await stack.enter_async_context(ClientSession(read, write))
            try:
                init = await session.initialize()
            except Exception as error:  # any failure here means "did not start"
                raise ServerStartError(_start_failure(target, error, errlog)) from error
            started = True
            yield PitWall(session, server=f"{init.server_info.name} {init.server_info.version}")
    except BaseException as error:
        if started or isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise  # an error from the caller's own code, or a stop: not ours to rename
        cause = first_error(error)
        if isinstance(cause, ServerStartError):
            raise cause from error
        raise ServerStartError(_start_failure(target, cause, errlog)) from error


async def _server_name(url: str) -> str:
    """Name and version the HTTP server reports, e.g. "pitwall 0.5.0"."""
    try:
        async with (
            streamable_http_client(url) as (read, write),
            ClientSession(read, write) as session,
        ):
            init = await session.initialize()
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        cause = first_error(error)
        raise ServerUnavailableError(
            f"pitwall-mcp did not answer ({type(cause).__name__}: {cause})"
        ) from error
    return f"{init.server_info.name} {init.server_info.version}"


def first_error(error: BaseException) -> BaseException:
    """The first exception in a (nested) exception group, or the error itself.

    The MCP SDK runs its streams in task groups, which wrap errors in ``ExceptionGroup``.
    """
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return error


def _error_log() -> TextIO:
    """A temporary file for the server's error output; the caller closes it."""
    # Opened in text mode, so it is a TextIOWrapper; typeshed types it as the wider IO[str].
    return cast(TextIO, tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace"))


def _start_failure(target: str, error: BaseException, errlog: TextIO | None) -> str:
    """What went wrong when the server did not answer, with the end of its error output."""
    lines = [f"pitwall-mcp did not answer ({type(error).__name__}: {error}); {target}."]
    if errlog is not None and not errlog.closed:
        errlog.flush()
        errlog.seek(0)
        output = errlog.read().strip().splitlines()[-STDERR_TAIL:]
        lines.append("Its last output:\n" + "\n".join(output) if output else "It printed nothing.")
    if target.startswith("PITWALL_MCP_COMMAND"):
        lines.append(QUOTE_HINT)
    return "\n".join(lines)


def split_command(command: str, *, windows: bool) -> list[str]:
    """Split a command line. Windows paths keep their backslashes; quotes around a part go."""
    if not windows:
        return shlex.split(command)
    parts = shlex.split(command, posix=False)
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
