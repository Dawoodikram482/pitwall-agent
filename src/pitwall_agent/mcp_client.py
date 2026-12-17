"""A connection to the Pit Wall MCP server, over stdio or streamable HTTP.

The agent (PW-17) and the eval answer key use the same client, so they see the same tools.
"""

import json
import os
import shlex
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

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


class ToolCallError(RuntimeError):
    """The server answered a tool call with an error; the message is the server's text."""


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
        result = await self._session.call_tool(name, arguments)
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
async def connect(settings: Settings) -> AsyncIterator[PitWall]:
    """Connect to the server named in ``settings``: the HTTP URL if set, otherwise the command."""
    async with AsyncExitStack() as stack:
        if settings.pitwall_mcp_url:
            read, write = await stack.enter_async_context(streamable_http_client(settings.pitwall_mcp_url))
        else:
            command, *args = split_command(settings.pitwall_mcp_command, windows=os.name == "nt")
            env = {k: v for k in FORWARDED_ENV if (v := os.environ.get(k)) is not None}
            params = StdioServerParameters(command=command, args=args, env=env)
            read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        init = await session.initialize()
        yield PitWall(session, server=f"{init.server_info.name} {init.server_info.version}")


def split_command(command: str, *, windows: bool) -> list[str]:
    """Split a command line. Windows paths keep their backslashes; quotes around a part go."""
    if not windows:
        return shlex.split(command)
    parts = shlex.split(command, posix=False)
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
