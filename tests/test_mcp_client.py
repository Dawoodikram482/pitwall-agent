"""The MCP client against a real (tiny) MCP server started over stdio."""

import sys
from pathlib import Path

import pytest

from pitwall_agent.config import Settings
from pitwall_agent.mcp_client import ToolCallError, connect, split_command

pytestmark = pytest.mark.anyio

SERVER = '''
import os
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("fake-pitwall", version="1.2.3")

@server.tool()
def get_results(session_key: int) -> dict:
    """Results."""
    if session_key == 999:
        raise ToolError("There is no session 999.")
    env = os.environ
    return {"winner": "VER", "database": env.get("DATABASE_URL"), "secret": env.get("SECRET_TOKEN")}

server.run("stdio")
'''


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    script = tmp_path / "fake_server.py"
    script.write_text(SERVER, encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "postgresql://reader@db/pitwall")
    monkeypatch.setenv("SECRET_TOKEN", "do-not-forward")
    return Settings(_env_file=None, pitwall_mcp_command=f'"{sys.executable}" "{script}"')


async def test_calls_tools_and_forwards_only_the_listed_environment(settings: Settings) -> None:
    async with connect(settings) as pitwall:
        tools = await pitwall.tools()
        result = await pitwall.call("get_results", {"session_key": 1})

    assert pitwall.server == "fake-pitwall 1.2.3"
    assert tools == ["get_results"]
    assert result == {"winner": "VER", "database": "postgresql://reader@db/pitwall", "secret": None}


async def test_tool_specs_carry_descriptions_and_schemas(settings: Settings) -> None:
    async with connect(settings) as pitwall:
        (spec,) = await pitwall.tool_specs()

    assert spec.name == "get_results"
    assert spec.description == "Results."
    assert spec.input_schema["required"] == ["session_key"]


async def test_tool_errors_carry_the_server_message(settings: Settings) -> None:
    async with connect(settings) as pitwall:
        with pytest.raises(ToolCallError, match="There is no session 999"):
            await pitwall.call("get_results", {"session_key": 999})


def test_commands_split_on_both_systems() -> None:
    posix = split_command('uvx --from "pitwall-f1-mcp>=0.5.0" pitwall-mcp', windows=False)
    windows = split_command(
        r'"C:\Program Files\uv\uv.exe" run --directory "C:\Agent Avengers\pitwall-mcp" pitwall-mcp',
        windows=True,
    )

    assert posix == ["uvx", "--from", "pitwall-f1-mcp>=0.5.0", "pitwall-mcp"]
    assert windows == [
        r"C:\Program Files\uv\uv.exe",
        "run",
        "--directory",
        r"C:\Agent Avengers\pitwall-mcp",
        "pitwall-mcp",
    ]
