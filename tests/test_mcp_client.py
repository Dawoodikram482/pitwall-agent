"""The MCP client against a real (tiny) MCP server started over stdio."""

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pitwall_agent.config import Settings
from pitwall_agent.mcp_client import (
    ServerStartError,
    ServerUnavailableError,
    ToolCallError,
    connect,
    split_command,
)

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


async def test_a_server_that_exits_is_reported_with_its_output(tmp_path: Path) -> None:
    script = tmp_path / "broken.py"
    script.write_text(
        "import sys\nprint('boom: no database', file=sys.stderr)\nsys.exit(3)\n", encoding="utf-8"
    )
    settings = Settings(_env_file=None, pitwall_mcp_command=f'"{sys.executable}" "{script}"')

    with pytest.raises(ServerStartError) as caught:
        async with connect(settings):
            pass

    message = str(caught.value)
    assert message.startswith("pitwall-mcp did not answer")
    assert "Its last output:\nboom: no database" in message
    assert "starts with a quote" in message


async def test_a_silent_exit_says_so(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, pitwall_mcp_command=f'"{sys.executable}" -c "pass"')

    with pytest.raises(ServerStartError, match="It printed nothing"):
        async with connect(settings):
            pass


async def test_a_missing_command_is_reported() -> None:
    settings = Settings(_env_file=None, pitwall_mcp_command="no-such-pitwall-command --flag")

    with pytest.raises(ServerStartError, match="starts with a quote"):
        async with connect(settings):
            pass


async def test_an_unreachable_url_is_reported() -> None:
    settings = Settings(_env_file=None, pitwall_mcp_url="http://127.0.0.1:9/mcp")

    with pytest.raises(ServerStartError, match="PITWALL_MCP_URL"):
        async with connect(settings):
            pass


async def test_errors_from_the_callers_code_pass_through(settings: Settings) -> None:
    from pitwall_agent.mcp_client import first_error

    raised: BaseException | None = None
    try:
        async with connect(settings):
            raise LookupError("mine")
    except BaseException as error:  # the SDK's task groups may wrap it in an ExceptionGroup
        raised = error

    assert raised is not None
    assert not isinstance(raised, ServerStartError)
    assert isinstance(first_error(raised), LookupError)


def test_first_error_unwraps_nested_groups() -> None:
    from pitwall_agent.mcp_client import first_error

    inner = ValueError("x")
    assert first_error(ExceptionGroup("a", [ExceptionGroup("b", [inner])])) is inner
    assert first_error(inner) is inner


HTTP_SERVER = """
import sys
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("fake-pitwall", version="1.2.3")

@server.tool()
def get_results(session_key: int) -> dict:
    \"\"\"Results.\"\"\"
    if session_key == 999:
        raise ToolError("There is no session 999.")
    return {"winner": "VER"}

server.run("streamable-http", host="127.0.0.1", port=int(sys.argv[1]))
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_http(script: Path, port: int) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(  # noqa: S603 - our own test server
        [sys.executable, str(script), str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return process
        time.sleep(0.1)
    process.kill()
    raise RuntimeError("the test MCP server did not start")


def _stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    process.wait(timeout=10)


async def test_over_http_a_restarted_server_is_used_again(tmp_path: Path) -> None:
    script = tmp_path / "http_server.py"
    script.write_text(HTTP_SERVER, encoding="utf-8")
    port = _free_port()
    settings = Settings(_env_file=None, pitwall_mcp_url=f"http://127.0.0.1:{port}/mcp")
    server = _start_http(script, port)
    try:
        async with connect(settings) as pitwall:
            assert pitwall.server == "fake-pitwall 1.2.3"
            assert await pitwall.call("get_results", {"session_key": 1}) == {"winner": "VER"}

            _stop(server)  # what docker compose does when it recreates the mcp container
            with pytest.raises(ServerUnavailableError, match="did not answer"):
                await pitwall.call("get_results", {"session_key": 1})

            server = _start_http(script, port)
            assert await pitwall.tools() == ["get_results"]
            assert await pitwall.call("get_results", {"session_key": 1}) == {"winner": "VER"}
            with pytest.raises(ToolCallError, match="no session 999"):
                await pitwall.call("get_results", {"session_key": 999})
    finally:
        if server.poll() is None:
            _stop(server)
