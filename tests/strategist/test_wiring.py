"""open_strategist builds the real gateway and MCP connection from settings."""

import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from pitwall_agent.config import Settings
from pitwall_agent.strategist import Limits, Strategist, limits_from, open_strategist
from tests.test_mcp_client import SERVER

pytestmark = pytest.mark.anyio


async def test_opens_a_strategist_on_the_configured_server(tmp_path: Path) -> None:
    script = tmp_path / "fake_server.py"
    script.write_text(SERVER, encoding="utf-8")
    settings = Settings(
        _env_file=None,
        groq_api_key=SecretStr("test-key"),
        pitwall_mcp_command=f'"{sys.executable}" "{script}"',
        strategist_max_rounds=2,
    )

    async with open_strategist(settings) as strategist:
        assert isinstance(strategist, Strategist)


def test_limits_follow_the_settings() -> None:
    settings = Settings(
        _env_file=None,
        strategist_max_rounds=3,
        strategist_max_tool_calls=9,
        strategist_result_chars=4_000,
        strategist_context_chars=20_000,
    )

    assert limits_from(settings) == Limits(
        max_rounds=3, max_tool_calls=9, result_chars=4_000, context_chars=20_000
    )
