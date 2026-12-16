"""Settings for pitwall-agent, on top of agent-core's shared ones."""

from functools import lru_cache

from agent_core import AgentSettings
from pydantic import Field

DEFAULT_MCP_COMMAND = "uvx --from pitwall-f1-mcp>=0.5.0 pitwall-mcp"


class Settings(AgentSettings):
    """Where the Pit Wall MCP server is: a command to start over stdio, or an HTTP URL."""

    service_name: str = "pitwall-agent"
    pitwall_mcp_command: str = Field(
        default=DEFAULT_MCP_COMMAND,
        description="Command that starts pitwall-mcp over stdio. It inherits this process's environment, "
        "so DATABASE_URL reaches the server.",
    )
    pitwall_mcp_url: str | None = Field(
        default=None,
        description="Streamable HTTP URL of a running pitwall-mcp (e.g. http://127.0.0.1:8000/mcp).",
    )


@lru_cache
def get_settings() -> Settings:
    """Settings from the environment and ``.env``, read once."""
    return Settings()
