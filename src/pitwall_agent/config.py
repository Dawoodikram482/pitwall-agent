"""Settings for pitwall-agent, on top of agent-core's shared and LLM settings."""

from functools import lru_cache

from agent_core import LLMSettings
from pydantic import Field

DEFAULT_MCP_COMMAND = "uvx --from pitwall-f1-mcp>=0.5.0 pitwall-mcp"


class Settings(LLMSettings):
    """Where the Pit Wall MCP server is, and how far the strategist may go per question.

    The LLM providers (``GROQ_API_KEY``, ``GEMINI_API_KEY``, ``LLM_PROVIDERS``...) come from
    agent-core's ``LLMSettings``.
    """

    service_name: str = "pitwall-agent"
    pitwall_mcp_command: str = Field(
        default=DEFAULT_MCP_COMMAND,
        description="Command that starts pitwall-mcp over stdio. It inherits this process's environment, "
        "so DATABASE_URL reaches the server.",
    )
    public_url: str | None = Field(
        default=None,
        description="The URL callers use, for the agent card (e.g. on Cloud Run); by default the request's.",
    )
    pitwall_mcp_url: str | None = Field(
        default=None,
        description="Streamable HTTP URL of a running pitwall-mcp (e.g. http://127.0.0.1:8000/mcp).",
    )
    strategist_max_rounds: int = Field(
        default=4, ge=1, le=10, description="Rounds of tool calls per question."
    )
    strategist_max_tool_calls: int = Field(default=12, ge=1, le=50, description="Tool calls per question.")
    strategist_result_chars: int = Field(
        default=6_000, ge=500, description="Most characters of one tool result in a prompt."
    )
    strategist_context_chars: int = Field(
        default=30_000, ge=2_000, description="Most characters of all tool results in one prompt."
    )
    strategist_max_revisions: int = Field(
        default=2, ge=0, le=5, description="Times an answer with ungrounded numbers is sent back."
    )
    strategist_llm_retries: int = Field(
        default=2, ge=0, le=5, description="Extra tries of a model call when every provider is rate limited."
    )
    strategist_llm_retry_wait_s: float = Field(
        default=20.0, ge=0, description="Wait before the first extra try; doubles each time."
    )


@lru_cache
def get_settings() -> Settings:
    """Settings from the environment and ``.env``, read once."""
    return Settings()
