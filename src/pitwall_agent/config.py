"""Settings for pitwall-agent, on top of agent-core's shared and LLM settings."""

from functools import lru_cache
from typing import Annotated, Literal

from agent_core import LLMSettings
from pydantic import Field
from pydantic_settings import NoDecode

DEFAULT_MCP_COMMAND = "uvx --from pitwall-f1-mcp>=0.5.0 pitwall-mcp"
DEFAULT_POOL = ["groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b", "gemini"]
"""Free-tier models in fallback order; each Groq model has its own tokens-per-minute limit."""


class Settings(LLMSettings):
    """Where the Pit Wall MCP server is, and how far the strategist may go per question.

    The LLM providers (``GROQ_API_KEY``, ``GEMINI_API_KEY``, ``LLM_PROVIDERS``...) come from
    agent-core's ``LLMSettings``; Pit Wall's default ``LLM_PROVIDERS`` is a pool of two Groq
    models and Gemini (:data:`DEFAULT_POOL`).
    """

    service_name: str = "pitwall-agent"
    llm_providers: Annotated[list[str], NoDecode] = Field(default_factory=lambda: list(DEFAULT_POOL))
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
    strategist_reasoning_effort: Literal["low", "medium", "high", "default"] = Field(
        default="low",
        description="reasoning_effort for the plan and analyse steps; 'default' sends none.",
    )
    strategist_resolve_sessions: bool = Field(
        default=True, description="Resolve race names in the question to session keys before planning."
    )


@lru_cache
def get_settings() -> Settings:
    """Settings from the environment and ``.env``, read once."""
    return Settings()
