"""Run the service: ``python -m pitwall_agent``.

Reads ``HOST`` (default ``127.0.0.1``) and ``PORT`` (default ``8000``) from the environment.
"""

import os

import uvicorn

from pitwall_agent.api.app import serve_app


def main() -> None:
    """Start the HTTP server: /health and the agent contract, with the real strategist."""
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(serve_app(), host=host, port=port)


if __name__ == "__main__":
    main()
