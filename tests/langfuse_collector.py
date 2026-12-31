"""A local stand-in for Langfuse: decodes what the real SDK sends, for tracing tests."""

import gzip
import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from agent_core import Tracing


@dataclass
class Collected:
    """Spans (name, id, parent, trace, type, level, tags, session) and scores received."""

    spans: list[dict[str, Any]] = field(default_factory=list)
    scores: list[dict[str, Any]] = field(default_factory=list)

    def named(self, name: str) -> dict[str, Any]:
        """The one span with this name."""
        (span,) = [s for s in self.spans if s["name"] == name]
        return span


@contextmanager
def collector() -> Iterator[tuple[Collected, Tracing]]:
    """A collector and a ``Tracing`` that sends to it; flushed and shut down on exit."""
    from langfuse import Langfuse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    seen = Collected()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            if "otel" in self.path:
                request = ExportTraceServiceRequest()
                request.ParseFromString(body)
                for resource in request.resource_spans:
                    for scope in resource.scope_spans:
                        for span in scope.spans:
                            seen.spans.append(_span(span))
            elif "/scores" in self.path:  # Langfuse 5
                seen.scores += json.loads(body)
            else:  # Langfuse 4: an ingestion batch
                seen.scores += [
                    e["body"] for e in json.loads(body).get("batch", []) if e["type"] == "score-create"
                ]
            self._answer({})

        def do_GET(self) -> None:
            project = {"id": "proj", "name": "p", "metadata": {}, "organization": {"id": "o", "name": "o"}}
            self._answer({"data": [project]})

        def _answer(self, body: object) -> None:
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_: object) -> None:
            pass

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = Langfuse(public_key=f"pk-test-{port}", secret_key="sk-test", base_url=f"http://127.0.0.1:{port}")  # noqa: S106
    try:
        yield seen, Tracing(enabled=True, client=client)
    finally:
        client.flush()
        client.shutdown()
        server.shutdown()


def _span(span: Any) -> dict[str, Any]:
    attributes = {a.key: a.value for a in span.attributes}

    def text(key: str) -> str | None:
        return attributes[key].string_value if key in attributes else None

    tags = attributes.get("langfuse.trace.tags")
    return {
        "name": span.name,
        "id": span.span_id.hex(),
        "parent": span.parent_span_id.hex(),
        "trace": span.trace_id.hex(),
        "type": text("langfuse.observation.type"),
        "level": text("langfuse.observation.level"),
        "session": text("session.id") or text("langfuse.trace.session.id") or text("langfuse.session.id"),
        "tags": [v.string_value for v in tags.array_value.values] if tags is not None else [],
    }
