"""Ask the strategist from the command line.

::

    uv run poe ask "Would Leclerc have beaten Verstappen in Singapore 2026 on a one-stop?"
    uv run poe ask --json "Who won the 2026 Japanese Grand Prix?"
    uv run poe ask --claim winner="Winner's code" "Who won in Monza in 2026?"

Needs a Groq or Gemini key (``GROQ_API_KEY``, ``GEMINI_API_KEY``) and the Pit Wall server
(``PITWALL_MCP_COMMAND`` or ``PITWALL_MCP_URL``, plus ``DATABASE_URL`` for a stdio server),
from the environment or ``.env``. Logs go to stderr; the answer goes to stdout.
"""

import argparse
import sys
from collections.abc import Awaitable, Callable, Sequence
from functools import partial

import anyio
from agent_core import SettingsError, Tracing, bootstrap
from agent_core.llm import LLMError, NoProvidersConfiguredError

from pitwall_agent.config import Settings
from pitwall_agent.mcp_client import ServerStartError, first_error
from pitwall_agent.strategist.agent import open_strategist
from pitwall_agent.strategist.models import ClaimSpec, StrategistAnswer


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line: a question, optional claims and the output format."""
    parser = argparse.ArgumentParser(prog="pitwall-agent ask", description="Ask the Pit Wall strategist.")
    parser.add_argument("question", nargs="+", help="The question (quotes optional).")
    parser.add_argument("--json", action="store_true", help="Print the full answer as JSON.")
    parser.add_argument(
        "--claim",
        action="append",
        default=[],
        metavar="NAME=DESCRIPTION",
        help='A value to return separately, e.g. winner="Winner\'s code". Repeatable.',
    )
    return parser.parse_args(argv)


def parse_claim(raw: str) -> ClaimSpec:
    """``name=description`` as a claim; raises ``ValueError`` when malformed."""
    name, sep, description = raw.partition("=")
    if not sep or not name.strip() or not description.strip():
        raise ValueError(f"--claim must look like name=description, got {raw!r}")
    return ClaimSpec(name=name.strip(), description=description.strip())


def render(answer: StrategistAnswer) -> str:
    """The answer for a terminal: the text, the claims, then how it was reached."""
    lines = [answer.text, ""]
    lines += [f"  {name}: {value}" for name, value in answer.claims.items()]
    if answer.claims:
        lines.append("")
    for call in answer.tool_calls:
        arguments = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
        status = "" if call.ok else f"  -> failed: {call.error}"
        lines.append(f"  tool  {call.name}({arguments}){status}")
    if answer.ungrounded:
        lines.append(f"  check NOT VERIFIED: {', '.join(answer.ungrounded)} not found in the tool results")
    else:
        lines.append("  check every number traced to a tool result")
    if answer.revisions:
        lines.append(f"  check revised {answer.revisions} time(s) for ungrounded numbers")
    models = sorted({f"{s.provider}/{s.model}" for s in answer.llm_steps})
    lines.append(
        f"  model {', '.join(models) or '-'}; {len(answer.llm_steps)} calls, {answer.tokens} tokens; "
        f"{answer.rounds} rounds; stopped: {answer.stopped}"
    )
    return "\n".join(lines)


async def ask(
    settings: Settings, tracing: Tracing | None, question: str, claims: list[ClaimSpec], *, as_json: bool
) -> str:
    """Ask one question and return the printable answer."""
    async with open_strategist(settings, tracing) as strategist:
        answer = await strategist.ask(question, claims)
    return answer.model_dump_json(indent=2) if as_json else render(answer)


def run(func: Callable[[], Awaitable[str]]) -> str:
    """``anyio.run``, re-raising the first real error from inside an exception group.

    The MCP client runs inside task groups, which wrap errors in ``ExceptionGroup``; the
    command reports the error itself, not the group.
    """
    try:
        return anyio.run(func)
    except BaseExceptionGroup as group:
        raise first_error(group) from group


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns the exit code."""
    args = parse_args(argv)
    try:
        claims = [parse_claim(raw) for raw in args.claim]
        settings, tracing = bootstrap(Settings)
        question = " ".join(args.question)
        output = run(partial(ask, settings, tracing, question, claims, as_json=args.json))
    except NoProvidersConfiguredError:
        print("error: no LLM provider has a key; set GROQ_API_KEY or GEMINI_API_KEY in .env", file=sys.stderr)
        return 2
    except (ValueError, SettingsError, LLMError, ServerStartError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
