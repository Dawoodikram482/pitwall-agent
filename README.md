# pitwall-agent

[![CI](https://github.com/Dawoodikram482/pitwall-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Dawoodikram482/pitwall-agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

The agent of [Pit Wall](https://github.com/Dawoodikram482/agent-avenger), an AI race
strategist for Formula 1. It answers strategy questions by planning, gathering data through the
[pitwall-mcp](https://github.com/Dawoodikram482/pitwall-mcp) tools and checking that every
number it quotes comes from a tool result. This repository also holds the agent's evaluations.

## Status

| Story | What | State |
| --- | --- | --- |
| PW-16 | Evaluation set: 40 strategy questions from real races with known answers | Done (0.1.0) |
| PW-17, PW-18 | The strategist agent and its grounding verifier | Planned |

## Strategy evaluation

[`evals/strategy/questions.yaml`](https://github.com/Dawoodikram482/pitwall-agent/blob/main/evals/strategy/questions.yaml)
holds 40 questions about 21 races of the 2026 season:

| Category | Questions | Example |
| --- | --- | --- |
| results | 6 | Who won Singapore, and from which grid slot? |
| strategy | 8 | Which compounds did Leclerc use in Austin, and when did he first stop? |
| pit_stops | 6 | What did a stop under the VSC cost in Singapore, and who made the cheapest? |
| neutralisations | 5 | What closed out the Mexico City race, and from which lap? |
| pace | 5 | How big was Verstappen's lead over Leclerc on lap 24 in Singapore? |
| what_if | 10 | Would Leclerc have beaten Verstappen on a one-stop? |

Each question lists the **facts** a correct answer states. For each fact it says which Pit
Wall tool call has the true value and where in the result it is, for example
`get_results(11388)` and `results[position=1].driver`. The expected values are not written by
hand: `uv run poe eval-key` computes them through the MCP server into
[`answers.json`](https://github.com/Dawoodikram482/pitwall-agent/blob/main/evals/strategy/answers.json),
the same interface the agent uses. Rebuild it when the data or the strategy model changes.

An answer is scored on three things:

| Score | Meaning |
| --- | --- |
| Correctness | Share of facts stated correctly (exactly, within a tolerance for numbers, or the same list); a question passes when all are |
| Tool use | Share of the question's expected tools the agent called |
| Grounding | Share of numbers in the answer's text found in a tool result it received (lap times count as seconds, years are ignored) |

The agent (PW-17) is run against the set in PW-21, with traces in Langfuse.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.12 itself if needed.

```bash
uv sync              # create .venv with all dependencies
uv run poe check     # lint, type check and tests
uv run poe run       # start the service on http://127.0.0.1:8000
```

Then open <http://127.0.0.1:8000/health> or the API docs at <http://127.0.0.1:8000/docs>.

With Docker:

```bash
docker build -t pitwall-agent .
docker run --rm -p 8000:8000 pitwall-agent
```

## Tasks

Run `uv run poe` to list them.

| Task | What it does |
| --- | --- |
| `uv run poe check` | Everything CI runs: lint, type check, tests |
| `uv run poe lint` | ruff lint and format check |
| `uv run poe format` | Fix lint issues and format the code |
| `uv run poe typecheck` | mypy --strict on `src`, `tests` and `scripts` |
| `uv run poe test` | pytest with coverage |
| `uv run poe run` | Start the service |
| `uv run poe dev` | Start with auto-reload |
| `uv run poe hooks` | Install the pre-commit hooks |

## Project layout

```text
src/pitwall_agent/
├── api/         HTTP routes: turn requests into service calls
├── services/    Use cases: orchestrate domain logic through ports
├── domain/      Business models and ports (interfaces); depends on nothing else
├── adapters/    Implementations of ports: databases, HTTP clients, clocks
└── __main__.py  Entry point: python -m pitwall_agent
tests/           Unit and API tests
docs/adr/        Architecture decision records
```

Dependencies point inward: `api → services → domain ← adapters`. Services depend on
ports, not on adapters, so tests swap in fakes (see `FakeClock` in `tests/conftest.py`).

## Configuration

Copy `.env.example` to `.env` and adjust. `.env` is git-ignored.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `127.0.0.1` (Docker: `0.0.0.0`) | Address the server binds to |
| `PORT` | `8000` | Port the server listens on |

## Design decisions

- [ADR 1: Record architecture decisions](docs/adr/0001-record-architecture-decisions.md)
- [ADR 2: Use poethepoet as the task runner](docs/adr/0002-poethepoet-task-runner.md)
- [ADR 3: Eval answers computed through the MCP tools](docs/adr/0003-eval-answers-from-mcp-tools.md)

## License

[MIT](LICENSE)
