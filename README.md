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
| PW-17 | The strategist: a LangGraph agent over the Pit Wall MCP tools | Done (0.2.0) |
| PW-18 | Grounding verifier: every number traced to a tool result | Done (0.3.0) |
| PW-22 | Agent contract: an AgentCard and a run API for the future supervisor | Done (0.4.0) |
| PW-33, PW-34 | Model pool, session lookup in code and half the tokens per question | Done (0.5.0) |
| PW-19 | Post-race debrief, written after every race and saved as a draft | Done (0.6.0) |

## The strategist

```bash
uv run poe ask "Would Leclerc have beaten Verstappen in Singapore 2026 on a one-stop, softs for 28 laps then mediums for 34?"
```

The output looks like this (the wording is the model's; the numbers are the tools'):

```text
No. The model puts that one-stop at 1.734 s slower than what Leclerc really did, so he
would still have finished P2. It is the model's estimate: traffic and track position are
not modelled.

  tool  list_sessions(year=2026, event='Singapore', session_name='Race')
  tool  get_stints(session_key=11388, driver='LEC')
  tool  simulate_strategy(session_key=11388, driver='LEC', stints=[...])
  check every number traced to a tool result
  model groq/openai/gpt-oss-120b; 4 calls, <n> tokens; 2 rounds; stopped: answered
```

It is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine with six steps:

```text
START -> resolve -> plan -> gather -> analyse -> verify -> END     (the usual path)

plan    --(no calls needed)----------------------> answer
analyse --(more data needed)---------------------> gather
analyse --(enough, but wrote no answer)----------> answer
verify  --(ungrounded, data budget left)---------> analyse
verify  --(ungrounded, no data budget left)------> answer
verify  --(grounded, or out of revisions)--------> END
```

| Step | What happens |
| --- | --- |
| resolve | Code, not a model: race names and seasons in the question ("Singapore 2026") are matched to session keys using pitwall-mcp's own session list. Only an unambiguous match is used; otherwise the model looks the race up itself |
| plan | The model picks an approach and the first tool calls |
| gather | The calls go to pitwall-mcp. Calls with an unknown tool or wrong arguments are not sent, repeats are skipped, and server errors are recorded |
| analyse | The model lists what the results show, with their numbers, and asks for more calls if something is missing. When the data is enough, it writes the answer in the same reply |
| answer | Only when analyse did not answer (no data needed, a limit hit, a revision without budget): the model writes the answer and the named claims, with a short system prompt without the tool catalog |
| verify | Code, not a model: every number in the answer and its claims must appear in the data the agent had. If one does not, the answer goes back with the numbers named, at most twice |

- **Any provider works.** The model returns its tool calls as JSON; the agent makes them.
  That needs no native tool calling, so Groq and Gemini are interchangeable behind
  agent-core's gateway, and every call is checked against the server's own schema first.
- **Grounded, and checked.** The prompts require every number to come from a tool result and
  differences to come from tools that report them (`gap_to_reference_s`, `delta_s`), not from
  the model's arithmetic. The verify step then checks it: a number counts as grounded when it
  matches, at the precision written, a number in a tool result, a tool call's arguments or
  the question (24.2 matches 24.182; 24.3 does not). An invented "1.9 s" or a calculated
  "0.3%" sends the answer back with those numbers named. After two revisions the answer is
  returned with `ungrounded` listed and the output says `check NOT VERIFIED`. The evals'
  grounding score uses the same rules (`pitwall_agent.grounding`), so the agent cannot pass
  its own check and still lose points.
- **Small prompts.** Results are shown as tables with the keys written once and every number
  unchanged: about a third of the JSON size, which matters on free tiers' tokens-per-minute.
- **Light on free tiers.** A typical question takes two model calls (plan, then analyse
  with the answer), about half the prompt tokens of four separate steps, and plan and
  analyse run at low reasoning effort (`STRATEGIST_REASONING_EFFORT`). The default
  `LLM_PROVIDERS` is a pool: Groq's gpt-oss-120b, then gpt-oss-20b (each with its own
  per-minute limit), then Gemini. agent-core's gateway skips a rate-limited model until its
  limit resets and, when all are limited, waits exactly until the first one resets.
- **Lookups in code, judgement in the model.** The resolve step only acts when it is
  sure: the question names a season, a race session, and a name that fits one race
  ("United States" fits three, so it is left to the model). The match is shown to the model
  as the `list_sessions` result it came from, and `resolved` in the answer records it.
- **Bounded.** At most `STRATEGIST_MAX_ROUNDS` rounds and `STRATEGIST_MAX_TOOL_CALLS` calls per
  question; the answer says why it stopped (`answered`, `round limit`, `tool-call limit`,
  `no new calls`).

`--json` prints everything: text, claims, findings, each tool call with its full result, and
each model call with its provider and tokens.

## Agent contract

The service implements the [agent-core contract](https://github.com/Dawoodikram482/agent-core#agent-contract),
so a supervisor can discover Pit Wall and call it like any other Agent Avenger agent:

```bash
uv run pitwall-agent    # /health, the card and the run API on port 8000

curl http://127.0.0.1:8000/.well-known/agent-card.json
curl -X POST http://127.0.0.1:8000/v1/run -H "content-type: application/json" \
  -d '{"skill": "strategy.ask", "input": "Who won Singapore 2026?"}'
```

| | |
| --- | --- |
| Card | `GET /.well-known/agent-card.json`: A2A Agent Card shape; two skills, `strategy.ask` and `race.debrief`, with examples and input schemas |
| Run | `POST /v1/run`: `input` is the question; optional `data.claims` (`[{"name", "description"}]`) and `data.include_tool_results` |
| Result | `output` is the answer; `data` has `claims`, `grounded`, `ungrounded`, `revisions`, `findings`, `tool_calls`, `rounds`, `stopped` and `llm` (calls, tokens, models) |
| Ready | `GET /ready`: 200 `{"status": "ready"}`, or 503 `{"status": "not_ready", "reason": ...}` |
| Failures | Always a `RunResult` with an error code: `not_ready` and `llm_unavailable` (503, retryable), `invalid_input` (400), `unknown_skill` (404), `llm_not_configured`, `internal` (500) |

### Race debriefs

`race.debrief` writes a short Markdown report of one finished race (PW-19). n8n asks for it
after each race (see pitwall-ingest's `docs/automation.md`), and the ingest service stores
it as a draft for you to review.

```bash
curl -X POST http://127.0.0.1:8000/v1/run -H "content-type: application/json" -d '{
  "skill": "race.debrief", "input": "2026 Qatar Grand Prix",
  "data": {"session_key": 9970, "meeting_name": "Qatar Grand Prix", "year": 2026}}'
```

It is four questions to the strategist, one per section (result; strategy and pit stops;
safety cars and key moments; pace), each answered and grounding-checked like any question.
The headings and the closing "how this was written" line are written in code. A section
whose numbers are not all in the data gets a "Check before publishing" note naming them;
`data.sections` gives each section's check, `data.llm` the cost. If any section cannot be
answered (for example every model rate-limited), the run fails as a whole with
`llm_unavailable`, so nothing half-written is saved. Why sections: [ADR 7](docs/adr/0007-debrief-from-grounded-sections.md).

The strategist (LLM gateway and pitwall-mcp connection) opens when the service starts and
closes when it stops. If it cannot connect (no LLM key, pitwall-mcp not starting), the
service still starts and logs the error: `GET /health` (liveness) answers 200, while
`GET /ready` (readiness) and every run answer 503 with the reason, so a platform can wait
for readiness and an operator can see what is missing. The request id becomes the correlation id of every log line
of the run. Set `PUBLIC_URL` when callers reach the service at another address (Cloud Run).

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
| Tool use | Share of the question's expected tools the agent used; a tool counts when the agent got the same data through `ask_sql` and every fact from it is right |
| Grounding | Share of numbers in the answer's text found in a tool result it received (lap times count as seconds, years are ignored) |

### Running the full evaluation

```bash
uv run poe eval --run r2              # start the run, or carry on where it stopped
uv run poe eval --run r2 --limit 10   # at most ten more questions now
uv run poe eval --run r2 --report     # rebuild the report only, no model calls
```

The 40 questions are asked one at a time. Each answer is appended to
`evals/strategy/runs/<run>/answers.jsonl` as soon as it is scored, so a run can stop at any
point and lose nothing. The free Groq quota (200K tokens a day per model) does not cover all
40 in one go, so when every provider is rate limited for longer than `--max-wait` (120 s)
the run stops, prints when the quota resets and exits with code 3; the same command carries
on from the next question. Short per-minute limits are waited out.

- **One model per run.** The run uses only the first entry of `LLM_PROVIDERS`
  (`--providers` names another pool), so running out of quota stops the run rather than
  switching to a smaller model halfway. Resuming with another pool, question set or answer
  key is refused; start a new run name instead.
- **Real numbers.** The local response cache is off for the run: latency and tokens are what
  the provider did.
- **Prompt caching.** Groq caches repeated prompt prefixes and does not count cached tokens
  against its rate limits. Each step's prompt starts with the same schema and system prompt,
  so most of every prompt is cached; the report shows how much (cached tokens per call are
  also on every Langfuse generation as `input_cached_tokens`).
- **Langfuse.** With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` set,
  every question is one trace (`eval q01`): the strategist's model calls
  (`strategist.plan`, `strategist.analyse`, `strategist.answer`) and tool calls inside it,
  tagged `eval`, `run:<run>`, its kind and difficulty, in session `eval-<run>`, with four
  scores: passed, correctness, grounding and tool use. A question cut off by the quota leaves
  an error trace and gets a fresh one when it is asked again.

### Results: run r2 (release R2)

The strategist (gpt-oss-120b on Groq's free tier, 2.1 model calls a question) on all 40
questions, from [`evals/strategy/runs/r2/report.md`](evals/strategy/runs/r2/report.md):

| Measure | Result |
| --- | --- |
| Accuracy (every fact right) | **38/40 = 95%** (95% CI 83% to 99%) |
| Facts right | 98% |
| Fully grounded answers | 100% |
| Tool use | 98% |
| Seconds per question, median / p95 | 16.4 / 31.4 |
| Tokens per question, median (counting against limits) | 5,230 (2,266) |
| Prompt tokens served from Groq's cache | 55% |

Strategy, pit stops, pace and what-if questions were all right. The two misses:

- **q06**: the text says Hamilton finished 4th, but the structured claim `position` holds his
  driver code (`HAM`) instead of `4`: the claim was filled from the wrong field.
- **q25**: asked when the Las Vegas safety car came in, the agent read the lap-by-lap
  history instead of the race result's safety-car periods and gave lap 24 (the data marks
  lap 25 too).

The whole run took one sitting of about 15 minutes, well inside the free daily quota,
because over half of every prompt came from the cache.

`report.md` next to the answers is rebuilt after every sitting: accuracy (every fact right)
with a 95% Wilson interval, overall, by kind and by difficulty; facts right, grounding and tool
use; latency (median, p95); tokens per question, how many came from the prompt cache and how
many counted against the limits; tool calls; every miss with a link to its trace; and the
setup (versions, model, limits, sittings). `run.json` holds the setup.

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
| `uv run poe ask "..."` | Ask the strategist (needs an LLM key and the Pit Wall server) |
| `uv run poe bench` | Five eval questions on the real models: scores, LLM calls, tokens and seconds per question |
| `uv run poe eval --run r2` | The full evaluation, resumable, traced in Langfuse; writes `evals/strategy/runs/r2/report.md` |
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
├── strategist/  The LangGraph agent: graph, prompts, tool catalog, result compaction, CLI
├── grounding.py Which numbers are grounded: shared by the verify step and the evals
├── contract.py  Pit Wall behind the agent contract: its card and run requests
├── evals/       Strategy questions, answer key and scoring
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
| `PUBLIC_URL` | the request's | URL the agent card advertises (set it behind a proxy or on Cloud Run) |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | - | LLM keys (free tiers); at least one |
| `LLM_PROVIDERS` | `groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,gemini` | Model pool in fallback order (agent-core) |
| `PITWALL_MCP_COMMAND` | `uvx --from pitwall-f1-mcp>=0.5.0 pitwall-mcp` | Starts pitwall-mcp over stdio |
| `PITWALL_MCP_URL` | - | A running pitwall-mcp over HTTP instead |
| `DATABASE_URL` | - | Passed to a stdio server (the read-only login) |
| `STRATEGIST_MAX_ROUNDS` | `4` | Rounds of tool calls per question |
| `STRATEGIST_MAX_TOOL_CALLS` | `12` | Tool calls per question |
| `STRATEGIST_RESULT_CHARS` | `6000` | Most characters of one result in a prompt |
| `STRATEGIST_CONTEXT_CHARS` | `30000` | Most characters of all results in a prompt |
| `STRATEGIST_REASONING_EFFORT` | `low` | `reasoning_effort` for plan and analyse; `default` sends none |
| `STRATEGIST_RESOLVE_SESSIONS` | `true` | Match race names in the question to sessions before planning |
| `STRATEGIST_MAX_REVISIONS` | `2` | Times an answer with ungrounded numbers is sent back |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | - | Langfuse project keys; tracing is off without them |
| `LANGFUSE_BASE_URL` | Langfuse Cloud (EU) | Langfuse host, e.g. `https://cloud.langfuse.com` |

## Design decisions

- [ADR 1: Record architecture decisions](docs/adr/0001-record-architecture-decisions.md)
- [ADR 2: Use poethepoet as the task runner](docs/adr/0002-poethepoet-task-runner.md)
- [ADR 3: Eval answers computed through the MCP tools](docs/adr/0003-eval-answers-from-mcp-tools.md)
- [ADR 4: A LangGraph loop with JSON-planned tool calls](docs/adr/0004-langgraph-json-planned-tool-calls.md)
- [ADR 5: A deterministic grounding verifier](docs/adr/0005-deterministic-grounding-verifier.md)
- [ADR 6: Lookups in code with a fallback, and the answer written in analyse](docs/adr/0006-token-diet.md)
- [ADR 7: A debrief written as grounded sections](docs/adr/0007-debrief-from-grounded-sections.md)
- [ADR 8: A resumable eval run, one model, one trace per question](docs/adr/0008-resumable-traced-eval-run.md)
- The agent contract itself: [agent-core ADR 8](https://github.com/Dawoodikram482/agent-core/blob/main/docs/adr/0008-agent-contract.md)

## License

[MIT](LICENSE)
