# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.1] - 2026-12-31

### Added

- The release now also builds the Docker image for linux/amd64 and linux/arm64 and pushes
  it to GitHub Container Registry as `ghcr.io/dawoodikram482/pitwall-agent:<version>`
  (also `<major>.<minor>` and `latest`), for the always-on stack on the Oracle Ampere VM
  (PW-28).

## [0.8.0] - 2026-12-31

### Added

- Typed claims: `ClaimSpec.type` (`integer`, `number`, `text`, `list`, `boolean`), shown to
  the model next to each claim. The verify step corrects values that only differ in form
  (`"4"` to `4`, `"yes"` to `true`) and sends an answer whose claim cannot be the requested
  kind back for revision, like an ungrounded number. Fixes R2's q06 (the text said 4th, the
  claim said `HAM`). The evals type every claim from its answer-key value; API callers can
  pass `type` with each claim.

### Changed

- Strategist rule 6: when a safety car, VSC or red flag started and ended comes from
  `get_results`' `safety_car_periods`; the per-lap marks in `gap_history` show the laps
  affected, not the period (R2's q25). Helps the debriefs' safety-car section too.

## [0.7.2] - 2026-12-31

### Added

- The R2 evaluation results: `evals/strategy/runs/r2/` (answers with every tool result,
  `run.json`, `report.md`) and a results section in the README. 38 of 40 questions fully
  right (95%, 95% CI 83% to 99%), every answer grounded, in one sitting on Groq's free tier.

### Fixed

- A sitting that ended without saying why (a crash, Ctrl+C) is recorded as `interrupted`
  instead of staying `running`.

## [0.7.1] - 2026-12-31

### Fixed

- `poe eval` checks the Langfuse keys before asking anything: wrong keys or the wrong
  region now stop the run at once with a message saying what to check, instead of a
  traceback after the first question. Without keys the run goes on untraced, as before.
- A trace link Langfuse cannot give no longer stops a question; the answer is kept
  without the link.

## [0.7.0] - 2026-12-30

### Added

- `uv run poe eval --run <name>`: the full evaluation (PW-21). All 40 questions, one at a
  time; every answer appended to `evals/strategy/runs/<name>/answers.jsonl` as it is scored.
  When the free quota runs out the run stops cleanly (exit code 3), says when it resets, and
  the same command carries on. One model per run (the first `LLM_PROVIDERS` entry, or
  `--providers`); resuming with another setup is refused. The local response cache is off.
  `report.md`: accuracy with 95% Wilson intervals overall, by kind and by difficulty;
  grounding, tool use, latency p50/p95, tokens with the prompt-cache share, tool calls, every
  miss with its trace link, and the setup.
- Langfuse traces: each strategist question is a `strategist` span with its model calls
  (named `strategist.plan`, `.analyse`, `.answer`) and every tool call as a tool span,
  including the session resolver's. In the eval each question is one trace, tagged with the
  run, kind and difficulty, with scores for passed, correctness, grounding and tool use.
- Prompt-cache hits: `LLMStep.cached_prompt_tokens` and `StrategistAnswer.cached_prompt_tokens`
  (Groq does not count them against its limits); `poe bench` shows them.

### Changed

- Tool use: an expected tool the agent did not call still counts when it called `ask_sql`
  successfully and every fact that tool would have given is right (`Score.via_sql` lists
  them; `Score.tools_called` lists what was called).
- Requires agent-core 0.7.0 with its `langfuse` extra.

## [0.6.2] - 2026-12-25

### Fixed

- agent-core 0.6.2: a reply the provider refuses (gpt-oss on Groq calling a tool nobody
  offered, or writing JSON Groq cannot validate) is retried once on the same model before
  the gateway moves on. In the second Qatar debrief run each Groq model was refused once on
  the same call while Gemini was overloaded, and the whole debrief failed.

## [0.6.1] - 2026-12-25

### Fixed

- Over HTTP (`PITWALL_MCP_URL`), a restarted MCP server no longer breaks the agent until it
  is restarted too. The agent kept the session it opened at startup; a new server does not
  know it and answered every call with "404 Session not found", so each run failed as an
  internal error (500). Now every operation opens its own short session, and a restarted
  server is simply used again. Over stdio nothing changes: the agent owns that server.
- A data server that does not answer during a run is now `mcp_unavailable`, retryable
  (503), with the server's address in the message, instead of an internal error.
- agent-core 0.6.1: when a model's reply is refused by the provider (gpt-oss-20b calling a
  tool in JSON mode: "Tool choice is none, but model called a tool"), the gateway moves on
  to the next model in the pool instead of failing the run.

## [0.6.0] - 2026-12-24

### Added

- The `race.debrief` skill (PW-19): a Markdown debrief of a finished race in four sections
  (result; strategy and pit stops; safety cars and key moments; pace), each one question to
  the strategist with the race's session key, so each is grounding-checked. Sections with
  unchecked numbers are flagged in the text and in `data.sections`; any failed section fails
  the run (nothing partial). `pitwall_agent.debrief` (`Debriefer`, `RaceRef`, `render`).
- ADR 7.

### Changed

- The agent card lists two skills. The `Asks` protocol moved to `pitwall_agent.domain.ports`.

## [0.5.0] - 2026-12-18

### Added

- The resolve step (PW-34): race names and seasons in a question are matched to session
  keys in code, from pitwall-mcp's own session list, before planning. Only an unambiguous
  race match is used (a season named, no sprint or qualifying, a name that fits one race,
  at most three races); otherwise the model looks it up as before. The match is shown as
  the `list_sessions` call it came from; `StrategistAnswer.resolved` and the run result's
  `data.resolved` record it. `STRATEGIST_RESOLVE_SESSIONS` turns it off.
- `uv run poe bench`: five eval questions (one per kind) on the real models, with scores,
  LLM calls, tokens and seconds per question; `--only` and `--output`.
- ADR 6.

### Changed

- Analyse writes the answer in the same reply when the data is enough, so a typical
  question takes two model calls instead of four.
- Plan and analyse send `reasoning_effort` (`STRATEGIST_REASONING_EFFORT`, default `low`).
- The answer step's system prompt leaves out the tool catalog.
- The default `LLM_PROVIDERS` is a pool (PW-33): `groq:openai/gpt-oss-120b`,
  `groq:openai/gpt-oss-20b`, `gemini`. Requires agent-avenger-core 0.6.0.
- A run that fails on rate limits says when to retry (`Retry in 7 s.`).

### Removed

- The strategist's own fixed retry (`STRATEGIST_LLM_RETRIES`, `STRATEGIST_LLM_RETRY_WAIT_S`):
  agent-core's gateway now waits exactly as long as the provider says.

## [0.4.0] - 2026-12-18

### Added

- The agent contract (PW-22): the service serves Pit Wall's `AgentCard` at
  `GET /.well-known/agent-card.json` and answers `POST /v1/run` with the strategist, using
  agent-core 0.5.0's contract. One skill, `strategy.ask`; the result's `data` carries the
  claims, the grounding check, the findings and the tool calls.
- The strategist opens with the service (FastAPI lifespan) and closes with it. If it cannot
  connect, the service still starts: `/health` stays 200 (liveness), while the new `/ready`
  (readiness) and every run answer 503 with the reason.
- CI's container smoke test also checks the agent card and that `/ready` is 503 without keys.
- `PUBLIC_URL` for the URL the card advertises.

### Changed

- Requires `agent-avenger-core[http]>=0.5.0`.
- `python -m pitwall_agent` and `poe dev` serve the full app (`serve_app`), not just `/health`.

## [0.3.0] - 2026-12-18

### Added

- The grounding verifier (PW-18): a verify step after answer checks every number in the
  answer's text and claims against the data the agent had. An ungrounded number sends the
  answer back for revision, naming the numbers: to analyse, which may fetch the missing
  data, or straight to answer when the data budget is spent. At most
  `STRATEGIST_MAX_REVISIONS` (2) revisions; then the answer is returned with `ungrounded`
  listed. No model call is spent on the check itself.
- `StrategistAnswer.ungrounded`, `.revisions` and `.grounded`; `poe ask` prints a `check`
  line (`every number traced to a tool result`, or `NOT VERIFIED: ...`).
- `pitwall_agent.grounding`: the grounding rules in one place, shared by the verifier and
  the evals.
- ADR 5.

### Changed

- The evals' grounding score also accepts numbers from the agent's tool-call arguments and
  from the question (a user's "28 laps" repeated is not invented), the same rules as the
  verifier.

## [0.2.0] - 2026-12-16

### Added

- The strategist (PW-17): a LangGraph agent that plans, gathers data through the Pit Wall
  MCP tools, analyses it over up to four rounds and answers, on agent-core's LLM gateway
  (Groq, then Gemini). It returns the answer text, optional named claims, its findings and
  every tool call with its result.
- Planned tool calls are checked against the server's own tool schemas before they are sent;
  repeats are skipped, and invalid or failing calls are shown to the model to correct.
- Limits per question on rounds, tool calls and prompt size (`STRATEGIST_*`).
- Tool results are shown to the model as compact tables with every number unchanged, about
  a third of the JSON size.
- `uv run poe ask "question"` (`python -m pitwall_agent.strategist`), with `--json` and `--claim`.
- `PitWall.tool_specs()`; `ToolCall` gains `error` and moves to `pitwall_agent.domain`.
- A model call that finds every provider rate limited or failing waits and tries again
  (`STRATEGIST_LLM_RETRIES`, `STRATEGIST_LLM_RETRY_WAIT_S`), instead of failing the question.
- `ServerStartError`: when pitwall-mcp does not start, the error quotes the end of its
  output, shows how `PITWALL_MCP_COMMAND` was parsed, and explains the `.env` quoting trap.
  A stdio server's error output now goes to a temporary file, not the terminal.

### Fixed

- `poe ask` and `poe eval-key` print errors raised inside the MCP client's task groups as a
  one-line error instead of a nested exception-group traceback.
- ADR 4.

### Changed

- `Settings` now extends agent-core's `LLMSettings`, so the LLM keys come from the same `.env`.

## [0.1.0] - 2026-12-16

### Added

- Strategy evaluation (PW-16): 40 questions about 21 races of the 2026 season in six
  categories, each with the facts a correct answer states and the Pit Wall tool call and
  result path each fact comes from (`evals/strategy/questions.yaml`).
- `answers.json`, computed through the Pit Wall MCP server by
  `pitwall_agent.evals.answer_key` (`uv run poe eval-key`).
- Scoring on correctness, tool use and grounding, and a Markdown report per category.
- An MCP client for the Pit Wall server over stdio or streamable HTTP, shared with the agent.
- Settings on top of agent-core: `PITWALL_MCP_COMMAND` and `PITWALL_MCP_URL`.
- ADR 3.
- Project created from python-service-template: layered package, uv, ruff, mypy strict,
  pytest with an 80% coverage gate, pre-commit hooks, Dockerfile and CI.
