# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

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

### Added

- Project created from python-service-template: layered package, uv, ruff, mypy strict,
  pytest with an 80% coverage gate, pre-commit hooks, Dockerfile and CI.
