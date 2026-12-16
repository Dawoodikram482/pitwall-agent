# 3. Eval answers computed through the MCP tools

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

The agent has to be measured before it is trusted, and again after every prompt or model
change. Pit Wall's design asks for about 40 strategy questions from real races with known
answers, scored on correctness, grounding and tool use. Two things make that hard:

- **Answers written by hand go stale and are wrong.** A race has thousands of numbers; a
  hand-typed "17.6 s" is a typo away from false, and a model or data change silently
  invalidates it.
- **Free text is hard to score.** "Leclerc would still have been second, about 1.7 seconds
  slower" is correct; matching it to "P2, +1.734 s" needs structure.

## Decision

- **Questions are data**, in a versioned YAML file. Each question names its **facts**: a claim
  key, a description, the Pit Wall tool call that holds the true value and a path into the
  result (a small path language: fields, indexes, `[*]`, `[key=value]`, `[?key=value]`, plus
  `len`, `max`, `min` and `negative` transforms). Each also lists the tools a good answer uses.
- **The answer key is computed, not written**: `answer_key` calls each tool through the MCP
  server, the same client the agent uses, and stores the values with the server version. A
  fact that does not resolve stops the build, so a broken question cannot ship.
- **The agent answers with claims**: alongside its text it returns the facts by claim key,
  and the tool calls it made with their results.
- **Three scores**: correctness per fact (exact, numeric tolerance, or ordered list); tool use
  (expected tools called); grounding (numbers in the text found in its tool results, at the
  precision written, lap times read as seconds, years ignored).
- **What-if questions use the deterministic model**, so their answers are the model's, not
  ground truth about an unraced strategy. The eval checks that the agent uses and reports the
  model faithfully; the model's own accuracy is the backtest's job (pitwall-mcp ADR 6).

## Alternatives considered

- **An LLM judge for every answer:** flexible, but slow and costly on free tiers, and its
  verdicts drift. It may be added later for answer quality; facts stay deterministic.
- **Answers typed into the YAML:** simplest, and wrong at the first data refresh.
- **Querying Postgres directly for the key:** independent of the server, but a second
  implementation of every tool's logic that would disagree with it.

## Consequences

- Regenerating the key (`uv run poe eval-key`) is part of changing data or the strategy model;
  the diff shows exactly which answers moved.
- The agent's output contract must include claims and tool calls (PW-17).
- All 40 questions cover the 2026 season; earlier seasons can be added by appending questions
  and regenerating the key.
