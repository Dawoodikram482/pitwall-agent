# 6. Lookups in code with a fallback, and the answer written in analyse

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

On Groq's free tier each model allows a few thousand tokens per minute, and a strategist
question used about 10,000 tokens over four model calls: plan (usually just
`list_sessions` to find the race), analyse, analyse again, answer. Each call repeats the
system prompt with the tool catalog (about 1,300 tokens), and gpt-oss spent about 450
tokens per call reasoning. The full evaluation (40 questions) would not fit in a day's
quota on one model.

## Decision

- **Resolve the race in code, with a fallback.** Matching "Singapore 2026" to session
  11388 is a lookup with one right answer, so a resolve step does it before planning,
  from pitwall-mcp's own session list (event, country, circuit names), cached per season.
  It acts only when it is sure: a season is named, no other session type is mentioned, the
  name fits exactly one race of that season, and at most three races match. The match is
  added as the `list_sessions` call it came from, so the model sees it with the other
  results and can still look up anything else. When unsure, it adds nothing.
- **Answer in analyse.** When analyse decides the data is enough, it writes the answer and
  the claims in the same reply. The answer step remains for the cases where analyse did not
  (no data needed, a limit hit, a revision without data budget).
- **No tool catalog where no tools are called.** The answer step's system prompt has the
  rules but not the catalog.
- **Low reasoning effort for plan and analyse**, configurable, because reasoning tokens
  count against the same limits.

## Consequences

- A typical question takes two model calls instead of four; for eval question q31 on the
  real 2026 data, prompt characters fell from 28,582 to 14,911 with the same score (1.0 on
  correctness, tool use and grounding). Live tokens and seconds are measured with
  `poe bench`.
- A wrong resolution would enter the context as data, which the grounding check cannot
  catch (the numbers would be real, for the wrong race). Hence the strict rules: names that
  fit several races are ignored, and in testing against the real 2026 calendar the
  "last word of the circuit" rule was dropped because it produced "city" for Mexico City.
- Answers written in analyse are written at low reasoning effort. The evals (PW-21)
  compare this against the separate answer step; if quality drops, the answer step can be
  restored for some kinds of question.
- `reasoning_effort` is sent to every model in the pool. gpt-oss and Gemini accept `low`;
  a model that rejects it fails with a clear error, and `STRATEGIST_REASONING_EFFORT=default`
  stops sending it.

## Alternatives considered

- **A hard router** (code picks the session and the model is never asked): cheapest, but
  brittle for comparisons, relative phrasing ("the race after Monza") and sprints, and a
  wrong guess could not be corrected.
- **The whole season calendar in the system prompt**: no lookup needed, but about 2,000
  more tokens on every call of every question.
- **Fewer, larger prompts** (one call that plans and answers): impossible when the session
  key or the race distance must be fetched first.
