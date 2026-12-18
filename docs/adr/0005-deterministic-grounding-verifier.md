# 5. A deterministic grounding verifier

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

The strategist's answers are full of numbers: gaps, pit losses, lap times, simulated
deltas. An LLM writing them can round wrongly, mix up two drivers' numbers, or calculate a
"0.3% loss" of its own. The prompts forbid all of that (ADR 4), but a prompt is a request,
not a guarantee. The evals already measure grounding after the fact; the agent should catch
the problem before the answer leaves it.

## Decision

- **A verify step after answer, in code.** It extracts every number from the answer's text
  and its numeric claims and checks each against the numbers the agent had: tool results
  (including numbers inside strings such as notes), tool-call arguments, and the question.
- **Match at the precision written.** 24.2 matches 24.182, 24.3 does not; a sign may be
  dropped (a gap of -9.5 s written as 9.5 s); lap times like 1:35.202 are read as seconds;
  years are skipped.
- **Ungrounded means revise, at most twice.** The answer goes back with the offending
  numbers named and the rejected text attached. If the data budget allows, it goes to
  analyse, which may ask for the call that provides the number; otherwise straight to
  answer, which must quote the results or drop the number.
- **Never hide a failure.** After the last revision the answer is returned as it is, with
  `ungrounded` listed and the output marked `NOT VERIFIED`. Silently deleting numbers
  would produce confident-sounding text that says less than it seems to.
- **One definition for agent and evals.** `pitwall_agent.grounding` holds the rules; the
  eval score uses them too, so passing the check and scoring well on grounding are the same
  thing.

## Consequences

- The check is free (no model call) and deterministic, so it is unit-tested exhaustively
  and never disagrees with itself.
- A revision costs one or two model calls, only when something was wrong.
- It checks that numbers exist in the data, not that they are used correctly: "Leclerc
  lost 9.501 s" passes even if 9.501 s was someone else's gap. Correctness is what the
  evals' fact checks measure.
- Small integers (positions, lap counts) almost always appear somewhere in the results, so
  the check is weakest for them; it is strongest for decimals, where invented numbers live.
- The evals' grounding score now accepts numbers from call arguments and the question, so
  scores of answers that repeated the user's numbers go up slightly.

## Alternatives considered

- **An LLM judge** ("is this answer supported by these results?"): flexible, but costs a
  model call per answer, can be wrong, and is hard to test.
- **Strip ungrounded numbers automatically**: always "passes", but rewrites the model's
  meaning without telling anyone.
- **Constrained output with number placeholders** (the model writes {result.delta_s} and
  code fills it in): strongest guarantee, but rigid prose and much harder prompting; worth
  revisiting if the verifier's revision rate is high in the PW-21 evals.
