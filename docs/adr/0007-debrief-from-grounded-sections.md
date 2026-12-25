# 7. A debrief written as grounded sections

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

PW-19 drafts a debrief after every race. It has to be as trustworthy as an answer (every
number from the data), cheap enough for the free model tiers, and easy to review.

One large prompt ("write a debrief of this race") would need many tool results at once:
results, stints, pit stops, race control, laps. That overflows the context limits we set
for the free models (PW-34), and one wrong number would taint a whole report with no way to
see which part.

## Decision

- **Four questions, one per section** (result; strategy and pit stops; safety cars and key
  moments; pace), each sent to the existing strategist with the race's session key in the
  question, so it skips the session lookup. Each answer goes through plan, tools, analyse
  and the grounding verifier, exactly like a user question.
- **Structure in code.** The title, the section headings, the per-section "Check before
  publishing" notes and the closing line about how the debrief was made are written by
  `render`, not by the model, so they are always there and always true.
- **All or nothing.** If a section cannot be answered (every provider rate-limited, a reply
  that never fits its schema), the run fails with a contract error code and nothing is
  saved; the caller retries the whole debrief later. Half a debrief saved as a draft would
  look finished.
- **The agent writes, the ingest service stores.** The skill returns the Markdown; it never
  touches the database, so the agent keeps its read-only login.

## Consequences

- A debrief costs about four questions (around 10 to 15 model calls) and a minute or two.
- The sections are fixed; a new kind of section is a new entry in `SECTIONS`.
- The text reads as four answers rather than one essay; that is the price of a check per
  section, and a reviewer can rewrite the joins.
