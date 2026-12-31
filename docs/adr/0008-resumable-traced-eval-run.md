# 8. A resumable eval run, one model, one trace per question

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

PW-21 runs the strategist on all 40 eval questions and reports how good it is. The free
Groq tier allows 200K tokens a day per model, and a question costs several thousand tokens
over three or more model calls, so the run does not fit in one sitting. The pool the service
uses falls back from gpt-oss-120b to gpt-oss-20b and Gemini when a model is rate limited.
The local response cache answers repeated prompts without the provider. Each answer should
be inspectable afterwards: which calls were made, with what, at what cost.

## Decision

- **Append, then resume.** Each answer is appended to `answers.jsonl` the moment it is
  scored. A run is named; running the same name again asks only the questions it has no
  answer for. Nothing is lost when the process stops, whatever the reason.
- **Stop on quota, not on every 429.** When every provider is rate limited for longer than
  two minutes, or a short limit keeps coming back, the run stops with exit code 3 and says
  when the limit resets. Shorter limits are waited out. Any other model failure is recorded
  as a miss and the run goes on.
- **One model per run.** The run uses the first pool entry only, unless told otherwise, and
  refuses to resume with a different pool, question set or answer key. The scores then
  describe one model.
- **No local cache.** The response cache is off for the run, so latency and tokens are real.
  The provider's prompt cache stays on and is measured: cached tokens are recorded per call
  and in the report.
- **One trace per question.** The question is the trace's root span, the strategist a child
  with its model and tool calls, scores attached to the trace. The tag `run:<name>` and the
  session `eval-<run>` group a run in Langfuse.
- **Valid tool use includes SQL.** An answer that got its facts through `ask_sql` instead of
  the purpose-built tool used valid tools; the report counts how often that happened.

## Alternatives considered

- **The full fallback pool.** Finishes sooner, but answers from three models get one score,
  and a model switch halfway changes the result without anyone seeing it.
- **Paid API credits for the run.** Faster, but the project uses free tiers; GCP credits
  stay in reserve should the free run be too slow.
- **Langfuse datasets and experiment runs.** Langfuse can hold the questions and run them as
  an experiment. Keeping the questions and the key in the repo (ADR 3) keeps the run
  reproducible without the Langfuse project, and traces with scores still show it there.
- **Concurrency.** Asking several questions at once uses the per-minute limit faster and
  makes latency figures depend on each other; the daily limit is the bottleneck anyway.

## Consequences

- A full run takes a few days on the free tier; the report shows each sitting.
- `answers.jsonl` holds every tool result, so scoring can be rerun (`--report`) when the
  scorer changes, without asking the model again. It is large, so it is exempt from the
  large-file hook.
- A question cut off by the quota leaves an error trace in Langfuse; its fresh trace on the
  next sitting is the one with scores.
