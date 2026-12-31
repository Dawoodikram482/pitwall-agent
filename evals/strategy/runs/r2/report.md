# Pit Wall strategist evaluation: run r2

40 of 40 questions asked (pitwall-strategy v1), 0 without an answer. Generated 2026-12-31.

## Headline

| Measure | Value |
| --- | --- |
| Accuracy (every fact right) | 38/40 = 95% (95% CI 83% to 99%) |
| Facts right (mean) | 98% |
| Fully grounded answers | 100% |
| Grounding (mean share of numbers found in the data) | 100% |
| Tool use (mean) | 98% |
| Answers where ask_sql stood in for a tool | 0 |

## By kind of question

| Kind | Asked | Passed | Accuracy (95% CI) | Facts right | Grounding | Tool use |
| --- | --- | --- | --- | --- | --- | --- |
| results | 6 | 5 | 83% (44% to 97%) | 92% | 100% | 100% |
| strategy | 8 | 8 | 100% (68% to 100%) | 100% | 100% | 100% |
| pit_stops | 6 | 6 | 100% (61% to 100%) | 100% | 100% | 100% |
| neutralisations | 5 | 4 | 80% (38% to 96%) | 90% | 100% | 80% |
| pace | 5 | 5 | 100% (57% to 100%) | 100% | 100% | 100% |
| what_if | 10 | 10 | 100% (72% to 100%) | 100% | 100% | 100% |

| Difficulty | Asked | Passed | Accuracy (95% CI) | Facts right | Grounding | Tool use |
| --- | --- | --- | --- | --- | --- | --- |
| easy | 13 | 11 | 85% (58% to 96%) | 92% | 100% | 92% |
| medium | 15 | 15 | 100% (80% to 100%) | 100% | 100% | 100% |
| hard | 12 | 12 | 100% (76% to 100%) | 100% | 100% | 100% |

## Cost and speed

| Measure | Value |
| --- | --- |
| Seconds per question, median / p95 | 16.4 / 31.4 |
| LLM calls per question (mean) | 2.1 |
| Tokens per question, median / p95 | 5,230 / 8,887 |
| Tokens that count against rate limits per question, median | 2,266 |
| Prompt tokens, total | 204,904 |
| of which from the provider's prompt cache | 112,896 (55%) |
| Completion tokens, total | 17,453 |
| Revisions for ungrounded numbers | 1 |
| Models that answered (calls) | groq/openai/gpt-oss-120b (84) |

## Tool calls

| Tool | Calls | Failed |
| --- | --- | --- |
| ask_sql | 1 | 1 |
| compare_drivers | 4 | 0 |
| gap_history | 2 | 0 |
| get_results | 11 | 0 |
| get_stints | 21 | 1 |
| list_sessions | 40 | 0 |
| pit_loss | 4 | 0 |
| simulate_strategy | 11 | 1 |

## Every miss

- **q06** (results) ([trace](https://cloud.langfuse.com/project/cmxnq3bx204j5ad0dq8zg7dwz/traces/26bf340efdba5f7a9284ccd9310543a2)): position: expected 4, got 'HAM'
- **q25** (neutralisations) ([trace](https://cloud.langfuse.com/project/cmxnq3bx204j5ad0dq8zg7dwz/traces/20ac83c2d6467ac032d32b31cc808b9f)): end_lap: expected 25, got 24; missing tool get_results

## Setup

- pitwall-agent 0.7.0, agent-core 0.7.0, server pitwall 0.7.0
- LLM pool, in order: groq:openai/gpt-oss-120b
- Limits: max_rounds=4, max_tool_calls=12, result_chars=6000, context_chars=30000, max_revisions=2, reasoning_effort=low
- Answer key generated 2026-12-16; local response cache off; Langfuse tracing on
- Sittings: 2026-12-31 00:22 UTC, 0 answered (interrupted); 2026-12-31 00:25 UTC, 40 answered (finished)
