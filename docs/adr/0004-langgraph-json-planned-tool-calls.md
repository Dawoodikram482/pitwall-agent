# 4. A LangGraph loop with JSON-planned tool calls

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

The strategist answers questions like "would Leclerc have beaten Verstappen on a one-stop?"
with data from the Pit Wall MCP tools. Answering takes several dependent steps: find the
race's session key, look at what really happened, run the simulation, then explain it.
Constraints:

- **Free tiers, two providers.** Calls go through agent-core's gateway, Groq first and
  Gemini as fallback. Native tool calling differs between providers and models, and a
  fallback in the middle of a tool-calling conversation must not break it.
- **Small token budgets.** Groq's free tier allows a few thousand tokens per minute on the
  large models; raw tool results (a lap-by-lap gap history is about 13,000 characters of
  JSON) would use it up in one prompt.
- **Grounding.** Every number must be traceable to a tool result (scored by the evals, and
  verified in PW-18), so the agent must keep every result it saw, in full.
- **It must stop.** A model that keeps asking for "one more call" must not loop forever.

## Decision

- **An explicit LangGraph state machine** with four nodes: plan, gather, analyse, answer.
  Analyse loops back to gather while data is missing. The flow is visible in the code,
  each step has its own prompt, and the state (calls, results, findings, model usage) is
  a typed dict that the tests inspect.
- **The model plans tool calls as JSON; the agent makes them.** Each step asks for a reply
  that validates against a Pydantic schema (`Plan`, `Analysis`, `Draft`) through the
  gateway's `chat_json`. No provider's native tool calling is used, so Groq and Gemini are
  interchangeable, even between two steps of one question.
- **Calls are checked before they are sent**, against the tool schemas the server reports:
  unknown tools, missing and unknown arguments become errors the model sees in the next
  round. Repeated calls are skipped. Server errors are recorded the same way.
- **Results are compacted for the prompt, never for the record.** Lists of rows become
  tables with each key written once, and the session block becomes one line. Values are
  written exactly as returned, so a number quoted from the table is found in the full
  result, which the answer keeps.
- **Hard limits** on rounds, tool calls and prompt characters, all configurable. When one is
  hit, the agent still answers with what it has and reports why it stopped.

## Consequences

- A typical question costs three to five model calls and two to three rounds; each prompt
  carries the system prompt with the tool catalog (about 1,300 tokens) plus the compacted
  results.
- The model cannot call tools mid-thought; it must ask for a round. That costs a step for
  dependent calls (find the session, then use it), and is what makes every call checkable.
- Prompts and parsing are ours to maintain, but they are plain text and small schemas,
  tested with a scripted model; no framework-specific tool binding is involved.
- Adding a tool to pitwall-mcp needs no change here: the catalog is built from the server's
  own tool list.

## Alternatives considered

- **A ReAct agent with native tool calling** (LangGraph's prebuilt agent): less code, but
  tied to providers' tool-calling formats, weaker on free models, and harder to bound and
  test step by step.
- **One prompt with every tool result**: no loop, but the agent cannot know the session key
  or the race distance before it asks, and the prompt would exceed free-tier limits.
