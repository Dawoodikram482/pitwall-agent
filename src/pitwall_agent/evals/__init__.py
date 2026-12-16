"""Evaluations of the Pit Wall agent.

The strategy evaluation (``evals/strategy/`` at the repository root) is a set of questions
about real races. Each question lists the facts a correct answer contains and where each fact
comes from: a Pit Wall MCP tool call and a path into its result. ``answer_key`` makes those
calls and writes the expected values, so the key is computed from the same data and the same
interface the agent uses, never typed by hand. ``scoring`` scores an answer on correctness,
tool use and grounding.
"""
