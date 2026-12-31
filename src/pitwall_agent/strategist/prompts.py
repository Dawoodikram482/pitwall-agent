"""The strategist's prompts: one system prompt, and one message per step.

Rules the prompts enforce, and why:

- Every number comes from a tool result, quoted as the tool gave it (rounding allowed).
  The grounding score (and PW-18's verifier) checks exactly this.
- Differences come from tools that report them (``gap_to_reference_s``, ``delta_s``,
  ``gap_to_winner_s``), never from the model's own arithmetic, which is where invented
  numbers creep in.
- "What if" answers come from ``simulate_strategy`` and repeat its notes, because the model
  behind it ignores traffic and track position.
"""

from collections.abc import Sequence
from datetime import date

from pitwall_agent.strategist.models import ClaimSpec, PlannedCall

RULES = """\
Rules:
1. Every number you write must appear in a tool result. Quote it as the tool gave it; you may
   round it (24.182 -> 24.2). Times are in seconds unless the tool says otherwise.
2. Never calculate a number yourself (no adding, subtracting or averaging). When you need a
   difference, use a tool that reports it: gap_history with reference_driver
   (gap_to_reference_s), get_results (gap_to_winner_s) or simulate_strategy (delta_s).
3. Find a race's session_key with list_sessions first (year, event, session_name "Race"),
   unless the question gives it. Only sessions with load_status "loaded" or "partial" have data.
4. "What if" questions: call get_stints to see what really happened and the race distance,
   then simulate_strategy. Report delta_s (negative = the plan is faster), the estimated
   position, and repeat its notes. It is a model, not a fact: say so.
5. Name drivers by their three-letter code (VER, LEC). If the data cannot answer something,
   say so instead of guessing.
6. Safety cars, virtual safety cars and red flags: when one started and ended comes from
   get_results (safety_car_periods: kind, start_lap, end_lap). The per-lap safety_car marks
   in gap_history show the laps affected, not the period.
"""

SYSTEM = """\
You are Pit Wall, a Formula 1 race strategist. You answer questions about races from 2023
onwards using only the Pit Wall tools below. Today is {today}.

{rules}
Tools:
{tools}
"""

ANSWER_SYSTEM = """\
You are Pit Wall, a Formula 1 race strategist. You write answers from the tool results you
are given. Today is {today}.

{rules}"""


def system(tools: str, today: date) -> str:
    """The system prompt with the tool catalog, for the steps that may call tools."""
    return SYSTEM.format(tools=tools, today=today.isoformat(), rules=RULES)


def answer_system(today: date) -> str:
    """The answer step's system prompt: the rules without the tool catalog (it calls no tools)."""
    return ANSWER_SYSTEM.format(today=today.isoformat(), rules=RULES)


def plan(
    question: str,
    claims: Sequence[ClaimSpec],
    max_calls: int,
    *,
    resolved: Sequence[str] = (),
    results: str = "",
) -> str:
    """Step 1: decide the approach and the first tool calls.

    ``resolved`` lists sessions matched in code before planning, and ``results`` their
    list_sessions result, so the model can skip that lookup.
    """
    known = ""
    if resolved:
        known = (
            "Already looked up for you (from the question): "
            + "; ".join(resolved)
            + ". Use these session keys; call list_sessions only for other races.\n"
            f"{results}\n"
        )
    return (
        f"Question: {question}\n"
        f"{_claims(claims)}\n"
        f"{known}"
        "Plan how to answer it. Give the approach, and the tool calls to make now: only calls whose "
        f"arguments you already know (at most {max_calls}). If you need a session_key, call "
        "list_sessions first. If the question needs no data, give no calls."
    )


def analyse(
    question: str,
    approach: str,
    results: str,
    round_number: int,
    max_rounds: int,
    calls_left: int,
    *,
    ungrounded: Sequence[str] = (),
    claims: Sequence[ClaimSpec] = (),
    previous: str = "",
    claim_problems: Sequence[str] = (),
) -> str:
    """After a round of tool calls: findings so far, and whether to gather more.

    When the data is enough, the model also writes the answer (text and claims) in the
    same reply, which saves the answer step's model call. ``ungrounded`` lists numbers from
    a rejected answer (``previous``); the model is asked for the calls that would provide
    them, or for a corrected answer.
    """
    last = round_number >= max_rounds or calls_left == 0
    more = (
        "This was the last round: set enough to true and list what the data shows."
        if last
        else f"If something is still missing, set enough to false and give the next calls "
        f"(at most {calls_left}; never repeat a call above; fix any call that failed)."
    )
    rejected = f"Your previous answer:\n{previous}\n\n" if previous and (ungrounded or claim_problems) else ""
    return (
        f"Question: {question}\n"
        f"Approach: {approach}\n\n"
        f"{rejected}{_rejected(ungrounded, fetch=True, claim_problems=claim_problems)}"
        f"Tool results so far (round {round_number} of {max_rounds}):\n{results}\n\n"
        "List the findings that answer the question, each with its exact numbers from the results. "
        f"Set enough to true when they answer the whole question. {more}\n"
        'When enough is true, also write the answer in "text": '
        f"{ANSWER_STYLE}\n"
        f"{_claims(claims, final=True)}"
    )


def answer(
    question: str,
    findings: Sequence[str],
    results: str,
    claims: Sequence[ClaimSpec],
    *,
    ungrounded: Sequence[str] = (),
    previous: str = "",
    claim_problems: Sequence[str] = (),
) -> str:
    """The final step: write the answer and the requested claims.

    On a revision, ``previous`` is the rejected answer and ``ungrounded`` its numbers that
    no result contains.
    """
    listed = "\n".join(f"- {f}" for f in findings) or "- (none)"
    why = _rejected(ungrounded, fetch=False, claim_problems=claim_problems)
    revision = f"Your previous answer:\n{previous}\n\n{why}" if ungrounded or claim_problems else ""
    return (
        f"Question: {question}\n\n"
        f"{revision}"
        f"Findings:\n{listed}\n\n"
        f"Tool results:\n{results or '(no tool calls were made)'}\n\n"
        f"Write the answer: {ANSWER_STYLE}\n"
        f"{_claims(claims, final=True)}"
    )


ANSWER_STYLE = (
    "the direct answer first, then the numbers that support it, in two to six sentences of plain "
    "English. Quote numbers exactly as the results give them (rounding is fine). If "
    "simulate_strategy was used, say it is the model's estimate and repeat its notes briefly."
)


def results_block(calls: Sequence[tuple[PlannedCall, str]]) -> str:
    """Numbered tool calls with their compact results, for the analyse and answer steps."""
    return "\n\n".join(
        f"[{i}] {call.tool}({_args(call)})\n{body}" for i, (call, body) in enumerate(calls, start=1)
    )


def _rejected(ungrounded: Sequence[str], *, fetch: bool, claim_problems: Sequence[str] = ()) -> str:
    """Why the previous answer was sent back, and what to do about it."""
    parts: list[str] = []
    if ungrounded:
        todo = (
            "If a tool can provide them, ask for those calls; otherwise set enough to true."
            if fetch
            else "Rewrite the answer: use the numbers exactly as the results give them (rounding is fine), "
            "or leave those numbers out. Do not calculate new ones."
        )
        listed = ", ".join(ungrounded)
        parts.append(
            f"A previous answer was rejected: these numbers are not in any tool result: {listed}. {todo}"
        )
    if claim_problems:
        parts.append(
            "These claims have the wrong kind of value: "
            + "; ".join(claim_problems)
            + ". Fill each claim with the value it asks for, taken from the results."
        )
    return "\n".join(parts) + "\n\n" if parts else ""


def _args(call: PlannedCall) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())


def _claims(claims: Sequence[ClaimSpec], *, final: bool = False) -> str:
    if not claims:
        return 'Set "claims" to {}.' if final else ""
    listed = "\n".join(f"- {c.name}{f' ({c.type})' if c.type else ''}: {c.description}" for c in claims)
    if not final:
        return f"The answer must also state these values:\n{listed}"
    return (
        'Also fill "claims" with exactly these keys:\n'
        f"{listed}\n"
        'Values: driver codes as strings ("VER"), positions and laps as integers, times and gaps as '
        "numbers in seconds, lists as JSON arrays in order, yes/no as true/false, and null when the "
        "results do not say."
    )
