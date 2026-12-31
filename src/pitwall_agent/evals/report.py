"""Summaries and a Markdown report of scored answers."""

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import mean
from typing import TYPE_CHECKING

from pitwall_agent.evals.schema import AnswerKey, QuestionSet
from pitwall_agent.evals.scoring import Score, score

if TYPE_CHECKING:
    from pitwall_agent.evals.run import Record, RunInfo


@dataclass(frozen=True)
class Summary:
    """Mean scores over a group of answers."""

    questions: int
    passed: int
    correctness: float
    tool_use: float
    grounding: float


def summarise(scores: list[Score]) -> Summary:
    """Mean correctness, tool use and grounding, and how many questions passed."""
    return Summary(
        questions=len(scores),
        passed=sum(s.passed for s in scores),
        correctness=round(mean(s.correctness for s in scores), 3) if scores else 0.0,
        tool_use=round(mean(s.tool_use for s in scores), 3) if scores else 0.0,
        grounding=round(mean(s.grounding for s in scores), 3) if scores else 0.0,
    )


def by_category(scores: list[Score]) -> dict[str, Summary]:
    """A summary per question category."""
    groups: dict[str, list[Score]] = defaultdict(list)
    for s in scores:
        groups[s.category].append(s)
    return {category: summarise(group) for category, group in sorted(groups.items())}


def render(scores: list[Score], title: str) -> str:
    """The scores as a Markdown report: overall, per category, then every failed fact."""
    overall = summarise(scores)
    lines = [
        f"# {title}",
        "",
        "| Scope | Questions | Passed | Correctness | Tool use | Grounding |",
        "| --- | --- | --- | --- | --- | --- |",
        _row("All", overall),
    ]
    lines += [_row(category, summary) for category, summary in by_category(scores).items()]
    failures = [s for s in scores if not s.passed or s.missing_tools or s.ungrounded]
    if failures:
        lines += ["", "## Details", ""]
        for s in failures:
            wrong = [
                f"{f.name}: expected {f.expected!r}, got {f.claimed!r}" for f in s.facts if not f.correct
            ]
            parts = wrong + [f"missing tool {t}" for t in s.missing_tools]
            parts += [f"ungrounded {', '.join(s.ungrounded)}"] if s.ungrounded else []
            lines.append(f"- **{s.question_id}**: " + "; ".join(parts))
    return "\n".join(lines) + "\n"


def _row(scope: str, s: Summary) -> str:
    scores = f"{s.correctness:.0%} | {s.tool_use:.0%} | {s.grounding:.0%}"
    return f"| {scope} | {s.questions} | {s.passed} | {scores} |"


# --- the full run's report (PW-21) ---------------------------------------------------------------


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval for ``passed`` of ``n`` (95% by default)."""
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q`` quantile (0..1), interpolated between the closest ranks."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


DIFFICULTY = ("easy", "medium", "hard")


@dataclass(frozen=True)
class _Row:
    record: "Record"
    score: Score

    @property
    def failed(self) -> bool:
        return self.record.error is not None


def render_run(
    info: "RunInfo", questions: QuestionSet, key: AnswerKey, records: Mapping[str, "Record"]
) -> str:
    """The full run as a Markdown report: headline, per kind, cost and speed, then every miss.

    Accuracy counts every question asked, an error as a fail. Grounding and tool use are
    over the questions that got an answer (an empty answer has no numbers to check).
    """
    rows = [
        _Row(records[q.id], score(q, key.answers[q.id], records[q.id].answer()))
        for q in questions.questions
        if q.id in records
    ]
    answered = [r for r in rows if not r.failed]
    total = len(questions.questions)
    lines = [
        f"# Pit Wall strategist evaluation: run {info.run}",
        "",
        f"{len(rows)} of {total} questions asked ({questions.name} v{questions.version}), "
        f"{len(rows) - len(answered)} without an answer. Generated {_today()}.",
        "",
        "## Headline",
        "",
        "| Measure | Value |",
        "| --- | --- |",
    ]
    passed = sum(r.score.passed for r in rows)
    low, high = wilson(passed, len(rows))
    grounded = sum(r.score.grounding == 1.0 for r in answered)
    grounding = _mean([r.score.grounding for r in answered])
    lines += [
        f"| Accuracy (every fact right) | {passed}/{len(rows)} = {_pct(passed, len(rows))} "
        f"(95% CI {low:.0%} to {high:.0%}) |",
        f"| Facts right (mean) | {_mean([r.score.correctness for r in rows]):.0%} |",
        f"| Fully grounded answers | {_pct(grounded, len(answered))} |",
        f"| Grounding (mean share of numbers found in the data) | {grounding:.0%} |",
        f"| Tool use (mean) | {_mean([r.score.tool_use for r in answered]):.0%} |",
        f"| Answers where ask_sql stood in for a tool | {sum(bool(r.score.via_sql) for r in answered)} |",
        "",
        "## By kind of question",
        "",
        "| Kind | Asked | Passed | Accuracy (95% CI) | Facts right | Grounding | Tool use |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, group in _groups(rows, lambda r: r.score.category):  # in the question set's order
        lines.append(_kind_row(label, group))
    lines += [
        "",
        "| Difficulty | Asked | Passed | Accuracy (95% CI) | Facts right | Grounding | Tool use |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_difficulty = dict(_groups(rows, lambda r: r.record.difficulty))
    for label in sorted(
        by_difficulty, key=lambda d: DIFFICULTY.index(d) if d in DIFFICULTY else len(DIFFICULTY)
    ):
        lines.append(_kind_row(label, by_difficulty[label]))
    lines += _cost(answered)
    lines += _tools(answered)
    lines += _misses(rows)
    lines += _setup(info)
    return "\n".join(lines) + "\n"


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _pct(k: int, n: int) -> str:
    return f"{k / n:.0%}" if n else "n/a"


def _mean(values: Sequence[float]) -> float:
    return mean(values) if values else 0.0


def _groups(rows: Sequence[_Row], by: Callable[[_Row], str]) -> list[tuple[str, list[_Row]]]:
    """Rows grouped by ``by``, groups in order of first appearance."""
    groups: dict[str, list[_Row]] = defaultdict(list)
    for row in rows:
        groups[by(row)].append(row)
    return list(groups.items())


def _kind_row(label: str, group: Sequence[_Row]) -> str:
    done = [r for r in group if not r.failed]
    passed = sum(r.score.passed for r in group)
    low, high = wilson(passed, len(group))
    correctness = _mean([r.score.correctness for r in group])
    grounding = _mean([r.score.grounding for r in done])
    return (
        f"| {label} | {len(group)} | {passed} | {_pct(passed, len(group))} ({low:.0%} to {high:.0%}) "
        f"| {correctness:.0%} | {grounding:.0%} | {_mean([r.score.tool_use for r in done]):.0%} |"
    )


def _cost(rows: Sequence[_Row]) -> list[str]:
    if not rows:
        return []
    steps = [s for r in rows for s in r.record.llm_steps]
    prompt = sum(s.prompt_tokens for s in steps)
    cached = sum(s.cached_prompt_tokens for s in steps)
    completion = sum(s.completion_tokens for s in steps)
    seconds = [r.record.seconds for r in rows]
    per_question = [sum(s.prompt_tokens + s.completion_tokens for s in r.record.llm_steps) for r in rows]
    uncached = [
        sum(s.prompt_tokens - s.cached_prompt_tokens + s.completion_tokens for s in r.record.llm_steps)
        for r in rows
    ]
    models: dict[str, int] = defaultdict(int)
    for s in steps:
        models[f"{s.provider}/{s.model}"] += 1
    return [
        "",
        "## Cost and speed",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Seconds per question, median / p95 | {percentile(seconds, 0.5):.1f} / "
        f"{percentile(seconds, 0.95):.1f} |",
        f"| LLM calls per question (mean) | {len(steps) / len(rows):.1f} |",
        f"| Tokens per question, median / p95 | {percentile(per_question, 0.5):,.0f} / "
        f"{percentile(per_question, 0.95):,.0f} |",
        f"| Tokens that count against rate limits per question, median | {percentile(uncached, 0.5):,.0f} |",
        f"| Prompt tokens, total | {prompt:,} |",
        f"| of which from the provider's prompt cache | {cached:,} ({_pct(cached, prompt)}) |",
        f"| Completion tokens, total | {completion:,} |",
        f"| Revisions for ungrounded numbers | {sum(r.record.revisions for r in rows)} |",
        f"| Models that answered (calls) | {', '.join(f'{m} ({n})' for m, n in sorted(models.items()))} |",
    ]


def _tools(rows: Sequence[_Row]) -> list[str]:
    calls = [c for r in rows for c in r.record.tool_calls]
    if not calls:
        return []
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for call in calls:
        counts[call.name][0] += 1
        counts[call.name][1] += not call.ok
    lines = ["", "## Tool calls", "", "| Tool | Calls | Failed |", "| --- | --- | --- |"]
    lines += [f"| {name} | {n} | {failed} |" for name, (n, failed) in sorted(counts.items())]
    return lines


def _misses(rows: Sequence[_Row]) -> list[str]:
    misses = [
        r for r in rows if r.failed or not r.score.passed or r.score.missing_tools or r.score.ungrounded
    ]
    if not misses:
        return []
    lines = ["", "## Every miss", ""]
    for row in misses:
        s = row.score
        if row.failed:
            parts = [f"no answer: {row.record.error}"]
        else:
            parts = [
                f"{f.name}: expected {f.expected!r}, got {f.claimed!r}" for f in s.facts if not f.correct
            ]
            parts += [f"missing tool {t}" for t in s.missing_tools]
            parts += [f"ungrounded {', '.join(s.ungrounded)}"] if s.ungrounded else []
        link = f" ([trace]({row.record.trace_url}))" if row.record.trace_url else ""
        lines.append(f"- **{s.question_id}** ({s.category}){link}: " + "; ".join(parts))
    return lines


def _setup(info: "RunInfo") -> list[str]:
    limits = ", ".join(f"{k}={v}" for k, v in info.limits.items())
    return [
        "",
        "## Setup",
        "",
        f"- pitwall-agent {info.pitwall_agent}, agent-core {info.agent_core}, server {info.server}",
        f"- LLM pool, in order: {', '.join(info.pool) or 'none recorded'}",
        f"- Limits: {limits}",
        f"- Answer key generated {info.answer_key_generated}; local response cache off; "
        f"Langfuse tracing {'on' if info.tracing else 'off'}",
        "- Sittings: "
        + "; ".join(
            f"{s.started[:16].replace('T', ' ')} UTC, {s.answered} answered ({s.stopped})"
            for s in info.sittings
        ),
    ]
