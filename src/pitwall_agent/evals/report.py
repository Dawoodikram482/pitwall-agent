"""Summaries and a Markdown report of scored answers."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from pitwall_agent.evals.scoring import Score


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
