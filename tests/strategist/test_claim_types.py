"""Typed claims: harmless differences corrected in code, wrong kinds sent back for revision."""

from typing import Any

import pytest

from pitwall_agent.strategist import prompts
from pitwall_agent.strategist.claim_types import ClaimType, check, coerce, kind_of
from pitwall_agent.strategist.models import Analysis, ClaimSpec, Plan, PlannedCall
from tests.strategist.fakes import ScriptedLLM
from tests.strategist.test_strategist import strategist

pytestmark = pytest.mark.anyio

RESULTS = PlannedCall(tool="get_results", arguments={"session_key": 11388})


@pytest.mark.parametrize(
    ("value", "kind", "expected", "fits"),
    [
        (4, "integer", 4, True),
        ("4", "integer", 4, True),
        ("P4", "integer", 4, True),
        (4.0, "integer", 4, True),
        ("HAM", "integer", "HAM", False),
        (True, "integer", True, False),
        (4.5, "integer", 4.5, False),
        ("12.0", "number", 12.0, True),
        (12, "number", 12, True),
        ("fast", "number", "fast", False),
        ("yes", "boolean", True, True),
        ("maybe", "boolean", "maybe", False),
        (["VER", "LEC"], "list", ["VER", "LEC"], True),
        ("VER, LEC", "list", "VER, LEC", False),
        (44, "text", "44", True),
        (["VER"], "text", ["VER"], False),
        (None, "integer", None, True),
    ],
)
def test_coerce(value: Any, kind: ClaimType, expected: Any, fits: bool) -> None:
    assert coerce(value, kind) == (expected, fits)


def test_check_fixes_forms_and_names_wrong_kinds() -> None:
    fixed, problems = check(
        {"position": "HAM", "points": "12.0", "winner": "VER", "extra": 1},
        [("position", "integer"), ("points", "number"), ("winner", None), ("missing", "integer")],
    )
    assert fixed == {"position": "HAM", "points": 12.0, "winner": "VER", "extra": 1}
    assert problems == ["position must be an integer, not 'HAM'"]


def test_kind_of_answer_key_values() -> None:
    assert [kind_of(v) for v in (True, 4, 12.0, ["VER"], "VER", None)] == [
        "boolean",
        "integer",
        "number",
        "list",
        "text",
        None,
    ]


def test_typed_claims_are_listed_with_their_kind_in_the_prompt() -> None:
    claims = [
        ClaimSpec(name="position", description="Finishing position", type="integer"),
        ClaimSpec(name="x", description="X"),
    ]
    assert "- position (integer): Finishing position\n- x: X" in prompts.analyse(
        "Q?", "-", "", 1, 4, 3, claims=claims
    )


def test_the_safety_car_rule_points_at_the_periods() -> None:
    assert "safety_car_periods" in prompts.RULES


async def test_a_claim_of_the_wrong_kind_is_sent_back_and_corrected() -> None:
    """q06 of the R2 run: the text said 4th, the claim said HAM."""
    claims = [ClaimSpec(name="position", description="Hamilton's finishing position", type="integer")]
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[RESULTS]),
            Analysis(enough=True, text="He finished 1st.", claims={"position": "HAM"}),
            Analysis(enough=True, text="He finished 1st.", claims={"position": "1"}),
        ]
    )

    answer = await strategist(llm).ask("Where did VER finish?", claims)

    assert answer.claims == {"position": 1}
    assert answer.revisions == 1
    revise = llm.prompts[2]
    assert "These claims have the wrong kind of value: position must be an integer, not 'HAM'" in revise
    assert "Your previous answer:\nHe finished 1st." in revise


async def test_a_claim_only_in_the_wrong_form_is_fixed_without_a_revision() -> None:
    claims = [ClaimSpec(name="position", description="Finishing position", type="integer")]
    llm = ScriptedLLM(
        [
            Plan(approach="-", calls=[RESULTS]),
            Analysis(enough=True, text="He finished 1st.", claims={"position": "1"}),
        ]
    )

    answer = await strategist(llm).ask("Where did VER finish?", claims)

    assert (answer.claims, answer.revisions) == ({"position": 1}, 0)
