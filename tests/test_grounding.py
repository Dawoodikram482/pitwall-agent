import math

from pitwall_agent import grounding
from pitwall_agent.domain.tool_calls import ToolCall
from pitwall_agent.grounding import WrittenNumber

STINTS = ToolCall(
    name="simulate_strategy",
    arguments={"session_key": 11388, "stints": [{"compound": "SOFT", "laps": 28}]},
    result={"delta_s": 1.734, "estimated_position": 2, "notes": ["Pit loss 24.182 s under green."]},
)


def test_numbers_in_text_reads_lap_times_and_ignores_years() -> None:
    found = grounding.numbers_in_text("In 2026 his best was 1:35.202 on lap 41, 0.07 s quicker; gap -9.5 s.")

    assert [(n.raw, round(n.value, 3), n.decimals) for n in found] == [
        ("1:35.202", 95.202, 3),
        ("41", 41.0, 0),
        ("0.07", 0.07, 2),
        ("-9.5", -9.5, 1),
    ]


def test_codes_and_positions_written_into_words_are_not_numbers() -> None:
    assert grounding.numbers_in_text("VER took P1 on C3s") == []
    assert [n.raw for n in grounding.numbers_in_text("a 2-stop")] == ["2"]


def test_numbers_in_json_include_strings() -> None:
    assert grounding.numbers_in({"a": 1, "b": [2.5, "lap 7"], "c": True, "d": None, "e": object()}) == [
        1.0,
        2.5,
        7.0,
    ]


def test_rounding_and_sign_are_accepted_at_the_written_precision() -> None:
    assert grounding.check("1.7 s slower and 1.73 s, -1.734 s", [STINTS]).grounded
    assert grounding.check("1.8 s slower", [STINTS]).ungrounded_raw == ["1.8"]


def test_numbers_inside_result_strings_count() -> None:
    assert grounding.check("A stop costs 24.2 s.", [STINTS]).grounded


def test_call_arguments_and_the_question_count() -> None:
    result = grounding.check(
        "Softs for 28 laps, then 34 on mediums.",
        [STINTS],
        question="softs for 28 laps then mediums for 34?",
    )

    assert result.grounded
    assert grounding.check("then 34 on mediums", [STINTS]).ungrounded_raw == ["34"]


def test_claims_are_checked_and_booleans_and_text_skipped() -> None:
    claims = {"delta_s": 1.734, "plan_faster": False, "winner": "VER", "laps": [28, 35], "season": 2026}

    result = grounding.check("", [STINTS], claims=claims)

    assert [n.raw for n in result.checked] == ["delta_s=1.734", "laps=28", "laps=35"]
    assert result.ungrounded_raw == ["laps=35"]
    assert grounding.numbers_in_claims({"x": math.nan, "tiny": 1e-07}) == [
        WrittenNumber("tiny=1e-07", 1e-07, 12)
    ]


def test_scores() -> None:
    assert grounding.check("No numbers here.", []).score == 1.0
    half = grounding.check("1.734 and 9.9", [STINTS])
    assert half.score == 0.5
    assert not half.grounded
    assert not grounding.is_grounded(WrittenNumber("1", 1.0, 0), [math.inf])
