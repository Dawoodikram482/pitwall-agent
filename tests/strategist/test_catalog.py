from pitwall_agent.strategist.catalog import ToolCatalog
from pitwall_agent.strategist.models import PlannedCall
from tests.strategist.fakes import SPECS

catalog = ToolCatalog(SPECS)


def test_render_lists_tools_arguments_and_nested_fields() -> None:
    text = catalog.render()

    assert catalog.names == ["list_sessions", "get_results", "simulate_strategy"]
    assert "### list_sessions\nFind sessions and their session_key." in text
    assert "- year (integer, optional): Season." in text
    assert "- session_key (integer, required): Session id." in text
    assert "- stints (array of object, required)" in text
    assert "  - compound (SOFT | MEDIUM | HARD, required)" in text
    assert "  - laps (integer, required)" in text


def test_valid_calls_have_no_problem() -> None:
    assert catalog.problem(PlannedCall(tool="get_results", arguments={"session_key": 1})) is None
    assert catalog.problem(PlannedCall(tool="list_sessions")) is None


def test_problems_name_the_fix() -> None:
    unknown = catalog.problem(PlannedCall(tool="lap_chart"))
    wrong = catalog.problem(PlannedCall(tool="get_results", arguments={"session": 1}))

    assert unknown == "unknown tool 'lap_chart'; the tools are: list_sessions, get_results, simulate_strategy"
    assert wrong == (
        "missing required argument(s) session_key; unknown argument(s) session; get_results takes session_key"
    )


def test_odd_schemas_still_render() -> None:
    from pitwall_agent.domain.tool_calls import ToolSpec

    spec = ToolSpec(
        name="odd",
        input_schema={
            "properties": {
                "nothing": {"anyOf": [{"type": "null"}]},
                "ref": {"$ref": "#/$defs/Missing"},
                "untyped": {},
            }
        },
    )

    text = ToolCatalog([spec]).render()

    assert "- nothing (null, optional)" in text
    assert "- ref (object, optional)" in text
    assert "- untyped (object, optional)" in text
