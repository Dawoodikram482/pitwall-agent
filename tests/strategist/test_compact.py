from pitwall_agent.strategist.compact import render


def test_tables_name_columns_once_and_keep_numbers_exact() -> None:
    result = {
        "session": {
            "session_key": 11388,
            "year": 2026,
            "event": "Singapore Grand Prix",
            "session_name": "Race",
        },
        "laps": [
            {"lap": 1, "gap_s": 0.605, "pit_in": False, "safety_car": None},
            {"lap": 2, "gap_s": 0.1 + 0.2, "pit_in": True, "safety_car": "VSC"},
        ],
    }

    text = render(result, 10_000)

    assert text.splitlines() == [
        "session: 11388 2026 Singapore Grand Prix Race",
        "laps (2 rows): lap | gap_s | pit_in | safety_car",
        "1 | 0.605 | no | -",
        "2 | 0.30000000000000004 | yes | VSC",
    ]


def test_nested_rows_put_their_keys_in_the_header() -> None:
    result = {
        "drivers": [
            {
                "driver": "LEC",
                "stints": [{"compound": "SOFT", "laps": 24}, {"compound": "MEDIUM", "laps": 15}],
            },
            {"driver": "BOR", "stints": []},
            {"driver": "HUL", "stints": None},
        ]
    }

    assert render(result, 10_000).splitlines() == [
        "drivers (3 rows): driver | stints[compound,laps]",
        "LEC | SOFT,24; MEDIUM,15",
        "BOR | -",
        "HUL | -",
    ]


def test_objects_flatten_and_lists_of_values_stay_json() -> None:
    result = {
        "alternative": {"total_s": 6128.115, "stops": [{"lap": 28, "loss_s": 24.182}]},
        "pit_loss": {"green_s": 24.182, "sc_s": None},
        "notes": ["Traffic is not modelled."],
        "empty": {},
    }

    assert render(result, 10_000).splitlines() == [
        "alternative.total_s: 6128.115",
        "alternative.stops (1 rows): lap | loss_s",
        "28 | 24.182",
        "pit_loss: green_s=24.182, sc_s=-",
        'notes: ["Traffic is not modelled."]',
        "empty: {}",
    ]


def test_mixed_columns_are_not_split() -> None:
    result = [{"x": [{"a": 1}]}, {"x": "text"}]

    assert render(result, 10_000).splitlines() == ["rows (2 rows): x", '[{"a":1}]', "text"]


def test_a_budget_drops_lines_and_says_how_many() -> None:
    result = {"laps": [{"lap": n} for n in range(1, 51)]}

    lines = render(result, 30).splitlines()

    assert lines[:2] == ["laps (50 rows): lap", "1"]
    assert lines[-1].startswith("... ")
    assert "more lines not shown" in lines[-1]
    assert len(lines) < 10


def test_scalars() -> None:
    assert render(12.5, 100) == "12.5"
    assert render("no data", 100) == "no data"
    assert render(None, 100) == "-"
    assert render([1, 2], 100) == "[1,2]"
