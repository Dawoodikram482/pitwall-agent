"""The path language into tool results."""

from typing import Any

import pytest

from pitwall_agent.evals.paths import PathError, apply, resolve

DATA: dict[str, Any] = {
    "results": [
        {"position": 1, "driver": "VER", "status": "finished", "grid": 1},
        {"position": 2, "driver": "LEC", "status": "finished", "grid": 2},
        {"position": None, "driver": "ALB", "status": "DNF", "grid": 9},
        {"position": None, "driver": "STR", "status": "DNF", "grid": 12},
    ],
    "stops": {"green": 19, "flag": True},
}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("results[0].driver", "VER"),
        ("results[-1].driver", "STR"),
        ("results[position=2].driver", "LEC"),
        ("results[driver=ver].grid", 1),  # codes compare case-insensitively
        ("results[*].driver", ["VER", "LEC", "ALB", "STR"]),
        ("results[?status=DNF]", [DATA["results"][2], DATA["results"][3]]),
        ("results[?status=DNF].driver", ["ALB", "STR"]),
        ("results[position=None].driver", "ALB"),
        ("stops.green", 19),
        ("stops.flag", True),
    ],
)
def test_resolve(path: str, expected: object) -> None:
    assert resolve(DATA, path) == expected


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("nothing", "no field 'nothing'"),
        ("results[9].driver", "index 9 out of range"),
        ("results[driver=HAM].grid", "no item with driver=HAM"),
        ("stops[0]", "'stops' is not a list"),
        ("results[0].bad-name", "bad segment"),
        ("results[position=x].driver", "no item with position=x"),
    ],
)
def test_resolve_errors(path: str, message: str) -> None:
    with pytest.raises(PathError, match=message):
        resolve(DATA, path)


def test_transforms() -> None:
    assert apply([1, 5, 3], "len") == 3
    assert apply([1, 5, 3], "max") == 5
    assert apply([1, 5, 3], "min") == 1
    assert apply(-1.2, "negative") is True
    assert apply(0.4, "negative") is False
    assert apply("x", None) == "x"
    with pytest.raises(ValueError, match="unknown transform"):
        apply(1, "sqrt")
