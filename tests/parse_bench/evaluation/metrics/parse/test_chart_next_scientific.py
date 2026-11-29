"""Scientific notation must retain its exponent in chart values and rule references."""

import pytest

from parse_bench.evaluation.metrics.parse.chart_next import interps, num_cands, rule_number, score_chart_next


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1e3", 1000),
        ("1E+3", 1000),
        ("1e-3", 0.001),
        ("-2.5e2", -250),
        (".25e3", 250),
        ("\u22122.5e\u22122", -0.025),
        ("$1e3", 1000),
        ("($1e3)", -1000),
        ("1e2%", 100),
    ],
)
def test_complete_exponent_readings(text: str, expected: float) -> None:
    assert num_cands(text) == [expected]
    assert rule_number(text) == expected
    assert interps(text).vals == [expected]


def test_fallback_and_compound_cells_keep_exponents() -> None:
    assert rule_number("about 1e3") == 1000
    assert interps("about 1e3").vals == [1000]
    assert rule_number("1e3 (39.4%)") == 1000
    reading = interps("1e3 (39.4%)")
    assert reading.vals == [1000, 39.4]
    assert reading.compound and reading.pct
    assert rule_number("76 (39.4%)") == 76
    assert interps("76 (39.4%)").vals == [76, 39.4]


def test_range_midpoints_keep_exponents() -> None:
    reading = interps("1e3\u20132e3")
    assert reading.range and reading.vals == [1500]
    assert interps("10\u201320").vals == [15]


def test_scale_suffix_keeps_the_existing_unscaled_reading() -> None:
    assert num_cands("2e3k") == [2_000_000]
    assert rule_number("2e3k") == 2_000_000
    assert interps("2e3k").vals == [2_000_000, 2000]
    assert interps("2k").vals == [2000, 2]


@pytest.mark.parametrize(("text", "expected"), [("10kg", 10), ("USD10", 10), ("Q1", 1), ("10 people", 10)])
def test_existing_non_exponent_fallback_readings_are_preserved(text: str, expected: float) -> None:
    assert rule_number(text) == expected
    assert interps(text).vals == [expected]


@pytest.mark.parametrize("text", ["v1e3", "1e", "1e+", "1e-", "1e+2e3", "1e--2", "1e3foo", "1e309"])
def test_no_partial_or_nonfinite_exponent_readings(text: str) -> None:
    assert num_cands(text) == []
    assert rule_number(text) is None
    assert interps(text).vals == []


@pytest.mark.parametrize(
    ("reference", "prediction"),
    [("1000", "1e3"), ("1e3", "1000"), ("0.001", "1E-3"), ("-250", "-2.5e2")],
)
def test_equivalent_chart_values_receive_full_credit(reference: str, prediction: str) -> None:
    result = chart(reference, prediction)
    assert result is not None and result.score == 1.0
    assert result.events.kinds() == {}


def chart(reference: str, prediction: str):
    spec = {
        "title": "Sales",
        "categories": ["Alpha", "Beta", "Gamma"],
        "series": [{"name": "Revenue", "values": [reference, "20", "30"]}],
        "data_labels_shown": True,
    }
    markdown = f"## Sales\n\n|Item|Revenue|\n|---|---|\n|Alpha|{prediction}|\n|Beta|20|\n|Gamma|30|"
    return score_chart_next(markdown, [spec])


def test_mantissa_alone_is_still_a_wrong_value() -> None:
    control = chart("1000", "1000")
    result = chart("1e3", "1")
    assert control is not None and control.score == 1.0
    assert result is not None and result.score < 1.0
    assert result.events.kinds().get("wrong value") == 1
