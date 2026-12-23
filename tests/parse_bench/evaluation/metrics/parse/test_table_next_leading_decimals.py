"""Leading zeroes on decimal fractions are number formatting, not changed values."""

import pytest

from parse_bench.evaluation.metrics.parse.table_next import nx_digits, nx_number, score_table_next, value_sim


@pytest.mark.parametrize(
    ("reference", "prediction"),
    [
        ("0.25", ".25"),
        ("-0.25", "-.25"),
        ("(0.25)", "(.25)"),
        ("0.25%", ".25%"),
        ("$0.25", "$.25"),
        ("<0.25", "<.25"),
        ("0.25 mg", ".25 mg"),
    ],
)
def test_leading_dot_is_a_number_format_change(reference: str, prediction: str) -> None:
    assert nx_digits(reference) == nx_digits(prediction)
    assert nx_number(reference) == nx_number(prediction)
    assert value_sim(reference, prediction) == value_sim(prediction, reference) == 0.9


def test_unit_tail_and_version_comparisons_keep_their_existing_policy() -> None:
    assert value_sim("2/1. 05", "2/1 .5") == 0.5
    assert value_sim("1.2.05", "1.2.5") == 0.5


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        ("0.25", ".26", 0.0),
        ("0.25", "-.25", 0.0),
        ("0.25%", ".25", 0.5),
        ("v1.25", "v1.025", 0.0),
        ("ID.25", "ID0.25", 0.0),
        ("-4%", "-.4%", 0.0),  # saved V2 output: a changed value, not a format difference
    ],
)
def test_different_values_and_identifiers_are_not_equivalent(reference: str, prediction: str, expected: float) -> None:
    assert value_sim(reference, prediction) == expected


@pytest.mark.parametrize("markdown", [False, True])
def test_public_table_score_keeps_the_existing_format_penalty(markdown: bool) -> None:
    def table(value: str) -> str:
        if markdown:
            return f"|Item|Value|\n|---|---|\n|Alpha|{value}|\n|Beta|20|\n|Gamma|30|"
        return (
            "<table><tr><th>Item</th><th>Value</th></tr>"
            f"<tr><td>Alpha</td><td>{value}</td></tr>"
            "<tr><td>Beta</td><td>20</td></tr><tr><td>Gamma</td><td>30</td></tr></table>"
        )

    control = score_table_next(table("0.25"), table("0.250"))
    result = score_table_next(table("0.25"), table(".25"))
    wrong = score_table_next(table("0.25"), table(".26"))
    assert result.score == pytest.approx(control.score)
    assert result.events.critical == 0 and result.events.minor == 1
    assert wrong.events.critical == 1 and wrong.score < result.score
