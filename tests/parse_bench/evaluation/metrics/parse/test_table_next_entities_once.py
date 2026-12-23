"""Entity decoding consumes references from the original input exactly once."""

import pytest

from parse_bench.evaluation.metrics.parse.table_next import decode_entities, parse_tables, score_table_next


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("&#38;lt;", "&lt;"),
        ("&#x26;lt;", "&lt;"),
        ("&#X26;lt;", "&lt;"),
        ("&#x26;#60;", "&#60;"),
        ("&#x26;#x3c;", "&#x3c;"),
        ("&#38;#x3c;", "&#x3c;"),
        ("&#38;#60;", "&#60;"),
        ("&amp;lt;", "&lt;"),
        ("&amp;#60;", "&#60;"),
        ("&#38;NotEqualTilde;", "&NotEqualTilde;"),
        ("&NotEqualTilde;", "\u2242\u0338"),
        ("&lt; &#60; &#x3c;", "< < <"),
        ("&unknown; &parent", "&unknown; &parent"),
        ("&#xD800; &#1114112;", "&#xD800; &#1114112;"),
        ("&#000000038; &#x000000026;", "&#000000038; &#x000000026;"),
    ],
)
def test_references_decode_once(source: str, expected: str) -> None:
    assert decode_entities(source) == expected


def table(value: str) -> str:
    return (
        "<table><tr><th>Item</th><th>Value</th></tr>"
        f"<tr><td>Alpha</td><td>{value}</td></tr>"
        "<tr><td>Beta</td><td>20</td></tr><tr><td>Gamma</td><td>30</td></tr></table>"
    )


@pytest.mark.parametrize(
    ("reference", "prediction"),
    [("&#38;lt;", "&amp;lt;"), ("&#x26;lt;", "&amp;lt;"), ("&#x26;#60;", "&amp;#60;")],
)
def test_equivalent_html_has_identical_cell_text_and_score(reference: str, prediction: str) -> None:
    assert parse_tables(table(reference))[0].cells[3].text == parse_tables(table(prediction))[0].cells[3].text
    result = score_table_next(table(reference), table(prediction))
    assert result.score == 1.0
    assert result.events.major == result.events.critical == 0


def test_double_escaped_text_is_not_the_decoded_character() -> None:
    result = score_table_next(table("&#38;lt;"), table("&lt;"))
    assert result.score < 1.0


def test_escaped_literal_markup_stays_in_the_cell_text() -> None:
    parsed = parse_tables(table("&lt;b&gt;Alpha&lt;/b&gt;"))[0]
    assert parsed.cells[3].text == "<b>Alpha</b>"
