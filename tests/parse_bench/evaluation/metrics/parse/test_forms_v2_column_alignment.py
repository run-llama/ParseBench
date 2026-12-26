"""forms_v2: a row-header table whose output drops a blank spacer column, and a caption in a colspan cell."""

from __future__ import annotations

from typing import Any

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_tree, render_reference, score_forms


def _value(v: str | None) -> dict[str, Any]:
    field: dict[str, Any] = {"type": "field", "field": "text"}
    if v is None:
        field["isEmpty"] = True
    else:
        field["value"] = v
    return {"items": [field]}


# row header | blank spacer | printed code | amount, then a total below the table
_REF = reference_from_tree(
    [
        {
            "page_number": 1,
            "items": [
                {
                    "type": "table",
                    "columns": ["", "", "", ""],
                    "rows": [
                        ["Ramp", None, "914.145.2", _value("361,760")],
                        ["Stair lift", None, "914.145.3", _value("78,777.76")],
                        ["Building works", None, "914.145.4", _value(None)],
                        ["Repairs", None, "914.145.99", _value("193,020")],
                    ],
                },
                {"type": "field", "field": "text", "label": "Total in CHF", "value": "23,479.01"},
            ],
        }
    ]
)
_ROWS = [("Ramp", "914.145.2", "361,760"), ("Stair lift", "914.145.3", "78,777.76")]
_ROWS += [("Building works", "914.145.4", ""), ("Repairs", "914.145.99", "193,020")]


def _table(cells: list[list[str]], total: str) -> str:
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in cells)
    return f"<table>{body}{total}</table>"


def _charged(md: str) -> list[str]:
    return [e.kind for e in score_forms(_REF, md).events if e.charged]


def test_reference_scores_itself_perfectly():
    assert score_forms(_REF, render_reference(_REF)).score == 1.0


def test_dropped_blank_spacer_column_keeps_values_under_their_columns():
    total = '<tr><td colspan="2"><b>Total in CHF</b></td><td>23,479.01</td></tr>'
    md = _table([[h, code, v] for h, code, v in _ROWS], total)
    assert _charged(md) == []


def test_kept_spacer_column_still_scores_perfectly():
    total = '<tr><td colspan="3"><b>Total in CHF</b></td><td>23,479.01</td></tr>'
    md = _table([[h, "", code, v] for h, code, v in _ROWS], total)
    assert _charged(md) == []


def test_dropped_amount_column_is_not_realigned():
    # the spacer is kept and the amounts are gone: the spacer slot stays where it is, amounts read missing
    total = '<tr><td colspan="2"><b>Total in CHF</b></td><td>23,479.01</td></tr>'
    md = _table([[h, "", code] for h, code, _ in _ROWS], total)
    kinds = _charged(md)
    assert kinds.count("field missing") == 3
    assert "wrong value" not in kinds and "value of another field" not in kinds


def test_empty_cell_after_a_colspan_caption_is_still_blank():
    total = '<tr><td colspan="2"><b>Total in CHF</b></td><td></td></tr>'
    md = _table([[h, code, v] for h, code, v in _ROWS], total)
    assert _charged(md) == ["value lost"]


def test_colspan_caption_with_printed_text_beside_reads_the_value_below():
    ref = reference_from_tree(
        [
            {
                "page_number": 1,
                "items": [{"type": "field", "field": "text", "label": "Total dividends", "value": "14.53"}],
            }
        ]
    )
    md = (
        '<table><tr><td colspan="2">1a Total dividends</td><td>OMB No. 1545-0110</td></tr>'
        '<tr><td colspan="2">$ 14.53</td><td>Form 1099</td></tr></table>'
    )
    assert [e.kind for e in score_forms(ref, md).events if e.charged] == []


def _blank_name_ref() -> Any:
    return reference_from_tree(
        [
            {
                "page_number": 1,
                "items": [
                    {"type": "field", "field": "text", "label": "1.1 Official name", "isEmpty": True},
                    {"type": "field", "field": "text", "label": "1.2 Tax number", "value": "Canada"},
                    {"type": "field", "field": "text", "label": "1.3 End date", "value": "2001-05-01"},
                ],
            }
        ]
    )


# the output writes each value above its caption; the first caption spans the whole row and is blank
_VALUES_ABOVE = (
    '<table><tr><td colspan="2">1.1 Official name</td></tr>'
    "<tr><td><em>Canada</em></td><td><em>2001-05-01</em></td></tr>"
    "<tr><td>1.2 Tax number</td><td>1.3 End date</td></tr></table>"
)


def test_blank_caption_spanning_the_row_does_not_take_the_next_captions_value():
    kinds = [e.kind for e in score_forms(_blank_name_ref(), _VALUES_ABOVE).events if e.charged]
    assert "value of another field" not in kinds and "invented value" not in kinds


def test_filled_caption_spanning_the_row_still_reads_the_cell_below():
    ref = reference_from_tree(
        [
            {
                "page_number": 1,
                "items": [{"type": "field", "field": "text", "label": "1.1 Official name", "value": "Ada"}],
            }
        ]
    )
    md = '<table><tr><td colspan="2">1.1 Official name</td></tr><tr><td>Ada</td><td></td></tr></table>'
    assert [e.kind for e in score_forms(ref, md).events if e.charged] == []


def test_a_shifted_subheading_cannot_borrow_the_amount_to_its_left() -> None:
    table = {
        "type": "table",
        "columns": ["Principal in EUR", "Interest – Amount in EUR", "Interest – Ending date", "Fees in EUR"],
        "rows": [
            [_value("101"), _value("12"), _value(None), _value("4")],
            [_value("200"), _value("18"), _value("17.05.24"), _value("9")],
        ],
    }
    ref = reference_from_tree([{"page_number": 1, "items": [table]}])
    assert ref
    md = (
        "<table><tr><th>Principal in EUR</th><th colspan='2'>Interest</th><th>Fees in EUR</th></tr>"
        "<tr><th>Amount in EUR</th><th>Ending date</th></tr>"
        "<tr><td>101</td><td>12</td><td></td><td>4</td></tr>"
        "<tr><td>200</td><td>18</td><td>17.05.24</td><td>9</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("12</td>", "101</td>"),
        md.replace("<td></td>", "<td>17.05.24</td>"),
        md.replace("18</td><td>17.05.24", "17.05.24</td><td>18"),
        md.replace("Amount in EUR</th><th>Ending date", "Ending date</th><th>Amount in EUR"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_dotted_field_id_under_spanning_header_is_separate_from_blank_amount() -> None:
    def field(pid: str, amount: str) -> dict[str, Any]:
        return {"items": [{"type": "field", "id": pid, "field": "text", "value": amount}]}

    table = {
        "type": "table",
        "columns": ["", "Cost", "Notes"],
        "rows": [["Machinery", field("7.21", "50"), None], ["Supplies", field("7.22", ""), None]],
    }
    ref = reference_from_tree([{"page_number": 1, "items": [table]}])
    assert ref
    md = (
        '<table><tr><th></th><th colspan="2">Cost</th><th>Notes</th></tr>'
        "<tr><td>Machinery</td><td>7.21</td><td>£ 50</td><td></td></tr>"
        "<tr><td>Supplies</td><td>7.22</td><td></td><td></td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in ("7.22", "58", "£ 52"):
        assert score_forms(ref, md.replace("7.22</td><td>", f"7.22</td><td>{wrong}")).score < 1


def test_swapped_columns_cannot_self_correct_by_matching_the_expected_values() -> None:
    rows = [["North", None, "120", None, "340"], ["South", None, "960", None, "790"]]
    table = {"type": "table", "columns": [""] * 5, "rows": rows}
    ref = reference_from_tree([{"page_number": 1, "items": [table]}])
    assert ref
    correct = "| North | 120 | 340 |\n|---|---|---|\n| South | 960 | 790 |\n"
    swapped = "| North | 340 | 120 |\n|---|---|---|\n| South | 790 | 960 |\n"
    errors = [e.expected for e in score_forms(ref, swapped).events if e.cls == "critical"]
    assert sorted(errors) == ["120", "340", "790", "960"]
    assert score_forms(ref, correct).score == 1


def test_repeated_header_prefix_cannot_hide_a_value_in_an_aligned_blank_cell() -> None:
    table = {
        "type": "table",
        "columns": ["Address", "Address 1", "Address 2"],
        "rows": [[title, _value(None), _value(None)] for title in ("Address", "Year")],
    }
    ref = reference_from_tree([{"page_number": 1, "items": [table]}])
    md = "| Address | Address 1 | Address 2 |\n|---|---|---|\n| Address | Cedar | |\n| Year | | |"
    result = score_forms(ref, md)
    assert [(e.label, e.kind) for e in result.events if e.charged] == [("Address / Address 1", "invented value")]
