"""Printed totals below a table are separate fields even when HTML puts them in the grid."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_column_total_does_not_fill_last_missing_row() -> None:
    caption = "Total taxable allowance claimed in the current year"
    gt = {
        "pages": [
            {
                "items": [
                    {
                        "type": "table",
                        "columns": ["Region", "Tax", "Amount", "Date"],
                        "rows": [
                            [{"items": [{"type": "field", "field": "text", "value": v}]} for v in row]
                            for row in [["North", "19", "26.00", "April"], ["", "", "", ""]]
                        ],
                    },
                    {"type": "field", "field": "text", "label": "ii " + caption, "value": "26.00"},
                ]
            }
        ]
    }
    ref = forms_reference({"forms": {"gt": gt}, "printed_text": caption + " (see form 12) ► ii"}, [])
    assert ref
    start = (
        "<table><tr><th>Region</th><th>Tax</th><th>Amount</th><th>Date</th></tr>"
        "<tr><td>North</td><td>19</td><td>26.00</td><td>April</td></tr>"
    )
    footer = f'<tr><td colspan="2">{caption} (see form 12) ►</td><td>26.00</td><td>ii</td></tr>'
    result = score_forms(ref, start + footer + "</table>")
    assert len(result.events) == 4 and all(e.kind.startswith("empty field omitted") for e in result.events)
    wrong = footer.replace("26.00", "54.00")
    for changed in (wrong, footer + wrong, wrong + footer, footer.replace("26.00", "")):
        events = score_forms(ref, start + changed + "</table>").events
        assert any(e.label == "ii " + caption and e.charged for e in events)
        assert sum(e.kind.startswith("empty field omitted") for e in events) == 4
