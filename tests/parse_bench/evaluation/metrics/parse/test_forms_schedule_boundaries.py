"""Printed row numbers and column headings keep each schedule response with its own item."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_repeat_tables_require_every_code_and_peer_to_enclose_the_same_amount() -> None:
    rules = [
        {"type": "form_field", "label": f"{n} — Net income", "value_type": "text", "value": v}
        for n, v in [("381", "0,00"), ("382", None), ("385", "41,00"), ("386", None)]
    ]
    ref = forms_reference({"printed_text": "Local 381 382\nForeign 385 386"}, rules)
    assert ref
    sheet = (
        "<table><tr><td>Local</td><td>381</td><td>0,00</td><td>382</td><td></td></tr>"
        "<tr><td>Foreign</td><td>385</td><td>41,00</td><td>386</td><td></td></tr></table>"
    )
    text = "## 09 Net income\n\n" + sheet + "\n"

    def resolved(other: str) -> bool:
        return not any(e.item in (0, 2) and e.charged for e in score_forms(ref, text + other).events)

    assert resolved(sheet.replace("41,00", "41, 00"))
    for replacement in ("42,00", "-41,00", ""):
        assert not resolved(sheet.replace("41,00", replacement))
    assert not resolved(sheet.replace("386", "382"))


def test_wrapped_schedule_preserves_answer_after_a_code_merged_into_its_caption() -> None:
    lines = [
        "Incoming sales of equipment on installment contracts",
        "Interest credits earned on deposits for new residents under article 4 of act 17",
        "Expenditure on legal and professional support",
    ]
    printed = "\n".join(f"{line} {i} 0,00" for i, line in enumerate(lines, 501))
    rules = [
        {"type": "form_field", "label": f"{i} {line}", "value_type": "text", "value": "0,00"}
        for i, line in enumerate(lines, 501)
    ]
    ref = forms_reference({"printed_text": printed}, rules)
    assert ref
    top = f"<table><tr><td>{lines[0]}</td><td>501</td><td>0,00</td></tr>"
    bottom = f"<tr><td>{lines[2]}</td><td>503</td><td>0,00</td></tr></table>"
    middle = (
        "<tr><td>Interest credits earned on deposits for new residents under article</td>"
        "<td>4 of act 17 502</td><td>0,00</td></tr>"
    )
    assert score_forms(ref, top + middle + bottom).states[1]["verdict"] == "ok"
    for altered in (
        middle.replace("0,00", ""),
        middle.replace("0,00", "1,50"),
        middle.replace("502", "503"),
        middle + middle.replace("0,00", "1,50"),
    ):
        assert score_forms(ref, top + altered + bottom).states[1]["verdict"] != "ok"


def test_merged_tables_cannot_fill_a_missing_row_from_the_next_header() -> None:
    def table(labels: list[str], rows: list[list[str]]) -> dict[str, object]:
        return {
            "type": "table",
            "columns": labels,
            "rows": [
                [{"items": [{"type": "field", "field": "text", "label": "", "value": v}]} for v in row] for row in rows
            ],
        }

    first = table(["Class number", "Opening balance"], [["8", "11.00"], ["10", "29.00"], ["8", "11.00"]])
    second = table(["Final tax", "Closing amount", "Balance due"], [["8", "11.00", "0.00"]])
    ref = forms_reference({"forms": {"gt": {"pages": [{"items": [first, second]}]}}}, [])
    assert ref
    output = (
        '<table><tr><th>Class number</th><th colspan="2">Opening balance</th></tr>'
        "<tr><td>8</td><td>11.00</td><td></td></tr><tr><td>10</td><td>29.00</td><td></td></tr>"
        "<tr><th>Final tax</th><th>Closing amount</th><th>Balance due</th></tr>"
        "<tr><td>8</td><td>11.00</td><td>0.00</td></tr></table>"
    )
    result = score_forms(ref, output)
    assert any(e.kind == "value without its caption" or e.kind == "field missing" for e in result.events)
    assert not any(e.cls == "critical" for e in result.events)
    wrong = output.replace("29.00</td><td>", "29.00</td><td>14.00")
    assert any(e.kind == "contradicting copy" for e in score_forms(ref, wrong).events)
