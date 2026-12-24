from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_a_third_fractional_zero_does_not_change_zero_or_become_a_blank() -> None:
    ref = forms_reference({}, [{"type": "form_field", "label": "Balance", "value_type": "text", "value": "0,00"}])
    assert ref
    assert score_forms(ref, "Balance: 0,000").score == 1
    for wrong in ("0,001", "1,000", "000", "[___]"):
        assert score_forms(ref, "Balance: " + wrong).score < 1


def test_numbered_rows_keep_an_entered_zero_on_the_line_after_its_code() -> None:
    rows = (
        ("Net earnings before expenses in this accounting period", "321", "0,00"),
        ("Other expenses incurred on qualifying capital assets", "367", "2,50"),
        ("Interest on deposits paid by an overseas bank", "323", "0,00"),
    )
    rules = [
        {"type": "form_field", "label": f"{code} {caption}", "value_type": "text", "value": value}
        for caption, code, value in rows
    ]
    printed = "\n".join(" ".join(row) for row in rows)
    ref = forms_reference({"printed_text": printed}, rules)
    assert ref
    md = "\n\n".join("\n\n".join(row) for row in rows)
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("0,00", "8,00", 1),
        md.replace("0,00", "", 1),
        md.replace("2,50", "-2,50"),
        md + "\n321\n90,00",
    ):
        assert score_forms(ref, wrong).score < 1
    table = (
        "<table>"
        + "".join(
            f"<tr><td>{caption}</td><td>{code}</td><td>{amount}</td><td></td></tr>" for caption, code, amount in rows
        )
        + "</table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("0,00", "", 1)).states[0]["verdict"] != "ok"
    assert score_forms(ref, table.replace("0,00", "7,00", 1)).states[0]["verdict"] != "ok"


def test_one_answer_under_a_spanning_header_can_change_subcell_by_row() -> None:
    rows = (("9.00", "48"), ("0.00", "58"), ("7.00", "68"))
    cells = [[{"items": [{"type": "field", "field": "text", "label": "", "value": v}]} for v in row] for row in rows]
    table = {"type": "table", "columns": ["12 Allowance", "13 Total"], "rows": cells}
    ref = forms_reference({"forms": {"gt": {"pages": [{"items": [table]}]}}}, [])
    assert ref
    md = (
        '<table><tr><th colspan="2">12 Allowance</th><th>13 Total</th></tr>'
        "<tr><td>9.00</td><td></td><td>48</td></tr>"
        "<tr><td></td><td>0.00</td><td>58</td></tr>"
        "<tr><td>7.00</td><td></td><td>68</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("0.00", "2.00"),
        md.replace("0.00", ""),
        md.replace("<td></td><td>0.00", "<td>7.00</td><td>0.00"),
        md.replace("<td></td><td>0.00", "<td>0.00</td><td>7.00"),
    ):
        assert score_forms(ref, wrong).score < 1
    cells[1][0]["items"][0]["value"] = ""
    empty = forms_reference({"forms": {"gt": {"pages": [{"items": [table]}]}}}, [])
    assert empty
    assert score_forms(empty, md.replace("0.00", "")).score == 1
    assert score_forms(empty, md.replace("<td></td><td>0.00", "<td>7.00</td><td>0.00")).score < 1
