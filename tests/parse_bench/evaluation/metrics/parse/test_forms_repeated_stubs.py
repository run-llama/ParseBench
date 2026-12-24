"""Printed row numbers and split pairs must retain their own answers."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, reference_from_tree, score_forms


def test_repeated_dotted_row_numbers_leave_the_neighboring_name_cell_scorable() -> None:
    table = {
        "type": "table",
        "columns": ["Recipient name", "Gift amount"],
        "rows": [
            [{"items": [{"type": "field", "field": "text", "isEmpty": True, "id": pid}]} for pid in ("", n)]
            for n in ("1", "2")
        ],
    }
    ref = reference_from_tree([{"page_number": 1, "items": [table]}])
    ref.page_text = "Recipient name  Gift amount\n1.  1.  00\n2.  2.  00"
    text = (
        '<table><tr><th colspan="2">Recipient name</th><th>Gift amount</th></tr>'
        "<tr><td>1.</td><td></td><td>1. 00</td></tr>"
        "<tr><td>2.</td><td></td><td>2. 00</td></tr></table>"
    )
    assert score_forms(ref, text).score == 1
    for value in ("Taylor", "2", "00", "[x]"):
        wrong = text.replace("2.</td><td></td>", f"2.</td><td>{value}</td>")
        assert [(e.item, e.cls) for e in score_forms(ref, wrong).events if e.charged] == [(4, "critical")]
    assert score_forms(ref, text.replace("2. 00", "3. 00")).score < 1
    assert score_forms(ref, text.replace("2.</td>", "2. Taylor</td>")).score < 1


def test_mark_at_end_of_first_cell_can_belong_to_second_binary_option() -> None:
    rules = [
        {"type": "form_field", "label": ["Have you registered?", label], "value_type": "checkbox", "value": state}
        for label, state in [("No", False), ("Yes", True)]
    ]
    ref = reference_from_rules(rules)
    assert ref
    text = '<table><tr><td colspan="2">Have you registered?</td></tr><tr><td>[ ] No [x]</td><td>Yes</td></tr></table>'
    assert score_forms(ref, text).score == 1
    flipped = score_forms(ref, text.replace("[ ] No [x]", "[x] No [ ]"))
    assert {e.label for e in flipped.events if e.charged and e.kind == "box state flipped"} == {"No", "Yes"}
    assert score_forms(ref, text.replace("No [x]", "No")).score < 1
    assert score_forms(ref, text.replace("Yes", "Yes [ ]")).score < 1


def test_wrapped_subtotal_is_neither_a_detail_row_nor_its_footnote() -> None:
    cols = ["1 Day", "2 Type", "3 Rate", "4 Tax", "5 Balance"]
    table = {
        "type": "table",
        "columns": cols,
        "rows": [[{"items": [{"type": "field", "field": "text", "isEmpty": True}]} for _ in cols]],
    }
    caption = "Total due for the year from column 4"
    total = {"type": "field", "field": "text", "label": "ii " + caption, "value": "37.60"}
    ref = reference_from_tree([{"page_number": 1, "items": [table, total]}])
    ref.page_text = f"{caption} (enter here ► ii\nless any prior payments) 8"
    head = "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
    body = "<tr>" + "<td></td>" * len(cols) + "</tr>"
    footer = (
        f'<tr><td colspan="2">{caption} (enter here less any prior payments) <sup>8</sup></td>'
        "<td></td><td>37.60</td><td>ii</td></tr></table>"
    )
    assert score_forms(ref, head + body + footer).score == 1
    missing = score_forms(ref, head + footer).events
    assert len(missing) == len(cols) and all(e.kind.startswith("empty field omitted") for e in missing)
    for bad in (
        footer.replace("37.60", "93.75"),
        footer.replace("ii", "iii"),
        footer.replace("<td></td>", "<td>13.00</td>"),
        footer.replace("prior", "future"),
    ):
        assert score_forms(ref, head + body + bad).score < 1
