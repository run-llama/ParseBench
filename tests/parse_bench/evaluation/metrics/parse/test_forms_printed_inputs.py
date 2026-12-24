"""Printed row structure distinguishes explicit blanks from missing components."""

from parse_bench.evaluation.metrics.parse.forms_v2 import FieldLocation, Item, Reference, score_forms


def test_stacked_records_keep_all_delimited_slots_and_reject_a_lone_dash() -> None:
    items = [
        Item(
            "text",
            f"No.{n} Code {j}",
            location=FieldLocation(
                anchor="No",
                header="Code",
                column=2,
                width=2,
                row=str(n),
                body_row=n,
                body_rows=2,
                number=str(j),
                unit="-",
            ),
        )
        for n in (1, 2)
        for j in (1, 2, 3)
    ]
    ref = Reference(items, [], "rules")
    line = '<tr><td rowspan="2">{}</td><td>12</td></tr><tr><td>- [___] -</td></tr>'
    form = (
        '<table><tr><th rowspan="2">No</th><th>ID</th></tr><tr><th>Code</th></tr>'
        + line.format(1)
        + line.format(2)
        + "</table>"
    )
    assert score_forms(ref, form).score == 1
    for i, wrong in enumerate(["33 - [___] -", "- 33 -", "- [___] - 33"]):
        changed = form.replace("- [___] -", wrong, 1)
        assert {e.item for e in score_forms(ref, changed).events if e.charged} == {i}
    for wrong in ("-", "- -", "[___]", "- [___]", "", "12-34-56-78"):
        assert score_forms(ref, form.replace("- [___] -", wrong)).score < 1


def test_nested_header_and_row_code_bound_the_only_eligible_empty_cell() -> None:
    loc = FieldLocation(row="A3", header="Birth Day", width=3, column=3, body_row=2, body_rows=2)
    ref = Reference([Item("text", "Dependent 2 — day", location=loc)], [], "rules")
    grid = (
        '<table><tr><th rowspan="2">ID</th><th colspan="2">Birth</th></tr>'
        "<tr><th>Month</th><th>Day</th></tr><tr><td>A2</td><td></td><td>30</td></tr>"
        "<tr><td>A3</td><td>4</td><td></td></tr></table>"
    )
    assert score_forms(ref, grid).score == 1
    for wrong in (
        grid.replace("A3", "A2"),
        grid.replace("Birth", "Entry"),
        grid.replace("4</td><td>", "4</td><td>13"),
        grid + "\n" + grid.replace("4</td><td>", "4</td><td>9"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_shared_number_keeps_a_stack_of_marks_in_printed_order() -> None:
    loc = FieldLocation(anchor="Guardian", option="Mother", number="1", choices="Father Mother")
    ref = Reference([Item("box", "Mother", state=True, location=loc)], [], "rules")
    assert score_forms(ref, "Guardian\n[ ] [x] 1. Father Mother").score == 1
    for wrong in (
        "[x] [ ] 1. Father Mother",
        "[ ] [x] 1. Mother Father",
        "[x] 1. Father Mother",
        "[ ] [x] 2. Father Mother",
    ):
        assert score_forms(ref, "Guardian\n" + wrong).score < 1


def test_numbered_question_has_an_amount_beside_the_checkbox_answers() -> None:
    caption = "Is any balance outstanding?"
    ref = Reference([Item("text", "4a " + caption), Item("box", "No", state=True, ctx=caption)], [], "rules")
    form = "4 **a Is any balance outstanding?**: [___]\n[x] No\n[ ] Yes"
    assert score_forms(ref, form).score == 1
    for wrong in ("0", "24", ""):
        assert score_forms(ref, form.replace("[___]", wrong)).score < 1


def test_date_range_requires_its_own_six_slots() -> None:
    ref = Reference([Item("text", f"任期 {owner} {unit}") for owner in "自至" for unit in "年月日"], [], "rules")
    form = "任期： [___] 年 [___] 月 [___] 日至 [___] 年 [___] 月 [___] 日"
    assert score_forms(ref, form).score == 1
    for text, i in [("2026 年", 0), ("09 月", 1), ("12 日", 2)]:
        wrong = form.replace("[___] " + text[-1], text, 1)
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {i}
    assert score_forms(ref, form.replace("至 [___] 年", "至")).score < 1


def test_formula_and_printed_mask_do_not_supply_a_missing_amount() -> None:
    printed = "（A3）净收入=A1-A2=□□□.□□（元）"
    ref = Reference([Item("text", "净收入", "124.60")], [], "rules", page_text=printed)
    assert score_forms(ref, printed + " 124.60").score == 1
    for value in ("", "124.06", "[___]", "124.60 500"):
        assert score_forms(ref, printed + " " + value).score < 1


def test_repeated_transfer_code_does_not_replace_total_in_last_cell() -> None:
    ref = Reference([Item("text", "Total block K", "8,200")], [], "tree", page_text="Total block K K")
    form = '<table><tr><td colspan="3">Total block K K</td><td>8,200</td></tr></table>'
    assert score_forms(ref, form).score == 1
    assert score_forms(ref, form.replace("8,200", "8,100")).score < 1
    assert score_forms(ref, form + form.replace("8,200", "8,100")).score < 1


def test_trailing_code_needs_an_explicit_slot_and_rejects_a_second_amount() -> None:
    loc = FieldLocation(number="H19", after=True)
    ref = Reference([Item("text", "Payment amount H19", location=loc)], [], "rules")
    line = "Payment amount H19"
    assert score_forms(ref, line + " <empty>").score == 1
    assert score_forms(ref, line + " <empty> 31").score < 1
    assert score_forms(ref, line + " <empty>\n31").score < 1
    assert score_forms(ref, line + " <empty>\n" + line + " 31").score < 1
    assert score_forms(ref, line + " [___]").score == 1
    assert score_forms(ref, line).score < 1
    assert score_forms(ref, line + " [___]\n" + line + " 130").score < 1


def test_following_checkbox_does_not_hide_a_free_text_answer() -> None:
    items = [Item("text", "4 What is your status?", "Permanent resident"), Item("box", "Updated", state=True)]
    ref = Reference(items, [], "rules")
    line = "4 What is your status?: Permanent resident\n[x] Updated"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("Permanent resident", "Visitor")).score < 1


def test_collapsed_unrelated_column_keeps_complete_code_and_answer_pairs() -> None:
    items = [
        Item(
            "text",
            header,
            location=FieldLocation(row=code, header=header, width=7, column=col, body_row=1, body_rows=2),
        )
        for code, header, col in (("A01", "Type", 2), ("A01", "Item", 3), ("B01", "Value", 7))
    ]
    ref = Reference(items, [], "rules")
    line = "<tr><td>A01</td><td></td><td></td><td>C01</td><td>B01</td><td></td></tr>"
    grid = (
        '<table><tr><th colspan="2">Type</th><th>Item</th><th>Source</th><th colspan="2">Value</th></tr>'
        + line
        + line.replace("01", "02")
        + "</table>"
    )
    assert score_forms(ref, grid).score == 1
    for bad in (
        grid.replace("B01", "B02"),
        grid.replace("Item", "Other"),
        grid.replace("B01</td><td>", "B01</td><td>12"),
        grid.replace("A01</td><td></td><td>", "A01</td><td></td><td>X"),
        grid.replace("B01</td><td></td>", 'B01</td><td colspan="2"></td>'),
    ):
        assert score_forms(ref, bad).score < 1
