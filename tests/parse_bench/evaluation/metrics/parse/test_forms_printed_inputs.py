"""Printed row structure distinguishes explicit blanks from missing components."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    RefTable,
    forms_reference,
    score_forms,
)
from parse_bench.test_cases.parse_rule_schemas import ParseFormFieldRule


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


def test_transfer_codes_in_separate_cells_keep_their_own_totals() -> None:
    ref = Reference(
        [Item("text", "Total block K", "8,200"), Item("text", "Other credits (18)", "640")],
        [],
        "tree",
        page_text="Total block K  K\nOther credits  18",
    )

    def table(first: list[str], second: list[str]) -> str:
        def row(label: str, cells: list[str]) -> str:
            return f'<tr><td colspan="3">{label}</td>' + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"

        return "<table>" + row("Total block K", first) + row("Other credits", ["18", *second]) + "</table>"

    for first in (["K [___]", "8,200"], ["K", "8,200"], ["K 8,200"], ["![arrow] K", "8,200"]):
        assert score_forms(ref, table(first, ["640"])).score == 1
    assert score_forms(ref, table(["K", "640"], ["8,200"])).field_matches == {0: False, 1: False}
    assert score_forms(ref, table(["8,200", "100"], ["640"])).field_matches == {0: False, 1: True}
    for bad in ([""], ["645"], ["140", "640"], ["[___]", "640"]):
        assert score_forms(ref, table(["K 8,200"], bad)).field_matches == {0: True, 1: False}


def test_transfer_code_needs_one_row_and_cannot_supply_a_missing_amount() -> None:
    ref = Reference([Item("text", "Other credits (18)", "18")], [], "tree", page_text="Other credits  18")
    label = "<td>Other credits</td><td>18</td>"
    row = f"<tr>{label}<td>18</td></tr>"
    assert score_forms(ref, "<table>" + row + "</table>").score == 1
    for bad in (
        f"<tr>{label}</tr>",
        row + f"<tr>{label}<td>777</td></tr>",
        row + "<tr><td>Other credits</td><td>777</td></tr>",
    ):
        assert score_forms(ref, "<table>" + bad + "</table>").score < 1


def test_wide_transfer_code_footer_cannot_shift_or_supply_a_body_cell() -> None:
    ref = Reference(
        [
            Item("anchor", "Number (1)", table=0, col=0, role="caption"),
            Item("anchor", "Charge", table=0, col=1, role="caption"),
            Item("text", "Number (1)", "1", table=0, row=0, col=0, phrase=False),
            Item("text", "Charge", "245", table=0, row=0, col=1, phrase=False),
            Item("text", "Total block K", "245"),
        ],
        [RefTable(2, 1, [0, 1], [-1])],
        "tree",
        page_text="Number (1) Charge\nTotal block K  K",
    )
    table = (
        "<table><tr><th></th><th>Charge</th></tr><tr><td>1</td><td>245</td></tr>"
        "<tr><td>Total block K</td><td>K</td><td>245</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace(">1<", ">2<")).field_matches == {2: False, 3: True, 4: True}
    assert score_forms(ref, table.replace("245", "", 1)).field_matches == {2: True, 3: False, 4: True}
    shifted = table.replace("<th></th><th>Charge</th>", "<th>Charge</th><th></th>")
    assert score_forms(ref, shifted).field_matches == {2: False, 3: False, 4: True}


def test_printed_footnote_stays_on_the_caption_side_of_the_answer() -> None:
    ref = Reference([Item("text", "Registration code", "ZX74512", printed_value_prefix="❹")], [], "rules")

    for label in ("Registration code", "Registration code 4:", "Registration code ④", "Registration code<sup>4</sup>"):
        assert score_forms(ref, f"{label} ZX7/4512").score == 1
    for suffix in (": 4 ZX74512", " 4ZX74512", " 4: 4ZX74512", " 4: ZX74517", " 9: ZX74512", " ④"):
        assert score_forms(ref, "Registration code" + suffix).field_matches == {0: False}

    digits = Reference([Item("text", "Group number", "4 0 8 6", printed_value_prefix="❹")], [], "rules")
    assert score_forms(digits, "Group number 4 0 8 6").score == 1


def test_printed_footnote_does_not_hide_a_contradictory_copy() -> None:
    ref = Reference([Item("text", "Registration code", "Z X 7 4 5 1 2", printed_value_prefix="❹")], [], "rules")
    first = "Registration code ❹ ZX7/4512"
    second = "Registration code <sup>4</sup> Z X 7 / 4 5 1 2"
    assert score_forms(ref, first + "\n" + second).score == 1
    for wrong in (second.replace("Z X", "T X"), second.replace("5", "9")):
        for lines in ((first, wrong), (wrong, first)):
            assert score_forms(ref, "\n".join(lines)).field_matches == {0: False}


def test_character_boxes_cannot_borrow_a_second_row_or_cross_a_blank() -> None:
    def row(value: str) -> str:
        return "<tr>" + "".join(f"<td>{c}</td>" for c in value) + "</tr>"

    code = row("ZX7/4512")
    boxes = f"<table>{code}</table>"
    for value in ("ZX74512", "Z X 7 4 5 1 2"):
        ref = Reference([Item("text", "Document number", value)], [], "rules")
        assert score_forms(ref, "Document number\n" + boxes).score == 1
        for bad in (
            boxes.replace(">X<", ">T<"),
            boxes.replace(">5<", "><"),
            boxes.replace("</tr>", "<td>7</td></tr>"),
            "[___]\n" + boxes,
            "Other entry\n" + boxes,
            f"<table>{code}{row('AB9/7648')}</table>",
        ):
            assert score_forms(ref, "Document number\n" + bad).field_matches == {0: False}


def test_copies_of_a_boxed_number_compare_all_characters() -> None:
    ref = Reference([Item("text", "Document number", "ZX74512")], [], "rules")
    line = "<tr><td>Document number</td>" + "".join(f"<td>{c}</td>" for c in "ZX74512") + "</tr>"
    assert score_forms(ref, f"<table>{line}{line}</table>").score == 1
    for wrong, severity in ((">R<", "minor"), (">2<", "critical")):
        copy = line.replace(">X<", wrong)
        result = score_forms(ref, f"<table>{line}{copy}{copy}</table>")
        assert result.field_matches == {0: False}
        assert [e.cls for e in result.events if e.charged] == [severity]


def test_registration_copies_do_not_share_an_answer_across_lines() -> None:
    ref = Reference([Item("text", "Registration number", "ZX74512", printed_value_prefix="❹")], [], "rules")
    good = "Registration number\nZX74512"
    wrong_row = "".join(f"<td>{x}</td>" for x in "ZX7412")
    for wrong in (
        "Registration number AB69917",
        "Registration number 4: AB69917",
        "Registration number\nAB69917",
        f"Registration number\n<table><tr>{wrong_row}</tr></table>",
    ):
        for lines in ((good, wrong), (wrong, good), (good, wrong, good)):
            assert score_forms(ref, "\n".join(lines)).field_matches == {0: False}


def test_repeated_code_caption_cannot_claim_a_neighboring_table_cell() -> None:
    ref = Reference([Item("text", "Account number", "AB301")], [], "rules")
    header = "<table><tr><th>Account number</th><th></th><th>FW362</th></tr></table>"
    assert score_forms(ref, "Account number: AB301\n" + header).score == 1
    assert score_forms(ref, "Account number: FW362\n" + header.replace("FW362", "AB301")).score < 1


def test_second_printed_recipient_neither_overrides_nor_repairs_the_first() -> None:
    ref = Reference(
        [Item("text", "Postal code", "AB123")],
        [],
        "rules",
        page_text="First recipient\nPostal code\nSecond recipient\nPostal code",
    )
    first = "# First recipient\nPostal code\nA B 1 2 3\n"
    second = "# Second recipient\nPostal code\n<table><tr>"
    other = "".join(f"<td>{x}</td>" for x in "ZX369") + "</tr></table>"
    assert score_forms(ref, first + second + other).score == 1
    for wrong in ("ZX369", "ZB123"):
        assert score_forms(ref, f"Postal code: {wrong}\nPostal code: AB123").score < 1
    assert score_forms(ref, first + second + other + "\nPostal code: ZX369").score < 1


def test_only_declared_integer_boxes_tolerate_padding_within_the_mask() -> None:
    data = {"type": "form_field", "label": "Gross pay", "value": "126"}
    rule = ParseFormFieldRule.model_validate({**data, "integer_boxes": 6})
    ref = forms_reference({}, [rule])
    code = forms_reference({}, [data])
    assert ref and code
    for value in ("000126", "£0126.00", "£000126 · 00", "£ .00** 000126"):
        assert score_forms(ref, f"Gross pay: {value}").score == 1
    assert score_forms(code, "Gross pay: 000126").field_matches == {0: False}
    for bad in (
        "0000126",
        "000127",
        "000000",
        "−£000126.00",
        "(£000126.00)",
        "£000126.01",
        "0.000126",
        "000126%",
        "126%",
        "(126)",
        "£126.00-",
        "000126 80",
    ):
        assert score_forms(ref, f"Gross pay: {bad}").field_matches == {0: False}
    # A second amount is still extra content with either spelling.
    assert score_forms(ref, "Gross pay: 000126 80").score == score_forms(ref, "Gross pay: 126 80").score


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
