"""Printed field codes and line numbers flanking a single inline amount."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


@pytest.mark.parametrize(
    ("label", "row"),
    [
        ("12345 (6) Tax due", "Tax due **12345** + 312.40 **•6**"),
        ("12345 (6) Tax due", "6 Tax due **12345** + 312.40"),
        ("12345 Tax due", "Tax due 12345 312.40"),
        ("6 Tax due", "Tax due = 312.40 6"),
    ],
)
def test_inline_amount_keeps_the_sign_and_rejects_conflicting_copies(label: str, row: str) -> None:
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    assert score_forms(ref, row).score == 1
    assert score_forms(ref, row.replace("312.40", "-312.40")).score < 1
    assert score_forms(ref, row.replace("312.40", "[___]")).score < 1
    assert score_forms(ref, row + "\n" + row.replace("312.40", "78")).score < 1
    assert score_forms(ref, row + f"\n{label}: 500.00").score < 1


def test_blank_requires_its_own_code_line_number_and_marker() -> None:
    rule = {"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": None}
    ref = reference_from_rules([rule])
    assert ref
    assert score_forms(ref, "☐\nTax due 12345 + [___] 6").score == 1
    for wrong in ("12346 [___] 6", "12345 [___] 7", "12345 6", "12345 740.50 6", "12345 [___] 740.50 6"):
        assert score_forms(ref, f"Tax due {wrong}").score < 1


@pytest.mark.parametrize("amount", ["0.00", "0,00", "0.0", "0 , 00", "0. 00"])
def test_explicit_zero_cannot_trade_places_with_a_blank_cents_box(amount: str) -> None:
    zero = reference_from_rules([{"type": "form_field", "label": "Balance", "value_type": "text", "value": amount}])
    empty = reference_from_rules([{"type": "form_field", "label": "Balance", "value_type": "text", "value": None}])
    assert zero and empty
    assert score_forms(zero, "Balance: 0").score == 1
    assert score_forms(zero, f"Balance: {amount}").score == 1
    assert score_forms(empty, "Balance: [___] 00").score == 1
    assert score_forms(zero, "Balance: [___]").score < 1
    assert score_forms(empty, f"Balance: {amount}").score < 1


def test_zero_padded_prefix_cannot_be_omitted_as_printed_cents() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Parcel prefix", "value_type": "text", "value": "000"}])
    assert ref
    assert score_forms(ref, "Parcel prefix: 000").score == 1
    assert score_forms(ref, "Parcel prefix: 0 0 0").score == 1
    assert score_forms(ref, "Parcel prefix: [___]").score < 1
    assert score_forms(ref, "Parcel prefix: 00").score < 1


def test_next_record_caption_bounds_a_digit_box_prefix_on_a_sparse_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [("Parcel prefix", "000"), ("Parcel prefix", None), ("Section", None)]
        ]
    )
    assert ref
    boxes = r"$ \underline{0} $ $ \underline{0} $ $ \underline{0} $"
    for digits, valid in (
        ("0 0 0", True),
        (boxes, True),
        ("0 0", False),
        ("0 0 3", False),
        ("0 0 0 1", False),
        ("[___]", False),
    ):
        row = f"Parcel prefix: {digits} Section: L J\nParcel prefix: [___] Section: [___]"
        assert (score_forms(ref, row).score == 1) == valid
    assert score_forms(ref, "Parcel prefix: 000 Other: 34\nParcel prefix: [___] Section: [___]").score < 1


@pytest.mark.parametrize(
    "cells",
    [
        '<td colspan="2">Tax due</td><td>12345</td><td>=</td><td>312.40</td>',
        "<td>Tax due</td><td></td><td>12345 = 312.40</td>",
        "<td>Tax due 12345 = 312.40</td>",
    ],
)
def test_split_amount_row_requires_its_own_code_line_and_single_value(cells: str) -> None:
    label = "12345 (6) Add lines 3 to 5. Tax due"
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    row = f"<tr><td>Add lines 3 to 5.</td>{cells}<td>• 6</td></tr>"
    grid = f"<table>{row}</table>"
    assert score_forms(ref, grid).score == 1
    for wrong in (
        grid.replace("312.40", "-312.40"),
        grid.replace("312.40", "312.40 1.00"),
        grid.replace("312.40", ""),
        grid.replace("12345", "12346"),
        grid.replace("• 6", "• 7"),
        grid.replace("Tax due", "Tax paid"),
        grid.replace("</table>", row.replace("312.40", "58.50") + "</table>"),
        grid + "\nAdd lines 3 to 5. Tax due 12345 = 58.50 6",
    ):
        assert score_forms(ref, wrong).score < 1, wrong


def test_detached_calculation_needs_complete_title_code_and_line() -> None:
    label = "12345 (6) Add lines 3 to 5. Tax due"
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    for line in (
        "Tax due 12345 = 312.40 6",
        "<table><tr><td>Tax due</td><td>12345 = 312.40</td><td>6</td></tr></table>",
    ):
        assert score_forms(ref, line).score == 1
        for wrong in ("Tax paid", "Tax outstanding"):
            assert score_forms(ref, line.replace("Tax due", wrong)).score < 1
        assert score_forms(ref, line.replace("312.40", "312.41")).score < 1
        assert score_forms(ref, line.replace("12345", "12344")).score < 1
        assert score_forms(ref, line.replace("6", "7")).score < 1
        assert score_forms(ref, line + "\nAdd lines 3 to 5. Tax due 12345 = 100.00 6").score < 1


def test_repeated_printed_cents_can_precede_one_whole_amount_only() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference

    rules = [{"type": "form_field", "label": "15 Trading income", "value_type": "text", "value": "3125"}]
    meta = {"printed_text": "15 Trading income £ • 0 0\n16 Expenses £ • 0 0"}
    ref = forms_reference(meta, rules)
    assert ref
    output = "15 Trading income £ .00 3125\n16 Expenses £ .00 [___]"
    assert score_forms(ref, output).score == 1
    for wrong in ("", "318", "-3125", "3125 .00", "3125 3125", "3125.09", "3125 0"):
        assert score_forms(ref, output.replace("3125", wrong)).score < 1
    assert score_forms(ref, output.replace(".00 3125", ".17 3125")).score < 1
    assert score_forms(ref, output + "\n15 Trading income £ .00 510").score < 1
    no_mask = forms_reference({}, rules)
    assert no_mask
    assert score_forms(no_mask, output).score < 1


def test_boxed_amount_with_spaced_cents_keeps_first_digit() -> None:
    def score(value: str, amount: str) -> float:
        ref = reference_from_rules([{"type": "form_field", "label": "Income", "value_type": "text", "value": value}])
        assert ref
        return score_forms(ref, "Income: £ " + amount).score

    assert score("4826", "4 8 2 6 · 0 0") == 1
    assert score("826", "4 8 2 6 · 0 0") < 1
    assert score("4826", "4 8 2 6 · 0 1") < 1


def test_printed_code_can_precede_a_colon_but_cannot_replace_the_answer() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "Start",
                "value_type": "text",
                "value": "03092016",
                "printed_value_prefix": "4.4",
            }
        ]
    )
    assert ref
    assert score_forms(ref, "Start: 4.4: 03/09/2016").score == 1
    for wrong in ("4.4:", "4.4: 03/09/2017", "4.3: 03/09/2016"):
        assert score_forms(ref, "Start: " + wrong).score < 1


def test_dotted_code_before_the_caption_preserves_contradictions() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Registration number 6.10", "value_type": "text", "value": "ABC"}]
    )
    assert ref
    line = "6.10 Registration number: ABC"
    assert score_forms(ref, line).score == 1
    for wrong in (line.replace("6.10", "6.11"), line.replace("ABC", "BAD"), line + "\n" + line.replace("ABC", "BAD")):
        assert score_forms(ref, wrong).score < 1


def test_boxed_currency_preserves_leading_digit_and_sign() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "15 Trading income", "value_type": "text", "value": "3125"}]
    )
    assert ref
    for boxes in ("[3][1][2][5] • 0 0", "[  ] [3] [1] [2] [5] • [0] [0]"):
        md = "15 Trading income £ " + boxes
        assert score_forms(ref, md).score == 1
        for wrong in ("-" + boxes, "[7]" + boxes, boxes.replace("0", "1"), boxes.replace("5", "9"), boxes + " 9"):
            assert score_forms(ref, "15 Trading income £ " + wrong).score < 1, wrong


def test_dotted_calculation_requires_complete_formula_and_id_before_the_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "5.6 Boxes 5.2 to 5.4", "value_type": "text", "value": "120"}]
    )
    assert ref
    row = "<tr><td>Boxes 5.2 to 5.4</td><td>5.6</td><td>£ 120</td></tr>"
    md = "<table>" + row + "</table>"
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("120", "-120"),
        md.replace("5.6", "5.5"),
        md.replace("5.4", "5.3"),
        md.replace("120", "120 7"),
        md.replace(row, row + row.replace("120", "500")),
    ):
        assert score_forms(ref, wrong).score < 1, wrong


def test_joint_heading_amount_cannot_consume_the_second_named_amount() -> None:
    heading = "2.3 Enter opening and closing balance for this year"
    suffix = "balance for this year"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [heading, f"opening {suffix}"], "value_type": "text", "value": "3,250"},
            {"type": "form_field", "label": f"closing {suffix}", "value_type": "text", "value": "2,100"},
        ]
    )
    assert ref
    text = f"{heading} £ 3,250\nclosing {suffix} £ 2,100"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("3,250", "2,100")).score < 1
    assert score_forms(ref, text.replace("2,100", "3,250")).score < 1
    assert score_forms(ref, text + "\n£ 5,400").score < 1
    assert score_forms(ref, text + f"\nclosing {suffix} £ 5,400").score < 1


def test_split_currency_frames_require_both_printed_masks_and_one_amount() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference

    rules = [{"type": "form_field", "label": "7 Net sale proceeds", "value_type": "text", "value": "3972"}]
    meta = {"printed_text": "7 Net sale proceeds £ • 0 0\n£ • 0 0\n8 Dividend income"}
    ref = forms_reference(meta, rules)
    assert ref
    output = "7\nNet sale proceeds\n£\n. 00\n£ 3972 . 00\n8\nDividend income"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("£ 3972", "£\n3972")).score == 1
    for bad in ("-3972", "397", "", "3972 0", "3972 3972", "3972 . 01"):
        assert score_forms(ref, output.replace("3972", bad)).score < 1
    for wrong in (
        output.replace(". 00", ". 02", 1),
        output.replace("3972 . 00", "3972 . 01"),
        output.replace("3972 . 00", "3972 . 00\n£ 831 . 00"),
        output + "\n7 Net sale proceeds £ 9812 . 00",
    ):
        assert score_forms(ref, wrong).score < 1
    plain = forms_reference({}, rules)
    assert plain and score_forms(plain, output).score < 1


def test_detached_formula_requires_one_complete_box_and_one_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "5.6 Boxes 5.2 to 5.4", "value_type": "text", "value": "120"}]
    )
    assert ref
    for md in (
        "Boxes 5.2 to 5.4\n**5.6** £ 120",
        "Boxes 5.2 to 5.4\n<table><tr><td>5.6</td><td>£</td><td>120</td></tr></table>",
        "<table><tr><td>5.6</td><td>Boxes 5.2 to 5.4 total</td><td>£ 120</td></tr></table>",
    ):
        assert score_forms(ref, md).score == 1
        for wrong in (md.replace("120", "-120"), md.replace("5.6", "5.5"), md + "\n5.6 £ 99"):
            assert score_forms(ref, wrong).score < 1


def test_paired_dates_exclude_only_their_own_printed_codes() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": name, "value_type": "text", "value": date, "printed_value_prefix": code}
            for name, code, date in (("Start", "5.2", "07 04 2023"), ("End", "5.3", "06 04 2024"))
        ]
    )
    assert ref
    text = "Start 5.2 07 / 04 / 2023  End 5.3 06 / 04 / 2024"
    assert score_forms(ref, text).score == 1
    for wrong in (text.replace("07", "08"), text.replace("5.3", "5.4"), text + "\nStart 5.2 07/03/2024"):
        assert score_forms(ref, wrong).score < 1


def test_paired_numbered_captions_bind_both_amounts_and_keep_their_own_blank_masks() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "5 Benefit from meals", "value": ""},
            {"type": "form_field", "label": "8 Benefit from transport", "value": ""},
        ]
    )
    assert ref
    ref.page_text = "5  Benefit from meals  8  Benefit from transport\n£  •  0  0  £  •  0  0"
    labels = "5\nBenefit from meals\n8\nBenefit from transport\n"
    blank = "£\n. 00\n"

    def charged(slots: str) -> set[int]:
        return {e.item for e in score_forms(ref, labels + slots).events if e.charged}

    assert not charged(blank * 2)
    assert charged("£\n34 . 00\n" + blank) == {0}
    assert charged(blank + "£\n34 . 00\n") == {1}
    assert charged(blank + "£\n. 09\n") == {1}
    assert charged(blank)
    assert charged(blank * 2 + "77")
    assert charged(blank * 2 + "8 Benefit from transport £120.00")


def test_stacked_calculation_needs_the_title_and_both_printed_ids() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "12345 (6) Add lines 3 to 5. Tax due",
                "value_type": "text",
                "value": "312.40",
            }
        ]
    )
    assert ref
    lines = "Add lines 3 to 5.\n\nTax due\n\n12345\n\n=\n\n312.40\n\n6"
    assert score_forms(ref, lines).score == 1
    for bad in (
        lines.replace("312.40", "78.10"),
        lines.replace("12345", "54321"),
        lines.replace("Tax due", "Other"),
        lines[:-1] + "7",
        lines + "\n12345 = 87.00",
    ):
        assert score_forms(ref, bad).score < 1


def test_repeated_full_table_amount_must_agree_in_both_copies() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": "312.40"}]
    )
    assert ref
    grid = "<table><tr><td>Tax due</td><td>12345</td><td>312.40</td><td>6</td></tr></table>"
    for separator in ("\n## Copy\n", "\n\n"):
        assert score_forms(ref, grid + separator + grid).score == 1
        for wrong in ("78.10", "-312.40", "[___]", ""):
            other = grid.replace("312.40", wrong)
            assert score_forms(ref, grid + separator + other).score < 1
            assert score_forms(ref, other + separator + grid).score < 1
        assert score_forms(ref, grid + separator + grid.replace("12345", "54321")).score < 1
    row = grid.removeprefix("<table>").removesuffix("</table>")
    assert score_forms(ref, "<table>" + row + row + "</table>").score < 1


def test_total_with_a_blank_margin_still_requires_its_own_caption_and_code() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "12345 (6) Add lines 1 to 5. Tax due",
                "value_type": "text",
                "value": "312.40",
            }
        ]
    )
    assert ref
    table = "| Add lines 1 to 5. | Tax due | 12345 | = 312.40 | |\n| Amount from line 12345 | | | 312.40 | 7 |"
    assert score_forms(ref, table).score == 1
    for bad in (
        table.replace("= 312.40", "= 47.20"),
        table.replace("Tax due", "Sales"),
        table.replace("12345", "54321", 1),
        table.replace("312.40 | |", "312.40 | 8 |"),
        table.replace("= 312.40", "= 312.40 77.00"),
    ):
        assert score_forms(ref, bad).score < 1


def test_printed_zero_in_a_repeated_code_instruction_is_not_an_entered_zero() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": "0.00"}]
    )
    assert ref
    instruction = 'If none, enter "0" on line 12345'
    ref.page_text = "Tax due:\n" + instruction + ". 12345 - •6"
    for line in (
        instruction + ". 12345 6:**\n- : 0.00",
        f"• 6 12345 {instruction}: 0.00",
        instruction + ". [12345] (•6)**: − 0.00",
        f"[12345] {instruction}.**: 0.00",
    ):
        md = "**Tax due:**\n" + line
        assert score_forms(ref, md).score == 1
        for wrong in (
            md.replace("0.00", ""),
            md.replace("0.00", "12.00"),
            md.replace("0.00", "0.00 2.00"),
            md.replace("0.00", "0.00\n- : 7.00"),
            md + "\n" + line.replace("0.00", "8.00"),
        ):
            assert score_forms(ref, wrong).score < 1


def test_corrupting_a_copy_cannot_clear_a_conflicting_margin_number() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": "312.40"}]
    )
    assert ref
    good = "<table><tr><td>Tax due</td><td>12345 + 312.40</td><td></td><td>6</td></tr></table>"
    wrong = good.replace(">6<", ">5<")
    score = score_forms(ref, wrong + good).score
    assert score < score_forms(ref, good + good).score
    for damaged in (good.replace("312.40", ""), good.replace("12345", "55228")):
        assert score_forms(ref, wrong + damaged).score <= score
        assert score_forms(ref, damaged + wrong).score <= score


def test_carry_forward_uses_its_own_amount_after_the_referenced_code() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}
            for label in ("12345 (6) Tax due", "7 Amount from line 12345")
        ]
    )
    assert ref
    table = "| Tax due | 12345 | 312.40 | 6 |\n| Amount from line 12345 | | 312.40 | 7 |"
    assert score_forms(ref, table).score == 1
    other = table.replace(" | 312.40 | 7 |", " | 92.15 | 7 |")
    assert [(e.item, e.kind, e.got) for e in score_forms(ref, other).events if e.charged] == [
        (1, "wrong value", "92.15")
    ]
    for invalid in (table.replace("line 12345", "line 54321"), table.replace("312.40 | 7", " | 7")):
        assert [e.item for e in score_forms(ref, invalid).events if e.charged] == [1]


def test_list_then_figure_table_agree_on_exact_caption_and_amount() -> None:
    rule = {"type": "form_field", "label": "9 Benefit from travel", "value": "2041"}
    ref = reference_from_rules([rule])
    assert ref
    lines = "9. **Benefit from travel**\n    £2,041.00\n"
    table = "\n| Field | Description | Amount (£) |\n|---|---|---|\n| 9 | Benefit from travel | 2,041.00 |"
    assert score_forms(ref, lines + table).score == 1
    for wrong in ("2,040.00", "2,041.01", "-2,041.00", "[___]", "", "2,041.00 £2,041.00"):
        assert score_forms(ref, lines.replace("2,041.00", wrong) + table).score < 1
        assert score_forms(ref, lines + table.replace("2,041.00", wrong)).score < 1
    assert score_forms(ref, lines + lines + table).score < 1
    assert score_forms(ref, lines + "£2,040.00\n" + table).score < 1
    assert score_forms(ref, lines + table.replace("£", "$")).score < 1


def test_math_diamond_is_not_a_written_answer_to_an_amount_prompt() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Income threshold", "value_type": "text", "value": "0.00"}]
    )
    assert ref
    for glyph in ("◇", r"$\diamond$"):
        result = score_forms(ref, "Income threshold: " + glyph)
        assert [event.kind for event in result.events if event.charged] == ["value lost"]
        assert score_forms(ref, "Income threshold: " + glyph + " 0.00").score == 1.0
        assert any(e.kind == "wrong value" for e in score_forms(ref, "Income threshold: " + glyph + " 4.00").events)


def test_instruction_and_result_in_one_row_do_not_count_as_two_copies() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": "0.00"}]
    )
    assert ref
    table = (
        '<table><tr><td>Tax due: If exempt, enter "0" on line 12345.</td>'
        "<td>12345</td><td>– 0.00</td><td>•6</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    for bad in (
        table.replace("0.00", ""),
        table.replace("0.00", "1.25"),
        table.replace(">12345<", ">12346<"),
        table.replace("•6", "•7"),
        table + table.replace("0.00", "9.45"),
    ):
        assert score_forms(ref, bad).score < 1


def test_bold_right_margin_still_binds_the_carry_forward_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "24 Amount from line 4500", "value_type": "text", "value": "51.20"}]
    )
    assert ref
    table = "| Amount from line 4500 | | 51.20 | **24** |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("**24**", "**•24**")).score == 1
    for value, wrong in (("4500", "4501"), ("24", "26"), ("51.20", "51.22"), ("51.20", "")):
        assert score_forms(ref, table.replace(value, wrong)).score < 1


def test_parenthesized_formula_leader_preserves_signed_amount_and_requires_copies_to_agree() -> None:
    title = "Balance (amount 2 minus line 4321)"
    ref = reference_from_rules([{"type": "form_field", "label": f"3 {title}", "value_type": "text", "value": "176.32"}])
    assert ref
    table = f"| {title} | | 176.32 | 3 |"
    inline = f"{title} . . . . . 176.32 **3**"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table + "\n\n" + inline).score == 1
    for a, b in (("176.32", "-176.32"), ("176.32", ""), ("4321", "8765"), ("176.32", "176.32 22.00"), ("3 |", "4 |")):
        wrong = table.replace(a, b)
        assert score_forms(ref, wrong).score < 1
        assert score_forms(ref, wrong + "\n\n" + inline).score < 1


def test_margin_number_after_an_empty_amount_cell_is_not_an_answer() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": None}]
    )
    assert ref
    slot = '<td colspan="3"></td>'
    row = f"<tr><td>Tax due</td><td>12345</td><td>+</td>{slot}<td>•6</td></tr>"

    def score(rows: str) -> float:
        return score_forms(ref, f"<table>{rows}</table>").score

    assert score(row) == score(row.replace("<td>+</td>", "")) == 1
    filled = row.replace(slot, "<td>0.00</td>")
    for wrong in (
        filled,
        row + filled,
        row.replace("•6", "•7"),
        row.replace(slot, ""),
        row.replace(slot, "<td>6</td>"),
        row.replace("12345", "12346"),
    ):
        assert score(wrong) < 1


def test_amount_digits_cannot_complete_a_different_dotted_field_code() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "3.113 Capital introduced", "value": "7,200"},
            {"type": "form_field", "label": "3.114 Drawings", "value": "86,298"},
        ]
    )
    assert ref
    ref.page_text = "Capital introduced  3.113  £\nDrawings  3.114  £"
    output = "# Capital introduced\n# Drawings\n3.113 £ 7,200\n3.114 £ 86,298\nboxes 3.106 to 3.108\n**3.109** £ 35,114"
    assert score_forms(ref, output).score == 1
    for wrong in (
        output.replace("86,298", "92,310"),
        output.replace("3.114 £ 86,298", ""),
        output.replace("3.114", "3.113"),
        output + "\n3.114 £ 120",
        output + "\nDrawings 3.114: £ 120",
    ):
        assert score_forms(ref, wrong).score < 1


def test_unanswered_column_pair_cannot_borrow_the_next_amount_masks() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "58 - Nature of Employment — " + u, "value": ""}
            for u in ("Self", "Spouse or Civil Partner")
        ]
    )
    assert ref
    ref.page_text = "58 - Deductions\nNature of Employment\nPlease insert T in the box for this allowance"
    output = (
        "**58 - Deductions**\nNature of Employment\nPlease insert ☒ in the box for this allowance [ ]\n"
        "Claimed: Self , .00 | Spouse or Civil Partner , .00"
    )
    for changed in (output, output.replace("Employment", "Employment:"), output.replace(", .00", "125.00", 1)):
        assert [e.kind for e in score_forms(ref, changed).events if e.charged] == ["empty field omitted"] * 2


def test_conflicting_duplicate_line_cannot_turn_other_codes_into_answers() -> None:
    entries = [
        ("Staff expenses", "13010", "23.50"),
        ("Property expenses", "13110", "55.88"),
        ("Vehicle expenses", "13120", "78.29"),
    ]
    ref = reference_from_rules(
        [{"type": "form_field", "label": label, "value_type": "text", "value": amt} for label, _, amt in entries]
    )
    assert ref
    first, middle, last = [
        f"<tr><td>{label}</td><td>{code}</td><td>+</td><td>{amt}</td></tr>" for label, code, amt in entries
    ]
    conflict = middle.replace("55.88", "3.45")

    def charged(rows: str) -> set[int]:
        return {e.item for e in score_forms(ref, f"<table>{rows}</table>").events if e.charged}

    for copies in (middle + conflict, conflict + middle):
        assert charged(first + copies + last) == {1}
        assert charged(first + copies + last.replace("78.29", "1.12")) == {1, 2}


def test_boxed_amount_after_a_numbered_caption_keeps_the_first_digit_and_the_decimal() -> None:
    def grade(expected: str, amount: str) -> float:
        ref = reference_from_rules(
            [{"type": "form_field", "label": "7 Total costs (lines 2 to 6)", "value_type": "text", "value": expected}]
        )
        assert ref
        return score_forms(ref, f"| 7 Total costs (lines 2 to 6) £ {amount} |").score

    for marker in ("", "[___]", '<input type="text" size="1"/>'):
        value = f"{marker} 1 {marker} 7 · {marker} 0 {marker} 0"
        assert grade("17", value) == 1
        assert grade("-17", "− " + value) == 1
        for wrong in ("7", "-17", "1700", "171"):
            assert grade(wrong, value) < 1
        assert grade("17", value.replace("7", "8")) < 1
        assert grade("17", "− " + value) < 1
        fraction = f"{marker} 1 {marker} 7 · {marker} 3 {marker} 6"
        assert grade("17.36", fraction) == 1
        assert grade("1736", fraction) < 1
        assert grade("17.36", fraction.replace("3", "7")) < 1
    table = "<table><tr>\n<td>7 Total costs (lines 2 to 6)<br/>£ [  ] [1] [7] • [0] [0]</td>\n </tr></table>"
    ref = reference_from_rules(
        [{"type": "form_field", "label": "7 Total costs (lines 2 to 6)", "value_type": "text", "value": "17"}]
    )
    assert ref
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("[1]", "[2]")).score < 1


def test_leading_currency_padding_cannot_hide_a_missing_digit_in_the_amount() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Fee", "value_type": "text", "value": "12"}])
    assert ref
    assert score_forms(ref, "Fee: £ [___] [1] [2] . [0] [0]").score == 1
    # An outline may precede every printed symbol, including the decimal point.
    marked = "Fee: £ [___] 1 [___] 2 [___] · [___] 0 [___] 0"
    assert score_forms(ref, marked).score == 1
    for wrong in (marked.replace("2", "3"), marked.replace("·", "[___] ·"), marked.replace("2", "")):
        assert score_forms(ref, wrong).score < 1
    for amount in ("[1] [___] [2] . [0] [0]", "[1] [2] . [0] <empty> [0]", "[1] [2] . [0] [0] [___]"):
        result = score_forms(ref, "Fee: £ " + amount)
        assert result.score < 1 and result.field_accuracy == 0
