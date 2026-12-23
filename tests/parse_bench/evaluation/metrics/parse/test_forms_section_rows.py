"""Labeled dates and repeated slots below spanning headings."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_section_rows_preserve_column_order_and_reject_missing_or_repeated_rows() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"Annual payments received from third parties (row {r}) — {header}",
                "value_type": "text",
                "value": val,
            }
            for r, pair in enumerate([("DEU", "310"), (None, None)], 1)
            for header, val in zip(("A Country", "B Amount"), pair, strict=True)
        ]
    )
    assert ref
    first = "<tr><td>£ 310</td><td>DEU</td></tr>"
    blank = "<tr><td>£ [___]</td><td></td></tr>"
    table = (
        "<table><tr><th>B Amount</th><th>A Country</th></tr>"
        f'<tr><td colspan="2">Annual payments received from third parties</td></tr>{first}{blank}</table>'
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace(first + blank, blank + first)).score < 1
    assert score_forms(ref, table.replace(blank, "")).score < 1
    assert score_forms(ref, table.replace("<td></td>", "<td>ITA</td>")).score < 1
    assert score_forms(ref, table + table).score < 1
    # Ragged digit strips can expand one field into several physical cells.
    # The section caption remains present even when row ordinals cannot bind.
    strip = "<tr><td>3</td><td>1</td><td>0</td></tr>"
    ragged = score_forms(ref, table.replace(blank, strip + blank))
    assert 0 < ragged.coverage and ragged.score < 1


def test_labeled_date_parts_reject_swapped_digits_and_repeated_sections() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "3. First visit", "value_type": "text", "value": "05/09/2019"},
            {"type": "form_field", "label": "4. First visit (MM)", "value_type": "text", "value": None},
        ]
    )
    assert ref
    md = "3. First visit DD 05 / MM 09 / YYYY 2019\n4. Visits\nFirst visit DD [___] / MM [___] / YYYY [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("05 / MM 09", "09 / MM 05")).score < 1
    assert score_forms(ref, md.replace("MM [___]", "MM 07")).score < 1
    assert score_forms(ref, md.replace("MM [___] / ", "")).score < 1
    assert score_forms(ref, md + "\nFirst visit DD [___] / MM 11 / YYYY [___]").score < 1


def test_same_yes_no_pair_under_two_owners_cannot_exchange_marks() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"5. Personal status — {name}: {option}",
                "value_type": "checkbox",
                "value": name == "Owner" and option == "No",
            }
            for name in ("Owner", "Partner")
            for option in ("Yes", "No")
        ]
    )
    assert ref
    md = "| Reason | Partner | Owner |\n| 5. Personal status | Yes [ ] No [ ] | Yes [ ] No [x] |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Partner | Owner", "Owner | Partner")).score < 1
    assert score_forms(ref, md.replace("Yes [ ] No [x]", "Yes [x] No [ ]")).score < 1


def test_followup_box_ignores_the_instruction_mark_and_requires_its_letter() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "7. (c) For a return trip put ☒ in the box",
                "value_type": "checkbox",
                "value": False,
            }
        ]
    )
    assert ref
    md = "7. Select an option\n(c) Driver [x]\nFor a return trip put ☒ in the box [ ]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, md.removesuffix(" [ ]")).score < 1
    assert score_forms(ref, md.replace("(c)", "(e)")).score < 1
    assert score_forms(ref, md + "\n(c) Driver [x]\nFor a return trip put ☒ in the box [x]").score < 1
