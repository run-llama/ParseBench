"""Printed guidance can survive even when column and list markers disappear."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_information_symbol_before_exact_footer_cannot_erase_two_currency_frames() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": k, "value": ""} for k in ("3 Pension contributions", "6 Living costs")]
    )
    assert ref
    note = "Please see the attached guidance for more details."
    ref.page_text = "3 Pension contributions 6 Living costs\n£ • 0 0 £ • 0 0\n" + note
    text = "3\nPension contributions\n6\nLiving costs\n£\n.00\n£\n.00\ni\n" + note
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace(".00", "32.00", 1)).score < 1
    assert score_forms(ref, text.replace("\ni\n", "\n52\ni\n")).score < 1
    assert score_forms(ref, text.replace("£\n.00\ni", "i")).score < 1


def test_merged_caption_quoted_in_its_own_instruction_keeps_the_blank_row_below_it() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Address for delivery", "value": ""}])
    assert ref
    first = "The new rule 48 requires each applicant to give us an"
    last = "address for delivery in this region and to promptly report any changes to the office."
    ref.page_text = f"Address for delivery  Mailing address\n{first}  (if different from address for delivery)\n{last}"
    row = f'<table><tr><td colspan="2">Address for delivery<br>{first} {last}</td></tr>'
    entry = "<tr><td></td><td></td></tr></table>"
    assert score_forms(ref, row + entry).score == 1
    assert score_forms(ref, row.replace("<br>", "<br>53 Oak St ") + entry).score < 1
    assert score_forms(ref, row.replace("</td>", " 45</td>") + entry).score < 1
    assert score_forms(ref, row + entry.replace("<td>", "<td>53 Oak St", 1)).score < 1


def test_missing_dotted_id_needs_the_owner_heading_and_both_numbered_boundaries() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [owner, label], "value": value}
            for owner, code in [("First location", ""), ("Second location", "51910")]
            for label, value in [("4.b. Region", ""), ("4.c. Area number", code), ("4.d. Country", "")]
        ]
    )
    assert ref
    first = "## First location\n4.b. Region\n4.c. Area number\n4.d. Country\n"
    second = "## Second location\n4.b. Region\nArea number\n51910\n4.d. Country"
    assert score_forms(ref, first + second).score == 1
    for bad in (
        second.replace("51910", "51911"),
        second.replace("Area number\n51910", "51910\nArea number\n51911"),
        second.replace("51910", ""),
        second.replace("Area number", "4.f. Area number"),
        second.replace("Second location", "First location"),
        second.replace("4.d.", "4.e."),
        second.replace("51910", "51910\nArea number\n12345"),
    ):
        assert score_forms(ref, first + bad).score < 1
