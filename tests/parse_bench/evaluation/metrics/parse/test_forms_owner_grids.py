"""Resolve answers inside grids where one axis names a person."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_record_number_owns_date_and_place_in_a_combined_column() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"Member {n} — {label}",
                "value_type": "checkbox" if isinstance(value, bool) else "text",
                "value": value,
            }
            for n, values in enumerate([("One", "07062001", "York", False), ("Two", "04122010", "Bath", True)], 1)
            for label, value in zip(("Name", "Date of birth", "Place of birth", "Member abroad"), values, strict=True)
        ]
    )
    assert ref
    md = (
        "| Name | Date and place of birth | Member abroad |\n"
        "| One | 07062001 York | [ ] |\n"
        "| Two | 04122010 Bath | [x] |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("York", "Bath")).score < 1
    assert score_forms(ref, md.replace("07062001", "04122010")).score < 1
    assert score_forms(ref, md.replace("[x]", "[ ]")).score < 1
    assert score_forms(ref, md + "\n\n" + md).score < 1


def test_numbered_rows_keep_each_option_with_the_person_in_its_column() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{n} {label} ({owner}) — {option}",
                "value_type": "checkbox",
                "value": state == (option == "yes"),
            }
            for n, label, states in [(5, "Home owner", (True, False)), (6, "Lives abroad", (False, True))]
            for owner, state in zip(("Applicant", "Partner"), states, strict=True)
            for option in ("yes", "no")
        ]
    )
    assert ref
    md = (
        "| | Applicant | Partner |\n"
        "| 5 Home owner | [x] yes [ ] no | [ ] yes [x] no |\n"
        "| 6 Housing | | |\n"
        "| Lives abroad | [ ] yes [x] no | [x] yes [ ] no |"
    )
    assert score_forms(ref, md).score == 1
    reversed_marks = md.replace("[x] yes [ ] no", "yes [x] no [ ]").replace("[ ] yes [x] no", "yes [ ] no [x]")
    assert score_forms(ref, reversed_marks).score == 1
    assert score_forms(ref, md.replace("Applicant | Partner", "Partner | Applicant")).score < 1
    assert score_forms(ref, md.replace("[x] yes [ ] no", "[ ] yes [x] no", 1)).score < 1
    assert score_forms(ref, md.replace("[x] yes [ ] no", "[x]", 1)).score < 1


def test_repeated_headers_require_explicit_column_numbers_for_empty_amounts() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"1 Earnings — Tax paid ({owner})", "value_type": "text", "value": amt}
            for owner, amt in [("Applicant", "0"), ("Child col. 2", None), ("Child col. 3", "6")]
        ]
    )
    assert ref
    md = "| | Applicant | Child | Child |\n| 1 Earnings | | | |\n| Tax paid | 0 € | [___] € | 6 € |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___] € | 6 €", "6 € | [___] €")).score < 1
    assert score_forms(ref, md.replace(" | [___] €", "")).score < 1


def test_longer_date_caption_keeps_the_heading_for_related_options() -> None:
    heading = "You currently live abroad"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": heading + " since date", "value_type": "text", "value": "12032000"},
            {"type": "form_field", "label": [heading, "Rented"], "value_type": "checkbox", "value": False},
            {"type": "form_field", "label": [heading, "Owned"], "value_type": "checkbox", "value": False},
        ]
    )
    assert ref
    md = f"**{heading}**\n{heading} since date 12032000\n[ ] Rented [ ] Owned"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("12032000", "12032001")).score < 1
    assert score_forms(ref, md.replace("[ ] Owned", "[x] Owned")).score < 1


def test_period_units_retain_the_correct_prefix() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Payment period — {line} ({unit})", "value_type": "text", "value": value}
            for line, values in [("from", ("09", "2024")), ("to", ("08", "2025"))]
            for unit, value in zip(("month", "year"), values, strict=True)
        ]
    )
    assert ref
    md = "from month 09 year 2024\nto month 08 year 2025"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2024", "2025")).score < 1


def test_adjacent_headings_keep_complete_pairs_in_printed_order() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{owner} — {label}", "value_type": "text", "value": value}
            for owner, values in [("First parent", ("140", None, None)), ("Other parent", (None, "920", "350"))]
            for label, value in zip(("Salary", "Gifts", "Loans"), values, strict=True)
        ]
    )
    assert ref
    md = "**Other parent**\n**First parent**\nSalary : [___] 140\nGifts and loans : 920 350 [___] [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("920 350", "350 920")).score < 1
    assert score_forms(ref, md.replace("920 350", "920")).score < 1
    assert score_forms(ref, md.replace("[___] 140", "140 [___]")).score < 1
