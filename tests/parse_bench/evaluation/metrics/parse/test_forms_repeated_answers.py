"""One heading identifies the owners of consecutive pairs of amounts."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_printed_column_order_controls_values_on_a_continuation_page() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"8 - {caption} — {owner}", "value_type": "text", "value": value}
            for caption, values in [("Amount paid", ("325", "102")), ("Days worked", ("21", "14"))]
            for owner, value in zip(("Applicant", "Other person"), values, strict=True)
        ]
    )
    assert ref
    md = "**Other person** **Applicant**\nAmount paid: 102 .00 | 325 .00\nDays worked: 14 | 21"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("14 | 21", "21 | 14")).score < 1
    assert score_forms(ref, md.replace("14 | 21", "21")).score < 1
    assert score_forms(ref, md + "\nDays worked: 99 | 21").score < 1
    assert score_forms(ref, md.replace("Other person", "Applicant")).score < 1


def test_explicit_blank_pairs_stay_in_their_numbered_section() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{number} - amount contributed in the year — {owner}",
                "value_type": "text",
                "value": None,
            }
            for number in (3, 4)
            for owner in ("Primary", "Partner")
        ]
    )
    assert ref
    row = "State the amount contributed in the year: [___] .00 [___] .00"
    md = f"**Primary** **Partner**\n## 3 - First\n{row}\n## 4 - Second\n{row}"
    assert score_forms(ref, md).score == 1
    filled = score_forms(ref, md.replace("[___]", "512", 1))
    assert [e.item for e in filled.events if e.charged] == [0]
    assert score_forms(ref, md.replace("4 -", "3 -")).score < 1
    assert score_forms(ref, md.replace("[___] .00 ", "", 1)).score < 1


def test_signed_amount_is_not_a_blank_and_local_header_overrides_prose() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"8 - Amount paid — {owner}", "value_type": "text", "value": value}
            for owner, value in [("Applicant", None), ("Partner", "-456")]
        ]
    )
    assert ref
    header = "Applicant Partner\n"
    row = "Amount paid: [___] | -456"
    assert score_forms(ref, header + row).score == 1
    assert score_forms(ref, header + row.replace("[___]", "-123")).score < 1
    assert score_forms(ref, header + "Applicant Applicant\n" + row).score < 1
    table = "| Partner | Applicant |\n| Amount paid: -456 | [___] |"
    assert score_forms(ref, header + table).score == 1
    assert score_forms(ref, header + table.replace("Partner | Applicant", "Applicant | Partner")).score < 1
