"""Printed field IDs can follow a shared caption and interleaved instructions."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_numbered_amounts_cannot_take_instructions_or_a_sibling_value() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [
                ("42. Tax collected", "120,00"),
                ("43. Tax collected", "220,00"),
                ("44. Tax due", None),
            ]
        ]
    )
    assert ref
    md = (
        "## Tax amounts\nzł, gr — zł, gr\n"
        "**Tax collected**\nSubtract the deductions from the sums in boxes 34 and 35.\n"
        "42. 120,00\n**43.** 220,00\n"
        "**Tax due** Subtract box 41 from 42. 44. zł: [___]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("120,00", "220,00")).score < 1
    assert score_forms(ref, md.replace("Tax collected", "Tax refunded")).score < 1
    assert score_forms(ref, md.replace("43.", "42.")).score < 1
    assert score_forms(ref, md.replace("[___]", "154,00")).score < 1
    assert score_forms(ref, md.replace("220,00", "[___]")).score < 1
    assert score_forms(ref, md + "\n43. 80,00").score < 1


def test_numbered_owner_columns_need_matching_headers_and_ids() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{n}. {caption} — {owner}", "value_type": "text", "value": value}
            for n, caption, owner, value in [
                (41, "Other income", "Applicant", None),
                (42, "Other income", "Partner", None),
                (43, "Local wages", "Applicant", None),
                (44, "Local wages", "Partner", None),
            ]
        ]
    )
    assert ref
    md = "|Source|Applicant zł|Partner zł|\n|Other income|41. [___]|42. [___]|\n|Local wages|43. [___]|44. [___]|"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("42. [___]", "42. 15,00")).score < 1
    assert score_forms(ref, md.replace("Other income", "Other tax")).score < 1
    assert score_forms(ref, md.replace("Partner zł", "Applicant zł")).score < 1
    assert score_forms(ref, md.replace("41. [___]|42. [___]", "42. [___]|41. [___]")).score < 1
