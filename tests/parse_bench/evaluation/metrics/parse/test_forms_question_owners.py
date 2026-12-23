"""Printed question and signer names distinguish repeated dates, addresses and phone groups."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_signature_dates_require_the_correct_signer_and_explicit_units() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [
                ("B Date (witness)", "21/12/2025"),
                ("B Date (applicant)", "20/10/2026"),
                ("B Date (dependent child 2 over 16) (MM)", None),
            ]
        ]
    )
    assert ref
    md = (
        "## Section B Signatures\nSignature of applicant [signature: Red]\nDate DD 20 / MM 10 / YYYY 2026\n"
        "Signature of witness [signature: Green]\nDate DD 21 / MM 12 / YYYY 2025\n"
        "Signature of dependent children over 16 years of age (if applicable)\n"
        "Child one [___]\nDate DD [___] / MM [___] / YYYY [___]\n"
        "Child two [___]\nDate DD [___] / MM [___] / YYYY [___]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("DD 20", "DD 21")).score < 1
    assert score_forms(ref, md.replace("applicant", "witness")).score < 1
    assert (
        score_forms(
            ref, md.replace("Child two [___]\nDate DD [___] / MM [___]", "Child two [___]\nDate DD [___] / MM 11")
        ).score
        < 1
    )
    assert score_forms(ref, md.replace("Section B", "Section D")).score < 1


def test_area_code_is_separate_and_only_belongs_to_named_owner() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"12 Approval (Child {n}) — Office ({part})",
                "value_type": "text",
                "value": value,
            }
            for n, part, value in [
                (1, "number", "543 5678"),
                (1, "Area code", "7"),
                (2, "number", "555 6789"),
                (2, "Area code", "7"),
            ]
        ]
    )
    assert ref
    md = (
        "**12** Approval\n### Child 2\nOffice (Area code ) 7 555 6789\nSigned (full name of Child 2)\n"
        "### Child 1\nOffice (Area code ) 7 543 5678\nSigned (full name of Child 1)"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("7 543", "6 543")).score < 1
    assert score_forms(ref, md.replace("543 5678", "555 6789")).score < 1
    assert score_forms(ref, md.replace("### Child 1", "### Child 2")).score < 1
    assert (
        score_forms(
            ref,
            md.replace(
                "Office (Area code ) 7 543 5678", "Office (Area code ) 7 543 5678\nOffice (Area code ) 7 555 6789"
            ),
        ).score
        < 1
    )


def test_numbered_question_keeps_repeated_blank_dates_in_their_record() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"12 {n}. {caption}", "value_type": "text", "value": value}
            for n, caption, value in [(1, "Agency", "City"), (2, "Agency", "Metro"), (2, "From", None)]
        ]
    )
    assert ref
    md = (
        "**12** History\n2.\nAgency: Metro\nDay Month Year From: [___]\n"
        "1.\nAgency: City\nDay Month Year From: 10/04/2020"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Metro", "City")).score < 1
    assert score_forms(ref, md.replace("[___]", "10/04/2020")).score < 1
    assert score_forms(ref, md.replace("2.\nAgency", "1.\nAgency")).score < 1


def test_postcode_and_phone_rows_do_not_borrow_the_previous_response() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [
                ("6 Home address (line 2)", "Lakeside"),
                ("7 Address for returns (line 2)", None),
                ("Address for returns — Postcode", None),
                ("8 Night — Country code", "64"),
                ("8 Night — Area code", "0420"),
                ("8 Night — Number", "107 284"),
            ]
        ]
    )
    assert ref
    md = (
        "**6** Home address\n12 Birch Lane\nLakeside\nNew Zealand\nPostcode: 9041\n"
        "**7** Address for returns\nSame\n[___]\n[___]\nPostcode: [___]\n"
        "**8** Phones\n| | Country code | Area code | Number |\n"
        "| Day | 64 | 0310 | 647 111 |\n| Night | 64 | 0420 | 107 284 |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Postcode: [___]", "Postcode: 9041")).score < 1
    assert score_forms(ref, md.replace("0420", "0310")).score < 1
    assert score_forms(ref, md.replace("Lakeside\n", "")).score < 1
