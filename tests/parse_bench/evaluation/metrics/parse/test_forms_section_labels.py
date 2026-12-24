"""Printed section and question numbers may be separate from the field label."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_dotted_label_keeps_its_section_and_identifier() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Part {owner}. 2.a. City", "value_type": "text", "value": value}
            for owner, value in [(1, "Paris"), (2, "Bath")]
        ]
    )
    assert ref
    md = "## Part 1. Applicant\n**2.a.** City: Paris\n## Part 2. Partner\n2.a. City: Bath"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Part 2.", "Part 1.")).score < 1
    assert score_forms(ref, md.replace("2.a. City", "2.b. City")).score < 1
    assert score_forms(ref, md + "\n2.a. City: Rome").score < 1
    assert score_forms(ref, md.replace("Bath", "Paris")).score < 1


def test_next_subfield_cannot_hide_a_number_inserted_in_a_blank() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"Part 1. {number}.{letter}. {title} Number",
                "value_type": "text",
                "value": None,
            }
            for number in [1, 2]
            for letter, title in [("A", "Page"), ("B", "Part"), ("C", "Item")]
        ]
    )
    assert ref
    row = "A. Page Number [___]\nB. Part Number [___]\nC. Item Number [___]"
    md = f"## Part 1. Details\n1.\n{row}\n2.\n{row}"
    assert score_forms(ref, md).score == 1
    changed = score_forms(ref, md.replace("B. Part Number [___]", "B. Part Number 924", 1))
    assert [e.item for e in changed.events if e.charged] == [1]
    assert score_forms(ref, md.replace("2.\n", "1.\n")).score < 1


def test_inline_second_caption_ends_the_first_number() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Part 1. {label}", "value_type": "text", "value": value}
            for label, value in [
                ("1. Primary Daytime Telephone Number", "1234567"),
                ("2. Secondary Mobile Telephone Number", "9876543"),
            ]
        ]
    )
    assert ref
    md = "## Part 1. Details\n1. Primary Daytime Telephone Number 1234567 2. Secondary Mobile Telephone Number 9876543"
    assert not any(e.charged and e.item == 0 for e in score_forms(ref, md).events)
    wrong = score_forms(ref, md.replace("1234567", "9876543"))
    assert any(e.charged and e.item == 0 for e in wrong.events)


def test_date_mask_does_not_consume_signature_on_next_line() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Part 2. 6. Agent's Signature", "value_type": "signature", "value": True},
            {
                "type": "form_field",
                "label": "Part 2. 6. Date of Signature",
                "value_type": "text",
                "value": "05/22/2026",
            },
        ]
    )
    assert ref
    md = "## Part 2. Agent\n6.\nAgent's Signature\nDate of Signature (mm/dd/yyyy)\nPat Jones\n05/22/2026"
    assert not any(e.charged and e.kind == "signature lost" for e in score_forms(ref, md).events)
