"""Printed row numbers are distinct from entries, including omitted answers."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_caption_and_gutter_code_must_agree_before_reading_the_adjacent_slot() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "23 Net income", "value_type": "text", "value": "4 580"},
            {"type": "form_field", "label": "28 Child credit", "value_type": "text", "value": None},
            {"type": "form_field", "label": "29 Travel costs", "value_type": "text", "value": "150"},
            {"type": "form_field", "label": "31 Meal costs", "value_type": "text", "value": None},
        ]
    )
    assert ref
    ref.page_text = "Net income 23\nChild credit 28\nTravel costs 29\nMeal costs 31"
    md = "Net income 23 4 580\nChild credit 28 [___]\n\n| Travel costs | 29 | 150 |\n| Meal costs | 31 | |"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("4 580", "-4 580"),
        md.replace("4 580", "150").replace("| 150 |", "| 4 580 |"),
        md.replace("23", "28").replace("credit 28", "credit 23"),
        md.replace(" [___]", ""),
        md.replace("31 | |", "31 | 123 |"),
        md.replace("31 | |", "31 |"),
        md + "\n23 Net income 7 430",
        md + "\n| Travel costs | 29 | 190 |",
    ]:
        assert score_forms(ref, wrong).score < 1, wrong


def test_printed_gutter_heading_stops_at_next_section_and_keeps_all_body_lines() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "52 Tax withheld", "value_type": "text", "value": "450"},
            {
                "type": "form_field",
                "label": "86 Other details",
                "value_type": "text",
                "value": "Office closed. Moved in 2026.",
            },
        ]
    )
    assert ref
    ref.page_text = "Tax withheld 52\n8 Other details\n86\n9 Employee signature"
    md = "Tax withheld 52 450\n## 8 Other details 86\nOffice closed.\nMoved in 2026.\n## 9 Employee signature"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2026", "2025")).score < 1
    assert score_forms(ref, md.replace("Office closed.", "")).score < 1
