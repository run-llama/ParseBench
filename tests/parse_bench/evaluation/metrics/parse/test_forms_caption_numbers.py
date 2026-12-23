"""Printed field numbers can follow the caption on a flattened line."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_numbered_captions_require_distinct_complete_answers() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{number} Account balance", "value_type": "text", "value": balance}
            for number, balance in [(1, "340"), (2, "129"), (3, "")]
        ]
    )
    assert ref
    md = "Account balance 2: 129 ,00\nAccount balance 1: 340 ,00\nAccount balance 3: [___] ,00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2: 129", "1: 129").replace("1: 340", "2: 340")).score < 1
    assert score_forms(ref, md.replace("[___]", "29")).score < 1
    assert score_forms(ref, md.replace("340 ,00", "")).score < 1
    assert score_forms(ref, md + "\nAccount balance 2: 120").score < 1
    assert score_forms(ref, md + "\n2 Account balance: 120").score < 1


def test_flattened_column_needs_its_own_section_and_row_caption() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "AA1 col. 1 — Office — Credit used", "value_type": "text", "value": ""},
            {"type": "form_field", "label": ["Tax credits", "2 Equipment"], "value_type": "text", "value": ""},
        ]
    )
    assert ref
    md = "### **AA1** Tax credits\nOffice\nCredit used 1: [___] ,00\nEquipment\nCredit used 2: [___] ,00"
    assert score_forms(ref, md).score == 1
    for wrong in ("Credit used 2: 320", "Credit used 3: [___]", "Unrelated 2: [___]"):
        assert score_forms(ref, md.replace("Credit used 2: [___] ,00", wrong)).score < 1
    assert score_forms(ref, md.replace("Equipment", "Other")).score < 1
    assert score_forms(ref, md + "\nCredit used 2: 850").score < 1
    assert score_forms(ref, md.replace("Equipment", "### **AA2** Other\nEquipment")).score < 1
