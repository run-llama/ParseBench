"""Printed row numbers and local option codes identify separate form entries."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_row_numbers_are_not_answers_or_evidence_for_a_missing_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{i} — {field}", "value_type": "text", "value": None}
            for i in [1, 2]
            for field in ("Reference", "Payment date", "Notes")
        ]
    )
    assert ref
    header = "<tr><th>Reference</th><th>Payment date</th><th>Notes</th></tr>"
    rows = [f"<tr><td>{i} [___]</td><td>{i} [___]<br>Year Month Day</td><td></td></tr>" for i in [1, 2]]
    md = "<table>" + header + "".join(rows) + "</table>"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(rows[1], rows[0])).score < 1
    for old, new, idx in (("2 [___]", "2 4521", 3), ("1 [___]<br>", "1 2026<br>", 1)):
        result = score_forms(ref, md.replace(old, new, 1))
        assert [(e.item, e.kind) for e in result.events] == [(idx, "invented value")]
    assert score_forms(ref, md.replace("2 [___]", "1 4521", 1)).score < 1
    assert score_forms(ref, md.replace("<td></td>", "<td>extra</td>", 1)).score < 1


def test_checklist_uses_both_caption_and_code_on_each_mark() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "3 North", "value_type": "checkbox", "value": False},
            {"type": "form_field", "label": "4 South", "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": "2 Confirm all details", "value_type": "checkbox", "value": True},
        ]
    )
    assert ref
    md = "Region: North [ ] 3 South [x] 4\nConfirm all details .... 2 [x]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("South [x]", "South [ ]")).score < 1
    assert score_forms(ref, md.replace("2 [x]", "2 [ ]")).score < 1
    assert score_forms(ref, md + "\nConfirm all details .... 2 [ ]").score < 1


def test_numbered_section_dates_and_amounts_need_matching_words_and_real_answers() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "06 Start date", "value_type": "text", "value": "20230102"},
            {"type": "form_field", "label": "06 Service income", "value_type": "text", "value": "3600"},
            {"type": "form_field", "label": "06 Total fees", "value_type": "text", "value": None},
        ]
    )
    assert ref
    md = (
        "## 06 Revenue\nStart of contract date 2 (Year Month Day) 2023 01 02\n"
        "Service net income ... 5 3 600 ,00 €\nTotal fees 6 [___] ,00 €"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("01 02", "02 01")).score < 1
    assert score_forms(ref, md.replace("3 600", "3 660")).score < 1
    assert score_forms(ref, md.replace("[___]", "12")).score < 1
    assert score_forms(ref, md.replace("## 06", "## 09")).score < 1
    assert score_forms(ref, md + "\nService net income ... 5 1 ,00 €").score < 1


def test_short_amount_label_cannot_borrow_the_next_rows_blank() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "04 Equipment cost", "value_type": "text", "value": None},
            {"type": "form_field", "label": "04 Handling fees", "value_type": "text", "value": "230"},
        ]
    )
    assert ref
    ref.page_text = "Equipment total cost 21\nEquipment cost for resale 22\nHandling annual fees 23"
    first = "Equipment total cost ... 21 [___] ,00 €\n"
    second = "Equipment cost for resale ... 22 [___] ,00 €\n"
    md = "## 04 Costs\n" + first + second + "Handling annual fees 23 230 ,00 €"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(first, "")).score < 1
    assert score_forms(ref, md.replace(first, first.replace("[___]", "50"))).score < 1
    assert score_forms(ref, md.replace("21", "22")).score < 1
    assert score_forms(ref, md.replace(first, first + first)).score < 1


def test_repeated_instruction_does_not_hide_a_short_code_with_the_opposite_mark() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "4AB Resident", "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": "4AC Dependant", "value_type": "checkbox", "value": False},
        ]
    )
    assert ref
    lines = "4AB tick [x]\n4AC tick [ ]"
    assert score_forms(ref, lines).score == 1
    for extra in ("4AB [ ]", "[x] 4AC", "4AB tick [ ]"):
        assert score_forms(ref, lines + "\n" + extra).score < 1
