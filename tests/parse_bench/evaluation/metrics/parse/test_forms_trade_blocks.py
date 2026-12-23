"""Owner names govern repeated blocks and lists in numbered sections."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_reordered_owner_blocks_preserve_explicit_date_parts_and_abbreviated_rows() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"8 - {caption} — Unit {n}{part}", "value_type": "text", "value": value}
            for n in (1, 2)
            for caption, part, value in [
                ("First day", " (DD)", "21" if n == 1 else None),
                ("First day", " (MM)", None),
                ("Gross income", "", "950" if n == 1 else None),
                ("(a) Net expense", "", None),
            ]
        ]
    )
    assert ref
    md = (
        "## 8 - Summary\n**Unit 2**\nFirst day: M M: [___] / D D: [___]\nGross income .00: [___]\n(a) .00: [___]\n"
        "**Unit 1**\nFirst day: D D: 21 / M M: [___]\nGross income .00: 950\n(a) Net expense .00: [___]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("(a) .00: [___]", "(a) .00: 734")).score < 1
    assert score_forms(ref, md.replace("D D: 21", "M M: 21")).score < 1
    assert score_forms(ref, md.replace("Unit 2", "Unit 1")).score < 1
    assert score_forms(ref, md.replace("M M: [___] / ", "")).score < 1
    assert score_forms(ref, md.replace("950", "950\nGross income .00: 620")).score < 1


def test_bullets_cannot_borrow_answers_from_the_next_prompt() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"9 - (i) Store code — {name}", "value_type": "text", "value": val}
            for name, val in [("First", "A432"), ("Second", "B286")]
        ]
    )
    assert ref
    md = "## 9 - Stores\n(i) Store code:\n- Second: B286\n- First: A432\n(ii) Sales:\n- First: 900\n- Second: 300"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("- First: A432\n", "")).score < 1
    assert score_forms(ref, md.replace("A432", "A432\n- First: X111")).score < 1


def test_box_owner_pairs_are_scoped_to_their_section() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{n} - You qualify for annual permit — {owner}",
                "value_type": "checkbox",
                "value": checked,
            }
            for n in (1, 2)
            for owner, checked in [("Driver", n == 1), ("Passenger", n == 2)]
        ]
    )
    assert ref
    md = (
        "## 1 - First\nYou qualify for annual permit [ ] Passenger [x] Driver\n"
        "## 2 - Next\nYou qualify for annual permit [ ] Driver [x] Passenger"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x] Driver", "[ ] Driver")).score < 1
    assert score_forms(ref, md + "\nYou qualify for annual permit [x] Driver [ ] Passenger").score < 1
    assert score_forms(ref, md.replace("[ ] Passenger", "[ ] Driver [ ] Passenger")).score < 1


def test_section_and_instruction_can_label_the_same_pair_of_owners() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"12 - {caption} — {name}", "value_type": "checkbox", "value": False}
            for caption, name in [("Tax credits", "Driver"), ("Tick ☒ if claimed", "Passenger")]
        ]
    )
    assert ref
    md = (
        "**11 - Mileage**\nTick ☒ if claimed: [x] Driver [x] Passenger\n"
        "**12 - Tax credits**\nTick ☒ if claimed: [ ] Driver [ ] Passenger"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ] Driver", "[x] Driver")).score < 1
    assert score_forms(ref, md.replace("[ ] Passenger", "[x] Passenger")).score < 1
