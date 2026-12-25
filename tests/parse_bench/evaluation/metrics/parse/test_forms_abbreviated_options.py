"""Printed question IDs keep adjacent choices and their trailing fields together."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, render_reference, score_forms


def test_repeated_subquestion_uses_its_part_for_each_option_and_trailing_slot() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"Part {part}. 5.b. {label}",
                "value_type": "checkbox" if isinstance(value, bool) else "text",
                "value": value,
            }
            for part, values in [(1, (True, False, False, "12B")), (2, (False, False, False, None))]
            for label, value in zip(("Apt.", "Ste.", "Flr.", "Apt./Ste./Flr. Number"), values, strict=True)
        ]
    )
    assert ref
    line = "**5.b.** [x] Apt. [ ] Ste. [ ] Flr. 12B"
    md = f"## Part 1. Home\n{line}\n## Part 2. Office\n5.b. [ ] Apt. [ ] Ste. [ ] Flr. [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x]", "☑")).score == 1
    for wrong in [
        md.replace("[x] Apt. [ ] Ste.", "[ ] Apt. [x] Ste."),
        md.replace("[x] Apt.", "Apt."),
        md.replace("12B", "13B"),
        md.replace("[___]", "12B"),
        md.replace("[___]", ""),
        md.replace("Part 2.", "Part 1."),
        md + "\n" + line,
        md + "\n5.b. [x] Ste.",
    ]:
        assert score_forms(ref, wrong).score < 1


def test_block_options_accept_both_mark_directions_only_with_complete_captions() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{number}. {label}", "value_type": "checkbox", "value": checked == label}
            for number, checked in [(2, "Com."), (3, "Res.")]
            for label in ("Res.", "Com.", "Ind.")
        ]
    )
    assert ref
    md = (
        "2. Postal\nStreet: 9 Maple\nRes.Com. Ind.: [ ] Res. [x] Com. [ ] Ind.\n"
        "3. Delivery\nStreet: 5 Lane\nRes. [x] Com. [ ] Ind. [ ]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Res. [x] Com. [ ] Ind. [ ]", "Res. [ ] Com. [x] Ind. [ ]")).score < 1
    assert score_forms(ref, md.replace("[x] Com.", "[x] Res.")).score < 1
    assert score_forms(ref, md.replace("3. Delivery", "4. Delivery")).score < 1


def test_numbered_choices_stay_with_their_owner_across_markdown_lines() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"3. {owner} {name}", "value_type": "checkbox", "value": name == checked}
            for owner, checked in [("Home address", "Unit"), ("Work address", "Desk")]
            for name in ("Unit", "Desk", "Floor")
        ]
    )
    assert ref
    home = "- **Home address:**\n  - **3. Street:** High St\n    - ☒ Unit\n    - ☐ Desk\n    - ☐ Floor"
    work = "### Work address\n3. Street: Main St\nUnit Desk Floor: [ ] [x] [ ]"
    md = f"{home}\n{work}"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("☒ Unit", "☐ Unit"),
        md.replace("☐ Desk", "☒ Desk"),
        md.replace("☐ Desk", "☐ Yard"),
        md.replace("☐ Floor", "4. ☐ Floor"),
        md.replace("Home address", "Work address"),
        md.replace("[ ] [x] [ ]", "[x] [ ] [ ]"),
        md + "\n[x] Floor",
    ]:
        assert score_forms(ref, wrong).score < 1


def test_checked_option_is_bound_by_its_name_even_after_a_printed_prompt() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"2. {name}", "value_type": "checkbox", "value": name == "Red"}
            for name in ("Red", "Green", "Blue")
        ]
    )
    assert ref
    md = "2. Colour: [x] Red [ ] Green [ ] Blue"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x] Red [ ] Green", "[ ] Red [x] Green")).score < 1
    assert score_forms(ref, md.replace("[ ] Blue", "")).score < 1
    assert score_forms(ref, md.replace("[ ] Blue", "[ ] Blue [x] Red")).score < 1


def test_full_field_label_does_not_change_the_part_for_the_following_question() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": [question, label] if label else f"Part 2. {question} Apt./Ste./Flr. Number",
                "value_type": "checkbox" if label else "text",
                "value": False if label else None,
            }
            for question in ("3.a.", "4.a.")
            for label in ("Apt.", "Ste.", "Flr.", "")
        ]
    )
    assert ref
    md = render_reference(ref)
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Number**:", "Number**: 105", 1)).score < 1
