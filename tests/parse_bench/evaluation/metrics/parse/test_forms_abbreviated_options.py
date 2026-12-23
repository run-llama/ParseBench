"""Printed question IDs keep adjacent choices and their trailing fields together."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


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
