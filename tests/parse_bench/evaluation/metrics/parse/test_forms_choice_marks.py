"""Regression cases for loss of explicit option marks and printed column headings."""

from collections.abc import Sequence

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, reference_from_tree, score_forms


def errors(md: str, options: Sequence[tuple[str | list[str], bool | str]]) -> list[str]:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": label,
                "value_type": "checkbox" if isinstance(value, bool) else "text",
                "value": value,
            }
            for label, value in options
        ]
    )
    assert ref is not None
    return [e.kind for e in score_forms(ref, md).events]


@pytest.mark.parametrize("line", ["◯ Local Ⓧ Remote", "○ Local ⓧ Remote", r"Male $\square$ Female $\boxtimes$"])
def test_circled_cross_and_typeset_square_preserve_reversed_answers(line: str) -> None:
    labels = ("Male", "Female") if "Male" in line else ("Local", "Remote")
    assert not errors(line, [(labels[0], False), (labels[1], True)])
    assert errors(line, [(labels[0], True), (labels[1], False)]).count("box state flipped") == 2


def test_separate_typeset_binary_marks_belong_to_their_immediate_labels() -> None:
    labels = [(["Receive a copy?", "Yes"], False), (["Receive a copy?", "No"], True)]
    text = "Receive a copy?\nYes\n\n$\\square$\nNo\n$\\boxtimes$"
    assert not errors(text, labels)
    assert errors(text.replace("square", "boxtimes"), labels)
    assert errors(text.replace("No\n", "No\nA different choice\n"), labels)


@pytest.mark.parametrize("line", ["One Two Three: ☑ One ☐ Two ☐ Three", "One Two Three\n[x] One\n[ ] Two\n[ ] Three"])
def test_triplet_heading_does_not_take_first_choice_mark(line: str) -> None:
    options = [(["Options", name], name == "One") for name in ("One", "Two", "Three")]
    assert not errors("Options\n" + line, options)
    assert errors("Options\n" + line.replace("☑", "☐").replace("[x]", "[ ]"), options)


@pytest.mark.parametrize("mark", ["☒", "☐"])
def test_option_can_introduce_a_write_in_without_hiding_wrong_text(mark: str) -> None:
    options: list[tuple[str | list[str], bool | str]] = [(["Extras", "Other details:"], True), ("Other details", "oak")]
    assert errors(f"Extras\n{mark} Other details:\noak", options) == ([] if mark == "☒" else ["box state flipped"])
    assert "wrong value" in errors(f"Extras\n{mark} Other details: ash", options)


def test_separate_write_in_has_its_own_caption() -> None:
    options: list[tuple[str | list[str], bool | str]] = [(["Extras", "Other details:"], True), ("Other details", "oak")]
    assert "wrong value" in errors("Extras\n☒ Other details:\nOther details: ash", options)


@pytest.mark.parametrize("mark", ["X", "[x]"])
def test_choice_column_uses_number_and_caption_even_with_another_checked_column(mark: str) -> None:
    grid = f"| ID | Option | Yes | Price | No |\n| 3.1 | Extra items | {mark} | 10 | |\n| 3.2 | Delivery | | 4 | X |"
    assert not errors(grid, [("3.1 Extra items: Yes", True)])
    assert errors(grid, [("3.1 Extra items: Yes", False)]) == ["box state flipped"]
    assert errors(grid, [("3.2 Extra items: Yes", True)])
    assert errors(grid, [("3.1 Extra items: No", True)])
    assert errors(grid.replace("Extra items", "Extra items refused (annual)"), [("3.1 Extra items: Yes", True)])


def test_ambiguous_grid_does_not_choose_the_only_marked_duplicate() -> None:
    grid = "| ID | Option | Yes | No |\n| 1.1 | Extra items | X | |\n| 1.1 | Extra items | | X |"
    assert errors(grid, [("1.1 Extra items: Yes", True)])


def test_empty_choice_column_does_not_borrow_another_checked_cell() -> None:
    grid = "| ID | Item | Yes | Notes | No |\n| 2.1 | Other goods | X | [x] No | |"
    loss = errors(grid, [("2.1 Other goods: No", False)])
    assert loss and "box state flipped" not in loss


@pytest.mark.parametrize(("marks", "flips"), [("☐\n☒", 0), ("☒\n☐", 2)])
def test_two_detached_boxes_preserve_order_between_binary_siblings(marks: str, flips: int) -> None:
    opts = [(["Available?", "No"], False), (["Available?", "Yes"], True)]
    result = errors(f"Available?\n{marks}\nNo\nYes", opts)
    assert result == ["box state flipped"] * flips


def test_unrelated_or_extra_detached_marks_cannot_complete_a_pair() -> None:
    opts = [(["Available?", "No"], False), (["Available?", "Yes"], True)]
    assert errors("Available?\n☐\n☐\n☒\nNo\nYes", opts)
    assert errors("Available?\n☐\n☒\nAmount\nNo\nYes", opts)


def test_leading_x_on_a_complete_declaration_is_checked() -> None:
    caption = "I have attached all required supporting documents."
    assert not errors("X " + caption, [(caption, True)])
    assert "box state flipped" in errors("X " + caption, [(caption, False)])
    assert errors("X " + caption + " Signed by an agent", [(caption, True)])
    assert errors("X " + caption.replace("supporting ", ""), [(caption, True)])
    assert errors("X Agree", [("Agree", True)])
    assert errors("Section X " + caption, [(caption, True)])


def test_x_after_another_answer_column_does_not_select_the_next_caption() -> None:
    caption = "Send updates to the registered address"
    merged = f"<table><tr><td>12</td><td>X</td><td>13</td><td>X {caption}</td><td>14</td></tr></table>"
    assert "box state flipped" not in errors(merged, [(caption, False)])
    first = f"<table><tr><td></td><td>X {caption}</td></tr></table>"
    assert not errors(first, [(caption, True)])


def test_x_in_complete_sibling_row_selects_only_its_own_caption() -> None:
    caption = "I share a home with my partner"
    options = [(["Household", "Married"], False), (["Household", caption], True), (["Household", "Other"], False)]
    row = f"Household\n| Married | X {caption} | Other |"
    assert not any("checked state lost" == k or "flipped" in k for k in errors(row, options))
    assert "box state flipped" in errors(row, [(label, False) for label, _ in options])
    assert "checked state lost" in errors(row.replace("Married", "123"), options)


def test_x_is_a_tick_only_in_the_mapped_checkbox_cell() -> None:
    box = {"items": [{"type": "field", "field": "checkbox", "value": True}]}
    ref = reference_from_tree(
        [{"items": [{"type": "table", "columns": ["", "Verified", "Notes"], "rows": [["Primary", box, None]]}]}]
    )

    def charged(row: str) -> list[str]:
        md = "| Item | Verified | Notes |\n|---|---|---|\n" + row
        return [e.kind for e in score_forms(ref, md).events if e.charged]

    assert not charged("| Primary | X | |")
    assert charged("| Primary | | X |")
    assert charged("| Primary | X 123 | |")


def test_x_after_two_ordered_siblings_survives_spacers_and_a_missing_last_option() -> None:
    caption = "I share a home with my partner"
    options = [(["Household", label], False) for label in ("Married", "Civil union", caption, "Other")]
    row = f"Household\n| Married | Civil union | | X {caption} |"
    assert "box state flipped" in errors(row, options)
    assert "box state flipped" not in errors(row.replace("Civil union", "Code 16"), options)
    assert "box state flipped" not in errors(row.replace("Married | Civil union", "Civil union | Married"), options)


def test_lettered_rows_keep_each_name_and_mark_in_the_numbered_table() -> None:
    labels = [(["12 (a) Name", "A"], "West"), (["12 (b) Open", "B"], True)]
    grid = "| 12 | (a) Name | (b) Open |\n| A | West | ☐ |\n| B | East | ☒ |"
    assert not errors(grid, labels)
    assert errors(grid.replace("West", "East"), labels)
    assert errors(grid.replace("☒", "☐").replace("West | ☐", "West | ☒"), labels)
    assert errors(grid.replace("| B |", "| A |"), labels)
    assert errors(grid.replace("| 12 |", "| 13 |"), labels)
    assert errors(grid.replace("☒", "☒ ☐"), labels)


def test_lettered_columns_follow_the_header_even_when_reordered() -> None:
    labels = [("3.2 Expense paid (A)", "123"), ("3.2 Expense paid (B)", "456")]
    grid = "| | | B | A |\n| 3.2 | Expense paid | 456 | 123 |"
    assert not errors(grid, labels)
    assert errors(grid.replace("B | A", "A | B"), labels)
    assert errors(grid.replace("B | A", "A | A"), labels)
    assert errors(grid.replace("3.2", "3.1"), labels)
    assert errors(grid.replace("456 | ", ""), labels)


def test_corner_span_does_not_merge_lettered_answers_or_change_the_row_id() -> None:
    labels = [("3.2 Expense paid (A)", "123"), ("3.2 Expense paid (B)", "456")]
    grid = (
        '<table><tr><th colspan="2"></th><th>A</th><th>B</th></tr>'
        "<tr><td>3.2</td><td>Expense paid</td><td>123</td><td>456</td></tr></table>"
    )
    assert not errors(grid, labels)
    assert errors(grid.replace("3.2", "3/2"), labels)


def test_binary_grid_uses_header_order_and_prompt_instead_of_position() -> None:
    labels = [
        (["Send paper notices?", "Yes"], False),
        (["Send paper notices?", "No"], True),
        (["Allow phone contact?", "Yes"], True),
        (["Allow phone contact?", "No"], False),
    ]
    grid = "| Contact | No | Yes |\n| (b) Allow phone contact? | [ ] | [x] |\n| (a) Send paper notices? | [x] | [ ] |"
    assert not errors(grid, labels)
    assert errors(grid.replace("| No | Yes |", "| Yes | No |"), labels)
    assert errors(grid.replace("Send paper notices?", "Send printed receipts?"), labels)
    assert errors(grid + "\n| (a) Send paper notices? | [ ] | [x] |", labels)


def test_conflicting_marks_cannot_be_settled_by_the_nearest_one() -> None:
    options: list[tuple[str | list[str], bool | str]] = [("0 Not employed", False)]
    assert not errors("[ ] 0 Not employed", options)
    assert errors("[x] 0 Not employed", options) == ["box state flipped"]
    for row in (
        "<table><tr><td>[ ] [x] 0 Not employed</td></tr></table>",
        "[x] [ ] 0 Not employed",
        "0 Not employed [ ] [x]",
        "[ ] 0 Not employed [x]",
    ):
        assert errors(row, options) == ["unchecked state lost"]


def test_inline_option_does_not_ignore_a_second_conflicting_mark() -> None:
    options: list[tuple[str | list[str], bool | str]] = [("Person A", False), ("Person B", False)]
    assert not errors("[ ] Person A [ ] Person B", options)
    for conflict in ("[ ] Person A [x] [ ] Person B", "Person A [ ] [x] Person B [ ]"):
        assert errors(conflict, options) == ["unchecked state lost"]


def test_detached_tick_between_two_bare_choices_has_no_owner() -> None:
    options = [(["Receive a copy?", "No"], False), (["Receive a copy?", "Yes"], True)]
    for order in ("No\n✓\nYes", "Yes\n✓\nNo", "No go to question 12\n✓\nYes"):
        assert sorted(errors("Receive a copy?\n" + order, options)) == ["checked state lost", "unchecked state lost"]
    assert not errors("Receive a copy?\nNo\n☐\nYes\n✓", options)


@pytest.mark.parametrize("outline", ["◯", "□"])
def test_tick_touching_an_outline_is_one_checked_option(outline: str) -> None:
    options: list[tuple[str | list[str], bool | str]] = [("Consent", True)]
    assert not errors(f"{outline}✓ Consent", options)
    assert errors(f"{outline}✓ Consent", [("Consent", False)]) == ["box state flipped"]
    assert errors(f"{outline} ✓ Consent", options) == ["checked state lost"]
    assert errors(f"{outline} Consent", options) == ["box state flipped"]


def test_paired_input_labels_above_two_marks_identify_the_alternative() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Start — date (Month/Day)", "value_type": "checkbox", "value": False},
            {"type": "form_field", "label": "Month", "value": ""},
            {"type": "form_field", "label": "Day", "value": ""},
            {"type": "form_field", "label": ["Start", "Unknown"], "value_type": "checkbox", "value": True},
        ]
    )
    assert ref
    ref.page_text = "Start\nEnter the date\nMonth Day\nUnknown"
    md = "Start\nEnter the date\nMonth Day\n[ ] [x] Unknown"
    assert score_forms(ref, md).score == 1
    swapped = score_forms(ref, md.replace("[ ] [x]", "[x] [ ]"))
    assert {e.item for e in swapped.events if e.cls == "critical"} == {0, 4}
    for bad in (
        md.replace("Month Day", "Day Month"),
        md.replace("Enter the date", "Different question"),
        md.replace("[ ] [x]", "[ ] [ ] [x]"),
        md + "\n[x] [ ] Unknown",
    ):
        assert score_forms(ref, bad).score < 1


def test_superscript_tick_over_a_printed_outline_belongs_to_the_preceding_label() -> None:
    options = [(["Status", "Full-time"], True), (["Status", "Part-time"], False)]
    text = "Status\n☐ Full-time<sup>✓</sup> ☐ Part-time"
    assert not errors(text, options)
    assert errors(text.replace("☐ Part-time", "☒ Part-time"), options) == ["box state flipped"]
    for bad in (
        "[ ] Full-time<sup>✓</sup> ☐ Part-time",
        "☐ Full-time<sup>2</sup> ☐ Part-time",
        "☐ Full-time ☐ Part-time<sup>✓</sup>",
    ):
        assert errors("Status\n" + bad, options)


def test_repeated_field_dots_are_not_a_second_selected_checkbox() -> None:
    options: list[tuple[str | list[str], bool | str]] = [
        ("Name", ""),
        ("Phone", ""),
        ("Email", ""),
        (["Language", "French"], False),
        (["Language", "German"], False),
    ]
    prompts = "Name ●:\nPhone ●:\nEmail ●:\n"
    text = "Language\n[ ] French\n[ ] German ●"
    assert not errors(prompts + text, options)
    assert "unchecked state lost" in errors(text, options)
    assert "unchecked state lost" in errors(prompts + text + " [x]", options)
    assert "box state flipped" in errors(prompts + text.replace("[ ] German", "[x] German"), options)


def test_detached_square_needs_the_siblings_own_trailing_cross() -> None:
    opts = [(["Available?", "No"], False), (["Available?", "Yes"], True)]
    pair = "Available?\nNo\n☐\nYes X"
    assert not errors(pair, opts)
    assert errors(pair.replace("☐", "☒"), opts) == ["box state flipped"]
    assert errors(pair.replace(" X", ""), opts)
    assert errors(pair.replace("Yes X", "Yes\nX"), opts)


def test_separated_cross_needs_a_matching_outline_and_printed_instruction() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Are you available?", label], "value_type": "checkbox", "value": value}
            for label, value in (("No", False), ("Yes", True))
        ]
    )
    assert ref
    ref.page_text = "Are you available?\nNo  Go to Part B\nYes"
    pair = "Are you available?\nNo\n☐\nYes\nX\n"
    for tail in ("☒\nGo to Part B", "Go to Part B\n☒"):
        assert score_forms(ref, pair + tail).score == 1
        assert score_forms(ref, pair + tail.replace("☒", "☐")).score < 1
        assert score_forms(ref, pair + tail.replace("Part B", "Part D")).score < 1


def test_detached_binary_answers_stay_with_their_questions_in_reverse_rule_order() -> None:
    options: list[tuple[str | list[str], bool | str]] = []
    for caption, yes in (("Own a home?", True), ("Own a vehicle?", False), ("Pay rent?", False)):
        options.extend([([caption, "Yes"], yes), ([caption, "No"], not yes)])
    md = "Own a home?\nNo\n□\nYes\n√\nOwn a vehicle?\nNo\n✓\nYes\n□\nPay rent?\nNo\n√\nYes\n□"
    assert not errors(md, options)
    for wrong in (
        "No\n✓\nYes\n□",
        "No\n✓\nYes\n√",
        "No\n□\n✓\nYes\n√",
        "No\n□\nYes\n√9",
        "No\n✓\nYes",
        "No\n□\nYes\n√\nYes\n□",
    ):
        assert errors(md.replace("No\n□\nYes\n√", wrong), options)


def test_two_numbered_prompts_sharing_a_cell_keep_both_answer_rows() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference

    first = "Do you have dependants?"
    second = "Are they under eighteen?"
    merged = f"3.4 {first}3.5 {second}"
    ref = forms_reference(
        {"printed_text": f"3.4 {first} Yes No\n3.5 {second} Yes No"},
        [
            {"type": "form_field", "label": [question, option], "value_type": "checkbox", "value": selected == option}
            for question, selected in ((first, "No"), (second, "Yes"))
            for option in ("Yes", "No")
        ],
    )
    assert ref
    row1 = "<td>Yes □</td><td>No √</td>"
    row2 = "<td>Yes √</td><td>No □</td>"
    grid = f'<table><tr><td rowspan="2">{merged}</td>{row1}</tr><tr>{row2}</tr></table>'

    def lost(md: str) -> set[int]:
        return {e.item for e in score_forms(ref, md).events if e.charged}

    assert not lost(grid)
    assert lost(grid.replace(row1, row2)) == {1, 2}
    assert lost(grid.replace(row2, row1)) == {4, 5}
    for bad in (
        grid.replace(merged, ""),
        grid.replace(first, "Where do you live?"),
        grid.replace(first, second),
        grid.replace(merged, f"3.5 {second}3.4 {first}"),
        grid.replace("3.4", "3.6"),
        grid.replace(row1, "<td>Yes □</td>"),
        grid.replace(row2, "<td>Yes √</td><td>No</td>"),
        grid + grid,
        grid + grid.replace(row2, row1),
    ):
        assert lost(bad) == {1, 2, 4, 5}


def test_outline_with_a_detached_tick_needs_both_printed_options() -> None:
    options = [(["Delivery", "Pick up"], True), (["Delivery", "Ship"], False)]
    lead = "Delivery\n☐ ✓ Pick up ☐ Ship"
    assert not errors(lead, options)
    assert not errors(
        "<table><tr><td>Delivery<br/>☐ Pick up ☐ ✓ Ship</td></tr></table>",
        [(["Delivery", "Pick up"], False), (["Delivery", "Ship"], True)],
    )
    for wrong in (
        "☐ Pick up ☐ ✓ Ship",
        "☐ ✓ Pick up ☐ ✓ Ship",
        "☐ ✓ Pick up",
        "[ ] ✓ Pick up [ ] Ship",
        "☐ ✓ Pick up ☐ Ship [x]",
        "☐ ✓ [ ] Pick up ☐ Ship",
        "☐ ✓ Pick up ☐ Ship\n[ ] Pick up [x] Ship",
    ):
        assert errors("Delivery\n" + wrong, options), wrong


def test_split_last_caption_needs_two_complete_pairs_with_ordered_headings() -> None:
    options = [
        ([question, label], label == "Air")
        for question in ("First parcel", "Second parcel")
        for label in ("Ground", "Air")
    ]
    text = (
        "<table><tr><td>First parcel</td><td>Second parcel</td></tr>"
        "<tr><td>☐ Ground ☐ ✓</td><td>Air ☐ Ground ☐ ✓ Air</td></tr></table>"
    )
    assert not errors(text, options)
    assert errors(text.replace("☐ ✓", "☐", 1), options) == ["box state flipped"]
    assert errors(text.replace("✓ Air", "Air"), options) == ["box state flipped"]
    assert errors(text.replace("Air ☐", "Other ☐"), options)
    assert errors(text.replace("First parcel", "Second parcel"), options)
    assert errors(text + text, options)
