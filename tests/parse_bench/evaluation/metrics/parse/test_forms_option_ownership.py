"""Checkboxes in a shared row must stay under their own column heading."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def charged(md: str, labels: list[str | list[str]]) -> set[int]:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": i == 0}
            for i, label in enumerate(labels)
        ]
    )
    assert ref is not None
    return {e.item for e in score_forms(ref, md).events if e.charged}


def test_reversed_person_columns_keep_leading_marks_with_each_person() -> None:
    labels: list[str | list[str]] = ["Sender — Student", "Recipient — Student"]
    md = "| Status | Recipient | Sender |\n| Student (full time) | [ ] since [___] | [x] since [___] |"
    assert not charged(md, labels)
    assert charged(md.replace("Recipient | Sender", "Sender | Recipient"), labels) == {0, 1}
    assert charged(md.replace("[ ]", ""), labels) == {1}
    assert charged(md + "\n| Student | [x] | [ ] |", labels) == {0, 1}
    swapped = md.replace("Recipient | Sender", "Sender | Recipient")
    assert charged(md + "\n" + swapped, labels)


def test_numbered_checkboxes_require_both_id_and_owner() -> None:
    labels: list[str | list[str]] = ["21. Owner: Fee exemption", "22. Agent: Fee exemption"]
    md = "| Owner | Agent | Reason |\n| 21. [x] | 22. [ ] | Fee exemption for training |"
    assert not charged(md, labels)
    assert charged(md.replace("[x]", "[ ]"), labels) == {0}
    assert charged(md.replace("21.", "23."), labels) == {0}
    assert charged(md.replace("21.", "22."), labels) == {0, 1}
    assert charged(md.replace("Owner | Agent", "Agent | Owner"), labels)
    assert charged(md.replace("Fee exemption", "Mileage"), labels)


def test_colspan_over_code_and_mark_requires_one_box() -> None:
    labels: list[str | list[str]] = [["Owner", "Updated address"], ["Agent", "Updated address"]]
    md = (
        '<table><tr><th></th><th colspan="2">Owner</th><th colspan="2">Agent</th></tr>'
        "<tr><td>Updated address</td><td>51</td><td>[x]</td><td>52</td><td>[ ]</td></tr></table>"
    )
    assert not charged(md, labels)
    assert charged(md.replace("51", "51 [ ]"), labels)
    assert charged(md.replace("[ ]", "[x]"), labels)


def test_repeated_routing_option_stays_with_its_question() -> None:
    skip = "No. Continue to the next question"
    first = "Did you receive a grant?"
    second = "Did you receive an allowance?"
    third = "Did you claim other deductions?"
    labels: list[str | list[str]] = [[third, skip], [second, skip]]
    outside = f"{first}\n[ ] {skip}\n[ ] Yes\n"
    owned = f"{second}\n[ ] {skip}\n[ ] Yes\n{third}\n[x] {skip}\n[ ] Yes"
    assert not charged(outside + owned, labels)
    assert charged(outside.replace("[ ]", "[x]", 1) + owned.replace("[x]", "[ ]"), labels) == {1}
    assert charged(outside + owned.replace("[x]", ""), labels) == {1}
    assert charged(outside + owned.replace("[x]", "[ ] [x]"), labels) == {1}
    assert charged(outside.replace("[ ]", "[x]", 1) + owned.replace(f"[x] {skip}\n", ""), labels) == {1}
    assert charged(outside + owned.replace(f"[x] {skip}", f"[x] {skip}\n[ ] {skip}"), labels) == {1}
    assert not charged(outside + owned.replace(f"[x] {skip}", f"{skip} [x]"), labels)


def test_numbered_checkbox_rejects_reversed_meaning_under_the_correct_id() -> None:
    caption = "Do not waive the right to appeal"
    labels: list[str | list[str]] = ["21. Owner: " + caption, "22. Agent: " + caption]
    md = f"| Reason | Agent | Owner |\n| {caption} | 22. [ ] | 21. [x] |"
    assert not charged(md, labels)
    for wrong in (
        "Do waive the right to appeal",
        "Do not waive the right to vote",
        "Do not always waive the right to appeal",
        caption + " under section 12",
    ):
        assert charged(md.replace(caption, wrong), labels) == {0, 1}


def test_condensed_rule_accepts_only_its_printed_numbered_caption_when_columns_move() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{number}. {owner}: Claim allowance section 17",
                "value_type": "checkbox",
                "value": number == 21,
            }
            for number, owner in ((21, "Owner"), (22, "Agent"))
        ]
    )
    assert ref is not None
    caption = "Claim the full allowance under section 17"
    ref.page_text = f"21. 22. {caption}\n23. 24. Claim the partial allowance under section 17"
    line = f"| Agent | Reason | Owner |\n| 22. [ ] | {caption} | 21. [x] |"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("full", "partial")).score < 1
    assert score_forms(ref, line.replace("[x]", "[ ]")).score < 1


def test_detached_numbered_summary_uses_full_row_and_owner_before_the_mark() -> None:
    owner = "Sender confirms receipt"
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "id": str(n),
                "label": f"B7 Delivery {n} — {owner}",
                "value_type": "checkbox",
                "value": True,
            }
            for n in (1, 2)
        ],
        locations={str(n): {"row": f"Delivery {n}", "header": owner} for n in (1, 2)},
    )
    assert ref
    start = f"| {owner} | Courier |\n| [x] | [ ] |\n"
    first = f"B7 Delivery 1 — {owner} [x]\n"
    second = f"B7 Delivery 2 — {owner} [x]\n"
    assert score_forms(ref, start + first + second).score == 1
    assert score_forms(ref, start + first + second.replace("2", "3")).score < 1
    assert score_forms(ref, start + first + second.replace(owner, "Courier")).score < 1
    assert score_forms(ref, start + first + second + second.replace("[x]", "[ ]")).score < 1


def test_checklist_answer_spans_empty_text_cells_before_independent_marks() -> None:
    row = "State the type of permit"
    owner = "Sender"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"R2 Attachments — {row}", "value_type": "text", "value": ""},
            {"id": "p", "type": "form_field", "label": "Permit attached", "value_type": "checkbox", "value": False},
            {"id": "q", "type": "form_field", "label": "Receipt included", "value_type": "checkbox", "value": False},
        ],
        locations={
            "p": {"row": row, "header": owner},
            "q": {"row": "Receipt included", "header": owner, "other_header": "Courier"},
        },
    )
    assert ref
    answer = f"<tr><td>{row}</td><td></td><td></td><td>[ ]</td><td>[x]</td></tr>"
    md = (
        '<table><tr><th colspan="3">Enclosures</th><th>Sender</th><th>Courier</th></tr>'
        "<tr><td>Attachments</td><td></td><td></td><td></td><td></td></tr>"
        f"{answer}<tr><td>Receipt included</td><td></td><td></td><td>[ ]</td><td>[x]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for extra in ("<td>Pass</td><td></td>", "<td></td><td>Pass</td>"):
        filled = answer.replace("<td></td><td></td>", extra)
        result = score_forms(ref, md.replace(answer, filled))
        assert [(e.item, e.kind) for e in result.events if e.charged] == [(0, "invented value")]
        assert score_forms(ref, md.replace(answer, answer + filled)).score < 1
    assert score_forms(ref, md.replace("[ ]", "[x]", 1)).score < 1

    # The same entry can appear in a nested list above the role table.
    bullet = f"- **Attachments**:\n  - **{row}**:"
    for answer_value in (" Pass", "\nPass", " [___]\nPass"):
        result = score_forms(ref, bullet + answer_value)
        assert any(e.charged and e.item == 0 and e.kind == "invented value" for e in result.events)
    neighbor = bullet.replace("**", "") + "\n  - Tracking number: 123"
    assert not any(e.item == 0 for e in score_forms(ref, neighbor).events)
    assert not any(e.item == 0 for e in score_forms(ref, bullet).events)
    duplicate = bullet + "\n" + bullet + " Pass"
    assert any(e.item == 0 and e.kind == "contradicting copy" for e in score_forms(ref, duplicate).events)


def test_inline_empty_identifier_does_not_cancel_next_checked_option() -> None:
    title = "Type of registration"
    rules = []
    for option, identifier in (("Business", ""), ("Individual", "A1836P"), ("Other", None)):
        rules.append(
            {"type": "form_field", "label": [title, option], "value_type": "checkbox", "value": option == "Individual"}
        )
        if identifier is not None:
            rules.append(
                {"type": "form_field", "label": option + " Licence No.", "value_type": "text", "value": identifier}
            )
    ref = reference_from_rules(rules)
    assert ref is not None
    ref.page_text = title + "\nBusiness Licence No.\nIndividual Licence No.\nOther"
    row = f"| {title} | [ ] Business Licence No. [ ] [x] Individual Licence No. A 1 8 3 6 P [ ] Other |"

    def errors(text: str) -> set[str]:
        return {e.label for e in score_forms(ref, text).events if e.charged}

    assert not errors(row)
    assert errors(row.replace("[x]", "[ ]")) == {"Individual"}
    assert errors(row.replace("A 1 8 3 6 P", "A 1 8 3 9 P")) == {"Individual Licence No."}
    assert errors(row.replace("[ ] [x]", "B3147R [x]")) == {"Business Licence No."}
    assert errors(row.replace("[ ] [x]", "[x] [ ]"))
    assert errors(row + "\n" + row.replace("[x]", "[ ]"))


def test_omitting_a_binary_pair_does_not_shift_the_other_column() -> None:
    prompts = ("Receive a grant?", "Inherit money?", "Own stock?", "Pay rent?")
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [prompt, opt], "value_type": "checkbox", "value": (opt == "Yes") == (n < 2)}
            for n, prompt in enumerate(prompts)
            for opt in (("No", "Yes") if n == 0 else ("Yes", "No"))
        ]
    )
    assert ref

    def lost(first: str, stock: str = "[x] No") -> set[int]:
        md = (
            "| | Own stock? |\n"
            f"| | {stock} |\n"
            "| | [ ] Yes |\n"
            "| | Pay rent? |\n"
            "| | [x] No |\n"
            "| | [ ] Yes |\n"
            f"| Receive a grant? {first} | |\n"
            "| Inherit money? [ ] No [x] Yes | |"
        )
        return {e.item for e in score_forms(ref, md).events if e.charged}

    assert not lost("[ ] No [x] Yes")
    assert lost("") == {1, 2}
    assert lost("No Yes") == {1, 2}
    assert lost("[x] Yes") == {1}
    assert lost("[ ] No [x] Yes", "") == {8}
    assert lost("", "[ ] No") == {1, 2, 8}
    assert lost("[x] [ ] No [x] Yes", "") == {1, 8}
    assert lost("[ ] No [ ] [x] Yes", "") == {2, 8}


def test_option_mark_is_separate_from_a_mark_after_the_identifier_caption() -> None:
    title = "Owner type"
    rules = []
    for label, value in [("Local", ""), ("Foreign", "A3019"), ("Other", None)]:
        rules.append(
            {"type": "form_field", "label": [title, label], "value_type": "checkbox", "value": label == "Foreign"}
        )
        if value is not None:
            rules.append({"type": "form_field", "label": label + " Licence No.", "value": value})
    ref = reference_from_rules(rules)
    assert ref
    ref.page_text = title + "\nLocal Licence No.\nForeign Licence No.\nOther"
    text = title + "\n[ ] Local **Licence No.** [x]\n[x] Foreign **Licence No.** A3019\n[ ] Other"

    def charged(md: str) -> set[str]:
        return {e.label for e in score_forms(ref, md).events if e.charged}

    assert charged(text) == {"Local Licence No."}
    assert charged(text.replace("[ ] Local", "[x] Local")) == {"Local", "Local Licence No."}
    assert charged(text.replace("[x] Foreign", "[ ] Foreign")) == {"Foreign", "Local Licence No."}
    assert charged(text.replace("A3019", "[x] A3019")) == {"Local Licence No.", "Foreign Licence No."}
    assert not charged(text.replace("[x]", "[ ]", 1))
    assert charged(text.replace("[x]", "00", 1)) == {"Local Licence No."}
    assert not charged(text.replace("[x]", "[ ]" * 7, 1))
    assert charged(text.replace("[x]", "[ ][x][ ]", 1)) == {"Local Licence No."}


def test_two_inward_marks_need_both_options_and_a_unique_question() -> None:
    labels: list[str | list[str]] = [
        [question, option] for question in ("Did you contribute?", "Do you qualify?") for option in ("No", "Yes")
    ]
    first = "| Did you contribute? | No [x] [ ] Yes |"
    second = "| Do you qualify? No [ ] [ ] Yes | |"
    md = first + "\n" + second
    assert not charged(md, labels)
    assert charged(md.replace("No [x] [ ] Yes", "No [ ] [x] Yes"), labels) == {1, 2}
    assert charged(md.replace("No [x] [ ] Yes", "No [x] [ ] Yes No [ ] [x] Yes"), labels)
    assert charged(md + "\n" + first.replace("[x] [ ]", "[ ] [x]"), labels)
    assert charged(md.replace("No [x] [ ] Yes", "[ ] No [x] [ ] Yes"), labels)
