"""Checkbox pairs, wrapped prompts and explicitly owned marks."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_unmarked_option_needs_its_adjacent_selected_sibling() -> None:
    rules = [
        {"id": label, "type": "form_field", "label": label, "value_type": "checkbox", "value": state}
        for label, state in (("Early season", True), ("Full term", False))
    ]
    linked = {rule["id"]: {"exclusive_pair": "term"} for rule in rules}
    ref = reference_from_rules(rules, locations=linked)
    ordinary = reference_from_rules(rules)
    assert ref is not None and ordinary is not None
    md = "[x] Early season\nFull term"
    assert score_forms(ref, md).score == 1
    assert score_forms(ordinary, md).score < 1
    for wrong in (
        "[x] Early season",
        "Early season\nFull term",
        "[ ] Early season\nFull term",
        "[x] Early season\n[x] Full term",
        "[x] Early season\nAnother question\nFull term",
        "[x] Early season\nFull term requested",
        "[x] Early season\nFull term\nFull term",
    ):
        assert score_forms(ref, wrong).score < 1


def test_a_marked_short_caption_blocks_inference_on_a_longer_option_line() -> None:
    rules = [
        {"id": "a", "type": "form_field", "label": "Seasonal", "value_type": "checkbox", "value": True},
        {"id": "b", "type": "form_field", "label": ["Duration", "Annual:"], "value_type": "checkbox", "value": False},
    ]
    linked = {"a": {"exclusive_pair": "term"}, "b": {"option": "Annual: from – to:", "exclusive_pair": "term"}}
    ref = reference_from_rules(rules, locations=linked)
    assert ref
    md = "[x] Seasonal\nAnnual: from – to: [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md + "\nAnnual: [x]").score < 1


def test_id_list_must_end_at_its_last_digit() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "A7", "value_type": "text", "value": "1203456789"}])
    assert ref
    md = "- **[A7]**: 1\n" + "\n".join("- : " + n for n in "203456789")
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("- : 3", "- : 7")).score < 1
    assert score_forms(ref, md.replace("- : 3", "- A8: 3")).score < 1
    assert score_forms(ref, md + "\n- : 0").score < 1


def test_compressed_owner_options_keep_the_last_mark_and_its_own_answer() -> None:
    loc = {"row": "Delivery", "header": "Applicant", "body_rows": 2, "body_row": 2, "option": "Other service"}
    ref = forms_reference(
        {"field_locations": {"box": loc, "text": loc}},
        [
            {"type": "form_field", "id": "box", "label": "Applicant – Other", "value_type": "checkbox", "value": False},
            {"type": "form_field", "id": "text", "label": "Applicant – Other service", "value": ""},
        ],
    )
    assert ref
    table = "| Route | Applicant | Partner |\n|---|---|---|\n| Delivery | {} | ☑ Mail ☐ Other service ___ |"
    assert score_forms(ref, table.format("☑ Mail ☐ Other service ___")).score == 1
    titled = (
        '<table><tr><th colspan="3">Services</th></tr>'
        "<tr><th>Route</th><th>Applicant</th><th>Partner</th></tr>"
        "<tr><td>Delivery</td><td>☑ Mail ☐ Other service ………</td><td>☐ Mail ☑ Other service Fast</td></tr></table>"
    )
    assert score_forms(ref, titled).score == 1
    assert score_forms(ref, titled.replace("Applicant", "Partner")).score < 1
    for wrong in (
        "☐ Mail ☑ Other service ___",
        "☑ Mail ☐ Other service Express",
        "☑ Mail ___ ☐ Other service",
        "☑ Mail Other service ___",
        "☑ Other service ☐ Other service ___",
        "☑ Mail ☐ Other service ___ ☐ Courier",
    ):
        assert score_forms(ref, table.format(wrong)).score < 1, wrong


def test_missing_checkbox_leaves_separate_answer_under_its_owner() -> None:
    loc = {"row": "Route", "header": "Partner", "body_rows": 2, "body_row": 2, "option": "Other service"}
    ref = forms_reference(
        {"field_locations": {"box": loc, "text": loc}},
        [
            {"type": "form_field", "id": "box", "label": "Partner – Other", "value_type": "checkbox", "value": False},
            {"type": "form_field", "id": "text", "label": "Partner – Other service", "value": ""},
        ],
    )
    assert ref
    table = (
        "<table><tr><th>Plan</th><th>Applicant</th><th>Partner</th></tr>"
        '<tr><td rowspan="2">Route</td><td>☑ Postal</td><td>☑ Postal</td></tr>'
        "<tr><td>☐ Other service ___</td><td>{}</td></tr></table>"
    )
    for answer, charges in (("Other service ___", {0}), ("Other service", {0, 1}), ("Other service Courier", {0, 1})):
        assert {e.item for e in score_forms(ref, table.format(answer)).events if e.charged} == charges


def test_following_bands_first_checkbox_cannot_supply_a_missing_or_wrong_mark() -> None:
    loc = {
        "row": "Delivery",
        "header": "Applicant",
        "body_rows": 2,
        "body_row": 2,
        "option": "Other service",
        "until": "Foreign address",
    }
    ref = forms_reference(
        {"field_locations": {"box": loc}},
        [{"type": "form_field", "id": "box", "label": "Applicant – Other", "value_type": "checkbox", "value": False}],
    )
    assert ref
    table = "| Route | Applicant | Partner |\n|---|---|---|\n| Delivery | ☑ Mail {} | ☑ Mail ☐ Other service |"
    assert score_forms(ref, table.format("☐ Other service ☑ Foreign address")).score == 1
    for wrong in (
        "☑ Other service ☐ Foreign address",
        "Other service ☐ Foreign address",
        "☐ Other service ☑ Other service",
    ):
        assert score_forms(ref, table.format(wrong)).score < 1


def test_split_option_owns_the_attached_mark_but_not_the_next_choice() -> None:
    loc = {"anchor": "Schedule", "option": "Term: Summer (1-5)", "until": "Annual", "after": True}
    ref = forms_reference(
        {"field_locations": {"term": loc}},
        [{"type": "form_field", "label": loc["option"], "id": "term", "value_type": "checkbox", "value": True}],
    )
    assert ref
    for option in ("[x]\nTerm: Summer (1-5)", "Term:\n[x] Summer (1-5)", "Term: Summer (1-5) [x]"):
        source = f"Schedule\n{option}\nAnnual"
        assert score_forms(ref, source).score == 1
        assert score_forms(ref, source.replace("[x]", "[ ]")).score < 1
        assert score_forms(ref, source.replace("[x]", "").replace("Annual", "[x] Annual")).score < 1
    assert score_forms(ref, "Schedule\nTerm:\n[x] Winter (1-5)\nAnnual").score < 1


def test_adjacent_third_mark_cannot_hide_behind_complete_yes_no_pairs() -> None:
    loc = {"anchor": "Are you employed", "option": "No", "choices": "Yes No", "after": True}
    ref = forms_reference(
        {"field_locations": {"no": loc}},
        [{"type": "form_field", "label": "No", "id": "no", "value_type": "checkbox", "value": True}],
    )
    assert ref
    source = "Are you employed? Yes [ ] No [x]"
    for extra in ("", " ✓", "\n[ ] Other preference"):
        assert score_forms(ref, source + extra).score == 1
    for extra in (" No [ ]", " [ ]", " Yes [x]", " ✓ [ ]"):
        assert score_forms(ref, source + extra).score < 1

    # The next question may start with a box. A cross-line interpretation
    # of the three marks must not suppress both complete labelled pairs.
    stacked = "Are you employed?\n[ ] Yes\n[x] No\n[ ] 6. Other"
    assert score_forms(ref, stacked).score == 1
    assert score_forms(ref, stacked.replace("[x] No", "[ ] No")).score < 1


def test_one_mark_after_a_wrapped_choice_list_does_not_move_to_another_section() -> None:
    intro = "Provide any one of the following:"
    choices = [
        "a recent utility bill in your current name",
        "a signed copy of your lease for your current address",
        "an official proof of residence from the local authority",
    ]
    ref = Reference(
        [Item("box", " ".join([intro, *choices]), state=False)], [], "rules", page_text=" ".join([intro, *choices])
    )
    line = intro + "\n\n- " + "\n- ".join(choices) + "\n\n- [ ]\n\n### Additional records"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, line.replace("[ ]", "")).score < 1


def test_birth_date_mask_cannot_absorb_date_or_reverse_trailing_option_pairs() -> None:
    name = "Account holder"
    ref = Reference(
        [
            Item("text", "Date:"),
            Item("anchor", name, role="context"),
            Item("anchor", "Role:", role="context"),
            Item("box", "A", ctx=name + " > Role:", state=True),
            Item("box", "B", ctx=name + " > Role:", state=False),
            Item("text", "Date of birth:", ctx=name),
            Item("text", "Age:", ctx=name),
        ],
        [],
        "rules",
    )
    md = name + "\nDate of birth: [ ][ ] / [ ][ ] / [ ][ ][ ][ ] Age: [ ][ ] years  Role: A [x] B [ ]\nDate: ___"
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("A [x] B [ ]", "A [ ] B [x]"),
        md.replace("B [ ]", "B"),
        md.replace("Age: [ ][ ]", "Age: 73"),
        md.replace("Age: [ ][ ]", "Age: [ ][ ] 73"),
        md.replace("Date: ___", "Date: 08/10/2028"),
        md.replace("birth: [ ][ ]", "birth: 14"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_signed_name_between_declaration_and_caption_needs_independent_evidence() -> None:
    label = "Signature of the citizen"
    sentence = "I agree to the payment conditions listed above."
    ref = Reference(
        [Item("sig", label, state=True), Item("text", "Date", "15/02/2025")],
        [],
        "rules",
        page_text=sentence + "\nDate.  " + label,
    )
    md = f'Transcription: "Maria Rivera"\n\n{sentence} Maria Rivera {label} Date: 15/02/2025'
    assert score_forms(ref, md).score == 1
    partial = md.replace("15/02/2025", "15/0")
    assert {e.item for e in score_forms(ref, partial).events if e.charged} == {1}
    assert {e.item for e in score_forms(ref, partial.replace("Maria Rivera", "Unsigned")).events if e.charged} == {0, 1}
    for wrong in (
        md.replace(" Maria Rivera " + label, " [___] " + label),
        md + "\n" + label + ": [___]",
        md.replace("Maria Rivera", "Not Signed"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_lettered_amounts_in_one_cell_reject_duplicate_and_shifted_answers() -> None:
    ref = Reference(
        [
            Item("text", "a) Retail : S$", "425", ctx="Total sales"),
            Item("text", "b) Online : S$", "750", ctx="Total sales"),
        ],
        [],
        "rules",
    )
    md = (
        "<table><tr><td>Monthly report\nTotal sales: 425\n"
        "b) Online: 750\nTotal sales: 425\na) Retail: 425</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("Retail: 425", "Retail: 750"),
        md.replace("Retail: 425", "Retail: 425\na) Retail : S$ 999"),
        md.replace("Total sales: 425", "Total sales: 888", 1),
    ):
        assert score_forms(ref, wrong).score < 1


def test_question_under_numbered_heading_keeps_its_own_mark_and_missing_sibling() -> None:
    q = "Has the applicant ever worked in any other country?"
    path = "8 Applicant — Ever worked in other country?"
    ref = Reference(
        [Item("box", path + " — No", state=True), Item("box", path + " — Yes", state=False)],
        [],
        "rules",
        page_text="8  Has the applicant ever worked in\nApplicant  any other country?\nNo\nYes",
    )
    md = f"{q}\nNo [ ]\nYes [x]\n## 8 Applicant\n{q}\nNo [x]\nYes\n## Notes\nNo [ ]\nYes [x]"
    assert [e.item for e in score_forms(ref, md).events if e.charged] == [1]
    for wrong in (
        md.replace("No [x]", "No [ ]"),
        md.replace("No [x]", "No [x]\nNo [ ]"),
        md.replace("No [x]", "No [x]\nYes\n" + q + "\nNo [ ]"),
    ):
        assert any(e.item == 0 and e.charged for e in score_forms(ref, wrong).events)


def test_explicit_second_check_does_not_erase_the_selected_option_above() -> None:
    rules = [
        {"id": "a", "type": "form_field", "label": "Duration: Seasonal", "value_type": "checkbox", "value": True},
        {"id": "b", "type": "form_field", "label": "Annual", "value_type": "checkbox", "value": False},
    ]
    linked = {
        "a": {
            "exclusive_pair": "term",
            "anchor": "Area",
            "option": "Duration: Seasonal",
            "until": "Annual",
            "after": True,
        },
        "b": {"exclusive_pair": "term", "option": "Annual"},
    }
    ref = reference_from_rules(rules, locations=linked)
    assert ref
    for first in ("Duration:\n[x] Seasonal", "X\nDuration: Seasonal"):
        line = f"Area\n{first}\n"
        assert score_forms(ref, line + "[ ] Annual").score == 1
        both = score_forms(ref, line + "[x] Annual")
        assert [e.item for e in both.events if e.charged] == [1]
    orphan = score_forms(ref, "Area\nDuration: Seasonal\n[x] Annual")
    assert {e.item for e in orphan.events if e.charged} == {0, 1}
