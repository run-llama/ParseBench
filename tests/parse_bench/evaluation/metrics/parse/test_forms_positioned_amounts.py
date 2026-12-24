"""Printed grid coordinates survive flattened groups and checkbox row notes."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_ordered_amounts_require_complete_unambiguous_slots() -> None:
    caption = "Deductible expenses"
    ref = reference_from_rules(
        [
            {"id": str(i), "type": "form_field", "label": f"104 {caption} — Plan {i}", "value_type": "text", "value": v}
            for i, v in enumerate(("42", None, "8"), 1)
        ],
        locations={str(i): {"number": "104", "row": caption, "column": i, "width": 3} for i in range(1, 4)},
    )
    assert ref
    line = "Deductible expenses: 42 + [___] + 8"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, "104 Deductible expenses: 42 [___] 8").score == 1
    swapped = score_forms(ref, "Deductible expenses: 8 + [___] + 42")
    assert len({e.item for e in swapped.events if e.charged}) == 2
    assert score_forms(ref, line.replace("[___]", "50")).score < 1
    assert score_forms(ref, line.replace("[___] + ", "")).score < 1
    assert score_forms(ref, line + "\n" + line).score < 1
    assert score_forms(ref, "109 " + line).score < 1
    assert score_forms(ref, line.replace("42 +", "___ + 42 +")).score < 1


def test_checked_treatment_with_notes_keeps_its_fee_column() -> None:
    ref = reference_from_rules(
        [{"id": "amount", "type": "form_field", "label": ["Cost", "Visit"], "value_type": "text", "value": "42"}],
        locations={"amount": {"anchor": "Services", "row": "Visit", "header": "Cost"}},
    )
    assert ref
    md = "| Services | Cost |\n|---|---|\n| Visit [x] Date 12/03 | 42 |\n| Other [ ] | 13 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("42", "13").replace("Other [ ] | 13", "Other [ ] | 42")).score < 1
    assert score_forms(ref, md.replace("Visit [x]", "Visit abroad [x]")).score < 1
    assert score_forms(ref, md.replace("Services", "Payments")).score < 1


def test_repeated_headers_use_the_printed_subtotal_code_not_table_order() -> None:
    ref = reference_from_rules(
        [
            {
                "id": "amount",
                "type": "form_field",
                "label": "Income from capital, first investor",
                "value_type": "text",
                "value": "509",
            }
        ],
        locations={
            "amount": {
                "anchor": "Investor",
                "header": "Amount",
                "column": 2,
                "width": 3,
                "body_row": 1,
                "body_rows": 1,
                "until": "Subtotal",
                "number": "C23",
            }
        },
    )
    assert ref
    labor = "| Investor | Amount | |\n| Alex | 128 | |\n| Subtotal | 128 | C22 |"
    capital = "## Section 2\n| Investor | Amount | |\n| Iris | 509 | |\n| Subtotal | 509 | C23 |"
    assert score_forms(ref, labor + "\n\n" + capital).score == 1
    assert score_forms(ref, labor.replace("128", "509") + "\n\n" + capital.replace("509", "128")).score < 1
    assert score_forms(ref, labor + "\n\n" + capital.replace("C23", "C22")).score < 1


def test_separate_row_number_still_binds_third_amount() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["412 Transfer amount", "Column 3 of 3", "Payments to third party"],
                "value_type": "text",
                "value": "234",
            }
        ]
    )
    assert ref
    md = "| 412 | Transfer amount | 197 | 85 | 234 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("412", "413")).score < 1
    assert score_forms(ref, md.replace("85 | 234", "234 | 85")).score < 1


def test_repeated_codes_own_only_the_mark_after_the_instruction() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": code + " Foreign coverage", "value_type": "checkbox", "value": state}
            for code, state in (("4RE", False), ("4RF", True), ("4RG", False))
        ]
    )
    assert ref
    line = "Foreign coverage 4RE Tick [ ] 4RF Tick [x] 4RG Tick [ ]"
    assert score_forms(ref, line).score == 1
    swapped = score_forms(ref, line.replace("[ ] 4RF Tick [x]", "[x] 4RF Tick [ ]"))
    assert {e.item for e in swapped.events if e.charged} == {0, 1}
    assert score_forms(ref, line.replace("[x]", "")).score < 1
    assert score_forms(ref, line + "\n4RF Tick [ ]").score < 1


def test_repeated_address_captions_cannot_borrow_from_a_different_owner() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "c", "label": "Contact city", "value_type": "text", "value": "York"}],
        locations={"c": {"anchor": "Shipping address", "option": "City"}},
    )
    assert ref
    md = "## Billing address\nCity: Leeds\n## Shipping address\nCity: York"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Leeds", "York").removesuffix("City: York")).score < 1
    assert score_forms(ref, md + "\nCity: Leeds").score < 1
    assert score_forms(ref, md.replace("York", "Leeds")).score < 1


def test_signature_after_place_and_date_requires_an_actual_signature() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Signature", "At"], "value_type": "text", "value": "Rome"},
            {"type": "form_field", "label": ["Signature", "On"], "value_type": "text", "value": "10/11/2023"},
            {"type": "form_field", "label": "Signature of applicant", "value_type": "signature", "value": True},
        ]
    )
    assert ref
    md = "## Signature of applicant\nAt: Rome\nOn: 10/11/2023\n"
    assert score_forms(ref, md + "[signature: James Smith]").score == 1
    assert score_forms(ref, md + "[___]").score < 1
    assert score_forms(ref, md + "[signature: ___]").score < 1
    assert score_forms(ref, md + "## Witness\n[signature: Pat Green]").score < 1


def test_multiline_blank_requires_both_rows_under_the_same_header() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "a", "label": "Secondary address", "value_type": "text", "value": ""}],
        locations={"a": {"row": "Address", "header": "Secondary", "body_rows": 2}},
    )
    assert ref
    md = (
        "<table><tr><th></th><th>Primary</th><th>Secondary</th></tr>"
        '<tr><td rowspan="2">Address</td><td>12 Pine Way</td><td></td></tr>'
        "<tr><td>New York</td><td></td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("New York</td><td>", "New York</td><td>Vegas")).score < 1
    assert score_forms(ref, md.replace("12 Pine Way</td><td>", "12 Pine Way</td><td>Vegas")).score < 1
    assert score_forms(ref, md.replace("Secondary", "Other")).score < 1


def test_explicit_mail_separator_binds_local_and_domain_independently() -> None:
    ref = reference_from_rules(
        [
            {"id": str(i), "type": "form_field", "label": label, "value_type": "text", "value": v}
            for i, label, v in [(1, "Mail (local)", "alex"), (2, "Mail (domain)", "example.net")]
        ],
        locations={str(i): {"anchor": "Mail", "column": i, "width": 2, "unit": "@"} for i in (1, 2)},
    )
    assert ref
    assert score_forms(ref, "Mail: alex@example.net").score == 1
    assert score_forms(ref, "Mail: alex@").score < 1
    assert score_forms(ref, "Mail: example.net@alex").score < 1
    assert score_forms(ref, "Mail: alex@x@example.net").score < 1


def test_one_blank_cannot_cover_the_other_side_of_a_printed_mail_separator() -> None:
    ref = reference_from_rules(
        [
            {"id": str(i), "type": "form_field", "label": label, "value_type": "text", "value": ""}
            for i, label in [(1, "Applicant — Mail (local)"), (2, "Mail (domain)")]
        ],
        locations={str(i): {"anchor": "Mail", "column": i, "width": 2, "unit": "@"} for i in (1, 2)},
    )
    assert ref
    complete = "Mail: [___] @ [___]"
    assert score_forms(ref, complete).score == 1
    assert score_forms(ref, complete + "\nCountry: [___]").score == 1
    assert score_forms(ref, "Mail: [___]\n@\n[___]").score == 1
    assert score_forms(ref, complete + "\n[___] @ [___]").score < 1
    for extra, owner in [("[___] @ test.net", 1), ("other @ [___]", 0)]:
        events = score_forms(ref, complete + "\n" + extra).events
        assert [(e.item, e.cls) for e in events if e.charged] == [(owner, "critical")]
    for wrong in ("Mail:", "Mail: [___]"):
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {0, 1}
    for wrong, item in [("Mail: @ [___]", 0), ("Mail: [___] @", 1), (complete + "\nexample.net", 1)]:
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {item}


def test_wrapped_mailbox_cannot_drop_a_conflict_or_use_a_nearby_caption() -> None:
    ref = reference_from_rules(
        [
            {"id": str(i), "type": "form_field", "label": label, "value_type": "text", "value": v}
            for i, label, v in [(1, "Mail (local)", "alex.b"), (2, "Mail (domain)", "example.net")]
        ],
        locations={str(i): {"anchor": "Mail", "column": i, "width": 2, "unit": "@"} for i in (1, 2)},
    )
    assert ref
    for value in (
        "alex.b________@______example.net",
        "\n\nalex.b@example.net",
        "alex.b\n@ example.net",
        "alex.b @\nexample.net",
    ):
        assert score_forms(ref, "Mail: " + value).score == 1
    for value in (
        "alex.b@\nCountry: example.net",
        "alex.b@example.net\nother@example.net",
        "alex-b@example.net",
        "[___] @ [___]\nalex.b@example.net",
    ):
        assert score_forms(ref, "Mail: " + value).score < 1


def test_address_punctuation_cannot_move_a_message_to_another_mailbox() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Address", "value": "a.b@example.net"}])
    assert ref
    assert score_forms(ref, "Address: A.B @ example.net").score == 1
    assert score_forms(ref, "- **Address:** A.B\n- **@:** example.net").score == 1
    for value in ("a-b@example.net", "a_b@example.net", "a.b@example-net"):
        assert score_forms(ref, "Address: " + value).score < 1


def test_only_dotted_fill_lines_at_the_printed_mail_separator_are_optional() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Address", "value": "a.b@example.net"}])
    assert ref
    output = "Address: a.b ..... @ ..... example.net"
    ref.page_text = "Address\nOther field @"
    assert score_forms(ref, output).score < 1
    ref.page_text = "Address :  @"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, "Address: **a.b**........... **@** **example.net**").score == 1
    for value in (
        "a.b ..... @ example..net",
        "a..b ..... @ example.net",
        "a.b.....@example.net",
        "a.b ..... example.net @",
    ):
        assert score_forms(ref, "Address: " + value).score < 1


def test_second_mailbox_is_extra_only_inside_the_same_answer() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Address", "value": "a.b@example.net"}])
    assert ref
    output = "Address: a.b@example.net\n"
    assert score_forms(ref, output + "Alternate: c@example.com").score == 1
    assert score_forms(ref, output + "c@example.com").score < 1
    ref.page_text = "For questions write to c@example.com"
    assert score_forms(ref, output + "c@example.com").score == 1


def test_repeated_amount_cannot_hide_behind_missing_details() -> None:
    caption = "Enter the amount and its purpose"
    ref = reference_from_rules(
        [
            {"id": str(j), "type": "form_field", "label": label, "value_type": "text", "value": value}
            for j, (label, value) in enumerate([("Total paid", "12.50"), ("Reason", "Delivery")], 1)
        ],
        locations={str(j): {"anchor": caption, "unit": "$", "column": j, "width": 2} for j in (1, 2)},
    )
    assert ref
    line = caption + " $ 12.50 Delivery"
    assert score_forms(ref, line).score == 1
    for extra in (" $ 17.50", "\n$ 17.50", ":$17.50"):
        assert {e.item for e in score_forms(ref, line + "\n" + caption + extra).events if e.charged} == {0}


def test_detached_details_require_one_line_and_the_printed_boundary() -> None:
    caption = "Enter the amount and its purpose"
    note = "1 You must attach proof of payment."
    ref = reference_from_rules(
        [
            {"id": str(j), "type": "form_field", "label": label, "value_type": "text", "value": value}
            for j, (label, value) in enumerate([("Total paid", "12.50"), ("Payment purpose", "Delivery")], 1)
        ],
        locations={str(j): {"anchor": caption, "unit": "$", "column": j, "width": 2} for j in (1, 2)},
    )
    assert ref
    ref.page_text = caption + "\n$\n" + note
    form = caption + "\n$ 12.50\nDelivery\n" + note
    assert score_forms(ref, form).score == 1
    assert score_forms(ref, form.replace("Delivery", "Purpose: Delivery")).score == 1
    for wrong in ("Refund", "Destination: Delivery", "[___] Delivery", "Delivery\nMore", "-\nDelivery", "[x] Delivery"):
        assert {e.item for e in score_forms(ref, form.replace("Delivery", wrong)).events if e.charged} == {1}
    assert score_forms(ref, form.replace(note, "Other instructions")).score < 1
