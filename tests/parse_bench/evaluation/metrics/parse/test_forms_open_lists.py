"""Continuation lines, lists and the independent inputs below them."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_free_list_requires_matching_rows_even_when_a_subtotal_is_missing() -> None:
    fields = [("Description", "Lease"), ("Amount", "2,300"), ("Description", "Rent"), ("Amount", "875")]
    rules = [
        {
            "type": "form_field",
            "id": str(i),
            "label": f"Annual plan {caption} ({i // 2 + 1})",
            "value_type": "text",
            "value": value,
        }
        for i, (caption, value) in enumerate(fields)
    ]
    locs = {
        str(i): {
            "prefix": "1 Annual plan",
            "anchor": "Description",
            "header": caption,
            "until": "Grand total annual plan",
            "width": 2,
            "body_rows": 2,
            "body_row": i // 2 + 1,
            "column": i % 2 + 1,
        }
        for i, (caption, _) in enumerate(fields)
    }
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref

    def misses(rows: str, title: str = "1 Annual plan") -> set[int]:
        text = f"{title}\n<table><tr><th>Description</th><th>Amount</th></tr>{rows}</table>"
        return {e.item for e in score_forms(ref, text).events if e.charged}

    flat = r"<tr><td>Lease\nRent</td><td>2,300\n875</td></tr>"
    normal = "<tr><td>Lease</td><td>2,300</td></tr><tr><td>Rent</td><td>875</td></tr>"
    assert not misses(flat)
    assert not misses(flat.replace(r"\n", "<br>"))
    assert not misses(normal + "<tr><td></td><td></td></tr>")
    assert misses(flat.replace("875", "89")) == {3}
    assert misses(flat.replace("Rent", "Misc")) == {2}
    assert misses(flat.replace(r"\n875", " 875"))
    assert misses(normal, "2 Other plan")
    assert misses(normal + normal)
    assert misses(normal + "<tr><td>Wrong</td><td>110</td></tr>")

    pairs = "1 Annual plan\nDescription\nAmount\nLease\n2,300\nRent\n875\nGrand total annual plan"
    pipes = (
        "1 Annual plan\n| Description | Amount | |---|---| | Lease | 2,300 | | Rent | 875 | "
        "| Grand total annual plan | 3,175 |"
    )
    for page in (pairs, pipes):
        assert score_forms(ref, page).score == 1
        for wrong in (
            page.replace("875", "85"),
            page.replace("Lease", "Misc"),
            page.replace("Rent", ""),
            page.replace("Amount", "Category"),
            page.replace("Lease", "Rent").replace("875", "2,300"),
            page + "\n" + page,
        ):
            assert score_forms(ref, wrong).score < 1
    assert score_forms(ref, pairs.replace("Grand total annual plan", "Grand total capital plan")).score < 1
    assert score_forms(ref, pipes.replace("|---|---|", "|---|")).score < 1


def test_repeated_heading_does_not_assign_first_answer_to_omitted_continuation() -> None:
    caption = "C. Registered trade name"
    ref = Reference([Item("text", caption, "Maple Co"), Item("text", caption + " (lines 2–3)")], [], "rules")
    header = f"## {caption}\n\n"
    output = header + "| Entry | Answer |\n|---|---|\n| Registered trade name | Maple Co |"
    assert {e.item for e in score_forms(ref, output).events if e.charged} == {1}
    for bad in (output.replace("Maple Co", "Oak Inc"), output.replace("Maple Co", "")):
        assert {e.item for e in score_forms(ref, bad).events if e.charged} == {0, 1}
    written = header + "Maple Co\n\n"
    assert score_forms(ref, written + "[___]\n\n[___]").score == 1
    for bad in ("[___]", "Oak Inc\n[___]", "[___]\nOak Inc", "[___]\n[x]", "[___]\n[___]\nOak Inc"):
        assert {e.item for e in score_forms(ref, written + bad).events if e.charged} == {1}
    duplicate = written + "[___]\n\n[___]\n\n" + written.replace("Maple Co", "Oak Inc") + "[___]\n\n[___]"
    assert {e.item for e in score_forms(ref, duplicate).events if e.charged} == {0, 1}


def test_colspan_padding_cannot_hide_entry_before_an_adjacent_printed_instruction() -> None:
    caption = "Additional notes (date each entry)"
    instruction = "Check here if you submitted the full set of documents required for electronic filing."
    ref = forms_reference(
        {"printed_text": caption + "  " + instruction},
        [{"type": "form_field", "id": "notes", "label": caption, "value_type": "text", "value": ""}],
    )
    assert ref
    md = f'<table><tr><td colspan="3">{caption}<br/>{instruction}</td></tr></table>'
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(instruction, "Approved 18.06.2026 " + instruction)).score < 1
    assert score_forms(ref, md.replace(instruction, "Approved 18.06.2026" + instruction)).score < 1


def test_multiline_address_requires_an_uninterrupted_table_tail() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "Office address",
                "value_type": "text",
                "value": "42 Birch Road\nFloor 5\nLondon",
            }
        ]
    )
    assert ref
    md = (
        '<table><tr><td rowspan="2">Office address</td><td>42 Birch Road</td></tr>'
        "<tr><td>Floor 5</td></tr><tr><td></td><td>London</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Floor 5", "Floor 3")).score < 1
    assert score_forms(ref, md.replace("<td></td>", "<td>Birthplace</td>")).score < 1
    assert score_forms(ref, md.replace("</table>", "<tr><td></td><td>Paris</td></tr></table>")).score < 1


def test_repeated_continuation_labels_must_keep_the_same_owner() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Delivery", "value_type": "text", "value": "24 Hill Street\nUnit 3\nParis"}]
    )
    assert ref
    md = "Delivery: 24 Hill Street\nDelivery (cont): Unit 3\nDelivery (cont): Paris\n\n## Billing information"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Delivery (cont): Paris", "Billing (cont): Paris")).score < 1
    assert score_forms(ref, md.replace("Paris", "Nice")).score < 1


def test_date_mask_before_caption_cannot_consume_the_label_or_hide_wrong_date() -> None:
    ref = Reference([Item("text", "Date of issue: (dd/mm/yyyy)", value="13/05/2015")], [], "rules")
    line = "(dd/mm/yyyy) Date of issue: 13/05/2015"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("13/05", "14/05")).score < 1


def test_ruled_span_does_not_read_adjacent_records_in_a_compact_grid() -> None:
    loc = FieldLocation(
        anchor="Start time", header="Start time", body_row=1, body_rows=6, body_span=3, column=1, width=2
    )
    ref = Reference([Item("text", "11 Wind rating — Start time", location=loc)], [], "rules")
    table = (
        "<table><tr><th>Activity</th><th>Start time</th><th>End</th></tr>"
        "<tr><td>11 Wind rating</td><td></td><td></td></tr>"
        "<tr><td>12 Meeting</td><td>84</td><td></td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("<td></td>", "<td>84</td>", 1)).score < 1


def test_date_role_uses_the_preceding_signature_without_matching_declaration_prose() -> None:
    ref = Reference(
        [
            Item("sig", "Signature of first applicant", state=True),
            Item("sig", "Signature of first applicant’s legal representative", state=False),
            Item("text", "9 Date (legal representative)"),
        ],
        [],
        "rules",
    )
    line = (
        "## 9 Statement\nThe first applicant, the first applicant’s legal representative and the witness must sign.\n"
        "Signature of first applicant [signature: Kate]\nDate Day Month Year: 01/03/2024\n"
        "Signature of first applicant’s legal representative [___]\nDate Day Month Year: [___]"
    )
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line[:-5] + "01/03/2024").score < 1


def test_printed_question_after_an_arrow_cannot_be_an_invented_answer() -> None:
    printed = "2 Payment Card Other\nPlease check your billing address carefully"
    ref = Reference(
        [
            Item("anchor", "Payment"),
            Item("box", "Card", ctx="Payment", state=True),
            Item("box", "Other", ctx="Payment", state=False),
            Item("text", "Other", ctx="Payment"),
        ],
        [],
        "rules",
        page_text=printed,
    )
    text = "2 Payment Card [x] Other [ ] ▶ Please check your billing address carefully"
    assert [e.kind for e in score_forms(ref, text).events if e.charged] == ["empty field omitted"]
    assert [e.kind for e in score_forms(ref, text.replace("▶", "▶ Cash 88")).events if e.charged] == ["invented value"]


def test_one_blank_shared_by_questions_rejects_an_answer_after_either_option_group() -> None:
    loc = FieldLocation(anchor="7 Site access", choices="Pass Fail", until="Attach photos", body_span=5)
    paper = "7 Site access Pass Fail\nand signs\n8 Equipment Pass Fail\nAttach photos"
    ref = Reference([Item("text", "7/8 Explanations", location=loc)], [], "rules", page_text=paper)
    text = "7 Site access and signs Pass [x] Fail [ ] ▶ [___]\n8 Equipment Pass [x] Fail [ ]\nAttach photos"
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("[___]", ""),
        text.replace("[___]", "Blocked"),
        text.replace("Attach", "Broken\nAttach"),
        text.replace("8 Equipment", "8 Supplies"),
        text.replace("8 Equipment", "8 Equipment [___]"),
        text.replace("▶ [___]", "").replace("Attach", "[___]\nAttach"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_empty_middle_address_row_cannot_borrow_the_last_line() -> None:
    locs = {str(i): {"anchor": "Address", "column": i, "width": 3} for i in [1, 2, 3]}
    rules = [
        {"type": "form_field", "id": str(i), "label": f"Address (line {i})", "value_type": "text", "value": v}
        for i, v in enumerate(["12 Lane", "", "Hillside"], 1)
    ]
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    table = "| Address | 12 Lane |\n| | |\n| | Hillside |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("| | |", "| | Apt 5 |")).score < 1
    assert score_forms(ref, table.replace("| | |\n", "")).score < 1
    assert score_forms(ref, table.replace("| | |", "| Name | |")).score < 1


def test_repeated_caption_suffix_in_instructions_is_not_an_inserted_entry() -> None:
    caption = "9. Credit for an employee working outside the region"
    instruction = "If an employee working outside the region needs a credit, enter the amount requested below."
    ref = forms_reference(
        {"printed_text": caption + " — " + instruction},
        [{"type": "form_field", "id": "request", "label": caption, "value_type": "text", "value": ""}],
    )
    assert ref
    md = f'<table><tr><td colspan="3">{caption} — {instruction}</td></tr></table>'
    assert score_forms(ref, md).score == 1
    for extra in ("175 " + instruction, instruction + " 175"):
        assert score_forms(ref, md.replace(instruction, extra)).score < 1


def test_multiline_exact_matching_keeps_signs_mail_separators_and_empty_slots() -> None:
    for label, first, last, wrong in (
        ("Totals", "100", "200", "−200"),
        ("Contacts", "one@example.org", "two@example.org", "two example.org"),
    ):
        ref = Reference([Item("text", label, first + "\n" + last)], [], "rules")
        table = f"| {label} | {first} |\n| | {last} |"
        repeated = f"{label}: {first}\n{label} (cont): {last}"
        for md in (table, repeated, f"{label}: {first} {last}"):
            assert score_forms(ref, md).score == 1
            assert score_forms(ref, md.replace(last, wrong)).score < 1
        assert score_forms(ref, table.replace(last, "[___] | " + last)).score < 1
