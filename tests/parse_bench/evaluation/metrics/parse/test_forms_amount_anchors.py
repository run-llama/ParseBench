from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_repeated_code_after_an_instruction_owns_its_amount_only() -> None:
    loc = {"anchor": "Include additional expenses", "number": "7c"}
    rule = {"type": "form_field", "id": "p", "label": "7c Fees", "value_type": "text", "value": "172"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    head = "c Fees [ ] Include additional expenses"
    for sep in (" ", "\n\n"):
        assert score_forms(ref, head + sep + "**7c** 172").score == 1
        assert score_forms(ref, head + sep + "**7c** 177").score < 1
    assert score_forms(ref, head + "\n7b: 172").score < 1
    assert score_forms(ref, head + "\n9 Other costs\n7c: 172").score < 1
    assert score_forms(ref, head + "\n7c: 172\n7c: 173").score < 1


def test_printed_choice_does_not_count_as_the_amount_after_it() -> None:
    loc = {"anchor": "Other earnings threshold $340", "after": True}
    rule = {"type": "form_field", "id": "p", "label": "7 Applicable threshold", "value_type": "text", "value": "340"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    head = "7 Applicable threshold\n• Income threshold $450\n• Other earnings threshold $340"
    assert score_forms(ref, head + ": 340").score == 1
    assert score_forms(ref, head + ": 450").score < 1
    assert score_forms(ref, head).score < 1
    assert score_forms(ref, head + ": -340").score < 1


def test_inline_response_stops_before_printed_continuation() -> None:
    loc = {"anchor": "The translator speaks", "until": "and confirmed all answers", "after": True}
    rule = {"type": "form_field", "id": "p", "label": "Language", "value_type": "text", "value": "Arabic"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    line = "The translator speaks Arabic, and confirmed all answers."
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("Arabic", "Spanish")).score < 1
    assert score_forms(ref, line.replace("Arabic", "[___]") + " Arabic").score < 1
    assert score_forms(ref, line + "\n" + line.replace("Arabic", "Chinese")).score < 1


def test_repeated_record_requires_separate_blank_after_complete_captions() -> None:
    loc = {"anchor": "4.", "option": "Book No Chapter No Page No", "after": True, "until": "5."}
    rule = {"type": "form_field", "id": "p", "label": "4. Details", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    header = "4.\nBook No: [___]\nChapter No: [___]\nPage No: [___]\n"
    assert score_forms(ref, header + "[___]\n5.").score == 1
    assert score_forms(ref, header + "5.\n[___]").score < 1
    assert score_forms(ref, header + "Incorrect\n5.").score < 1
    assert score_forms(ref, header.replace("Page No: [___]", "") + "[___]\n5.").score < 1


def test_heading_and_stop_keep_two_states_separate() -> None:
    loc = {"anchor": "5. New address", "option": "State", "until": "6. Country"}
    rule = {"type": "form_field", "id": "p", "label": "State", "value_type": "text", "value": "WA"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    text = "4. Former address\nState: IL\n5. New address\nState: WA\n6. Country: US"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("State: WA", "State: CA").replace("State: IL", "State: WA")).score < 1
    assert score_forms(ref, text.replace("State: WA", "State: IL\nState: WA")).score < 1
    assert score_forms(ref, text.replace("State: WA", "") + "\nState: WA").score < 1
    assert score_forms(ref, text.replace("State: WA", "").replace("State: IL", "State: WA")).score < 1


def test_grouped_answer_uses_its_own_slots_excluding_printed_examples() -> None:
    for unit, heading, expected, raw, bad, omitted in [
        ("cm", "5 Length", ["1", "0", "4"], "cm 104", "cm 140", "cm 14"),
        ("", "Code (for example (b)(9)(ii))", ["b", "6", ""], "(b)(6)( )", "(b)(6)(i)", "(b)(6)"),
    ]:
        locs = {
            str(i): {"anchor": heading, "option": unit, "column": i, "width": 3, "after": True} for i in range(1, 4)
        }
        rules = [
            {"type": "form_field", "id": str(i), "label": f"Answer {i}", "value_type": "text", "value": v}
            for i, v in enumerate(expected, 1)
        ]
        ref = forms_reference({"field_locations": locs}, rules)
        assert ref
        assert score_forms(ref, heading + "\n" + raw).score == 1
        spaced = "cm 1 0 4" if unit else "( b ) ( 6 ) ( )"
        assert score_forms(ref, heading + "\n" + spaced).score == 1
        assert score_forms(ref, heading + "\n" + spaced.replace("6", "5").replace("4", "3")).score < 1
        for other in (bad, omitted, raw + "\n" + bad):
            assert score_forms(ref, heading + "\n" + other).score < 1


def test_numbered_amount_below_cannot_substitute_for_detail_line() -> None:
    loc = {"anchor": "Give recipient and account code", "number": "7c", "after": True}
    rule = {"type": "form_field", "id": "p", "label": "7c Payee details", "value_type": "text", "value": "Bayview 438"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    raw = "Give recipient and account code: Bayview 438\n7c: 940"
    assert score_forms(ref, raw).score == 1
    assert score_forms(ref, raw.replace("7c", "7d")).score < 1
    assert score_forms(ref, raw.replace("438", "940")).score < 1
    assert score_forms(ref, raw.replace("7c: 940", "8 Details\n7c: 940")).score < 1


def test_inline_amount_cannot_consume_the_following_field_number() -> None:
    loc = {"anchor": "Other earnings threshold $340", "inline": True}
    rule = {"type": "form_field", "id": "p", "label": "7 Applicable threshold", "value_type": "text", "value": "8"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    head = "7 Applicable threshold\nIncome threshold $450\nOther earnings threshold $340"
    assert score_forms(ref, head + ": 8").score == 1
    assert score_forms(ref, head + "\n8\nOther costs").score < 1
    assert score_forms(ref, head + ": 9\n8\nOther costs").score < 1


def test_answer_under_a_shared_heading_does_not_erase_the_second_blank() -> None:
    title = "Enter the city and region (if known)"
    rules = [
        {"type": "form_field", "id": "a", "label": title, "value_type": "text", "value": ""},
        {"type": "form_field", "id": "b", "label": title + " (line 2)", "value_type": "text", "value": ""},
    ]
    ref = forms_reference({}, rules)
    assert ref

    def missing(a: str, b: str) -> set[int]:
        return {event.item for event in score_forms(ref, f"{title} {a}\n{b}\ng [ ] Elsewhere").events if event.charged}

    assert missing("[___]", "[___]") == set()
    assert missing("Lisbon", "[___]") == {0}
    assert missing("[___]", "Lisbon") == {1}
    assert missing("[___]", "") == {1}


def test_bracketed_blank_fields_preserve_an_appended_answer() -> None:
    rule = {"id": "city", "type": "form_field", "label": "Delivery city", "value_type": "text", "value": ""}
    ref = forms_reference({}, [rule])
    assert ref
    for marker in ["[blank box]", "[blank field]"]:
        assert score_forms(ref, "Delivery city: " + marker).score == 1
        assert score_forms(ref, "Delivery city: " + marker + " Paris").score < 1
        assert score_forms(ref, "Delivery city: " + marker[:-1] + " Paris]").score < 1


def test_full_header_rowspan_preserves_cells_below_a_blank_continuation() -> None:
    loc = {"row": "Total", "header": "Paid"}
    rule = {"type": "form_field", "id": "p", "label": "Receipts", "value_type": "text", "value": "16"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    table = (
        '<table><tr><th rowspan="2">Type</th><th rowspan="2">Due</th><th rowspan="2">Paid</th></tr>'
        "<tr></tr><tr><td>Total</td><td>32</td><td>16</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace(">16<", ">32<")).score < 1
    assert (
        score_forms(
            ref, table.replace('rowspan="2">Paid', ">Paid").replace("<tr></tr>", "<tr><td>Other</td></tr>")
        ).score
        < 1
    )


def test_repeated_line_prefix_does_not_hide_an_explicit_section_blank() -> None:
    loc = {"anchor": "4. Mailing Address", "option": "Region", "until": "5. Contact"}
    rules = [
        {"id": field, "type": "form_field", "label": ["Mailing Address", field], "value_type": "text", "value": ""}
        for field in ("Region", "Postcode")
    ]
    ref = forms_reference({"field_locations": {"Region": loc}}, rules)
    assert ref

    def missing(form: str) -> bool:
        md = f"3. Street Address\nRegion: NJ\n4. Mailing Address\n{form}\n5. Contact"
        return any(event.charged and event.label == "Region" for event in score_forms(ref, md).events)

    assert not missing("Town: ___ Region: ___ Postcode: ___")
    assert not missing("Part 2. 4. Region: ___\nPart 2. 4. Postcode: ___")
    assert missing("Town: ___ Region: ___ NY Postcode: ___")
    assert missing("Part 2. 3. Region: ___")
    assert missing("Town: ___ Region: ___ Postcode: ___\nPart 2. 4. Region: NY")


def test_only_an_isolated_mark_or_single_cell_fills_a_bounded_slot() -> None:
    label = "B. Effective Date"
    loc = {"anchor": "4. Changes", "option": label, "until": "C. Reference"}
    rule = {"id": "p", "type": "form_field", "label": ["Changes", label], "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref

    def score(answer: str) -> float:
        return score_forms(
            ref, f"## 4. Changes\n<table><tr><td>A.</td></tr></table>\n{label}\n{answer}\nC. Reference"
        ).score

    assert score("<empty/>") == 1
    assert score("<table><tr><td></td></tr></table>") == 1
    assert score("<table><tr><td>12/25/2024</td></tr></table>") < 1
    assert score("<empty/> extra") < 1
    assert score("") < 1


def test_a_repeated_line_id_after_a_wide_caption_binds_only_its_adjacent_amount() -> None:
    rule = {"type": "form_field", "id": "p", "label": "12a Payroll tax", "value_type": "text", "value": "1,000"}
    ref = forms_reference({}, [rule])
    assert ref

    def score(row: str) -> float:
        return score_forms(ref, f"<table>{row}</table>").score

    row = '<tr><td>a</td><td colspan="5">Payroll tax</td><td>12a</td><td>1,000</td><td></td></tr>'
    assert score(row) == 1
    assert score(row.replace("1,000", "1,250")) < 1
    assert score(row.replace("12a", "12b")) < 1
    assert score(row.replace("1,000", "</td><td>1,000")) < 1
    assert score(row + row.replace("1,000", "1,250")) < 1


def test_identical_prompt_delimits_a_mark_and_amount_only_when_both_roles_are_explicit() -> None:
    tail = "check the box for overseas earnings"
    prompt = "8 Earnings " + tail
    rules = [
        {"id": "m", "type": "form_field", "label": tail, "value_type": "checkbox", "value": False},
        {"id": "amt", "type": "form_field", "label": "8 Earnings", "value_type": "text", "value": "700"},
    ]
    ref = forms_reference({"field_locations": {"amt": {"number": "8", "anchor": tail}}}, rules)
    assert ref

    def missing(a: str, b: str) -> bool:
        md = f"{prompt}: {a}\n{prompt}: {b}"
        return any(e.charged and e.label == "8 Earnings" for e in score_forms(ref, md).events)

    assert not missing("[ ]", "700")
    assert missing("[ ]", "701")
    assert missing("[___]", "700")
    assert missing("701", "700")
    assert missing("[ ] 701", "700")


def test_a_repeated_heading_is_ignored_only_when_it_has_no_answer_or_mark() -> None:
    prompt = "8 Check this box if applicable"
    rules = [
        {"id": "m", "type": "form_field", "label": prompt, "value_type": "checkbox", "value": False},
        {"id": "amt", "type": "form_field", "label": "8 Details", "value_type": "text", "value": ""},
    ]
    ref = forms_reference({"field_locations": {"amt": {"after": True, "anchor": "box if applicable"}}}, rules)
    assert ref

    def missing(heading: str, answer: str = "[___]") -> bool:
        md = f"{prompt}: {heading}\n[ ] {prompt}\n{prompt}: {answer}"
        return any(e.charged and e.label == "8 Details" for e in score_forms(ref, md).events)

    assert not missing("")
    assert missing("", "AB")
    assert missing("[___]")
    assert missing("[ ]")


def test_unrelated_header_span_cannot_shift_a_complete_summary_band() -> None:
    fields = {"Paid": "16", "Credited": "29"}
    rules = [
        {"id": k, "type": "form_field", "label": ["Summary", k], "value_type": "text", "value": v}
        for k, v in fields.items()
    ]
    locs = {k: {"row": "Summary", "header": k} for k in fields}
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    header = '<tr><th>Month</th><th colspan="2">Details</th><th>Paid</th><th>Credited</th></tr>'
    detail = "<tr><td>June</td><td>1</td><td>4</td><td>8</td><td>18</td></tr>"
    row = "<tr><td>Summary</td><td></td><td></td><td>16</td><td>29</td></tr>"

    def score(last: str) -> float:
        return score_forms(ref, f"<table>{header}{detail}{last}</table>").score

    assert score(row) == 1
    assert score(row.replace("16", "19")) < 1
    assert score(row.replace("<td>16</td>", "<td colspan='2'>16</td>")) < 1
    assert score(row + row) < 1


def test_a_printed_example_is_not_a_second_range_answer() -> None:
    title = "Enter the occupied months, e.g. 03 - 08"
    rules = [
        {"type": "form_field", "id": name, "label": "Months — " + name, "value_type": "text", "value": ""}
        for name in ("from", "to")
    ]
    locs = {name: {"anchor": title, "column": col, "width": 2} for col, name in enumerate(("from", "to"), 1)}
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref

    def errors(answers: str) -> list[tuple[int, str]]:
        return [(e.item, e.kind) for e in score_forms(ref, title + " " + answers).events if e.charged]

    assert errors("[___]") == [(1, "empty field omitted")]
    assert errors("[___] - [___]") == []
    assert errors("[___]\n-\n[___]") == []
    assert errors("[___] -\n11") == [(1, "invented value")]
    assert errors("[___] - [___]\nOther: 04 - 10") == []
    assert errors("[___] - [___]\n04 - [___]") == [(0, "contradicting copy")]
    assert len(errors("[___] - [___]\n[___] - [___]")) == 2
    assert errors("04 - [___]") == [(0, "invented value")]
    assert errors("[___] - 11") == [(1, "invented value")]
    assert errors(" - [___]") == [(0, "empty field omitted")]
    assert len(errors("")) == 2


def test_numbered_amount_blank_stops_at_the_next_code_and_retains_both_digits() -> None:
    rules = []
    locs = {}
    for number in ("17", "18", "19"):
        for col, part in enumerate(("units", "cents"), 1):
            ident = number + part
            rules.append(
                {
                    "type": "form_field",
                    "id": ident,
                    "value_type": "text",
                    "value": "",
                    "label": number + ". Amount (" + part + ")",
                }
            )
            locs[ident] = {"part_of": number + ".", "width": 2, "column": col, "unit": ","}
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref

    def missing(row: str) -> set[int]:
        text = f"17. [___]\n{row}\n19. [___]"
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert missing("18. [___]") == set()
    assert missing("18. 48,[___]") == {2}
    assert missing("18. [___],25") == {3}
    assert missing("18. 48,25") == {2, 3}
    assert missing("18. [___]\n: **812345**") == {2, 3}
    assert missing("18. [___]\n48,25") == {2, 3}
    assert missing("18. [___]\n18. 48,25") == {2, 3}
    assert missing("18.") == {2, 3}
    assert missing("98. [___]") == {2, 3}

    # A line break inside a cell can separate the printed number from the amount.
    table = "<table><tr><td>17. <empty></td><td>18.<br><empty> ,{}</td><td>19. <empty></td></tr></table>"
    assert score_forms(ref, table.format("")).score == 1
    assert [(e.item, e.kind) for e in score_forms(ref, table.format("25")).events] == [(3, "invented value")]


def test_detached_image_placeholder_is_an_omission_not_an_invented_answer() -> None:
    loc = {"anchor": "Reporting period", "after": True}
    rule = {"type": "form_field", "id": "p", "label": "Year", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    for payload, severity in (
        ("![picture](clip.png)", "minor"),
        ("picture", "critical"),
        ("![2024](a.png)", "critical"),
    ):
        result = score_forms(ref, "Reporting period\n" + payload)
        assert [e.cls for e in result.events if e.charged] == [severity]


def test_parenthesized_description_ends_before_a_separately_numbered_amount() -> None:
    loc = {"anchor": "c Credit details (see guide)", "number": "7c"}
    ref = forms_reference(
        {"field_locations": {"p": loc}},
        [
            {"type": "form_field", "label": "Credit details (see guide):", "value": ""},
            {"type": "form_field", "id": "p", "label": "7c Credit details", "value": ""},
        ],
    )
    assert ref

    def charges(detail: str, amount: str) -> set[int]:
        md = f"**c** Credit details (see guide): {detail}\n7c: {amount}"
        return {e.item for e in score_forms(ref, md).events if e.charged}

    assert charges("92", "[___]") == {0}
    assert charges("92", "37") == {0, 1}
    assert 1 in charges("92 7c 37", "[___]")


def test_printed_inline_boundaries_exclude_neighbors_but_preserve_conflicts() -> None:
    loc = {"anchor": "年度年末調整の", "until": "申告書", "inline": True}
    rule = {"type": "form_field", "id": "p", "label": "＿申告書（種類）", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    heading = "令和7年度年末調整の[___]申告書"
    assert score_forms(ref, heading).score == 1
    for value in ("　", "確定", "確定 [___]", "[___] 5"):
        assert score_forms(ref, heading.replace("[___]", value)).score < 1
    assert score_forms(ref, heading + "\n" + heading.replace("[___]", "確定")).score < 1


def test_checkbox_writeins_require_every_slot_and_their_own_caption() -> None:
    options = [
        {"id": "owner", "type": "form_field", "label": "Other", "value_type": "checkbox", "value": False},
        *[
            {"id": str(j), "type": "form_field", "label": f"Other ({j})", "value_type": "text", "value": ""}
            for j in range(1, 4)
        ],
    ]
    limits = {"anchor": "Other", "until": "Next address", "width": 3, "inline": True}
    ref = forms_reference({"field_locations": {str(j): dict(limits, column=j) for j in range(1, 4)}}, options)
    assert ref
    line = "[ ] Other [___] [___] [___]\nNext address"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("\n", " [ ] ")).score == 1
    wrong = line.replace("] [___] [", "] 7 [")
    assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {2}
    repeated = line.replace("] [___] [", "] Other [")
    assert {e.item for e in score_forms(ref, repeated).events if e.charged} == {2}
    for bad in (line.replace("[___] ", "", 1), line + "\n" + wrong, line.replace("[___]\n", "[___]\nExtra\n")):
        assert score_forms(ref, bad).score < 1


def test_amount_spanning_details_stays_in_the_numbered_column() -> None:
    loc = {"anchor": "b Describe additional income", "number": "4b"}
    ref = forms_reference(
        {"field_locations": {"sum": loc, "text": {**loc, "after": True}}},
        [
            {"type": "form_field", "id": "sum", "label": "4b Describe additional income", "value": "271"},
            {"type": "form_field", "id": "text", "label": "4b Details", "value": "Art sales"},
        ],
    )
    assert ref
    md = (
        '<table><tr><td>b</td><td>Describe additional income</td><td>4b</td><td rowspan="2">271</td></tr>'
        "<tr><td></td><td>Art sales</td><td></td></tr></table>"
    )

    def charged(text: str) -> set[int]:
        return {event.item for event in score_forms(ref, text).events if event.charged}

    assert not charged(md)
    for wrong in ("34", "", "271 38"):
        assert charged(md.replace("271", wrong)) == {0}
    assert charged(md.replace("Art sales", "Other")) == {1}
    assert charged(md.replace("4b", "5b"))
    assert charged(md + "\n4b: 178")


def test_paired_cents_masks_are_not_answers_or_shared_blanks() -> None:
    caption = "Total paid this quarter"
    rules = [
        {"type": "form_field", "label": f"8 - {caption} — {owner}", "value_type": "text", "value": None}
        for owner in ("Applicant", "Partner")
    ]
    ref = forms_reference({"printed_text": f"Applicant  Partner\n8 - Accounts\n{caption}  .00  .00"}, rules)
    assert ref
    start = f"Applicant Partner\n## 8 - Accounts\n{caption} "
    separate = start + ".00 [___]\n" + caption + " .00 "
    assert score_forms(ref, separate + "[___]").score == 1
    assert score_forms(ref, separate + "72").score < 1
    line = start + "[___] .00 [___] .00"
    assert score_forms(ref, line).score == 1
    for value, item in (
        ("0.00 [___] .00", 0),
        ("[___] .00 95 .00", 1),
        ("[___] .00 00.00", 1),
        ("[___] .00 3.14", 1),
        ("2.15 [___] .00", 0),
    ):
        assert [(e.item, e.cls) for e in score_forms(ref, start + value).events if e.charged] == [(item, "critical")]
    for bad in (
        "[___] .00",
        "[x] [___] .00 [___] .00",
        "00 [___] .00",
        "[___] .00 [___] .00 [___] .00",
        "[___] 00.00 [___] .00",
    ):
        assert score_forms(ref, start + bad).score < 1
