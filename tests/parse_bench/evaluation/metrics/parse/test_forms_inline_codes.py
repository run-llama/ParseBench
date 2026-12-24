"""Printed codes in captions and responses must remain attached to their own field."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_instruction_example_cannot_be_substituted_for_a_numbered_answer() -> None:
    loc = {"number": "18", "option": "If renewing the membership"}
    rule = {
        "type": "form_field",
        "id": "renew",
        "value_type": "checkbox",
        "value": False,
        "label": "18. If renewing the membership put ☒ in the box",
    }
    ref = forms_reference({"field_locations": {"renew": loc}}, [rule])
    assert ref
    md = "18. If renewing the membership put ☒ in the box"
    assert score_forms(ref, md + " [ ]").score == 1
    assert score_forms(ref, md.replace("☒", "") + " [ ]").score == 1
    for wrong in (md, md + " [x]", md + " [ ] [x]", md.replace("18.", "19.") + " [ ]", md + " [ ]\n" + md + " [x]"):
        assert score_forms(ref, wrong).score < 1


def test_a_mark_can_precede_a_repeated_margin_code_only_with_its_own_caption() -> None:
    loc = {"anchor": "Attach a receipt", "option": "iii", "after": True}
    rule = {
        "type": "form_field",
        "id": "third",
        "value_type": "checkbox",
        "value": True,
        "label": ["Reason", "(iii) Delivery abroad. Attach a receipt", "(iii)"],
    }
    ref = forms_reference({"field_locations": {"third": loc}}, [rule])
    assert ref
    md = "(iii) Delivery abroad. Attach a receipt"
    assert score_forms(ref, "[x] " + md).score == 1
    assert score_forms(ref, md.replace("(iii)", "(iii) [x]")).score == 1
    for wrong in (
        "[ ] " + md,
        "[x] " + md.replace("iii", "ii"),
        "[x] " + md.replace("abroad", "locally"),
        "[x] " + md + "\n[ ] " + md,
        md + "\n[x] Next question",
        md + " (iii) (☒ one of (i), (ii) or (iii) as appropriate)",
    ):
        assert score_forms(ref, wrong).score < 1


def test_code_owns_the_single_mark_to_its_right_even_in_a_separate_cell() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "4GT Tick (A)", "value_type": "checkbox", "value": False},
            {"type": "form_field", "label": "4HF Tick (B)", "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": "4JZ Tick (C)", "value_type": "checkbox", "value": False},
        ]
    )
    assert ref
    header = "| 4JZ Tick [ ] |\n| 4HF Tick [x] |\n"
    assert score_forms(ref, header + "| 4GT Tick | [ ] |").score == 1
    assert score_forms(ref, header + "| 4GT Tick | [x] |").score < 1
    assert score_forms(ref, header + "| 4GT Tick | [ ] | [x] |").score < 1
    assert score_forms(ref, header + "| [x] | 4GT Tick | [ ] |").score < 1
    assert score_forms(ref, header + "| 4GT Tick | [ ] |\n| 4GT Tick | [x] |").score < 1


def test_detached_code_requires_the_complete_caption_and_its_own_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Monthly income : K12", "value_type": "text", "value": "173"}]
    )
    assert ref
    text = "Monthly income : 1 7 3\nK12 €"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("7", "9")).score < 1
    assert score_forms(ref, text.replace("1 7 3", "[___]") + "\nOther: 173").score < 1
    assert score_forms(ref, text + "\n" + text.replace("7", "8")).score < 1
    assert score_forms(ref, text + "\nMonthly income : K12 187").score < 1


def test_margin_number_binds_only_its_own_cost_with_full_caption() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": ["First trip", "9 Days attended 391"], "value": "52"}])
    assert ref
    line = "[391] Days attended: 52"
    table = "<table><tr><td>9</td><td>Days attended</td><td></td><td>52</td><td></td><td>391</td></tr></table>"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, table).score == 1
    for wrong in (
        line.replace("52", "35"),
        line.replace("391", "392"),
        table.replace("52", "53"),
        table.replace(">9<", ">8<"),
        table.replace("391", "392"),
        table.replace("attended", "absent"),
        table + table,
    ):
        assert score_forms(ref, wrong).score < 1


def test_number_sign_variants_preserve_the_label_and_not_the_answer() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "N°", "value_type": "text", "value": "529"}])
    assert ref
    assert score_forms(ref, "Nº: 529").score == 1
    assert score_forms(ref, "Nº: 539").score < 1
    assert score_forms(ref, "Nº: [___]").score < 1


def test_plain_no_keeps_the_ordinal_caption_without_matching_a_checkbox() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Nº Account", "value_type": "text", "value": "481"},
            {"type": "form_field", "label": "Nº", "value_type": "text", "value": "732"},
        ]
    )
    assert ref
    for md in ("No Account: 481\nNo: 732", "N° Account: 481\nN°: 732"):
        assert score_forms(ref, md).score == 1
        assert score_forms(ref, md.replace("481", "732")).score < 1
        assert score_forms(ref, md.replace("732", "481")).score < 1
    assert score_forms(ref, "No Account: 481\nNo [ ]\nElsewhere: 732").score < 1


def test_amount_can_repeat_the_question_after_the_options_but_not_after_another_field() -> None:
    prompt = "Is any balance outstanding?"
    ref = Reference([Item("text", "4a " + prompt), Item("box", "No", state=True, ctx=prompt)], [], "rules")
    form = f"4 a {prompt}\n[x] No\n[ ] Yes\n4 a {prompt}: [___]"
    assert score_forms(ref, form).score == 1
    for wrong in ("12", "", "[___]\n4 a " + prompt + ": 12"):
        assert score_forms(ref, form.replace("[___]", wrong)).score < 1
    assert score_forms(ref, form.replace("[ ] Yes", "[ ] Yes\n5 Expenses: 50")).score < 1


def test_joined_row_code_requires_the_own_amount_even_if_another_line_repeats_it() -> None:
    loc = FieldLocation(number="4")
    ref = Reference([Item("text", "4 a Net income (2 + 3)", "1,500", location=loc)], [], "rules")
    form = "[4a] Net income: 1,500\n[4c] Total before tax: 1,500"
    assert score_forms(ref, form).score == 1
    for wrong in ("1,510", "", "- 1,500", "1,500\n[4a] Net income: [___]"):
        assert score_forms(ref, form.replace("1,500", wrong, 1)).score < 1
    assert score_forms(ref, form.replace("4a", "4b")).score < 1


def test_numbered_date_requires_one_year_within_the_right_section() -> None:
    loc = FieldLocation(number="5", anchor="5 発行年月日")
    ref = Reference([Item("text", "年 Year", "2030", ctx="5 発行年月日 Issue date", location=loc)], [], "rules")
    form = "5 発行年月日 Issue date\n年 Year: 2030\n月 Month: 6"
    assert score_forms(ref, form).score == 1
    assert score_forms(ref, "5 発行年月日 2 0 3 0 年 6 月 1 日").score == 1
    grid = "<table><tr><td>5 発行年月日</td><td>2030</td><td>年</td></tr></table>"
    assert score_forms(ref, grid).score == 1
    for wrong in (
        form.replace("2030", "2031"),
        "5 発行年月日 Year 2 030",
        form.replace("5 発行", "4 発行"),
        form.replace("2030", "2030\nYear: 2031"),
        form.replace("2030", "[___]\n2030"),
        grid.replace("</td><td>2030", "</td></tr><tr><td>2030"),
        "5 発行年月日 2030 年 6 月 1 日\nIssue date: 1 June 2031",
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_signature_cannot_be_both_present_and_blank() -> None:
    ref = Reference([Item("sig", "Personal signature", state=True, ctx="Applicant")], [], "rules")
    line = "Applicant\nPersonal signature: Jordan Lane"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line + "\nPersonal signature: [___]").score < 1


def test_separate_terminal_code_keeps_the_entire_address_and_its_own_value() -> None:
    loc = FieldLocation(anchor="Depot address", until="Zone", body_span=3)
    code = FieldLocation(anchor="Zone", until="Contact number")
    ref = Reference(
        [
            Item("text", "Depot address", "47 Maple Street\nBristol\nEngland", location=loc),
            Item("text", "Zone", "6061", location=code),
        ],
        [],
        "rules",
    )
    for output in (
        "Depot address\n47 Maple Street\nBristol\nEngland 6061\nContact number",
        "Depot address\n## 47 Maple Street\nBristol\nEngland\nZone\n6061\n## Contact number",
        "Depot address: 47 Maple Street, Bristol, Zone 6061, England Contact number",
        "Depot address: 47 Maple Street Bristol England Zone 6061 Contact number",
    ):
        assert score_forms(ref, output).score == 1
        for word, idx in [("47", 0), ("Bristol", 0), ("England", 0), ("6061", 1)]:
            result = score_forms(ref, output.replace(word, "9090"))
            assert idx in {e.item for e in result.events if e.charged}
        assert score_forms(ref, output.replace("England", "")).score < 1
    assert score_forms(ref, "Depot address: 47 Maple Street Bristol England 6061 Contact number").score < 1
    code_lines = "Depot address: 47 Maple Street Bristol England\nZone {}\nZone {}\nContact number"
    assert score_forms(ref, code_lines.format("6061", "6061")).score == 1
    for wrong in (code_lines.format("6061", "5102"), code_lines.format("5102", "6061")):
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {1}
    reordered = "Depot address: 47 Maple Street, Bristol, Zone 6061, England Contact number"
    for wrong in ("[___] 6061", "6061 6061", "6061, France"):
        assert score_forms(ref, reordered.replace("6061", wrong)).score < 1


def test_extra_address_lines_before_a_printed_boundary_cannot_be_dropped() -> None:
    loc = FieldLocation(anchor="Depot address", until="Zone", body_span=3)
    ref = Reference(
        [Item("text", "Depot address", "47 Maple Street\nBristol", location=loc), Item("text", "Zone", "6061")],
        [],
        "rules",
    )
    for caption in ("Zone", "## Zone"):
        layout = "Depot address: 47 Maple Street\nBristol{}\n" + caption + ": 6061"
        assert score_forms(ref, layout.format("")).score == 1
        for extra in ("\nSheffield", "\n\n## Sheffield", "\n[ ] Bad", "\nA\nB\nC"):
            result = score_forms(ref, layout.format(extra))
            assert {e.item for e in result.events if e.charged} == {0}


def test_flattened_column_needs_the_printed_amount_code_and_its_neighbours() -> None:
    title = "Taxable benefit from employment"
    ref = reference_from_rules([{"type": "form_field", "label": [title, "1FG"], "value": "1234"}])
    assert ref
    ref.page_text = f"Salaries  1AB  1CD\n{title}  1FG  1HG\nIncome  1PX  1PY"
    md = f"{title}\nUnrelated heading\n1AB\n1FG 1234\n1PX"
    assert score_forms(ref, md).score == 1
    for wrong in ("1FG 1235", "1HG 1234", "1FG 1234 90", "1FG 1234\n1FG 90"):
        assert score_forms(ref, md.replace("1FG 1234", wrong)).score < 1


def test_boxed_codes_after_repeated_captions_keep_their_order_and_all_digits() -> None:
    fields = [("Prefix", "002"), ("Prefix", ""), ("District", ""), ("Parcel", ""), ("Area", "")]
    ref = reference_from_rules(
        [
            {"type": "form_field", "id": str(i), "value_type": "text", "label": ["Lots", name], "value": value}
            for i, (name, value) in enumerate(fields)
        ]
    )
    assert ref
    headers = "Prefix: District: Parcel: Area:"
    doc = f"Lots\n{headers} 0 0 2 L K 0 1 4 9 785\n{headers}"
    assert score_forms(ref, doc).score == 1
    for changed in ("0 0 9", "0 0", "0 0 2 7", "[___]", "", "0 0 8 0 0 2"):
        bad = score_forms(ref, doc.replace("0 0 2", changed))
        assert [e.item for e in bad.events] == [1]
