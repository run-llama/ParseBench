"""Printed row and column ownership in flattened forms."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_flat_blank_cells_require_their_row_code_and_ordered_column_headings() -> None:
    rules = []
    locations = {}
    for row in ("3D", "3E"):
        for j, header in enumerate(("Project name", "Costs"), 1):
            rid = f"{row}_{j}"
            rules.append({"type": "form_field", "label": f"Group 3 — {row} {header}", "value": "", "id": rid})
            locations[rid] = {"row": row, "header": header, "column": j, "width": 2}
    ref = reference_from_rules(rules, locations=locations)
    assert ref
    output = "Project name: Costs\n3D: [___] [___]\n3E: [___] [___]"
    assert score_forms(ref, output).score == 1
    for wrong in (
        output.replace("3D:", "3E:"),
        output.replace("Project name: Costs", "Costs: Project name"),
        output.replace("3E: [___] [___]", "3E: [___]"),
        output + "\n3D: [___] 888",
    ):
        assert score_forms(ref, wrong).score < 1
    for value, item in (("Travel [___]", 2), ("[___] 882", 3)):
        result = score_forms(ref, output.replace("3E: [___] [___]", f"3E: {value}"))
        assert {e.item for e in result.events if e.charged} == {item}


def test_carried_amounts_do_not_share_credit_across_an_arrow() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "4870 Add fees.", "value": "189.40"},
            {"type": "form_field", "label": "(21) Amount from line 4870", "value": "189.40"},
            {"type": "form_field", "label": "Add taxes.", "value": ""},
            {"type": "form_field", "label": "(26) Add taxes", "value": ""},
        ]
    )
    assert ref
    output = "Add fees. 4870 = 189.40 ► – 189.40 **21**\nAdd taxes. = [___] ►\n\n+ [___] 26"
    assert score_forms(ref, output).score == 1
    for old, new, item in (
        ("= 189.40", "= 100.00", 0),
        ("– 189.40", "– 199.99", 1),
        ("= [___]", "= 38.00", 2),
        ("+ [___]", "+ 75.00", 3),
        ("– 189.40 **21**", "", 1),
        ("**21**", "**25**", 1),
    ):
        result = score_forms(ref, output.replace(old, new))
        assert any(e.item == item and e.charged for e in result.events)
    assert score_forms(ref, output + "\nAdd fees. 4870 = 500.00 ► – 500.00 21").score < 1


def test_write_in_detail_cannot_supply_a_missing_amount_or_override_another_row() -> None:
    coord = {"anchor": "Parts (specify):", "width": 2, "row": "5R", "number": "6102"}
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Parts (specify)", "id": "detail", "value": "Panel"},
            {"type": "form_field", "label": "6102 — 5R Parts", "id": "amount", "value": "39.99"},
        ],
        locations={"detail": dict(coord, column=1), "amount": dict(coord, column=2)},
    )
    assert ref
    output = "Parts (specify): Panel 6102 5R: 39.99"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, "Parts (specify): Panel\n5R 6102 + 39.99").score == 1
    for wrong in ("39.99", "5R", "6102", "Panel"):
        assert score_forms(ref, output.replace(wrong, "")).score < 1
    assert score_forms(ref, output + "\n" + output.replace("39.99", "79.50")).score < 1


def test_repeated_credit_caption_requires_the_matching_numbered_heading() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "4881 Price", "value": "56.78"},
            {"type": "form_field", "label": ["Rebate", "4882 (6) Credit"], "value": ""},
        ]
    )
    assert ref
    md = "6 Rebate\nPrice 4881 56.78\nCredit 4882 + [___]"
    assert score_forms(ref, md).score == 1
    for bad in (md.replace("6 Rebate", "7 Rebate"), md.replace("[___]", "12.30")):
        assert score_forms(ref, bad).score < 1


def test_numbered_paragraph_must_match_the_printed_conditions_up_to_next_row() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "2. Family rate", "value": "320.90"}])
    assert ref
    ref.page_text = "2. Family rate - Deduct the following:\n• Household expenses\nUp to 5,000.00.\n3. Other rate"
    page = "**2. Family rate** - Deduct the following:\n- Household expenses\nUp to 5,000.00. 320.90\n**3. Other rate**"
    assert score_forms(ref, page).score == 1
    assert score_forms(ref, page.replace("320.90", "234.56")).score < 1
    assert score_forms(ref, page.replace("320.90", "")).score < 1


def test_arrow_code_follows_the_entire_printed_note_and_requires_one_answer() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "v Total capital costs", "value": "800.00"}])
    assert ref
    ref.source = "tree"
    ref.page_text = "Total capital costs (subtract personal ► v\nuse first)"
    page = "Total capital costs (subtract personal use first) ► v: 800.00"
    assert score_forms(ref, page).score == 1
    for bad in (page.replace("800.00", "123.99"), page + "\n" + page.replace("800.00", "600.00")):
        assert score_forms(ref, bad).score < 1


def test_equation_answers_are_read_by_slot_without_recomputing_the_result() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "First price:", "value": "320.00"},
            {"type": "form_field", "label": "Discount:", "value": "45.00"},
            {"type": "form_field", "label": "7 First price: − Discount:", "value": "260.00"},
        ]
    )
    assert ref
    ref.page_text = "First price: - Discount: = 7"
    page = "7 First price: 320.00 – Discount: 45.00 = 260.00"
    assert score_forms(ref, page).score == 1
    for i, answer in enumerate(("320.00", "45.00", "260.00")):
        changed = score_forms(ref, page.replace(answer, "275.00"))
        assert {e.item for e in changed.events if e.charged} == {i}


def test_annotated_sentence_stops_before_the_continuation_and_next_checkbox() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Supplier", "id": "seller", "value": "Harbour Group"}],
        locations={"seller": {"anchor": "I (Supplier)", "until": ", headquartered in"}},
    )
    assert ref
    output = "I (Supplier) Harbour Group, headquartered in [ ] Canada"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("Harbour Group", "Harbour")).score < 1


def test_option_and_attachment_with_the_same_caption_can_have_different_states() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Period", "Other period"], "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": ["Period", "Other period"], "value": "180 days"},
        ]
    )
    assert ref
    output = "Period\n[x] Other period 180 days"
    assert score_forms(ref, output).score == 1
    for old, new in (("[x]", "[ ]"), ("180", "75")):
        assert score_forms(ref, output.replace(old, new)).score < 1


def test_subheadings_must_share_an_owner_and_must_not_repeat() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Place of issue", "id": "place", "value": "Kelowna, BC"}],
        locations={"place": {"anchor": "Place of issue", "header": "City\nProvince"}},
    )
    assert ref
    output = "Place of issue\nCity: Kelowna,\nProvince: BC"
    assert score_forms(ref, output).score == 1
    for altered in (output.replace("BC", "ON"), output.replace("City: Kelowna,", ""), output + "\nProvince: ON"):
        assert score_forms(ref, altered).score < 1


def test_option_owns_the_mark_before_its_inputs_not_the_next_choice() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Validity — period (Start/End)", "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": "Start", "value": "03"},
            {"type": "form_field", "label": "End", "value": "19"},
            {"type": "form_field", "label": ["Validity", "Unknown"], "value_type": "checkbox", "value": False},
        ]
    )
    assert ref
    ref.page_text = "Validity\nProvide details below.\nStart End Unknown"
    output = "Validity\nProvide details below.\n[x]\nStart: 03\nEnd: 19\n[ ] Unknown"
    assert score_forms(ref, output).score == 1
    for bad in (output.replace("[x]", "[ ]"), output.replace("[x]\n", "")):
        assert score_forms(ref, bad).score < 1


def test_inline_amount_is_distinct_from_the_description_after_the_currency_sign() -> None:
    loc = {"anchor": "Enter awards and details.", "unit": "$", "width": 2}
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Award amount", "id": "price", "value": "85.98"},
            {"type": "form_field", "label": "Description", "id": "detail", "value": "Team prize"},
        ],
        locations={"price": dict(loc, column=1), "detail": dict(loc, column=2)},
    )
    assert ref
    output = "Enter awards and details. $ 85.98 Team prize"
    assert score_forms(ref, output).score == 1
    for item, wrong in enumerate((output.replace("85.98", "12.99"), output.replace("Team", "Individual"))):
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {item}
    assert score_forms(ref, "Enter awards and details. $ Team prize 85.98").score < 1


def test_signature_anchored_after_a_printed_note_requires_a_signed_marker() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Signature of member", "id": "sig", "value_type": "signature", "value": True}],
        locations={"sig": {"anchor": "Signature of member (see part 9)"}},
    )
    assert ref
    output = "**Signature of member** (see part 9): [signature: Jordan Doe]"
    assert score_forms(ref, output).score == 1
    empty = output.replace("[signature: Jordan Doe]", "[___]")
    assert score_forms(ref, empty).score < 1
    assert score_forms(ref, output + "\n" + empty).score < 1


def test_unit_after_dotted_option_requires_the_same_unit_in_the_repeated_prompt() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "A4 Charge % of the total bill", "value_type": "checkbox", "value": False},
            {"type": "form_field", "label": "% of the total bill.", "id": "amount", "value": ""},
        ],
        locations={"amount": {"anchor": "Charge % of the total bill.", "unit": "%"}},
    )
    assert ref
    output = "[ ] Charge ... % of the total bill.\nCharge % of the total [___]"
    assert score_forms(ref, output).score == 1
    for bad in (
        output.replace("[___]", "8"),
        output.replace("Charge %", "Charge $"),
        output + "\nCharge % of the total 11",
    ):
        assert score_forms(ref, bad).score < 1


def test_repeated_country_prompt_is_bound_by_both_numbered_headings() -> None:
    rules = [
        {"type": "form_field", "label": "A9 Country", "value": "Belgium", "id": "home"},
        {"type": "form_field", "label": "A10 Country", "value": "", "id": "away"},
    ]
    ref = reference_from_rules(
        rules,
        locations={
            "home": {"anchor": "A9", "until": "A10", "header": "Country"},
            "away": {"anchor": "A10", "until": "A11", "header": "Country"},
        },
    )
    assert ref
    output = (
        "**A9**\nHome address: 31 Grove Rd\nTown: Antwerp\nCountry Belgium\n"
        "**A10**\nWork address: [___]\nTown: [___]\nCountry [___]\n**A11**"
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("Country Belgium", "Country [___]").replace(
        "Country [___]\n**A11", "Country Belgium\n**A11"
    )
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}


def test_printed_amount_limits_and_row_codes_do_not_count_as_answers() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "81100 (16) Allowed expenses", "value": "32.89"},
            {"type": "form_field", "label": "Line 9015 Net expenses", "value": "22.89"},
        ]
    )
    assert ref
    ref.page_text = "Allowed expenses (maximum $200.00) 81100 + 16\nNet expenses: amount 7A minus line 8A 9015"
    output = (
        "Allowed expenses **(maximum $200.00)** **81100** + 32.89 •16\n"
        "9015 **Net expenses**: amount 7A **minus** line 8A: 22.89"
    )
    assert score_forms(ref, output).score == 1
    for target, value in enumerate(("32.89", "22.89")):
        bad = score_forms(ref, output.replace(value, "200.00"))
        assert {e.item for e in bad.events if e.charged} == {target}


def test_printed_margin_binds_the_amount_across_cells_and_ignores_emphasis() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "81100 (16) Allowed expenses", "value": "32.89"},
            {"type": "form_field", "label": "81200 Add previous rows", "value": "87.13"},
        ]
    )
    assert ref
    ref.page_text = "Allowed expenses (maximum $200.00) 81100 + •16\nAdd previous rows 81200 = ◄ - 17"
    first = "Allowed expenses **(maximum $200.00)** **81100** + 32.89 • **16**"
    total = "Add previous rows 81200 = 87.13 ◄ – 87.13 **17**"
    grid = (
        "<table><tr><td>Allowed expenses (maximum $200.00)</td><td>81100</td>"
        "<td colspan='2'>+ 32.89</td><td>• 16</td></tr></table>"
    )
    wrapped = grid.replace("</td><td>81100", "</td></tr><tr><td></td><td>81100")
    for row in (first, grid, wrapped):
        page = row + "\n" + total
        assert score_forms(ref, page).score == 1
        for wrong in ("200.00", "−32.89", "32.89 74.11", "32,.89", "[___]"):
            assert score_forms(ref, page.replace("32.89", wrong)).field_matches == {0: False, 1: True}
        assert score_forms(ref, page.replace("16", "18")).field_matches[0] is False
        assert score_forms(ref, page.replace("87.13", "28.00", 1)).field_matches == {0: True, 1: False}

    for invalid in (
        first + "\nAllowed expenses 81100 = 35.67 16",
        first.replace("32.89 • **16**", "32.8916"),
        grid.replace(">+ 32.89", ">+ 32.89</td></tr><tr><td>"),
        grid.replace(">• 16", ">• 16</td><td>72.83"),
    ):
        assert not score_forms(ref, invalid + "\n" + total).field_matches[0]


def test_repeated_numbered_blank_cannot_hide_a_contradictory_copy() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "81100 (16) Allowed expenses", "value": None}])
    assert ref
    ref.page_text = "Allowed expenses 81100 + 16"
    row = "<table><tr><td>Allowed expenses</td><td>81100 +</td><td></td><td>16</td></tr></table>"
    assert score_forms(ref, row).score == 1
    explicit = row.replace("<td></td>", "<td>[___]</td>")
    assert score_forms(ref, row + explicit).score == 1
    for extra in ("813.92", "0.00", "12", "apples"):
        bad = explicit.replace("[___]", extra)
        assert not score_forms(ref, row + bad).field_matches[0]
        assert not score_forms(ref, bad + row).field_matches[0]
    assert not score_forms(ref, row.replace("16", "19")).field_matches[0]
    assert not score_forms(ref, row.replace("81100", "81105")).field_matches[0]
    assert not score_forms(ref, "81100 Allowed expenses + 81100 • 16").field_matches[0]


def test_explicit_blank_at_the_end_of_a_numbered_prompt_only_counts_once() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "73145 (9) Office expenses", "value": ""},
            {"type": "form_field", "label": "73146 Total expenses", "value": "49.80"},
        ]
    )
    assert ref
    ref.page_text = "Office expenses 73145 + 9\nTotal expenses 73146 = ► – 10"
    row = "- **Office expenses 73145 9:** [___]"
    total = "- **Total expenses 73146 10:**\n  - : 49.80\n  - : 49.80"
    page = row + "\n" + total
    assert score_forms(ref, page).score == 1
    for wrong in (page.replace("73145", "83145"), page + "\n" + row.replace("[___]", "0.00")):
        assert score_forms(ref, wrong).field_matches == {0: False, 1: True}
    for wrong in (page.replace("49.80", "58.30", 1), page[:-5] + "48.90", page + "\n  - : 0.00"):
        assert score_forms(ref, wrong).field_matches == {0: True, 1: False}


def test_amounts_use_their_own_printed_code_even_in_a_short_table() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "82101 Mileage credit", "value": "45.00"},
            {"type": "form_field", "label": "82102 Equipment grant", "value": ""},
        ]
    )
    assert ref
    ref.page_text = "Mileage credit 82101\nEquipment grant 82102"
    grid = (
        "<table><tr><td>Mileage credit</td><td>82101</td><td>45.00</td></tr>"
        "<tr><td>Equipment grant</td><td>82102</td><td></td></tr></table>"
    )
    assert score_forms(ref, grid).score == 1
    explicit = grid.replace("<td></td>", "<td>[___]</td>")
    assert score_forms(ref, grid + explicit).score == 1
    for wrong in (grid.replace("45.00", "54.00"), grid.replace("82101", "82111")):
        assert score_forms(ref, grid + wrong).field_matches == {0: False, 1: True}
    assert score_forms(ref, explicit.replace("[___]", "0.00")).field_matches == {0: True, 1: False}


def test_amount_code_after_a_detail_prompt_is_not_an_invented_answer() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": name, "value": ""} for name in ("(details):", "83211 (12) Other expenses")]
    )
    assert ref
    ref.page_text = "Other expenses (details): 83211 + 12"
    assert score_forms(ref, ref.page_text).score == 1
    assert not score_forms(ref, ref.page_text.replace("83211", "supplies 83211")).field_matches[0]


def test_sibling_code_is_part_of_a_nested_amount_prompt() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "73145 (9) Studio income — Net", "value": ""}])
    assert ref
    ref.page_text = "Studio income Gross 71142 Net 73145 + 9"
    row = (
        "<table><tr><td>Studio income</td><td>Gross 71142</td><td>19.87</td>"
        "<td>Net 73145</td><td>+</td><td>9</td><td>[___]</td></tr></table>"
    )
    assert score_forms(ref, row).score == 1
    for wrong in ("71142", "73145", "Studio income", "Net"):
        assert not score_forms(ref, row.replace(wrong, "Wrong")).field_matches[0]
    assert not score_forms(ref, row.replace("[___]", "19.87")).field_matches[0]


def test_an_arrow_separates_two_numbered_inputs_even_if_one_has_unexpected_text() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "73146 Total expenses", "value": ""},
            {"type": "form_field", "label": "(10) Amount from line 73146", "value": ""},
        ]
    )
    assert ref
    ref.page_text = "Total expenses 73146 = ► – 10"
    grid = (
        "<table><tr><td>Total expenses</td><td>73146</td><td>=</td><td>[___]</td>"
        "<td>◄</td><td>–</td><td>[___]</td><td>10</td></tr></table>"
    )
    assert score_forms(ref, grid).score == 1
    assert score_forms(ref, grid.replace("[___]", "")).score == 1
    before, after = grid.split("◄")
    for invented in ("0.00", "12", "words"):
        assert score_forms(ref, before.replace("[___]", invented) + "◄" + after).field_matches == {0: False, 1: True}
        assert score_forms(ref, before + "◄" + after.replace("[___]", invented)).field_matches == {0: True, 1: False}
    assert score_forms(ref, grid.replace(">10<", ">11<")).field_matches == {0: False, 1: False}
    for bad in (grid.replace("73146", "73147"), grid.replace("Total expenses", "Total dues")):
        assert score_forms(ref, grid + bad).field_matches == {0: False, 1: False}
    label = "\n(10) Amount from line 73146: "
    assert score_forms(ref, grid + label + "34.00").field_matches == {0: True, 1: False}
    assert score_forms(ref, before + "◄" + after.replace("[___]", "34.00") + label + "[___]").field_matches == {
        0: True,
        1: False,
    }


def test_a_field_code_alone_is_not_an_empty_or_adjacent_column_answer() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "82101 Mileage credit", "value": "45.00"},
            {"type": "form_field", "label": "82102 Equipment grant", "value": ""},
        ]
    )
    assert ref
    ref.page_text = "Mileage credit 82101\nEquipment grant 82102"
    row = "<tr><td>Mileage credit</td><td>82101</td><td>45.00</td></tr>"
    blank = "<tr><td>Equipment grant</td><td>82102</td><td></td></tr>"
    for invalid in (
        blank.replace("<td></td>", ""),
        blank + "<tr><td></td><td></td><td>12.35</td></tr>",
    ):
        result = score_forms(ref, f"<table>{row}{invalid}</table>")
        assert result.field_matches == {0: True, 1: False}
    columns = "<tr><th>Title</th><th>ID</th><th>Current</th><th>Prior</th></tr>"
    shifted = row.replace("<td>45.00", "<td></td><td>45.00")
    assert not score_forms(ref, f"<table>{columns}{shifted}{blank}</table>").field_matches[0]


def test_moving_a_field_code_and_margin_together_cannot_relabel_the_previous_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "71600 (16) New equipment (use worksheet)", "value": ""},
            {"type": "form_field", "label": "71700 (17) Training costs", "value": ""},
        ]
    )
    assert ref
    ref.page_text = "New equipment (use worksheet) 71600 + 16\nTraining costs 71700 + 17"
    assert score_forms(ref, ref.page_text).score == 1
    shifted = "Allowable amount 71600 + 16\n" + ref.page_text.replace("71600 + 16", "71700 + 17")
    assert score_forms(ref, shifted).field_matches == {0: False, 1: False}
