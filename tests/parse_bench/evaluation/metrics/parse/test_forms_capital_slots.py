"""Printed coordinates keep income fields attached to their own rows and columns."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_abbreviated_column_identifies_only_its_own_box() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "302 — Property 1 — Homes owned under scheme X 25 %",
                "value_type": "checkbox",
                "value": True,
            }
        ]
    )
    assert ref
    md = (
        "302 Rental schemes\n"
        "<table><tr><th></th><th>Plan Y</th><th>Homes owned under the current scheme X 25 %</th></tr>"
        "<tr><td>Property 1</td><td>[ ]</td><td>[x]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ]", "[x]").replace("[x]</td></tr>", "[ ]</td></tr>")).score < 1
    assert score_forms(ref, md.replace("25 %", "30 %")).score < 1


def test_flat_lettered_headers_keep_dates_and_addends_in_their_own_slots() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{title} — Asset {col}", "value_type": "text", "value": v}
            for title, values in [
                ("201 Purchase date", ("25122024", None, None)),
                ("202 Net income", ("2 345", "125", None)),
            ]
            for col, v in zip("ABC", values, strict=True)
        ]
    )
    assert ref
    md = "Asset A Asset B Asset C\n201 Purchase date 25122024 [___] [___]\n202 Net income 2 345 + 125 + [___]"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("25122024", "25122025"),
        md.replace("2 345 + 125", "125 + 2 345"),
        md.replace(" + [___]", ""),
        md.replace("Asset A", "Asset B"),
        md + "\n202 Net income 150 + 125 + [___]",
    ]:
        assert score_forms(ref, wrong).score < 1


def test_rate_and_code_must_match_the_same_owner_before_reading_middle_cell() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"5 Income — Owner {owner} — {rate} % ({code})",
                "value_type": "text",
                "value": v,
            }
            for owner, rate, code, v in [
                (1, "5,3", "8AB", "589"),
                (1, "4,7", "8AC", None),
                (2, "5,3", "8AD", "265"),
                (2, "4,7", "8AE", None),
            ]
        ]
    )
    assert ref
    md = (
        "## 5 Annual totals\n"
        "\n"
        "| Income | | | | | | |\n"
        "| Owner 1 | 5,3% | 589 | 8AB | 4,7 % | | 8AC |\n"
        "| Owner 2 | 5,3% | 265 | 8AD | 4,7 % | | 8AE |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("589", "265")).score < 1
    assert score_forms(ref, md.replace("8AB", "8AD")).score < 1
    assert score_forms(ref, md.replace(" | | 8AE", " | 123 | 8AE")).score < 1


def test_embedded_identifier_distinguishes_the_base_row_from_its_suffix() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{row} — Asset 2", "value_type": "text", "value": v}
            for row, v in [("301 Repair costs", "150"), ("301bis Upgrade costs", "420"), ("302 Common charges", "176")]
        ]
    )
    assert ref
    md = (
        "| | Asset 1 | Asset 2 |\n"
        "| 301 Repair costs | | 150 |\n"
        "| 301 Bis Optional upgrade costs | | 420 |\n"
        "| Shared expenses 302 Common charges | | 176 |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("420", "150")).score < 1
    assert score_forms(ref, md.replace("302", "303")).score < 1


def test_repeated_record_requires_both_the_numbered_prompt_and_its_owner() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{n} Owner {owner} — Agent 1 (name and address)",
                "value_type": "text",
                "value": value,
            }
            for n, owner, value in [(411, 1, "Alex, Main St"), (421, 2, "Casey, Hill Rd")]
        ]
    )
    assert ref
    md = (
        "### 41 Owner 1\n411 Contact (name and address of agent)\nAgent 1 Alex, Main St\n"
        "### 42 Owner 2\n421 Contact (name and address of agent)\nAgent 1 Casey, Hill Rd"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("421", "411")).score < 1
    assert score_forms(ref, md.replace("Casey", "Alex")).score < 1


def test_numbered_agent_owns_address_on_next_line_without_borrowing_another_caption() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"411 Owner 1 — Agent {n} (name and address)",
                "value_type": "text",
                "value": v,
            }
            for n, v in [(1, "Alex, Main St"), (2, "Casey, Hill Rd")]
        ]
    )
    assert ref
    md = "### 41 Owner 1\n411 Contact (name and address of agent)\nAgent 1\nAlex, Main St\nAgent 2\nCasey, Hill Rd"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Alex, Main St\n", "")).score < 1
    assert score_forms(ref, md.replace("Agent 2", "Agent 1")).score < 1


def test_numbered_header_missing_corner_cannot_shift_amount_to_next_owner() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "302 Portfolio — Asset 2", "value_type": "text", "value": "176"}]
    )
    assert ref
    md = "| Asset 1 | Asset 2 | Asset 3 |\n| Expenses 302 Portfolio | 176 | 267 |"
    assert score_forms(ref, md).score < 1
    fixed = md.replace("| Asset 1", "| | Asset 1").replace("176 | 267 |", "267 | 176 | |")
    assert score_forms(ref, fixed).score == 1


def test_matching_column_spans_keep_blanks_separate_from_neighboring_amounts() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"302 Portfolio — Asset {n}", "value_type": "text", "value": v}
            for n, v in [(1, "176"), (2, None)]
        ]
    )
    assert ref
    md = (
        '<table><tr><th></th><th colspan="2">Asset 1</th><th colspan="2">Asset 2</th></tr>'
        '<tr><td>Expenses 302 Portfolio</td><td colspan="2">176</td><td colspan="2"></td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(">176<", "><").replace("></td></tr>", ">176</td></tr>")).score < 1
    assert score_forms(ref, md.replace('<td colspan="2">176</td>', "<td>176</td><td>50</td>")).score < 1


def test_repeated_record_headers_do_not_erase_answers_but_conflicting_copies_do() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"411 Owner 1 — Agent {n} (name and address)",
                "value_type": "text",
                "value": v,
            }
            for n, v in [(1, "Alex, Main St"), (2, "Casey, Hill Rd")]
        ]
    )
    assert ref
    response = (
        "### 41 Owner 1\n411 Contact (name and address of agent)\nAgent 1: Alex, Main St\nAgent 2: Casey, Hill Rd\n\n"
    )
    headers = "Agent 1\nAgent 2\n\n412 Amounts"
    assert score_forms(ref, response + "Agent 1  Agent 2\n412 Amounts").score == 1
    assert score_forms(ref, response + headers).score == 1
    assert score_forms(ref, response + headers.replace("Agent 1", "Agent 1: Robin, Lane")).score < 1


def test_grouped_amount_between_plus_signs_keeps_the_adjacent_blank_columns() -> None:
    rules = [{"type": "form_field", "id": x, "label": "Interest " + x, "value": ""} for x in "ABC"]
    locs = {
        x: {"row": "Interest from line 24", "number": "27", "column": i, "width": 3} for i, x in enumerate("ABC", 1)
    }
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    caption = "Interest from line 24: "
    for i, unit in enumerate("ABC"):
        pieces = ["[___]"] * 3
        pieces[i] = "12 345,60"
        result = score_forms(ref, caption + " + ".join(pieces))
        assert [e.label for e in result.events if e.charged] == ["Interest " + unit]
    for ambiguous in ("[___] + 12 345,60 + [___] + [___]", "[___] + 12 34 + [___]", "[___] 12 345 [___]"):
        result = score_forms(ref, caption + ambiguous)
        assert len({e.label for e in result.events if e.item >= 0}) == 3
