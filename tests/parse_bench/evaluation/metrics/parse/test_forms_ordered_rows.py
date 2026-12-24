"""Ordered form rows with a single caption and multiple answers."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_numbered_continuation_inherits_only_a_complete_unambiguous_grid() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} Owner 1 — {label} — Unit {j}", "value_type": "text", "value": v}
            for code, label, vals in [
                (101, "Date", ("2018", "")),
                (102, "Price", ("81", "39")),
                (103, "Net", ("53", "")),
            ]
            for j, v in enumerate(vals, 1)
        ]
    )
    assert ref
    ref.page_text = "10 Owner 1\nUnit 1 Unit 2\n101 Date\nTotal revenue\n102 Price\n103 Net (l. 102)"
    header = "10 Owner 1\n| | | Unit 1 | Unit 2 |\n| 101 | Date | 2018 | |\n"
    body = "| 102 | Price | 81 | 39 |\n| 103 | Net (I. 102) | 53 | |"
    text = header + "## Total revenue\n" + body
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("53 | |", "53 | 7 |"),
        text.replace("53 | |", " | 53 |"),
        text.replace("53 | |", "53 |"),
        text.replace("81 | 39", "39 | 81"),
        text.replace("103", "104"),
        text.replace("I. 102", "I. 105"),
        text.replace("Total revenue", "Other owner"),
        text + "\n\n" + body.replace("53", "62"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_ordered_amounts_do_not_borrow_from_neighbors_or_the_total() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"125 Net income — {key}", "value_type": "text", "value": value}
            for key, value in [("column 1", "1 234"), ("column 2", "321"), ("column 3", None), ("total", "1 555")]
        ]
    )
    assert ref
    line = "125 Net income 1 234 + 321 + [___] = 1 555"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("1 234 + 321", "321 + 1 234")).score < 1
    assert score_forms(ref, line.replace("1 555", "1 556")).score < 1
    assert score_forms(ref, line.replace(" + [___]", "")).score < 1
    assert score_forms(ref, line + "\n" + line).score < 1


def test_flat_amount_columns_reject_a_swap_or_missing_placeholder() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"321 Withholding — colonne {i}", "value_type": "text", "value": value}
            for i, value in enumerate(["137", "243", None], 1)
        ]
    )
    assert ref
    assert score_forms(ref, "321 Withholding 137 243 [___]").score == 1
    assert score_forms(ref, "**321 Withholding:** 137 | 243 | [___]").score == 1
    assert score_forms(ref, "**321 Withholding:** 243 | 137 | [___]").score < 1
    assert score_forms(ref, "321 Withholding 243 137 [___]").score < 1
    assert score_forms(ref, "321 Withholding 137 243").score < 1


def test_headerless_grid_requires_the_entire_repeated_column_sequence() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for first, second in [("300", "31"), ("121", None), (None, None)]
            for label, value in [("350 Paid", first), ("351 Refund", second)]
        ]
    )
    assert ref
    grid = "## 350 Paid wages\n| | | | |\n| 350 Paid | 300 | 121 | |\n| 351 Refund | 31 | | |"
    assert score_forms(ref, grid).score == 1
    assert score_forms(ref, grid.replace("300 | 121", "121 | 300")).score < 1
    assert score_forms(ref, grid.replace("31 | |", "31 |")).score < 1
    assert score_forms(ref, grid + "\n\n" + grid).score < 1


def test_named_grid_follows_column_header_and_numbered_section() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"352 Employer 2 — Amount — Pay {i}", "value_type": "text", "value": value}
            for i, value in enumerate(["71", "48"], 1)
        ]
    )
    assert ref
    grid = "## 35 Employer 2\n| | Pay 2 | Pay 1 |\n| 352 Amount | 48 | 71 |"
    assert score_forms(ref, grid).score == 1
    assert score_forms(ref, grid.replace("Employer 2", "Employer 1")).score < 1
    assert score_forms(ref, grid.replace("Pay 2", "Pay 1")).score < 1
    assert score_forms(ref, grid.replace("48 | 71", "71 | 48")).score < 1


def test_split_row_under_plain_or_nested_section_keeps_exact_owner_and_cells() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"411 Payer 2 — Amount — Pay {i}", "value_type": "text", "value": v}
            for i, v in enumerate(["71", "48", ""], 1)
        ]
    )
    assert ref
    ref.page_text = "40 Payer 2\n410 Identification\nPay 1 Pay 2 Pay 3\n411 Amount"
    grid = "| | | Pay 1 | Pay 2 | Pay 3 |\n| 411 | Amount | 71 | 48 | |"
    for title in ("40 Payer 2", "40\n\nPayer 2", "## 40 Payer 2\n## 410 Identification", "| 40 | Payer 2 | |\n"):
        text = title + "\n\n" + grid
        assert score_forms(ref, text).score == 1
        assert score_forms(ref, text.replace("Payer 2", "Payer 3")).score < 1
    text = "40 Payer 2\n" + grid
    for wrong in (
        text.replace("40", "42"),
        text.replace("71 | 48", "48 | 71"),
        text.replace("48 | |", "48 | 8 |"),
        text.replace("411", "412"),
        text.replace("Amount", "Charges"),
        text.replace("Pay 3", "Pay 2"),
        text + "\n\n" + grid.replace("71", "96"),
        "40 Payer 2\n42 Payer 3\n" + grid,
    ):
        assert score_forms(ref, wrong).score < 1
    combined = grid.replace("| | |", "| |").replace("411 | Amount", "411 Amount")
    assert score_forms(ref, "40 Payer 3\n" + combined).score < 1
    assert score_forms(ref, "42 Payer 2\n" + combined).score < 1


def test_row_names_after_a_table_cannot_claim_the_next_tables_values() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} Owner 1 — {label} — Unit {j}", "value": v}
            for code, label, values in (
                (101, "Date", ("2019", "2016", "")),
                (102, "Price", ("81", "39", "")),
                (103, "Net", ("53", "42", "")),
            )
            for j, v in enumerate(values, 1)
        ]
    )
    assert ref
    ref.page_text = "10 Owner 1\nUnit 1 Unit 2 Unit 3\n101 Date\n102 Price paid\nRevenue\n103 Net"
    text = (
        "## 10 Owner 1\n| Unit 1 | Unit 2 | Unit 3 |\n| 2019 | 2016 | |\n| 81 | 39 | |\n\n"
        "101 Date\n102 Price paid\n## Revenue\n| | | Unit 1 | Unit 2 | Unit 3 |\n| 103 | Net | 53 | 42 | |"
    )
    assert score_forms(ref, text).score == 1
    for target, label in (("2016", "101"), ("39", "102"), ("42", "103")):
        result = score_forms(ref, text.replace(target + " | |", target + " | 708 |"))
        assert [e.label.split()[0] for e in result.events if e.charged] == [label]
    for malformed in (text.replace("102 Price paid", "103 Net"), text.replace("81 | 39", "39 | 81")):
        assert score_forms(ref, malformed).score < 1
