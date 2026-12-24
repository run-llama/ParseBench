"""Printed period keys identify both values in a shared table cell."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_period_owns_year_and_amount_even_when_cells_reordered() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "value_type": "text", "label": ["Part D", label], "value": value}
            for period, year, amount in [("JAN", "2021", "120.00"), ("FEB", "2022", "328.15")]
            for label, value in [(f"Details of rent paid: {period} (year)", year), (f"{period} rent paid $", amount)]
        ]
    )
    assert ref
    header = "## Part D - Payments\n"
    cell = "FEB 2022 $ 328.15"
    line = f"| Details of rent paid (month and year) | {cell} | JAN 2021 $ 120.00 |"
    md = header + line
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("328.15", "120.00").replace("2021 $ 120.00", "2021 $ 328.15")).score < 1
    assert score_forms(ref, md.replace("2021", "2022")).score < 1
    assert score_forms(ref, md.replace("Part D", "Part C")).score < 1
    assert score_forms(ref, md.replace(cell, "")).score < 1
    assert score_forms(ref, md.replace(cell, cell + " | FEB 2022 $ 120.00")).score < 1
    assert score_forms(ref, md.replace(cell, "FEB 2022 $ -328.15")).score < 1


def test_answer_start_repeating_caption_suffix_is_not_a_second_caption() -> None:
    label = "Name and address of city bike station"
    value = "City Bike Station, 111 Main Street"
    ref = reference_from_rules(
        [
            {"type": "form_field", "value_type": "text", "label": label, "value": value},
            {"type": "form_field", "value_type": "text", "label": ["City Bike Orders", "Date"], "value": "2025-02-26"},
        ]
    )
    assert ref
    md = f"## City Bike Orders\n{label}: {value}\nDate: 2025-02-26"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("111", "123")).score < 1
    assert score_forms(ref, md + "\n" + label + ": Other location").score < 1


def test_blank_year_cannot_take_tokens_from_amount_or_next_period() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "value_type": "text", "label": ["Part D", label], "value": value}
            for label, value in [("Details of rent paid: JAN (year)", None), ("JAN rent paid $", "2021")]
        ]
    )
    assert ref
    md = "## Part D - Payments\n| Details of rent paid | JAN [___] $ 2021 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "2021")).score < 1
    assert score_forms(ref, md.replace("2021", "[___]")).score < 1


def test_periods_above_amounts_keep_their_own_column_in_each_band() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "value_type": "text", "label": ["Part D", label], "value": value}
            for period, year, amount in [
                ("JAN", "2021", "120.00"),
                ("FEB", "2022", "328.15"),
                ("MAR", "2023", "100.02"),
                ("APR", "2024", "422.16"),
            ]
            for label, value in [(f"Details of rent paid: {period} (year)", year), (f"{period} rent paid $", amount)]
        ]
    )
    assert ref
    md = (
        "## Part D - Payments\n<table>"
        '<tr><td rowspan="2">Details of rent paid (month and year)</td><td>JAN 2021</td><td>FEB 2022</td></tr>'
        "<tr><td>$ 120.00</td><td>$ 328.15</td></tr>"
        '<tr><td rowspan="2"></td><td>APR 2024</td><td>MAR 2023</td></tr>'
        "<tr><td>$ 422.16</td><td>$ 100.02</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("422.16", "100.02").replace("100.02</td></tr>", "422.16</td></tr>")).score < 1
    assert score_forms(ref, md.replace("<td>$ 120.00</td>", "")).score < 1
    assert score_forms(ref, md.replace("FEB 2022", "JAN 2022")).score < 1
    assert score_forms(ref, md.replace('rowspan="2"></td>', 'rowspan="2">Other</td>')).score < 1


def test_period_sublabels_cannot_supply_a_missing_or_conflicting_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Schedule D", label], "value_type": "text", "value": v}
            for period, year, amount in [("MAR", "2021", "12.90"), ("OCT", "2022", "45.70")]
            for label, v in [(f"Details of rent: {period} (year)", year), (f"{period} rent £", amount)]
        ]
    )
    assert ref
    march = "<td>MAR Year 2021<br/>Amount £ 12.90</td>"
    grid = (
        "Schedule D\n<table><tr><td rowspan='2'>Details of rent</td>"
        + march
        + "</tr><tr><td>OCT Yr. 2022<br/>Amount: £ 45.70</td></tr></table>"
    )
    assert score_forms(ref, grid).score == 1
    for bad in (
        grid.replace("2021", "2022"),
        grid.replace("12.90", ""),
        grid.replace("45.70", "12.90"),
        grid.replace("£", "$"),
        grid.replace("OCT", "MAR"),
        grid.replace(march, march + march.replace("12.90", "56.00")),
    ):
        assert score_forms(ref, bad).score < 1
