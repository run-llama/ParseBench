"""Printed coordinates keep answers attached to their own table and ID."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Reference, forms_reference, score_forms


def test_same_first_header_requires_all_sibling_column_names() -> None:
    fields = {}
    rules = []
    for size, name, value in [(1, "Fees", "70"), (2, "Days", "8")]:
        for col, header in enumerate(("Client", name), 1):
            key = f"{name}{col}"
            fields[key] = {
                "anchor": "Client",
                "header": header,
                "column": col,
                "width": 2,
                "body_row": size,
                "body_rows": size,
            }
            rules.append(
                {
                    "type": "form_field",
                    "id": key,
                    "label": f"{name} row {size} — {header}",
                    "value": "Ada" if col == 1 else value,
                }
            )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    fees = "|Client|Fees|\n|---|---|\n|Ada|70|"
    days = "|Client|Days|\n|---|---|\n|Ben|2|\n|Ada|8|"
    md = days + "\n\n" + fees
    assert score_forms(ref, md).score == 1.0
    assert score_forms(ref, md.replace("Ada|8", "Ada|70")).score < 1
    assert score_forms(ref, md.replace("Days", "Fees")).score < 1
    assert score_forms(ref, md + "\n\n" + fees).score < 1


def test_printed_id_shares_merged_header_with_answer_in_each_block() -> None:
    ref = forms_reference(
        {"field_locations": {"due": {"row": "12", "anchor": "Tax", "width": 6, "column": 5, "header": "Tax"}}},
        [{"id": "due", "type": "form_field", "label": "12 — Tax", "value": "700"}],
    )
    assert ref
    md = (
        '<table><tr><th colspan="2">Tax</th><th>Fee</th><th colspan="2">Tax</th><th>Fee</th></tr>'
        "<tr><td>11</td><td>15</td><td></td><td>12</td><td>700</td><td></td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("700", "701"),
        md.replace(">12<", ">13<").replace(">11<", ">12<"),
        md.replace("<td>15</td>", ""),
        md + md,
    ):
        assert score_forms(ref, wrong).score < 1


def test_symbol_header_is_distinct_from_empty_header() -> None:
    ref = forms_reference(
        {
            "field_locations": {
                "pct": {"anchor": "Owner", "header": "(%)", "column": 2, "width": 2, "body_row": 1, "body_rows": 1}
            }
        },
        [{"id": "pct", "type": "form_field", "label": "Owner percentage", "value": ""}],
    )
    assert ref
    md = "| Owner | (%) |\n|---|---|\n| Ada | |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("(%)", "")).score < 1
    assert score_forms(ref, md.replace("Ada | |", "Ada | 12 |")).score < 1


def test_printed_instruction_can_follow_a_complete_grid_but_cannot_replace_a_row() -> None:
    note = "Please enter your registration number on the following page"
    ref = forms_reference(
        {
            "printed_text": note,
            "field_locations": {
                "due": {"anchor": "Name", "header": "Fee", "width": 2, "column": 2, "body_rows": 2, "body_row": 2}
            },
        },
        [{"id": "due", "type": "form_field", "label": "Fee for row two", "value": "940"}],
    )
    assert ref
    first = "<tr><td>A</td><td>12</td></tr>"
    md = (
        f"<table><tr><th>Name</th><th>Fee</th></tr>{first}"
        f'<tr><td>B</td><td>940</td></tr><tr><td colspan="2">{note}</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("940", "941")).score < 1
    assert score_forms(ref, md.replace(first, "")).score < 1
    assert score_forms(ref, md.replace(note, "123")).score < 1


def test_rectangular_blank_table_counts_only_visible_rows_and_rejects_inventions() -> None:
    loc = {}
    rules = []
    for row in (1, 2):
        for col, name in enumerate(("Name", "Fee"), 1):
            ident = f"{name}{row}"
            loc[ident] = {"anchor": "Name", "header": name, "width": 2, "body_rows": 2, "body_row": row, "column": col}
            rules.append({"type": "form_field", "id": ident, "label": f"{name} row {row}", "value": ""})
    ref = forms_reference({"field_locations": loc}, rules)
    assert ref
    md = "|Name|Fee|\n|---|---|\n| | |"
    assert {e.item for e in score_forms(ref, md).events if e.charged} == {2, 3}
    extra = md + "\n| | |\n| | |"
    assert score_forms(ref, extra).score == 1
    assert score_forms(ref, extra + "\n| |58|").score < 1
    assert score_forms(ref, extra + "\n| |[x]|").score < 1
    assert {e.item for e in score_forms(ref, md + "\n| |[x]|").events if e.charged} == {3}
    assert {e.item for e in score_forms(ref, md + "\n| |31|\n| | |").events if e.charged} == {3}


def test_missing_blank_beside_id_preserves_later_named_columns() -> None:
    fields = {"due": {"row": "12", "anchor": "Tax", "width": 6, "column": 6, "header": "Fee"}}
    ref = forms_reference(
        {"field_locations": fields}, [{"id": "due", "type": "form_field", "label": "12 — Fee", "value": "700"}]
    )
    assert ref
    md = "|Tax|Fee|Tax|Fee|\n|---|---|---|---|\n|11|15|12|700|"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("15|12|700", "700|12|15")).score < 1
    assert score_forms(ref, md.replace("12|700", "13|700")).score < 1
    assert score_forms(ref, md + "\n|11|15|12|900|").score < 1


def test_two_horizontal_groups_can_stack_only_as_complete_header_pairs() -> None:
    fields = {}
    rules = []
    for col, name in enumerate(("Name", "Fee", "Name", "Fee"), 1):
        fields[str(col)] = {"anchor": "Name", "header": name, "width": 4, "column": col, "body_rows": 1, "body_row": 1}
        rules.append(
            {"type": "form_field", "id": str(col), "label": f"Column {col}", "value": ["A", "10", "B", "20"][col - 1]}
        )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    md = "|Name|Fee|\n|---|---|\n|A|10|\n|Name|Fee|\n|B|20|"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("B|20", "B|10")).score < 1
    assert score_forms(ref, md.replace("|Name|Fee|\n|B", "|Name|Other|\n|B")).score < 1


def test_checked_text_cell_with_first_row_in_header_is_charged_at_its_physical_position() -> None:
    loc = {"anchor": "Name", "header": "Name", "width": 1, "column": 1, "body_rows": 2, "first_row_in_header": True}
    ref = forms_reference(
        {"field_locations": {str(n): dict(loc, body_row=n) for n in (1, 2)}},
        [{"type": "form_field", "label": "Name", "id": str(n), "value": ""} for n in (1, 2)],
    )
    assert ref
    table = "<table><tr><th>Name</th></tr><tr><td>[x]</td></tr></table>"
    assert {e.item for e in score_forms(ref, table).events if e.charged} == {1}


def _filing_dates() -> Reference:
    rules = [
        {"type": "form_field", "label": f"2.4 Date of {caption} — {part}", "value_type": "text", "value": value}
        for caption, values in [("the initial filing", ("12", "05", "2024")), ("the revised filing", ("", "", ""))]
        for part, value in zip(["Date", "Month", "Year"], values, strict=True)
    ]
    ref = forms_reference({}, rules)
    assert ref
    return ref


def test_column_dates_bind_by_exact_caption_and_unit_even_when_joined() -> None:
    ref = _filing_dates()
    lines = (
        "2.4 Date of\n<table><tr><th colspan='3'>The initial filing</th>"
        "<th colspan='3'>The revised filing</th></tr>"
        "<tr><td>Date12</td><td>Month 05</td><td>Year2024</td><td>Date</td><td>Month</td><td>Year</td></tr></table>"
    )
    assert score_forms(ref, lines).score == 1
    for wrong in (
        lines.replace("Date12", "Date10"),
        lines.replace("Month 05", "Month 05 09"),
        lines.replace("Year2024", "Year"),
        lines.replace("Date</td>", "Date12</td>"),
        lines.replace("initial", "replacement"),
        lines.replace("initial", "temp").replace("revised", "initial").replace("temp", "revised"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_flattening_three_date_columns_cannot_give_one_date_to_second_heading() -> None:
    ref = _filing_dates()
    title = "2.4 Date of\nThe initial filing\n"
    body = "The revised filing\nThe final ruling\nDate 12\nMonth 05\nYear 2024\n2.5 Remarks"
    result = score_forms(ref, title + body)
    assert result.score < 1
    assert all(not e.got for e in result.events if e.charged)


def test_closing_subtotal_is_preserved_in_merged_or_adjacent_table_row() -> None:
    footer = "Sub-total for all the school fees"
    loc = {
        "anchor": "Pupil",
        "header": "Pupil",
        "column": 1,
        "width": 2,
        "body_row": 1,
        "body_rows": 1,
        "until": footer,
    }
    ref = forms_reference(
        {"field_locations": {"a": loc}}, [{"id": "a", "type": "form_field", "label": "Child", "value": "Ada"}]
    )
    assert ref
    ref.page_text = footer
    grid = "<table><tr><th>Pupil</th><th>Fee</th></tr><tr><td>Ada</td><td>12</td></tr>"
    for end in (f'<tr><td colspan="2">{footer}</td></tr>', f"</table>\n<table><tr><td>{footer}</td><td>12</td></tr>"):
        md = grid + end + "</table>"
        assert score_forms(ref, md).score == 1
        assert score_forms(ref, md.replace("Ada", "Sam")).score < 1
        assert score_forms(ref, md.replace("school", "travel")).score < 1
        assert score_forms(ref, md + md).score < 1


def test_total_keeps_distinct_answers_under_matching_spans() -> None:
    loc = {"anchor": "Sales", "width": 4, "row": "Grand total"}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, header="Sales", column=3), "b": dict(loc, header="Cost", column=4)}},
        [
            {"type": "form_field", "value_type": "text", "id": k, "label": "Grand total — " + h, "value": v}
            for k, h, v in [("a", "Sales", None), ("b", "Cost", "813")]
        ],
    )
    assert ref
    md = (
        '<table><tr><th colspan="6">Amounts</th></tr>'
        '<tr><th colspan="2"></th><th colspan="2">Sales</th><th colspan="2">Cost</th></tr>'
        '<tr><td colspan="2">Grand total</td><td colspan="2">. . ,</td><td colspan="2">813</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    for i, index in enumerate((md.index(". . ,"), md.rindex("813"))):
        filled = md[:index] + "451" + md[index + (3 if i else 5) :]
        assert {e.item for e in score_forms(ref, filled).events if e.charged} == {i}
    assert score_forms(ref, md.replace('2">Sales', '1">Sales')).score < 1
    assert score_forms(ref, md + md).score < 1


def test_repeated_currency_guides_in_extra_empty_row_do_not_discard_real_data() -> None:
    fields = {}
    rules = []
    for row in (1, 2):
        for col, header in enumerate(("Country", "Tax"), 1):
            key = f"{row}_{col}"
            fields[key] = {
                "anchor": "Country",
                "header": header,
                "body_rows": 2,
                "body_row": row,
                "width": 2,
                "column": col,
                "until": "Tax total",
            }
            value = ("ABC", "120")[col - 1] if row == 1 else ""
            rules.append({"type": "form_field", "id": key, "label": f"{header} {row}", "value": value})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    for guide in ("£", "£ [ ] [ ]"):
        table = f"|Country|Tax|\n|---|---|\n|ABC|£ 120|\n||{guide}|\n||{guide}|\n\nTax total £ 120"
        assert score_forms(ref, table).score == 1
        changed = score_forms(ref, table.replace(f"||{guide}|", f"|XYZ|{guide}|", 1))
        assert {e.item for e in changed.events if e.charged} == {2}
        for wrong in ("£ 2", "£ [x]", "£ -"):
            assert score_forms(ref, table.replace(guide + "|\n\n", wrong + "|\n\n")).score < 1


def test_dated_record_requires_correct_cells_under_both_header_levels() -> None:
    labels = [
        ["2.3 Members", "Full name (member 1)"],
        "2.3 Member 1 — Admission — Date",
        ["2.3 Member 1", "Admission", "Month (MM)"],
        ["2.3 Member 1", "Admission", "Year (YYYY)"],
        "2.3 Member 1 — Branch",
    ]
    values = ["Alex", "12", "05", "2024", "West"]
    ref = forms_reference(
        {}, [{"type": "form_field", "label": k, "value": v} for k, v in zip(labels, values, strict=True)]
    )
    assert ref
    lines = ["Full name", "Admission", "Branch", "Date", "Month", "Year", *values]
    grid = (
        '<table><tr><th rowspan="2">Full name</th><th colspan="3">Admission</th><th rowspan="2">Branch</th></tr>'
        "<tr><th>Date</th><th>Month</th><th>Year</th></tr><tr><td>" + "</td><td>".join(values) + "</td></tr></table>"
    )
    for layout in ("\n".join(lines), grid):
        md = f"2.3 Details of members\n{layout}\n2.4 Remarks"
        assert score_forms(ref, md).score == 1
        for wrong in (
            md.replace("12", "11"),
            md.replace("12", "12 13"),
            md.replace("05", ""),
            md.replace("Admission", "Departure"),
            md.replace("Month", "Day"),
            md.replace("West", "East"),
            md + "\n" + md.replace("West", "South"),
        ):
            assert score_forms(ref, wrong).score < 1


def test_total_caption_in_multiple_cells_requires_a_complete_aligned_answer_band() -> None:
    loc = {"anchor": "Sales", "width": 4, "row": "Grand total 20"}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, header="Sales", column=3), "b": dict(loc, header="Cost", column=4)}},
        [
            {"type": "form_field", "value_type": "text", "id": k, "label": "Grand total 20 — " + h, "value": v}
            for k, h, v in [("a", "Sales", ""), ("b", "Cost", "362")]
        ],
    )
    assert ref
    md = "| | | | Sales | Cost |\n|---|---|---|---|---|\n| Grand | total | 20 | | 362 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("20 | |", "20 | 178 |")).score < 1
    assert score_forms(ref, md.replace("362", "")).score < 1
    assert score_forms(ref, md.replace("20 |", "21 |")).score < 1


def test_month_year_does_not_transfer_an_incorrect_component_or_credit_duplicate_dates() -> None:
    title = "Month/year of issue ❶"
    ref = forms_reference(
        {},
        [
            {"type": "form_field", "label": [title, "Month"], "value": "0 9"},
            {"type": "form_field", "label": [title, "Year"], "value": "2 0 1 4"},
        ],
    )
    assert ref
    ref.page_text = "Month/year of issue 1  X X  m m y y y y"

    def charged(text: str) -> set[int]:
        return {event.item for event in score_forms(ref, text).events if event.charged}

    line = title + ": 09/2014"
    assert not charged(line)
    assert charged(line.replace("09", "07")) == {1}
    assert charged(line.replace("2014", "2016")) == {2}
    assert charged(line + "\n" + line.replace("2014", "2015"))
    assert charged(line + "\n11/2010")
    assert charged(line + "\nMonth: 05\nYear: 2011")
    masked = "<table><tr><td>Month/year of issue¹</td><td>X X 0 9 2 0 1 4</td></tr></table>"
    assert not charged(masked)
    assert charged(masked.replace("0 9", "0 8")) == {1}
    assert charged(masked.replace("1 4", "1 5")) == {2}
    assert charged(masked.replace("1 4", "1 4 5"))
    assert not charged(masked.replace("0 9 2 0 1 4", "m0 m9 y2 y0 y1 y4"))
    assert charged(masked.replace("0 9 2 0 1 4", "m0 m9 m2 y0 y1 y4"))
    assert charged(masked.replace("issue", "expiry"))
    ref.page_text = ""
    assert charged(masked)
