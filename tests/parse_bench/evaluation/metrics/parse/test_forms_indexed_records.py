"""Printed row numbers and column headings identify individual repeated fields."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def errors(md: str, fields: list[tuple[str, bool | str | None]]) -> set[int]:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": label,
                "value_type": "checkbox" if isinstance(value, bool) else "text",
                "value": value,
            }
            for label, value in fields
        ]
    )
    assert ref is not None
    return {e.item for e in score_forms(ref, md).events if e.charged}


def test_printed_id_keeps_an_option_list_in_its_own_cell_after_reordering() -> None:
    fields: list[tuple[str, bool | str | None]] = [
        (f"Row No. {i} — Type {code}", i == 2 and code == "B") for i in [1, 2] for code in ["A", "B", "N.A."]
    ]
    md = "| Row No. | Type | Notes |\n| 2 | [ ] A [x] B [ ] N.A. | |\n| 1 | [ ] N.A. [ ] B [ ] A | |"
    assert not errors(md, fields)
    assert errors(md.replace("[x] B", "[ ] B"), fields) == {4}
    assert 4 in errors(md.replace("| 2 |", "| 1 |"), fields)
    assert 4 in errors(md.replace("[x] B", "[x] A"), fields)


def test_printed_instructions_do_not_supply_row_values() -> None:
    fields: list[tuple[str, bool | str | None]] = [("Row No. 1 — City", "Berlin"), ("Row No. 2 — City", None)]
    md = "| Row No. | City (include district) | Other |\n| 1 | Berlin | |\n| 2 | | |"
    assert not errors(md, fields)
    assert errors(md.replace("| 2 | |", "| 2 | Berlin |"), fields) == {1}
    assert errors(md.replace("Berlin", "Turin"), fields) == {0}


def test_adjacent_subcaptions_preserve_both_parts_of_a_compound_value() -> None:
    fields: list[tuple[str, bool | str | None]] = [("(Zip) (Town, region)", "10000 Berlin")]
    md = "(Zip): 10000\n(Town, region): Berlin"
    assert not errors(md, fields)
    assert errors(md.replace("10000", "20000"), fields)
    assert errors(md.replace("\n", "\n# Next\n"), fields)
