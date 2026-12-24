"""Long malformed output must preserve ordinary scoring without repeated work."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_tree, score_forms


def test_long_whitespace_without_colon_is_not_an_extra_field():
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "Name", "value": "Pierre"}]}]
    )
    text = "Name: Pierre\n" + "&nbsp;" * 16000
    assert score_forms(ref, text).score == 1


def test_repeated_prose_does_not_change_field_association():
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "The full name", "value": "Pierre"}]}]
    )
    text = "The full name: Pierre\n" + 'The "' * 15000
    assert score_forms(ref, text).score == 1


def test_literal_table_markers_do_not_resolve_to_internal_tables() -> None:
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "Name", "value": "Ava"}]}]
    )
    assert score_forms(ref, "\x00T0\x00\nName: Ava").score == 1


def test_runaway_html_spans_do_not_abort_a_valid_field() -> None:
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "Name", "value": "Ava"}]}]
    )
    digits = "9" * 4500
    table = f'<table><tr><td colspan="{digits}" rowspan="{digits}">Note</td></tr></table>'
    assert score_forms(ref, table + "\nName: Ava").score == 1


def test_runaway_year_still_costs_credit_instead_of_raising() -> None:
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "Date", "value": "01/02/2025"}]}]
    )
    for base in ("01/02/", "January 2 "):
        assert score_forms(ref, "Date: " + base + "9" * 4500).score < 1
