"""A narrow printed response cell may take a number or a checked state."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_checked_glyph_in_numbered_entry_counts_as_an_answer() -> None:
    label = "AB3 col. 1 — Purchase"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "id": "code", "value": ""},
            {"type": "form_field", "label": "AB3 col. 2 — Purchase", "value": "110"},
        ],
        locations={"code": {"code_entry": True}},
    )
    assert ref
    output = "AB3 Purchase\n1: [___]\n2: 110"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("[___]", "N/A")).score == 1
    assert score_forms(ref, output.replace("1: [___]", "")).score < 1
    assert score_forms(ref, output.replace("[___]", "[___]\n1: 2")).score < 1
    assert score_forms(ref, output.replace("1: [___]", "1 [___]")).score == 1
    assert score_forms(ref, output.replace("1: [___]", "1 [ ]")).score == 1
    for wrong in ("[x] 1: [___]", "1 [x]", "1 5", "1: [___]\n1 2"):
        assert score_forms(ref, output.replace("1: [___]", wrong)).score < 1
    for wrong in ("[x]", "☑", "00", "0 0", "2", "A"):
        result = score_forms(ref, output.replace("[___]", wrong))
        assert {e.label for e in result.events if e.charged} == {label}
    assert score_forms(ref, output.replace("2: 110", "2: 120")).score < 1


def test_stacked_code_cell_stays_under_its_own_number_and_row() -> None:
    label = "AA2 col. 4 — Code"
    ref = reference_from_rules(
        [{"type": "form_field", "label": label, "id": "code", "value": ""}],
        locations={"code": {"code_entry": True}},
    )
    assert ref
    output = (
        '<table><tr><th rowspan="2"></th><th>1 Name</th><th>2 Approved</th></tr>'
        "<tr><th>3 Year</th><th>4 Code</th></tr>"
        '<tr><td rowspan="2">AA1</td><td>Joe</td><td>[ ]</td></tr><tr><td>2024</td><td>1</td></tr>'
        '<tr><td rowspan="2">AA2</td><td>Ada</td><td>[x]</td></tr><tr><td>2025</td><td></td></tr></table>'
    )
    assert score_forms(ref, output).score == 1
    for wrong in ("[x]", "1", "00", "0 0"):
        assert score_forms(ref, output.replace("<td></td>", f"<td>{wrong}</td>")).score < 1
    assert score_forms(ref, output.replace("AA1", "AA2")).score < 1


def test_numbered_checkbox_in_legend_table_owns_only_its_column() -> None:
    rules = [
        {"type": "form_field", "label": f"Family row {n} — 8 Eligible", "value_type": "checkbox", "value": n == 1}
        for n in (1, 2)
    ]
    ref = reference_from_rules(rules)
    assert ref
    table = "## Family\nB = Buyer\nS = Seller\n\n| | Type | Eligible |\n| 1 | [ ] B | 8 [x] |\n| 2 | [x] S | [ ] |"
    assert score_forms(ref, table).score == 1
    for wrong in ("7 [x]", "[ ]", "[___]", "[x] [ ]"):
        assert score_forms(ref, table.replace("8 [x]", wrong)).score < 1
    assert score_forms(ref, table.replace("S | [ ]", "S | [x]")).score < 1


def test_stacked_code_number_inside_answer_cell_does_not_hide_wrong_entries() -> None:
    labels = [f"AA{n} col. 4 — Owner code" for n in (1, 2)]
    ref = reference_from_rules(
        [{"type": "form_field", "label": k, "id": k, "value": ""} for k in labels],
        locations={k: {"code_entry": True} for k in labels},
    )
    assert ref
    output = (
        "<table><tr><th></th><th>Name</th><th>Approved</th></tr>"
        "<tr><th></th><th>Year</th><th>Owner code</th></tr>"
        '<tr><td rowspan="2">AA1</td><td>Joe</td><td>[x]</td></tr>'
        "<tr><td>2024</td><td><sup>4</sup> [ ]</td></tr>"
        '<tr><td rowspan="2">AA2</td><td>Ada</td><td>[ ]</td></tr>'
        "<tr><td>2025</td><td><sup>4</sup> ___</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    for wrong in ("[x]", "1", "[ ] 2", "4", "[ ] [x]"):
        result = score_forms(ref, output.replace("[ ]", wrong, 1))
        assert [e.label for e in result.events if e.charged] == labels[:1]
    for conflict in ("<sup>3</sup>", "4", ""):
        assert score_forms(ref, output.replace("<sup>4</sup>", conflict, 1)).score < 1
    assert score_forms(ref, output.replace("AA1", "AA2")).score < 1
    assert score_forms(ref, "| AA1 | Owner code |\n| 1 | 4 [x] |").score == 0
