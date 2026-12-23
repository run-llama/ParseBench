from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_numbered_first_cell_and_date_prompt_keep_their_own_records() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"C4 A) Guest {i} — {column}", "value_type": "text", "value": value}
            for i, name, arrival in [(1, "John", None), (2, "Ruth", "2026-03-01")]
            for column, value in [("Guest name", name), ("Age", None), ("Date the guest arrived", arrival)]
        ]
    )
    assert ref
    header = "<tr><th>Guest name</th><th>Age</th><th>If known, enter the date the guest arrived (YYYY-MM-DD)</th></tr>"
    first = "<tr><td>1. John</td><td></td><td></td></tr>"
    second = "<tr><td>2. Ruth</td><td></td><td>2026-03-01</td></tr>"
    md = f"**A)** Guest details\n<table>{header}{first}{second}</table>"
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("2. Ruth", "1. Ruth"),
        md.replace(first, ""),
        md.replace("Ruth", "John"),
        md.replace("2026-03-01", "2026-03-02"),
        md.replace("guest arrived", "guest departed"),
        md.replace(first, first.replace("</td><td></td>", "</td><td>17</td>", 1)),
        md.replace("A)", "B)"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_numbered_heading_scopes_repeated_fields_and_separate_blanks() -> None:
    rules = [
        {"type": "form_field", "label": f"{n}. {caption}", "value_type": "text", "value": value}
        for n, name, city in [(3, "Jane", "Ottawa"), (4, None, None)]
        for caption, value in [("First name", name), ("City", city)]
    ]
    rules.extend(
        {"type": "form_field", "label": f"5. Other contacts ({i})", "value_type": "text", "value": value}
        for i, value in enumerate(["Sam", None, None], 1)
    )
    ref = reference_from_rules(rules)
    assert ref
    md = (
        "**3.**\nFirst name: Jane\nCity: Ottawa\n"
        "**4.**\nFirst name: [___]\nCity: [___]\n"
        "**5.** Any others?\nOther contacts: Sam [___] [___]"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("**4.**", "**3.**"),
        md.replace("City: Ottawa", "City: Montreal"),
        md.replace("City: [___]", "City: Ottawa"),
        md.rsplit(" ", 1)[0],
        md + " [___]",
        md.replace("Sam [___]", "[___] Sam"),
    ):
        assert score_forms(ref, wrong).score < 1
