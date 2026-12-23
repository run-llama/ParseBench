"""Printed question IDs, units and body rows disambiguate repeated form captions."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def errors(fields: list[tuple[str, str | bool]], md: str) -> set[int]:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": k,
                "value_type": "checkbox" if isinstance(v, bool) else "text",
                "value": v,
            }
            for k, v in fields
        ]
    )
    assert ref
    return {e.item for e in score_forms(ref, md).events if e.charged}


def test_inserted_second_city_does_not_contradict_the_first_city() -> None:
    fields: list[tuple[str, str | bool]] = [
        ("7A. Mailing address", "Oak Road"),
        ("City", "Leeds"),
        ("7A. County", "Yorkshire"),
        ("7B. City", ""),
        ("7B. County", ""),
    ]
    md = (
        "**7A.** Mailing address: Oak Road\nCity: Leeds\nCounty: Yorkshire\n"
        "**7B.** Home address\nCity: [___]\nCounty: [___]"
    )
    assert not errors(fields, md)
    assert errors(fields, md.replace("City: [___]", "City: York")) == {3}
    assert errors(fields, md.replace("7B.", "7C."))


def test_dollar_and_percentage_captions_follow_symbols_when_reordered() -> None:
    fields: list[tuple[str, str | bool]] = [
        ("8. $ Withholding tax (dollar amount)", ""),
        ("8. Withholding tax % (percentage)", "18"),
    ]
    md = "8. Deduction method\nWithholding tax %: 18\nWithholding tax $: [___]"
    assert not errors(fields, md)
    assert errors(fields, md.replace("%: 18", "%: [___]").replace("$: [___]", "$: 18")) == {0, 1}


def test_reordered_periods_and_options_preserve_both_levels_of_ownership() -> None:
    fields: list[tuple[str, str | bool]] = [
        (f"9 {letter}) {title} (YYYY-MM-DD)", value)
        for letter, value in [("a", ""), ("b", "2020-03-01")]
        for title in ["From", "To"]
    ]
    fields.extend(
        [
            ("Step 3 — Option 1 Phone", ""),
            ("Step 3 — Option 1 Extension", ""),
            ("Step 3 — Option 2 Phone", "1234567"),
            ("Step 3 — Option 2 Extension", ""),
        ]
    )
    md = (
        "**9.** Periods\n**b)**\nFrom YYYY-MM-DD: 2020-03-01\nTo YYYY-MM-DD: 2020-03-01\n"
        "**a)**\nFrom YYYY-MM-DD: [___]\nTo YYYY-MM-DD: [___]\n"
        "## Step 3 – Contact\n[x] **Option 2** – Firm\nPhone: 1234567\nExtension: [___]\n"
        "[ ] **Option 1** – Person\nPhone: [___]\nExtension: [___]"
    )
    assert not errors(fields, md)
    assert errors(fields, md.replace("To YYYY-MM-DD: [___]", "To YYYY-MM-DD: 2021-01-01")) == {1}
    assert errors(fields, md.replace("1234567", "7654321")) == {6}


def test_row_suffix_selects_its_own_mark_and_value_beside_a_separator() -> None:
    fields: list[tuple[str, str | bool]] = [
        ("Region — row 1", "East"),
        ("Region — row 2", "West"),
        ("All sites — row 1", True),
        ("All sites — row 2", False),
        ("Site number — row 1", ""),
        ("Site number — row 2", "32"),
    ]
    md = "| Region | All sites | | Site number |\n|---|---|---|---|\n| East | [x] | or | |\n| West | [ ] | or | 32 |"
    assert not errors(fields, md)
    assert errors(fields, md.replace("[ ]", "[x]")) == {3}
    assert errors(fields, md.replace("32", "99")) == {5}
    assert errors(fields, md.split("| West")[0])
