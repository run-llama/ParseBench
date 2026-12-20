"""forms_v2: nested Markdown indentation preserves parent-child field hierarchy without flat caption repetition."""

from __future__ import annotations

from typing import Any

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FormsResult,
    reference_from_rules,
    reference_from_tree,
    score_forms,
)


def _rule(label: str, value: Any, value_type: str = "text") -> dict[str, Any]:
    return {"type": "form_field", "label": label, "value": value, "value_type": value_type}


def _charged(res: FormsResult) -> list[tuple[str, str]]:
    return [(e.kind, e.label) for e in res.events if e.charged]


def test_nested_date_subboxes_and_repeated_trade_blocks() -> None:
    """Nested ``Trade 1`` -> ``Commencement Date`` -> ``DD/MM/YYYY`` matches compound GT labels cleanly
    without repeating ``Trade 1 / Profession 1`` on every sub-box line."""
    ref = reference_from_rules(
        [
            _rule("14 - Description of Trade or Profession — Trade 1 / Profession 1", ""),
            _rule("14 - Commencement Date — Trade 1 / Profession 1 (DD)", ""),
            _rule("14 - Commencement Date — Trade 1 / Profession 1 (MM)", ""),
            _rule("14 - Commencement Date — Trade 1 / Profession 1 (YYYY)", ""),
            _rule("14 - Accounting Period End Date — Trade 1 / Profession 1 (DD)", "31"),
            _rule("14 - Accounting Period End Date — Trade 1 / Profession 1 (MM)", "12"),
            _rule("14 - Accounting Period End Date — Trade 1 / Profession 1 (YYYY)", "2025"),
            _rule("14 - Gross Income — Trade 1 / Profession 1", "48,200"),
            _rule("14 - Commencement Date — Trade 2 / Profession 2 (DD)", ""),
            _rule("14 - Commencement Date — Trade 2 / Profession 2 (MM)", ""),
            _rule("14 - Commencement Date — Trade 2 / Profession 2 (YYYY)", ""),
            _rule("14 - Gross Income — Trade 2 / Profession 2", ""),
        ]
    )
    assert ref is not None
    md = (
        "## 14 - Income from a Trade or Profession\n"
        "- **TRADE 1 / PROFESSION 1**:\n"
        "  - **Description of Trade or Profession – you must clearly describe the trade**: [___]\n"
        "  - **Commencement Date**:\n"
        "    - **DD**: [___]\n"
        "    - **MM**: [___]\n"
        "    - **YYYY**: [___]\n"
        "  - **Accounting Period End Date**:\n"
        "    - **DD**: 31\n"
        "    - **MM**: 12\n"
        "    - **YYYY**: 2025\n"
        "  - **Gross Income**: 48,200\n"
        "- **TRADE 2 / PROFESSION 2**:\n"
        "  - **Commencement Date**:\n"
        "    - **DD**: [___]\n"
        "    - **MM**: [___]\n"
        "    - **YYYY**: [___]\n"
        "  - **Gross Income**: [___]\n"
    )
    res = score_forms(ref, md)
    assert _charged(res) == []
    assert res.score == pytest.approx(1.0)


def test_nested_trade_blocks_reject_cross_block_values_and_invented_subboxes() -> None:
    """Wrong values inside nested leaves or swapped Trade 1 / Trade 2 values are still charged as critical."""
    ref = reference_from_rules(
        [
            _rule("14 - Commencement Date — Trade 1 / Profession 1 (DD)", ""),
            _rule("14 - Gross Income — Trade 1 / Profession 1", "48,200"),
            _rule("14 - Gross Income — Trade 2 / Profession 2", "12,500"),
        ]
    )
    assert ref is not None
    # Swapped Trade 1 and Trade 2 amounts + invented value in blank DD
    md = (
        "- **TRADE 1 / PROFESSION 1**:\n"
        "  - **Commencement Date**:\n"
        "    - **DD**: 15\n"
        "  - **Gross Income**: 12,500\n"
        "- **TRADE 2 / PROFESSION 2**:\n"
        "  - **Gross Income**: 48,200\n"
    )
    res = score_forms(ref, md)
    kinds = {e.kind for e in res.events if e.charged}
    assert "invented value" in kinds
    assert "wrong value" in kinds or "value of another field" in kinds
    assert res.score < 0.75


def test_nested_month_and_currency_symbol_subfields() -> None:
    """Nested ``Section C`` -> ``Details of assistance paid`` -> ``JAN`` -> ``JAN: 2025`` / ``$: 904.09``
    binds both the year and currency-symbol leaf cleanly, and catches swapped/changed values."""
    ref = reference_from_rules(
        [
            _rule("Section C — Details of assistance paid: JAN (year)", "2025"),
            _rule("Section C — JAN assistance paid $", "904.09"),
            _rule("Section C — Details of assistance paid: FEB (year)", "2025"),
            _rule("Section C — FEB assistance paid $", "639.27"),
        ]
    )
    assert ref is not None
    md = (
        "- **Section C - Confirmation of Social Assistance Paid**:\n"
        "  - **Details of assistance paid (month and year)**:\n"
        "    - **JAN**:\n"
        "      - **JAN**: 2025\n"
        "      - **$**: 904.09\n"
        "    - **FEB**:\n"
        "      - **FEB**: 2025\n"
        "      - **$**: 639.27\n"
    )
    res = score_forms(ref, md)
    assert _charged(res) == []
    assert res.score == pytest.approx(1.0)

    # Changing a currency value must still be charged as a critical wrong value
    bad = md.replace("904.09", "999.99")
    res_bad = score_forms(ref, bad)
    assert any(e.cls == "critical" and "JAN" in e.label for e in res_bad.events if e.charged)


def test_nested_checkbox_options_with_comma_tail_do_not_collide_with_sibling() -> None:
    """Verbose indented option ``Beamter / DO-Angestellter, Versorgungsempfänger ...`` must match its own
    checkbox rather than colliding with shorter sibling ``Angestellter``."""
    ref = reference_from_rules(
        [
            _rule("6 Derzeitige Stellung im Beruf: 6 Angestellter", True, "checkbox"),
            _rule("6 Derzeitige Stellung im Beruf: 7 Beamter / DO-Angestellter", False, "checkbox"),
            _rule("6 Derzeitige Stellung im Beruf: 8 Selbständiger", False, "checkbox"),
        ]
    )
    assert ref is not None
    md = (
        "- **6 Derzeitige Stellung im Beruf / Erwerbsleben**:\n"
        "  - [x] Angestellter\n"
        "  - [ ] Beamter / DO-Angestellter, Versorgungsempfänger im Sinne des Beamtenrechts\n"
        "  - [ ] Selbständiger\n"
    )
    res = score_forms(ref, md)
    assert _charged(res) == []
    assert res.score == pytest.approx(1.0)


def test_tree_repeated_numbered_blocks_do_not_borrow_from_sibling_block() -> None:
    """In a ``FormNode`` tree with ``Applicant 1`` and ``Applicant 2``, a missing field inside ``Applicant 1``
    must not borrow ``Applicant 2``'s indented field."""
    ref = reference_from_tree(
        [
            {
                "page_number": 1,
                "items": [
                    {
                        "type": "section",
                        "label": "Applicant 1",
                        "items": [
                            {"type": "field", "field": "text", "label": "Legal surname", "value": "Alvarez"},
                            {"type": "field", "field": "text", "label": "Given name", "value": "David"},
                        ],
                    },
                    {
                        "type": "section",
                        "label": "Applicant 2",
                        "items": [
                            {"type": "field", "field": "text", "label": "Legal surname", "isEmpty": True},
                            {"type": "field", "field": "text", "label": "Given name", "value": "Marcus"},
                        ],
                    },
                ],
            }
        ]
    )
    # Complete nested output scores 1.0
    good_md = (
        "- **Applicant 1**:\n"
        "  - **Legal surname**: Alvarez\n"
        "  - **Given name**: David\n"
        "- **Applicant 2**:\n"
        "  - **Legal surname**: [___]\n"
        "  - **Given name**: Marcus\n"
    )
    assert score_forms(ref, good_md).score == pytest.approx(1.0)

    # Omitting Applicant 1's Given name must report missing, NOT borrow Marcus from Applicant 2
    missing_md = (
        "- **Applicant 1**:\n"
        "  - **Legal surname**: Alvarez\n"
        "- **Applicant 2**:\n"
        "  - **Legal surname**: [___]\n"
        "  - **Given name**: Marcus\n"
    )
    res_miss = score_forms(ref, missing_md)
    kinds = {e.kind for e in res_miss.events if e.charged}
    assert "wrong value" not in kinds
    assert "value of another field" not in kinds
    assert "field missing" in kinds


def test_distinct_indented_parent_block_is_not_contradicting_copy() -> None:
    """An unannotated sibling block (``Applicant 2`` -> ``Postcode: [___]``) is not a contradicting copy of
    ``Applicant 1`` -> ``Postcode: 75001``, whereas a duplicate under the same parent still is."""
    ref = reference_from_rules([_rule("Postcode", "75001")])
    assert ref is not None
    distinct_md = "- **Applicant 1**:\n  - **Postcode**: 75001\n- **Applicant 2**:\n  - **Postcode**: [___]\n"
    assert _charged(score_forms(ref, distinct_md)) == []

    same_parent_dup = "- **Applicant 1**:\n  - **Postcode**: 75001\n  - **Postcode**: 99999\n"
    res_dup = score_forms(ref, same_parent_dup)
    assert any(e.kind == "contradicting copy" for e in res_dup.events if e.charged)
