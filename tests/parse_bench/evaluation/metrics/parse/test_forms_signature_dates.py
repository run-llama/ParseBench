"""Printed instructions and grammatical date components can follow an option or a signature heading."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_prepositions_bind_month_and_year_only_under_their_signature_heading() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{heading} — {label}", "value_type": "text", "value": value}
            for heading, values in [
                ("1. Fecha de entrega", ("León", "mayo", "2024")),
                ("2. Fecha de recepción", ("", "", "")),
            ]
            for label, value in zip(["En (lugar)", "de (mes)", "de (año)"], values, strict=True)
        ]
    )
    assert ref
    md = (
        "## 1. Fecha de entrega\nEn León\n, día 9\nde mayo\nde 2024\n"
        "## 2. Fecha de recepción\nEn: [___]\ndía: [___]\nde: [___]\nde: [___]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("mayo\nde 2024", "2024\nde mayo")).score < 1
    assert score_forms(ref, md.replace("de: [___]", "de: julio", 1)).score < 1
    assert score_forms(ref, md.replace("1.", "2.")).score < 1
    assert score_forms(ref, md.replace("día 9", "día 9 de mayo")).score < 1
    assert score_forms(ref, md.replace("de mayo", "de marzo\nde mayo")).score < 1


def test_parenthetical_note_before_option_number_keeps_the_final_box() -> None:
    label = "Please send the statement by mail"
    note = "(Choose this option to receive a separate copy of the complete statement at home)"
    ref = reference_from_rules(
        [{"type": "form_field", "label": ["Delivery:", label], "value_type": "checkbox", "value": False}]
    )
    assert ref
    ref.page_text = f"Delivery:\n{label} ... 4\n{note}."
    md = f"Delivery:\n- {label} {note}. ... 4 [ ]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, md + "\n" + md.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, md.replace("4", "5")).score < 1
    assert score_forms(ref, md.replace("separate", "different")).score < 1


def test_date_precedes_signer_and_printed_form_id_on_the_same_line() -> None:
    title = "Date and signature of applicant"
    ref = reference_from_rules(
        [
            {"type": "form_field", "id": "date", "label": title + " — Date", "value": "23032025"},
            {"type": "form_field", "label": "Signature of applicant", "value_type": "signature", "value": True},
        ],
        locations={"date": {"anchor": title}},
    )
    assert ref
    ref.page_text = f"AB-123  {title}"
    text = f"{title}: 2 3 0 3 2 0 2 5 Marie Adams AB-123 Printed by Example"
    assert 0 not in {e.item for e in score_forms(ref, text).events if e.charged}
    for wrong in ("2 3 0 3 2 0 2 6", "2 3 0 3 2 0 2", "2 3 0 3 2 0 2 5 6"):
        bad = text.replace("2 3 0 3 2 0 2 5", wrong)
        assert 0 in {e.item for e in score_forms(ref, bad).events if e.charged}
