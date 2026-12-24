"""Extra marks on audited lines must remain separate from the form's visible controls."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_unprinted_option_cannot_gain_credit_or_hide_an_explicit_selection() -> None:
    caption = "Alternative procedure was used"
    rules = [
        {"type": "form_field", "label": "Owner", "value": "Ava"},
        {"type": "form_field", "label": "Verified", "value_type": "checkbox", "value": True},
    ]
    ref = forms_reference({"unmarked_options": [caption]}, rules)
    plain = forms_reference({}, rules)
    assert ref and plain
    output = "Owner: Ava\n" + caption + "\n[x] Verified"
    base = score_forms(plain, output)
    assert base.score == 1
    for extra in ("", " [ ]", " [___]", " not selected"):
        assert score_forms(ref, output.replace(caption, caption + extra)) == base
    for extra in ("[x] " + caption, caption + " ☑", caption + ": selected"):
        marked = score_forms(ref, output.replace(caption, extra))
        assert marked.score < 1 and marked.counts()["critical"] == 1
        assert (marked.atoms, marked.located, marked.lanes) == (base.atoms, base.located, base.lanes)
        assert marked.events[0].item == -1
    assert score_forms(ref, output.replace("Verified", "Verified " + caption)).counts()["critical"] == 0
    assert score_forms(ref, output.replace(caption, caption + "\n[x] Elsewhere")).counts()["critical"] == 0


def test_joint_panel_cannot_hide_a_second_signers_explicit_mark() -> None:
    heading = "Signature of applicants"
    rules = [
        {"type": "form_field", "label": [heading, "At"], "value": ""},
        {"type": "form_field", "label": [heading, "On"], "value": ""},
        {"type": "form_field", "label": heading, "value_type": "signature", "value": False},
    ]
    ref = forms_reference({}, rules)
    assert ref
    panel = f"## {heading}\nAt [___]\nOn [___]\n[___]\n"
    assert score_forms(ref, panel + "Signature of witness: [signed]").score == 1
    for blank in ("[___]", "[signature: ___]", "[signature: ]"):
        assert score_forms(ref, panel + "Signature of applicant 2: " + blank).score == 1
    for line in ("Signature of applicant 2: [signed]", "Signature of applicant 1 [signature: Eve]"):
        result = score_forms(ref, panel + line)
        assert [e.kind for e in result.events if e.charged] == ["signature invented"]


def test_unmarked_list_needs_the_entire_prompt_and_cannot_consume_another_row() -> None:
    caption = "Owner of these categories Violet Green"
    rules = [{"type": "form_field", "label": "Owner", "value": "Ava"}]
    ref = forms_reference({"unmarked_options": [caption]}, rules)
    assert ref
    output = "Owner: Ava\n\nOwner of these categories:\n- [x] Violet\n- [ ] Green"
    assert score_forms(ref, output).extras == 1
    assert score_forms(ref, output.replace("[ ]", "[x]")).extras == 1
    assert score_forms(ref, output + "\n" + output).extras == 1
    assert score_forms(ref, output.replace("Violet", "Red")).extras == 0
    assert score_forms(ref, output.replace("Owner of", "Not owner of")).extras == 0
    assert score_forms(ref, output.replace("[x] Violet", "[x]\nViolet")).extras == 0
    table = "Owner: Ava\n|Owner of these categories| Violet | [x] Green |"
    assert score_forms(ref, table).extras == 1
    assert score_forms(ref, table.replace("| [x]", "|\n| [x]")).extras == 0
