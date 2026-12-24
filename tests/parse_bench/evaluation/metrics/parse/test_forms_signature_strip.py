"""The date and signature on one ruled strip have different answer types."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, render_reference, score_forms


def test_joint_strip_keeps_date_and_signature_inventions_separate() -> None:
    title = "7 Date, signature(s)"
    instruction = "Each applicant must sign this form."
    fields = [
        {"id": "d", "type": "form_field", "label": "7 Date", "value": ""},
        {"id": "s", "type": "form_field", "label": "7 Signature(s)", "value": False, "value_type": "signature"},
    ]
    ref = forms_reference(
        {
            "printed_text": title + " " + instruction + " End of form",
            "field_locations": {"d": {"shared_signature": True, "until": instruction}},
        },
        fields,
    )
    assert ref
    output = f"**{title}** [___]\n{instruction}\nEnd of form"
    assert score_forms(ref, render_reference(ref)).score == 1
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output + "\nSignature: Not Signed").score == 1
    for replacement, bad in [
        ("03.04.2025", {0}),
        ("[signed]", {1}),
        ("[___]\n[signature: Pat Green]", {1}),
        ("03.04.2025 [signed]", {0, 1}),
    ]:
        result = score_forms(ref, output.replace("[___]", replacement))
        assert {e.item for e in result.events if e.charged} == bad
    for wrong in [
        output.replace("7 Date, signature(s)", "7 Date"),
        output.replace("7 Date", "8 Date"),
        output.replace("7 Date", "7 [signed] Date"),
        output + "\n7 Date: 03.04.2025",
        output + "\n7 Signature(s): Pat Green 03.04.2025",
        output + "\nSignature(s): Pat Green 03.04.2025",
    ]:
        assert score_forms(ref, wrong).score < 1
    for wrong in [
        output + "\nSignature(s): Pat Green",
        output + "\nSignature: Pat Green",
        output + "\nSignature(s): [signed]",
        output.removesuffix("\nEnd of form") + "\nSignature: [signature: Alex Doe]",
        output + "\n[signature: Pat Green]",
        "7 [signed]\n" + output,
        output + "\n7 Signature(s): Pat Green",
        output + "\n7 [signed]",
        output + "\n7\nSignature(s): Pat Green",
        "[signed]\n" + output,
    ]:
        result = score_forms(ref, wrong)
        assert [(e.item, e.kind) for e in result.events if e.charged] == [(1, "signature invented")]
