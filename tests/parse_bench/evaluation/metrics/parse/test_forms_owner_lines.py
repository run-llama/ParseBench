"""Owner headings disambiguate repeated dates and options in linearized records."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_reordered_options_stay_with_their_owner_and_date_parts() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{owner} — {field}", "value_type": kind, "value": value}
            for owner, day, first in [("1er membre", "08", True), ("2ème membre", "09", False)]
            for field, kind, value in [
                ("Date de début :", "text", day),
                ("Date de début (mois)", "text", "03"),
                ("Date de début (année)", "text", "2014"),
                ("Statut Étudiant", "checkbox", first),
                ("Statut Autre situation", "checkbox", not first),
            ]
        ]
    )
    assert ref
    md = (
        "## 1<sup>er</sup> membre\nDate de début : 08 / 03 / 2014\nStatut : [x] Étudiant [ ] Autre situation\n"
        "## 2<sup>ème</sup> membre\nDate de début : 09/03/2014\nStatut : [x] Autre situation [ ] Étudiant"
    )
    assert score_forms(ref, md).score == 1
    swapped = score_forms(ref, md.replace("09/03", "03/09"))
    assert {e.item for e in swapped.events if e.charged} == {5, 6}
    flipped = score_forms(ref, md.replace("[x] Étudiant [ ]", "[ ] Étudiant [x]"))
    assert {e.item for e in flipped.events if e.charged} == {3, 4}
    assert score_forms(ref, md.replace("2<sup>ème", "1<sup>er")).score < 1
    assert score_forms(ref, md + "\nDate de début : 08/03/2014").score < 1
    assert score_forms(ref, md + "\nStatut : [ ] Autre situation [x] Étudiant").score < 1
