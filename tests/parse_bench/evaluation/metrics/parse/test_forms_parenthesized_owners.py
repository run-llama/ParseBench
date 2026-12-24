"""Printed numbered responses have distinct owners even when rendered on a single line."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_numbered_owners_cannot_exchange_or_hide_a_response() -> None:
    labels = ["1. (Tenant)", "2. (Guarantor)"]
    rules = [{"id": name, "label": name, "type": "form_field", "value": ""} for name in labels]
    title = "13. Start year"
    locations = {name: {"anchor": title, "option": name} for name in labels}
    ref = reference_from_rules(rules, locations=locations)
    assert ref

    def misses(answer: str) -> set[int]:
        return {e.item for e in score_forms(ref, title + "\n" + answer).events if e.charged}

    for line in (
        "1. (Tenant): [___] 2. (Guarantor): [___]",
        "1. [___] (Tenant) 2. [___] (Guarantor)",
        "1. (Tenant): [___]\n2. (Guarantor): [___]",
    ):
        assert not misses(line)
        assert misses(line.replace("[___]", "2024", 1)) == {0}
        assert misses("2024".join(line.rsplit("[___]", 1))) == {1}
    assert misses("2. (Guarantor): 2024\n1. (Tenant): [___]") == {1}
    assert misses("1. (Tenant): [___]\n1. (Tenant): 2024\n2. (Guarantor): [___]") == {0}
