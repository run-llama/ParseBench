"""One printed prompt may cover several physical continuation lines."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_joined_entry_requires_all_components_in_order_at_the_same_owner() -> None:
    owners = ["Contact 1", "Contact 2"]
    rules = [
        {"id": f"{owner}-{j}", "type": "form_field", "label": [owner, f"Address (line {j})"], "value": part}
        for owner, address in zip(owners, [("1 Oak Rd", "Unit A"), ("3 Pine St", "Unit B")], strict=True)
        for j, part in enumerate(address, 1)
    ]
    locations = {
        f"{owner}-{j}": {"line_of": "Address", "anchor": owner, "body_row": j, "body_rows": 2, "until": "City"}
        for owner in owners
        for j in (1, 2)
    }
    ref = reference_from_rules(rules, locations=locations)
    assert ref
    first = "## Contact 1\nAddress: 1 Oak Rd Unit A\nCity: Leeds\n"
    second = "## Contact 2\nAddress: 3 Pine St Unit B\nCity: Hull"
    assert score_forms(ref, first + second).score == 1
    assert score_forms(ref, second + "\n" + first).score == 1
    for bad in (
        first.replace("1 Oak Rd Unit A", "Unit A 1 Oak Rd"),
        first.replace("1 Oak Rd Unit A", "3 Pine St Unit B"),
        first.replace("Unit A", "Unit B"),
        first.replace("Oak Rd", "Oak"),
        first.replace("Unit A", "Unit A Unit A"),
        first.replace("City:", "Address: 89 Pine St\nCity:"),
        first.replace("Unit A\nCity:", "\nCity: Unit A"),
        first.replace("Contact 1", "Contact 2"),
    ):
        assert score_forms(ref, bad + second).score < 1


def test_independently_labelled_components_cannot_inherit_a_joined_answer() -> None:
    fields = [
        {"id": "street", "type": "form_field", "label": "Street", "value": "Main Road"},
        {"id": "city", "type": "form_field", "label": "City", "value": "Riverside"},
    ]
    locations = {
        key: {"line_of": "Street", "body_row": j, "body_rows": 2, "until": "Region"}
        for j, key in enumerate(("street", "city"), 1)
    }
    ref = reference_from_rules(fields, locations=locations)
    assert ref
    assert score_forms(ref, "Street: Main Road\nCity: Riverside\nRegion: South").score == 1
    assert score_forms(ref, "Street: Main Road Riverside\nRegion: South").score < 1


def test_unlabelled_continuations_survive_both_wraps_and_flattening() -> None:
    fields = [
        {"id": "a", "type": "form_field", "label": "Address", "value": "52 High St"},
        {"id": "b", "type": "form_field", "label": "Address (line 2)", "value": "Hill Town"},
        {"id": "c", "type": "form_field", "label": "Address (line 3)", "value": "North"},
    ]
    locations = {
        key: {"line_of": "Address", "body_row": j, "body_rows": 3, "until": "Postcode"}
        for j, key in enumerate(("a", "b", "c"), 1)
    }
    ref = reference_from_rules(fields, locations=locations)
    assert ref
    output = "Address\n52 High St\nHill Town\nNorth\nPostcode: AB02"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("St\n", "St ")).score == 1
    assert score_forms(ref, output.replace("Town\nNorth", "Town East\nNorth")).score < 1
    assert score_forms(ref, output.replace("Town\nNorth", "Town\nPostcode: North")).score < 1


def test_preserved_line_breaks_bind_physical_rows_before_matching_the_combined_text() -> None:
    fields = [
        {"id": str(j), "type": "form_field", "label": f"Address (line {j})", "value": part}
        for j, part in enumerate(["79 Wood Rd", "Blue Hill", "North"], 1)
    ]
    locations = {
        str(j): {"line_of": "Address", "body_row": j, "body_rows": 3, "until": "Postcode"} for j in range(1, 4)
    }
    ref = reference_from_rules(fields, locations=locations)
    assert ref

    def charged(value: str) -> set[int]:
        result = score_forms(ref, f"Address: {value}\nPostcode: AB02")
        return {e.item for e in result.events if e.charged}

    assert charged("79 Wood\nRd Blue Hill\nNorth") == {0, 1}
    assert charged("79 Wood Rd\nNorth\nBlue Hill") == {1, 2}
    assert charged("79 Wood Rd\n[___]\nNorth") == {1}
    for separator in (", ", " / "):
        assert charged(separator.join(("79 Wood Rd", "Other", "North"))) == {1}
        assert charged(separator.join(("79 Wood Rd", "North", "Blue Hill"))) == {1, 2}
        assert charged(separator.join(("79 Wood Rd", "Blue Hill", "North", "South")))
    assert charged("22 Bay\nDover\nSouth") == {0, 1, 2}
    assert charged("79 Wood\nRd Blue Hill North")
    assert charged("79 Wood Rd Blue\nHill North")


def test_collapsed_single_error_keeps_only_the_complete_anchored_neighbours() -> None:
    fields = [
        {"id": str(j), "type": "form_field", "label": f"Route (line {j})", "value": part}
        for j, part in enumerate(["East", "South Ferry", "East"], 1)
    ]
    locations = {str(j): {"line_of": "Route", "body_row": j, "body_rows": 3, "until": "Distance"} for j in range(1, 4)}
    ref = reference_from_rules(fields, locations=locations)
    assert ref

    def charged(value: str) -> set[int]:
        result = score_forms(ref, f"Route: {value}\nDistance: 500")
        return {e.item for e in result.events if e.charged}

    assert charged("East New East") == {1}
    assert charged("East\nEast") == {1}
    assert charged("East South Ferry") == {2}
    assert charged("West Bay South Ferry East") == {0}
    assert len(charged("East")) >= 2
    assert charged("East East South Ferry East")
    assert charged("East South Ferry East 200")
    assert charged("East [___] South Ferry [___] East")
    assert charged("East SouthFerry East")
    assert charged("East / South / Ferry East")
    assert not charged("East / South Ferry / East")


def test_writing_on_an_extra_ruled_line_cannot_erase_an_earlier_invented_answer() -> None:
    fields = [{"id": str(j), "type": "form_field", "label": f"Notes (line {j})", "value": ""} for j in (1, 2)]
    locations = {
        str(j): {"line_of": "Notes", "body_row": j, "body_rows": 3, "blank_tail": 3, "until": "Payment details"}
        for j in (1, 2)
    }
    ref = reference_from_rules(fields, locations=locations)
    assert ref

    def failures(body: str) -> dict[int, str]:
        result = score_forms(ref, f"## Notes\n{body}\n## Payment details")
        return {e.item: e.kind for e in result.events if e.charged}

    assert not failures("[___]\n[___]\n[___]")
    assert not failures("[___] [___]")
    assert failures("[___]") == {1: "empty field omitted"}
    assert failures("Wales\n[___]\n[___]") == {0: "invented value"}
    for body in ("[___]\nWales", "[___]\n[___]\nWales", "[___]\nWales\nEngland", "[___]\nWales\n[___]\nEngland"):
        assert failures(body) == {1: "invented value"}
