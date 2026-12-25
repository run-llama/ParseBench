"""Forms v2 scoring policy.

Only the reference, field decisions and coverage enter the arithmetic.
For the same decisions every output representation receives the same
score. The scorer retains both the per-field loss and severity floor.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .forms_v2_inputs import Item, Reference

FLOOR = {"critical": 0.10, "major": 0.05, "minor": 0.01, "minor_cap": 0.15}
LOSS = {"critical": 1.0, "major": 0.5, "minor": 0.2, "ok": 0.0}
PRIOR_ATOMS = 3
FLOOR_K = 10
SYSTEMATIC_MIN = 3
COVERAGE_FREE = 0.5
SEV_ORDER = {"ok": 0, "minor": 1, "major": 2, "critical": 3}


@dataclass
class Event:
    kind: str
    cls: str
    lane: str
    label: str
    expected: str
    got: str
    group: str
    item: int = -1
    charged: bool = True


@dataclass
class FormsResult:
    score: float
    proportional: float
    floor: float
    coverage: float
    lanes: dict[str, float | None]
    atoms: int
    located: int
    events: list[Event]
    source: str
    unscorable: int = 0
    states: list[dict[str, Any]] = field(default_factory=list)
    extras: int = 0  # invented fields or selections on explicitly audited lines
    ids_found: int = 0  # located fields whose printed id came back with the caption
    ids_total: int = 0  # located fields that have a printed id

    # Indexed by Reference.items, excluding anchors. None means the output
    # did not preserve enough structure to check the individual answer.
    field_matches: dict[int, bool | None] = field(default_factory=dict)

    @property
    def field_accuracy(self) -> float | None:
        """Share of all scored fields with a matched answer and no field error."""
        if not self.field_matches:
            return None
        return sum(match is True for match in self.field_matches.values()) / len(self.field_matches)

    def counts(self) -> dict[str, int]:
        c = {"critical": 0, "major": 0, "minor": 0}
        for e in self.events:
            if e.charged and e.cls in c:
                c[e.cls] += 1
        return c

    def metadata(self, max_examples: int = 25) -> dict[str, Any]:
        from parse_bench.evaluation.metric_policy import atom_inputs

        counts = Counter(self.field_matches.values())
        kinds = dict(Counter(e.kind for e in self.events))
        ordered = sorted(self.events, key=lambda e: (-SEV_ORDER.get(e.cls, 0), not e.charged))
        return {
            "policy_inputs": atom_inputs(self.events, "forms"),
            "proportional": self.proportional,
            "floor": self.floor,
            "coverage": self.coverage,
            "atoms": self.atoms,
            "field_accuracy": self.field_accuracy,
            "field_counts": {"matched": counts[True], "mismatched": counts[False], "unverified": counts[None]},
            "located": self.located,
            "lanes": self.lanes,
            "events": self.counts(),
            "event_kinds": kinds,
            "uncharged_repeats": sum(1 for e in self.events if not e.charged),
            "event_examples": [
                {
                    "kind": e.kind,
                    "severity": e.cls,
                    "field": e.label[:120],
                    "expected": e.expected[:120],
                    "output": e.got[:160],
                    "charged": e.charged,
                }
                for e in ordered[:max_examples]
            ],
            "reference": self.source,
            "unscorable_reference_items": self.unscorable,
            "extra_fields": self.extras,
            "printed_ids": {"found": self.ids_found, "with_id": self.ids_total},
        }


def _lane(it: Item) -> str:
    if it.kind == "box":
        return "checkboxes"
    if it.kind == "sig":
        return "signatures"
    return "filled" if it.value is not None else "empty"


def check_boxes(
    items: Sequence[Item],
    observed: dict[int, bool | None],
    present: set[int],
    events: list[Event],
    states: list[dict[str, Any]],
) -> None:
    """A missing selection, a clear group and a choice of a different owner have different costs."""
    selected = {items[x].group for x, checked in observed.items() if checked}
    for x, checked in observed.items():
        it = items[x]
        glyph = "" if checked is None else "[x]" if checked else "[ ]"
        expected = "[x]" if it.state else "[ ]"
        group = ""
        if checked is None:
            if x in present:
                kind = "checked state lost" if it.state else "unchecked state lost"
            else:
                kind = "checked option missing" if it.state else "unchecked option omitted"
            severity = "major" if it.state else "minor"
        else:
            states.append({"item": x, "reading": glyph, "verdict": "ok" if checked == it.state else "critical"})
            if checked == it.state:
                continue
            if it.single and it.group >= 0:
                if it.group not in selected:
                    kind, severity = "choice lost (no option ticked)", "major"
                else:
                    kind, severity, group = "selected option changed", "critical", f"select {it.group}"
            else:
                kind, severity = "box state flipped", "critical"
        events.append(Event(kind, severity, "checkboxes", it.label, expected, glyph, group or kind, x))


def _instances(items: Sequence[Item]) -> dict[str, int]:
    """How many reference items a systematic event kind must hit."""
    filled = sum(1 for it in items if it.kind == "text" and it.value is not None)
    blank = sum(
        1 for it in items if it.kind in ("text", "sig") and (it.value is None if it.kind == "text" else not it.state)
    )
    checked = sum(1 for it in items if it.kind == "box" and it.state)
    unchecked = sum(1 for it in items if it.kind == "box" and not it.state)
    signed = sum(1 for it in items if it.kind == "sig" and it.state)
    return {
        "empty field omitted": blank,
        "value lost": filled,
        "field missing": filled,
        "value without its caption": filled,
        "value typo": filled,
        "extra text in value": filled,
        "value truncated": filled,
        "checked state lost": checked,
        "checked option missing": checked,
        "unchecked state lost": unchecked,
        "unchecked option omitted": unchecked,
        "signature lost": signed,
        "caption garbled": len([it for it in items if it.kind != "anchor"]),
    }


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _severity_floor(events: list[Event], items: list[Item], n: int) -> float:
    """Group related failures once for the severity floor. Field losses count every affected field."""
    groups: dict[str, list[Event]] = {}
    for e in events:
        groups.setdefault(e.group, []).append(e)
    instances = _instances(items)
    for name, group in groups.items():
        first = group[0]
        if first.kind == "selected option changed":
            limit = 1
        elif first.cls != "critical" and name in instances and len(group) >= max(SYSTEMATIC_MIN, instances[name]):
            # Cost the same as one fewer error so another miss cannot improve the score.
            limit = max(SYSTEMATIC_MIN, instances[name]) - 1
            first.kind += f" (systematic, {len(group)}x)"
        else:
            continue
        for e in group[limit:]:
            e.charged = False
    counts = Counter(e.cls for e in events if e.charged)
    scale = min(1.0, FLOOR_K / max(1, n))

    def penalty(cls: str) -> float:
        count = counts[cls]
        return FLOOR[cls] * (min(count, 1) + max(count - 1, 0) * scale)

    return _clamp01(
        1 - penalty("critical") - penalty("major") - min(FLOOR["minor_cap"], FLOOR["minor"] * counts["minor"])
    )


def score_fields(
    ref: Reference,
    located: set[int],
    events: list[Event],
    states: list[dict[str, Any]],
    *,
    ids_total: int,
    unchecked: int,
    resolved: set[int],
) -> FormsResult:
    """Compute accuracy from the final field decisions, with no knowledge of the output format.

    One field contributes its worst error once. Page-level issues and dropped
    printed identifiers count only toward the severity floor.
    """
    items = ref.items
    scored = [x for x, it in enumerate(items) if it.kind != "anchor"]
    n_atoms = len(scored)
    loss = dict.fromkeys(scored, 0.0)
    for e in events:
        if e.item in loss and e.lane != "ids":
            loss[e.item] = max(loss[e.item], LOSS[e.cls])
    # A value present somewhere on the page can preserve the legacy
    # content score of a flattened table. Only an owned response counts
    # as a match here. Repeated errors on one field count once.
    observed = resolved | {state["item"] for state in states if state["verdict"] == "ok"}
    field_matches = {x: False if error else True if x in observed else None for x, error in loss.items()}
    floor = _severity_floor(events, items, n_atoms)
    proportional = _clamp01(1 - sum(loss.values()) / (n_atoms + PRIOR_ATOMS))
    n_located = sum(x in located for x in scored)
    # Coverage is the better of all fields located and content fields (a value, a signature, a ticked box)
    # located. Blank fields and unticked boxes are minor events above; a form whose filled fields all came back
    # is not a lost form because its blank rows were dropped. An empty output still scores 0.
    content = [x for x in scored if (items[x].value is not None if items[x].kind == "text" else items[x].state)]
    n_content_located = sum(1 for x in content if x in located)
    n_checkable = n_atoms - unchecked
    coverage = n_located / n_checkable if n_checkable else 1.0
    if content:
        coverage = max(coverage, n_content_located / len(content))
    score = min(proportional, floor)
    if coverage < COVERAGE_FREE:
        score = min(score, coverage / COVERAGE_FREE)
        message = f"form fields missing ({n_checkable - n_located} of {n_checkable} not found)"
        events.append(Event(message, "major", "coverage", "", "", "", "coverage", charged=False))
    lanes: dict[str, float | None] = {}
    for lane in ("filled", "empty", "checkboxes", "signatures"):
        lane_loss = [loss[x] for x in scored if _lane(items[x]) == lane]
        lanes[lane] = _clamp01(1 - sum(lane_loss) / len(lane_loss)) if lane_loss else None
    ids_found = ids_total - sum(e.lane == "ids" for e in events)
    lanes["ids"] = ids_found / ids_total if ids_total else None
    extras = sum(e.kind == "extra field" for e in events)
    lanes["extra"] = (
        _clamp01(1 - extras / (n_located + extras))
        if ref.source == "tree" and ref.exhaustive and (n_located + extras)
        else None
    )
    return FormsResult(
        score=score,
        field_matches=field_matches,
        proportional=proportional,
        floor=floor,
        coverage=coverage,
        lanes=lanes,
        atoms=n_atoms,
        located=n_located,
        events=events,
        source=ref.source,
        unscorable=ref.unscorable,
        states=states,
        extras=sum(e.lane == "extra" for e in events),
        ids_found=ids_found,
        ids_total=ids_total,
    )
