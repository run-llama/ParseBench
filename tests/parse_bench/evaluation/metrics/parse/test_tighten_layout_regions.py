"""Region tightening must not drop a region's own marks or lines, or touch rotated text; covering must take in
only the region's own cut glyphs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from layout_grounding_rule_builders import _rule, _word

pytest.importorskip("pymupdf")
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
from tighten_layout_regions import DPI, _cover_box, _nested, _tight_box  # noqa: E402

from parse_bench.evaluation.metrics.parse.layout_grounding import _build_page  # noqa: E402
from parse_bench.evaluation.metrics.parse.layout_grounding_score import Page  # noqa: E402

SIZE = (100.0, 200.0)  # page in points; region 20..60 x 40..50 pt, word 25..55 x 42..48 pt


def _ink(*marks: tuple[float, float, float, float, int]) -> np.ndarray:
    """White page render with grey-level marks (x0, y0, x1, y1 in pt, grey)."""
    s = DPI / 72
    gray = np.full((int(SIZE[1] * s), int(SIZE[0] * s)), 255, dtype=np.int16)
    for x0, y0, x1, y1, level in marks:
        gray[int(y0 * s) : int(y1 * s), int(x0 * s) : int(x1 * s)] = level
    return gray


NO_NESTED = np.zeros((0, 4))


def _regions(page: Page) -> np.ndarray:
    return np.array([e.box for e in page.elements], dtype=float)


def test_pale_bullet_left_of_the_words_stays_inside_the_tightened_box() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.4, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    new = _tight_box(page, 0, _ink((25, 42, 55, 48, 0), (21, 44, 22, 45, 180)), NO_NESTED)
    assert new is not None
    assert new[0] == pytest.approx(21, abs=0.5)  # bullet kept, not snapped to the word at 25
    assert new[1:] == pytest.approx([42, 55, 48], abs=0.5)


def test_region_whose_words_hold_only_part_of_its_text_is_left_unchanged() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.4, 0.05], content={"type": "text", "text": "hello brave new world"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    assert _tight_box(page, 0, _ink((25, 42, 55, 48, 0)), NO_NESTED) is None


def test_line_nested_under_the_region_keeps_its_place_when_another_region_claims_its_words() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.4, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.01], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    second_line = np.array([[25.0, 45.0, 55.0, 48.0]])  # its words belong to an overlapping region
    new = _tight_box(page, 0, _ink((25, 42, 55, 44, 0)), second_line)
    assert new is not None and new[3] == pytest.approx(48, abs=0.5)


def test_region_with_rotated_words_is_reported_rotated() -> None:
    word = _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello")
    word.r = 270
    raw = [r.model_dump(mode="json", exclude_none=True) for r in (_rule("r", [0.2, 0.2, 0.4, 0.05]), word)]
    assert _nested(raw, SIZE)["r"][1] is True


def test_cover_grows_the_edge_over_the_cut_end_of_its_own_word() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.35, 0.05], content={"type": "text", "text": "hello"}),  # right edge 55 pt
        _word("w", "r", [0.25, 0.21, 0.32, 0.03], "hello"),  # word ink to 57 pt
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    new = _cover_box(page, 0, _ink((25, 42, 57, 48, 0)), NO_NESTED, False, _regions(page))
    assert new is not None
    assert new == pytest.approx([20, 40, 57, 50], abs=0.5)


def test_cover_leaves_ink_of_a_neighbouring_region_outside() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.35, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
        _rule("n", [0.56, 0.2, 0.2, 0.05], content={"type": "text", "text": "x"}),  # starts 1 pt after the edge
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    assert (
        _cover_box(
            page, 0, _ink((25, 42, 55, 48, 0), (56.5, 42, 60, 48, 0)), NO_NESTED, rotated=False, regions=_regions(page)
        )
        is None
    )


def test_cover_ignores_a_rule_line_running_through_the_region() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.35, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    assert (
        _cover_box(
            page, 0, _ink((25, 42, 55, 48, 0), (0, 49, 100, 49.5, 0)), NO_NESTED, rotated=False, regions=_regions(page)
        )
        is None
    )


def test_cover_leaves_ink_of_an_unscored_region_outside() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.35, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    unscored = np.array([[56.0, 40.0, 76.0, 50.0]])  # e.g. a page number the scorer skips
    regions = np.r_[_regions(page), unscored]
    assert _cover_box(page, 0, _ink((25, 42, 55, 48, 0), (56.5, 42, 60, 48, 0)), NO_NESTED, False, regions) is None


def test_cover_treats_the_panel_behind_white_text_as_background() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.35, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    gray = _ink((18, 38, 57, 52, 60), (25, 42, 55, 48, 255))  # dark panel 2 pt past the box, white glyphs
    assert _cover_box(page, 0, gray, NO_NESTED, False, _regions(page)) is None
