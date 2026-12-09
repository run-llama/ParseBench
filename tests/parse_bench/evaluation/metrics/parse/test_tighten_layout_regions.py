"""Region tightening must not drop a region's own non-word ink or shrink onto part of its text."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from layout_grounding_rule_builders import _rule, _word

pytest.importorskip("pymupdf")
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
from tighten_layout_regions import DPI, _tight_box  # noqa: E402

from parse_bench.evaluation.metrics.parse.layout_grounding import _build_page  # noqa: E402

SIZE = (100.0, 200.0)  # page in points; region 20..60 x 40..50 pt, word 25..55 x 42..48 pt


def _ink(*boxes_pt: tuple[float, float, float, float]) -> np.ndarray:
    s = DPI / 72
    ink = np.zeros((int(SIZE[1] * s), int(SIZE[0] * s)), dtype=bool)
    for x0, y0, x1, y1 in boxes_pt:
        ink[int(y0 * s) : int(y1 * s), int(x0 * s) : int(x1 * s)] = True
    return ink


def test_bullet_left_of_the_words_stays_inside_the_tightened_box() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.4, 0.05], content={"type": "text", "text": "hello"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    new = _tight_box(page, 0, _ink((25, 42, 55, 48), (21, 44, 22, 45)))
    assert new is not None
    assert new[0] == pytest.approx(21, abs=0.5)  # bullet kept, not snapped to the word at 25
    assert new[1:] == pytest.approx([42, 55, 48], abs=0.5)


def test_region_whose_words_hold_only_part_of_its_text_is_left_unchanged() -> None:
    rules = [
        _rule("r", [0.2, 0.2, 0.4, 0.05], content={"type": "text", "text": "hello brave new world"}),
        _word("w", "r", [0.25, 0.21, 0.3, 0.03], "hello"),
    ]
    page, _ = _build_page(rules, [], 1, SIZE)
    assert _tight_box(page, 0, _ink((25, 42, 55, 48))) is None
