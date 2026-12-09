"""Fit text-region boxes of a local HF layout dataset to their ink; keep sidecars and JSONL synchronized.

Usage: python scripts/tighten_layout_regions.py DATASET_ROOT [--cover] [--report changes.json]
Requires PyMuPDF.

Default pass (shrink): word boxes are ink-tight; region boxes drawn around them often carry 0.5-3 pt of
blank margin, which the tightness score charges to predictions that sit on the ink. Each edge of a scored
text region moves inward to the hull of its member words and of the word and line rules nested under it,
or to the outermost other ink between the old edge and that hull (bullets, badges, light or gradient
glyphs). Ink is any pixel that differs from the region's background, so pale marks count. Boxes never
grow; box-only regions and regions with rotated text are unchanged.

--cover pass (grow): edges move outward only, over glyphs of the region's own text that the edge cuts
(see `_cover_box`). Box-only and rotated regions are included.

Both passes leave Pictures, Tables, and word and line boxes unchanged, and keep the original boxes of any
page whose word-to-region assignment would change.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz
from scipy import ndimage

from parse_bench.evaluation.metrics.parse.layout_grounding import _build_page
from parse_bench.evaluation.metrics.parse.layout_grounding_score import Page
from parse_bench.test_cases.schema import LayoutTestRule

DPI = 216
INK_CONTRAST = 40  # grey levels from the region's background (median of its old border) that count as ink
MIN_SHRINK_PT = 0.25  # word boxes sit within ~0.25 pt of the ink; smaller gaps are annotation noise
NONMEMBER_PAD_PT = 0.5  # ink of other regions' words, plus antialiasing, is not this region's ink
MIN_TEXT_COVERAGE = 0.95  # share of the region's content tokens its member words must hold
LETTER_GAP = 0.3  # of the text height: ink closer than this along the text direction is the same word


def _render(page: fitz.Page) -> np.ndarray:
    pix = page.get_pixmap(dpi=DPI, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.int16)


def _nested(raw: list[dict[str, Any]], size: tuple[float, float]) -> dict[str, tuple[np.ndarray, bool]]:
    """Per region id: xyxy boxes (points) of the line and word rules nested under it, and whether any is rotated."""
    pw, ph = size
    by_id = {r["id"]: r for r in raw if r.get("id")}
    out: dict[str, tuple[list[np.ndarray], bool]] = {}
    for r in raw:
        if r.get("granularity") not in ("line", "word"):
            continue
        node, seen = r, set()
        while node.get("parent_test_id") in by_id and node["parent_test_id"] not in seen:
            seen.add(node["parent_test_id"])
            node = by_id[node["parent_test_id"]]
            if node.get("granularity") not in ("line", "word"):
                x, y, w, h = r["bbox"]
                boxes, rotated = out.get(node["id"], ([], False))
                boxes.append(np.array([x * pw, y * ph, (x + w) * pw, (y + h) * ph]))
                out[node["id"]] = (boxes, rotated or bool(r.get("r")))
                break
    return {k: (np.array(b).reshape(-1, 4), rot) for k, (b, rot) in out.items()}


def _owners(model: Page) -> dict[tuple[float, ...], str]:
    """Owning region id per scored word, keyed by its box (a word outside every region is not scored)."""
    by_word = {w: e.id for e in model.elements for w in e.words}
    seen: Counter[tuple[float, ...]] = Counter()
    owner = {}
    for w, box in enumerate(model.word_boxes):
        key = tuple(box.round(4))
        seen[key] += 1
        if w in by_word:
            owner[(*key, seen[key])] = by_word[w]
    return owner


def _tight_box(model: Page, i: int, gray: np.ndarray, nested: np.ndarray) -> np.ndarray | None:
    """Return the shrunk xyxy box of element ``i`` in points, or None when no edge moves.

    ``gray`` is the page render; ``nested`` holds the boxes of the line and word rules under the region,
    which can extend past the words the scorer assigns to it when an overlapping region claims some lines.
    """
    e = model.elements[i]
    # Words that cover only part of the region's text (other lines claimed by an overlapping region,
    # unannotated words) would shrink the box onto part of its content.
    words = Counter(model.token_text[t] for w in e.words for t in model.word_tokens[w])
    if e.tokens and sum((Counter(e.tokens) & words).values()) < MIN_TEXT_COVERAGE * len(e.tokens):
        return None
    old = np.array(e.box, dtype=float)
    members = np.r_[model.word_boxes[e.words], nested]
    hull = np.r_[members[:, :2].min(axis=0), members[:, 2:].max(axis=0)]
    s = DPI / 72
    # Free ink: pixels inside the old box that differ from its border colour, minus other regions' words.
    x0, y0 = np.maximum(0, np.floor(old[:2] * s).astype(int))
    x1, y1 = np.ceil(old[2:] * s).astype(int) + 1
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    background = np.median(np.r_[crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    free = np.abs(crop - background) > INK_CONTRAST
    pad = np.r_[-NONMEMBER_PAD_PT, -NONMEMBER_PAD_PT, NONMEMBER_PAD_PT, NONMEMBER_PAD_PT]
    near = model.word_boxes[np.setdiff1d(np.arange(len(model.word_boxes)), e.words)]
    near = near[(near[:, 0] < old[2]) & (near[:, 2] > old[0]) & (near[:, 1] < old[3]) & (near[:, 3] > old[1])]
    for b in near:
        bx0, by0, bx1, by1 = ((b + pad) * s).astype(int) - [x0, y0, x0, y0]
        free[max(0, by0) : max(0, by1), max(0, bx0) : max(0, bx1)] = False
    ys, xs = np.nonzero(free)
    pts = np.c_[xs + x0, ys + y0] / s
    # The new box covers the member words and any free ink inside the old box.
    lo = np.minimum(hull[:2], pts.min(axis=0)) if len(pts) else hull[:2]
    hi = np.maximum(hull[2:], pts.max(axis=0) + 1 / s) if len(pts) else hull[2:]
    new = np.r_[np.maximum(old[:2], lo), np.minimum(old[2:], hi)]
    moved = np.r_[new[:2] - old[:2], old[2:] - new[2:]] > MIN_SHRINK_PT
    if not moved.any():
        return None
    return np.where(np.r_[moved[:2], moved[2:]], new, old)


def _cover_box(
    model: Page, i: int, gray: np.ndarray, nested: np.ndarray, rotated: bool, regions: np.ndarray
) -> np.ndarray | None:
    """Return the grown xyxy box of element ``i`` in points when its edge cuts its own text, else None.

    Seeds are the ink inside the box and inside its member word and nested rule boxes. Ink outside the box
    that joins a seed within a letter gap along the text direction is the region's text and is taken in,
    unless it lies in another region (``regions``: xyxy boxes of every region on the page, scored or not)
    or another region's words. Not this region's glyphs, so ignored: a joined blob that reaches the search
    window's border (a rule, a panel, a neighbouring column) or another region's ink, and outside pieces
    taller than 1.6 text heights, thin rules longer than 2.5, or detached specks smaller than a period.
    The background is the median of the box's own border, so a panel behind white text is not ink.
    Rotated nested rules are stored in the unrotated frame, so a rotated region uses ink seeds only.
    """
    e = model.elements[i]
    old = np.array(e.box, dtype=float)
    members = np.zeros((0, 4)) if rotated else np.r_[model.word_boxes[e.words], nested].reshape(-1, 4)
    height = np.median(members[:, 3] - members[:, 1]) if len(members) else min(old[2:] - old[:2])
    height = float(np.clip(height, 4.0, 40.0))
    spans = np.r_[[old], members]
    reach = np.r_[spans[:, :2].min(axis=0), spans[:, 2:].max(axis=0)]
    s = DPI / 72
    margin = max(1.2 * height, 6.0)
    x0, y0 = np.maximum(0, np.floor((reach[:2] - margin) * s).astype(int))
    x1, y1 = np.minimum(gray.shape[::-1], np.ceil((reach[2:] + margin) * s).astype(int))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    def mask(boxes: Any, pad: int = 0) -> np.ndarray:
        out = np.zeros(crop.shape, dtype=bool)
        for b in boxes:
            bx0, by0, bx1, by1 = (np.asarray(b) * s).round().astype(int) - [x0 + pad, y0 + pad, x0 - pad, y0 - pad]
            out[max(0, by0) : max(0, by1), max(0, bx0) : max(0, bx1)] = True
        return out

    bx0, by0 = np.maximum(0, (old[:2] * s).round().astype(int) - [x0, y0])
    bx1, by1 = (old[2:] * s).round().astype(int) - [x0, y0]
    edge = crop[by0 : max(by0 + 1, by1), bx0 : max(bx0 + 1, bx1)]
    background = np.median(np.r_[edge[0], edge[-1], edge[:, 0], edge[:, -1]])
    ink = np.abs(crop - background) > INK_CONTRAST
    inside, mine = mask([old]), mask(members)
    others = [b for b in regions if not np.allclose(b, old)]
    mine &= ~mask(others)  # a member word inside another region's box does not pull this box over it
    taken = mask(others + list(model.word_boxes[np.setdiff1d(np.arange(len(model.word_boxes)), e.words)]), pad=1)
    usable = ink & (inside | mine | ~taken)
    gap = max(1, round(LETTER_GAP * height * s))
    along = np.ones((2 * gap + 1, 3) if rotated else (3, 2 * gap + 1), dtype=bool)
    labels, _ = ndimage.label(ndimage.binary_dilation(usable, structure=along))
    hit = np.setdiff1d(np.unique(labels[usable & (inside | mine)]), [0])
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    # a blob that reaches another region's ink (a neighbour's descender, the next column) is shared: skip it
    shared = np.unique(labels[ink & taken & ~(inside | mine)])
    out = usable & ~inside & np.isin(labels, np.setdiff1d(hit, np.r_[border, shared]))
    # outside pieces shaped like no glyph: bars taller than the text line, thin rules longer than a word,
    # and specks smaller than a period that do not touch the ink inside the box
    pieces, _ = ndimage.label(out, structure=np.ones((3, 3), dtype=bool))
    attached = np.unique(pieces[ndimage.binary_dilation(usable & inside, np.ones((3, 3), dtype=bool))])
    for n, (rows, cols) in enumerate(ndimage.find_objects(pieces), start=1):
        h, w = (rows.stop - rows.start) / s, (cols.stop - cols.start) / s
        across = w if rotated else h
        rule = min(h, w) < 0.12 * height and max(h, w) > 2.5 * height
        speck = n not in attached and (pieces == n).sum() / s**2 < (0.08 * height) ** 2
        if across > 1.6 * height or rule or speck:
            out[pieces == n] = False
    if not out.any():
        return None
    ys, xs = np.nonzero(out)
    lo = np.r_[xs.min() + x0, ys.min() + y0] / s
    hi = np.r_[xs.max() + 1 + x0, ys.max() + 1 + y0] / s
    new = np.r_[np.minimum(old[:2], lo), np.maximum(old[2:], hi)]
    moved = np.r_[old[:2] - new[:2], new[2:] - old[2:]] > MIN_SHRINK_PT
    return np.where(moved, new, old) if moved.any() else None


def tighten(root: Path, cover: bool = False) -> dict[str, Any]:
    """Validate and stage all modified objects before replacing local dataset files; return the change log."""
    rows = [json.loads(line) for line in (root / "layout.jsonl").read_text(encoding="utf-8").splitlines()]
    staged: dict[Path, str] = {}
    changes: list[dict[str, Any]] = []
    kept_pages: list[str] = []
    for row in rows:
        path = root / (row["id"] + ".test.json")
        obj = json.loads(path.read_text(encoding="utf-8"))
        page_changes: list[dict[str, Any]] = []
        with fitz.open(root / row["document"]) as source:
            doc = source if source.is_pdf else fitz.open("pdf", source.convert_to_pdf())
            for number in sorted({r["page"] for r in obj["test_rules"] if r.get("type") == "layout"}):
                page = doc[number - 1]
                if page.rotation:
                    page.remove_rotation()
                size = (page.rect.width, page.rect.height)
                raw = [r for r in obj["test_rules"] if r.get("type") == "layout" and r["page"] == number]
                by_id = {r["id"]: r for r in raw if r.get("id")}
                model, _ = _build_page([LayoutTestRule.model_validate(r) for r in raw], [], number, size)
                before = _owners(model)
                gray = _render(page)
                nested = _nested(raw, size)
                pw, ph = size
                regions = np.array(
                    [
                        [x * pw, y * ph, (x + w) * pw, (y + h) * ph]
                        for x, y, w, h in (r["bbox"] for r in raw if r.get("bbox") and r.get("granularity") is None)
                    ]
                ).reshape(-1, 4)
                edits = {}
                for i, e in enumerate(model.elements):
                    if e.cls in ("Picture", "Table") or e.id not in by_id:
                        continue
                    boxes, rotated = nested.get(e.id, (np.zeros((0, 4)), False))
                    if cover:
                        new = _cover_box(model, i, gray, boxes, rotated or bool(e.angle), regions)
                    elif not e.words or e.caption or e.angle or rotated:
                        continue
                    else:
                        new = _tight_box(model, i, gray, boxes)
                    if new is not None:
                        edits[e.id] = (np.array(e.box, dtype=float), new)
                if not edits:
                    continue
                originals = {rid: list(by_id[rid]["bbox"]) for rid in edits}
                for rid, (_, new) in edits.items():
                    pw, ph = size
                    by_id[rid]["bbox"] = [new[0] / pw, new[1] / ph, (new[2] - new[0]) / pw, (new[3] - new[1]) / ph]
                after = _owners(_build_page([LayoutTestRule.model_validate(r) for r in raw], [], number, size)[0])
                # A grown box may take in a word no region held (cut-off text), never another region's word;
                # it keeps the edits that move no owned word. The shrink pass keeps the page as released.
                while cover and (moved := {o for k, o in before.items() if after.get(k) != o} & set(edits)):
                    for rid in moved:
                        by_id[rid]["bbox"] = originals.pop(rid)
                        del edits[rid]
                        kept_pages.append(f"{row['id']}#p{number}#{rid}")
                    after = _owners(_build_page([LayoutTestRule.model_validate(r) for r in raw], [], number, size)[0])
                if (any(after.get(k) != o for k, o in before.items()) if cover else after != before) or not edits:
                    for rid, bbox in originals.items():
                        by_id[rid]["bbox"] = bbox
                    kept_pages.append(f"{row['id']}#p{number}")
                    continue
                adopted = Counter(o for k, o in after.items() if k not in before)
                for rid, (old, new) in edits.items():
                    page_changes.append(
                        {
                            "id": row["id"],
                            "page": number,
                            "rule": rid,
                            "class": by_id[rid]["canonical_class"],
                            "old_xyxy_pt": np.round(old, 3).tolist(),
                            "new_xyxy_pt": np.round(new, 3).tolist(),
                            "page_size_pt": [round(size[0], 3), round(size[1], 3)],
                            "adopted_words": adopted[rid],
                        }
                    )
            if doc is not source:
                doc.close()
        if page_changes:
            changes.extend(page_changes)
            staged[path] = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
            row["test_rules"] = json.dumps(obj["test_rules"], ensure_ascii=False)
    staged[root / "layout.jsonl"] = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    for path, text in staged.items():
        path.write_text(text, encoding="utf-8")
    kept = len(kept_pages)
    verb = "Grew" if cover else "Tightened"
    print(f"{verb} {len(changes)} regions on {len(staged) - 1} pages; {kept} pages kept to preserve word assignment")
    return {"changes": changes, "kept_pages": kept_pages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--cover", action="store_true", help="only grow boxes over text their edge cuts")
    parser.add_argument("--report", type=Path, help="write the per-region change log as JSON")
    args = parser.parse_args()
    log = tighten(args.dataset, args.cover)
    if args.report:
        args.report.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
