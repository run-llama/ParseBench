"""Locate answer cells in sparse form tables with multirow headings or repeated owners.

Rows and columns are zero-based in the expanded grid. Each grid entry indexes
out.cells. A missing grid entry or an ambiguous slot carries the sentinel -1.
Table matching uses printed structure and labels before any value comparison.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from itertools import pairwise

from .forms_v2 import (
    _BLANK_MARK,
    Cell,
    FieldLocation,
    Out,
    Reading,
    Reference,
    _cell_keys,
    _cell_tokens,
    _date_unit,
    _grid_cell,
    _header_path,
    _is_blank,
    _isdigits,
    _line_reading,
    _merged_cell,
    _question_grid_id,
    _rule_path,
    _span_text,
    word_keys,
)


def legend_slots(ref: Reference, out: Out) -> dict[int, tuple[int, int]]:
    """Bind 'Section row 2 — B Buyer' to the B mark on row 2 under a printed legend."""
    fields: dict[tuple[str, ...], list[tuple[int, str, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([^—]+) \w+ (\d+) — (.+)", _rule_path(it)):
            fields.setdefault(tuple(word_keys(m[1])), []).append((x, m[2], m[3]))
    results: dict[int, tuple[int, int]] = {}
    if not fields:
        return results
    for grid in out.grids:
        if len(grid) < 2 or not grid[0] or any(-1 in row or len(row) != len(grid[0]) for row in grid):
            continue
        # Require a blank row-number header and a single header band.
        # A missing stub or a second band shifts the answer columns.
        if out.cells[grid[0][0]].text.strip() or any(out.cells[ci].rowspanned for ci in grid[1]):
            continue
        legend: dict[str, list[str]] = {}
        section: list[tuple[int, str, str]] = []
        for c in reversed(out.cells[: grid[0][0]]):
            if c.table >= 0:
                break
            if c.text.startswith("#"):
                section = fields.get(tuple(word_keys(c.text)), [])
                break
            if "=" in c.text and (entry := word_keys(c.text)):
                legend[entry[0]] = entry if entry[0] not in legend else []
        if len(legend) < 2:
            continue
        # A nearby legend alone does not establish a row grid. An
        # unrelated or transposed table retains normal caption matching.
        if not any(_cell_keys(out, row[0]) == [number] for _, number, _ in section for row in grid[1:]):
            continue
        for x, number, title in section:
            rows = [row for row in grid[1:] if _cell_keys(out, row[0]) == [number]]
            if len(rows) != 1 or x in results:
                results[x] = (-1, 0)
                continue
            row = rows[0]
            keys = word_keys(title)
            if not keys:
                continue
            if ref.items[x].kind == "box" and legend.get(keys[0]) == keys:
                hits: list[int] = []
                for ci in row[1:]:
                    cell = out.cells[ci]
                    marks = [j for j in range(cell.first, cell.last + 1) if out.toks[j].box]
                    if len(marks) != 1 or cell.rowspanned:
                        continue
                    mark = marks[0]
                    before = [t.key for t in out.toks[cell.first : mark]]
                    if before and (len(before) != 1 or not _isdigits(before[0])):
                        continue
                    if [t.key for t in out.toks[mark + 1 : cell.last + 1]] in (keys, keys[:1]):
                        hits.append(ci)
                if hits:
                    results[x] = (hits[0], 0) if len(hits) == 1 else (-1, 0)
            elif _isdigits(keys[0]):
                # A numeric ID is printed only once, in the first
                # applicable data cell under the matching header.
                cols = []
                for j, ci in enumerate(grid[0][1:], 1):
                    header = out.cells[ci].text.split("(")[0].strip()
                    if (header == "%" and title.split()[1:2] == ["%"]) or (keys[1:] and word_keys(header) == keys[1:]):
                        cols.append(j)
                if not cols:
                    continue
                if len(cols) != 1 or _merged_cell(out, row[cols[0]]):
                    results[x] = (-1, 0)
                    continue
                ci = row[cols[0]]
                words = _cell_keys(out, ci)
                if ref.items[x].kind == "box":
                    # An optional printed field number can precede the
                    # single checkbox under its matching column heading.
                    cell = out.cells[ci]
                    marks = [t for t in range(cell.first, cell.last + 1) if out.toks[t].box]
                    matched = len(marks) == 1 and marks[0] == cell.last and words in ([], keys[:1])
                    results[x] = (ci if matched else -1, 0)
                    continue
                first = next((r[cols[0]] for r in grid[1:] if out.cells[r[cols[0]]].text.strip()), -1)
                prefix = ci == first and words[:1] == keys[:1] and (len(words) > 1 or "[__" in out.cells[ci].text)
                results[x] = (ci, int(prefix))
    return results


def _before_summary(out: Out, grid: list[list[int]], footer: list[str]) -> list[list[int]] | None:
    """A printed subtotal closes a table either in its first column or on the next line."""
    if not footer or any(not row or -1 in row for row in grid):
        return None
    # A summary code, caption and amount may occupy separate cells
    # or share one cell. Require the exact caption before the amount.
    ends = []
    for i, row in enumerate(grid[1:], 1):
        keys = [k for ci in row for k in _cell_keys(out, ci)]
        if keys[: len(footer)] == footer and all(_isdigits(k) for k in keys[len(footer) :]):
            ends.append(i)
    if ends:
        return grid[: ends[0]] if len(ends) == 1 else None
    for cell in out.cells[grid[-1][-1] + 1 :]:
        if cell.table >= 0:
            # A separate totals table may start on the very next row.
            if cell.row or cell.col:
                break
            first = out.grids[cell.table][0]
            if -1 not in first:
                keys = [k for ci in first for k in _cell_keys(out, ci)]
                if keys[: len(footer)] == footer and all(_isdigits(k) for k in keys[len(footer) :]):
                    return grid
            break
        if cell.text.strip():
            keys = word_keys(cell.text)
            if keys[: len(footer)] == footer and all(_isdigits(k) for k in keys[len(footer) :]):
                return grid
            break
    return None


def _compact_band_mark(out: Out, ci: int, loc: FieldLocation) -> int:
    """Find a final option when the owner cell combines all printed answer lines."""
    if not (loc.row and loc.body_row == loc.body_rows > 1 and loc.option):
        return -1
    cell = out.cells[ci]
    marks = [i for i in range(cell.first, cell.last + 1) if out.toks[i].box]
    # A parser may merge the first choice from the next row into
    # this cell. Keep it separate only with its complete printed label.
    if loc.until and len(marks) == loc.body_rows + 1:
        tail = [t.key for t in out.toks[marks[-1] + 1 : cell.last + 1]]
        if len(tail) < 2 or tail != word_keys(loc.until):
            return -1
        marks.pop()
    if len(marks) != loc.body_rows or marks[0] != cell.first or any(b <= a + 1 for a, b in pairwise(marks)):
        return -1
    keys = [t.key for t in out.toks[cell.first : cell.last + 1]]
    label = word_keys(loc.option)
    hits = [i for i in range(len(keys)) if label and keys[i : i + len(label)] == label]
    return marks[-1] if hits == [marks[-1] + 1 - cell.first] else -1


def _band_cell(out: Out, stub: Cell, col: int, loc: FieldLocation) -> int:
    """A vertical stub covers several answer lines or a list of options per owner."""
    grid = out.grids[stub.table]
    row = grid[stub.row]
    if (
        loc.body_row
        and stub.col == 0
        and 0 < col < len(row) == len(grid[0])
        and all(ci >= 0 and not _merged_cell(out, ci) for ci in row)
        and word_keys(stub.text) == word_keys(loc.row)
        and _compact_band_mark(out, row[col], loc) >= 0
    ):
        return row[col]
    rows = grid[stub.row : stub.row + loc.body_rows]
    if len(rows) != loc.body_rows or not 1 <= (loc.body_row or 1) <= len(rows):
        return -1
    if not 0 < col < len(grid[0]) or any(len(row) != len(grid[0]) or -1 in row for row in rows):
        return -1
    if not all(out.cells[row[0]].rowspanned for row in rows[1:]):
        return -1
    if any(_merged_cell(out, row[col]) for row in rows):
        return -1
    after = stub.row + len(rows)
    if after < len(grid) and grid[after] and grid[after][0] >= 0 and out.cells[grid[after][0]].rowspanned:
        return -1
    if not loc.body_row:
        # A multiline blank requires empty continuation cells as well.
        return rows[0][col] if all(not out.cells[row[col]].text.strip() for row in rows[1:]) else -1
    ci = rows[loc.body_row - 1][col]
    cell = out.cells[ci]
    label = word_keys(loc.option)
    # The physical row and exact caption still own a separate answer
    # when the checkbox itself is omitted. Its state is scored independently.
    if not label or _cell_keys(out, ci)[: len(label)] != label:
        return -1
    if any(t.box for t in out.toks[cell.first + 1 : cell.last + 1]):
        return -1
    return ci


def _printed_grid_body(ref: Reference, out: Out, table: list[list[int]], loc: FieldLocation) -> list[list[int]]:
    """Exclude merged titles or instructions that surround a complete body."""
    if len(table) <= loc.body_rows + 1 or not ref.page_text or loc.width < 2:
        return table

    anchor = word_keys(loc.anchor)
    if _cell_keys(out, table[0][0]) == anchor:
        body, notes = table[: loc.body_rows + 1], table[loc.body_rows + 1 :]
    elif len(table) == loc.body_rows + 2 and table[1] and table[1][0] >= 0 and _cell_keys(out, table[1][0]) == anchor:
        body, notes = table[1:], table[:1]
    else:
        return table
    for row in notes:
        if len(row) != loc.width or -1 in row or not any(out.cells[c].colspanned for c in row):
            return table
        if not any(_cell_keys(out, c) for c in row) or any(out.cells[c].rowspanned for c in row):
            return table
    text = " ".join(out.cells[c].text for row in notes for c in row)
    # A printed subtotal is the ownership boundary even when its amount is blank.
    if loc.until and word_keys(text)[: len(word_keys(loc.until))] == word_keys(loc.until):
        return table
    keys = re.sub(r"[\W_]+", "", text.casefold())
    if len(word_keys(text)) >= 6 and keys in re.sub(r"[\W_]+", "", ref.page_text.casefold()):
        return body
    return table


def _grouped_grid_columns(
    ref: Reference, out: Out, grid: list[list[int]], loc: FieldLocation, headers: dict[int, list[str]]
) -> list[list[int]]:
    """Fold subdivisions under one complete printed heading, retaining any entered answer."""
    head = grid[0]
    if -1 in head or any(out.cells[c].rowspanned for c in head):
        return grid
    starts = [i for i, c in enumerate(head) if not out.cells[c].colspanned]
    if len(starts) != len(headers) or any(
        not headers.get(j) or _cell_keys(out, head[i]) != headers[j] for j, i in enumerate(starts, 1)
    ):
        return grid
    body = _printed_grid_body(ref, out, grid, replace(loc, width=len(head)))
    # An expanded header can repeat shortened captions in a second
    # row. Require their printed order and an unambiguous logical body.
    if (
        len(body) >= 3
        and len(body[1]) == loc.width - 1 >= 2
        and -1 not in body[1]
        and out.cells[body[1][0]].rowspanned
        and starts[1] == 1
        and all(right - left > 1 for left, right in zip(starts[1:-1], starts[2:], strict=True))
    ):
        subheads = [_cell_keys(out, c) for c in body[1][1:]]
        if all(
            len(keys) >= 2 and " " + " ".join(keys) + " " in " " + " ".join(headers[i]) + " "
            for i, keys in enumerate(subheads, 2)
        ) and all(len(row) == loc.width and all(c >= 0 and not _merged_cell(out, c) for c in row) for row in body[2:]):
            return [[head[i] for i in starts], *body[2:]]
    # When every row repeats the entire header span pattern, each
    # logical answer occupies precisely one original table cell.
    if all(
        len(row) == len(head)
        and all(c >= 0 and not out.cells[c].rowspanned for c in row)
        and [i for i, c in enumerate(row) if not out.cells[c].colspanned] == starts
        for row in body[1:]
    ):
        return [[row[i] for i in starts] for row in body]
    grouped = [[head[i] for i in starts]]
    separators = set()
    bands = list(zip(starts, [*starts[1:], len(head)], strict=True))
    for row in body[1:]:
        if len(row) != len(head) or any(c < 0 or _merged_cell(out, c) for c in row):
            return grid
        cells = []
        for left, right in bands:
            if right == left + 1:
                cells.append(row[left])
                continue
            # A number mask may be segmented into one cell per printed
            # decimal or grouping separator. Two answers have no unique owner.
            parts = [c for c in row[left:right] if out.cells[c].text.strip()]
            entries = [c for c in parts if out.cells[c].text.strip(" .·,\t\n")]
            if len(entries) < len(parts):
                separators.add(left)
            if len(entries) > 1:
                return grid
            cells.append(entries[0] if entries else row[left])
        grouped.append(cells)
    # A final heading may span one extra column. Empty padding
    # on alternating sides leaves one response per printed record.
    if starts == list(range(loc.width)) and len(head) == loc.width + 1 and len(body) >= 3:
        sides = {tuple(bool(out.cells[c].text.strip()) for c in row[-2:]) for row in body[1:]}
        if sides == {(True, False), (False, True)}:
            return grouped
    return grouped if all(b == a + 1 or a in separators for a, b in bands) else grid


def _aligned_total(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """A total may span several initial columns. Match the entire answer band at its right edge."""
    band = {
        p.column: word_keys(p.header)
        for it in ref.items
        if (p := it.location) and (p.row, p.anchor, p.width) == (loc.row, loc.anchor, loc.width)
    }
    first = min(band)
    columns = list(range(first, loc.width + 1))
    if len(band) < 2 or sorted(band) != columns or band[first] != word_keys(loc.anchor):
        return None
    headers = [band[j] for j in columns]
    if len({tuple(h) for h in headers}) != len(headers):
        return None
    label = word_keys(loc.row)
    totals: list[tuple[list[list[int]], list[int], int, bool]] = []
    for grid in out.grids:
        for row in grid:
            if not row or row[0] < 0:
                continue
            if _cell_keys(out, row[0]) == label:
                totals.append((grid, row, 1, True))
                continue
            # A total caption can occupy several cells. Keep all of its
            # printed numbers and require a complete final header band.
            offset = len(row) - len(headers)
            if offset < 2 or -1 in row or not _cell_keys(out, row[offset - 1]):
                continue
            title = [k for c in row[:offset] for k in _cell_keys(out, c)]
            if title[:-1] == label[:-1] and (title == label or title[-1].isdigit() and label[-1].isdigit()):
                totals.append((grid, row, offset, title == label))
    if not totals:
        return None
    grid, row, offset, exact = totals[0]
    if len(totals) != 1 or row is not grid[-1] or any(c < 0 or out.cells[c].rowspanned for c in row):
        return -1
    # Extra physical columns are safe only if each logical answer
    # occupies the exact same span as its heading.
    starts = [i for i, c in enumerate(row) if i >= offset and not out.cells[c].colspanned]
    if len(starts) != len(headers):
        return None
    heads = [
        h
        for h in grid[:-1]
        if len(h) == len(row)
        and all(c >= 0 and not out.cells[c].rowspanned for c in h)
        and [i for i in range(starts[0], len(h)) if not out.cells[h[i]].colspanned] == starts
        and [_cell_keys(out, h[i]) for i in starts] == headers
    ]
    if not heads:
        return None
    return row[starts[loc.column - first]] if exact and len(heads) == 1 else -1


def _coded_total_slot(ref: Reference, out: Out, loc: FieldLocation, above: list[list[int]], body: list[int]) -> int:
    """A split-off subtotal may inherit the last numbered heading from the main grid."""
    code = re.fullmatch(r"([A-Z]+)([0-9]+)", loc.row)
    header = word_keys(loc.header)
    if not code or len(header) < 2 or not header[0].isdigit() or len(above) < 2 or len(body) < 4:
        return -1
    base, adjustment = above[-2:]
    if len(base) != len(body) or not adjustment or -1 in base + adjustment:
        return -1
    prior = [code[1].casefold() + str(int(code[2]) - j) for j in (2, 1)]
    if _cell_keys(out, base[0]) != prior[:1] or _cell_keys(out, adjustment[0]) != prior[1:]:
        return -1
    caption = _cell_keys(out, body[0]) + _cell_keys(out, body[1])
    if caption[-2:] != prior or not any(it.location is loc and word_keys(it.label) == caption for it in ref.items):
        return -1
    # The complete equation and its two consecutive source rows fix the
    # section. Require the registered heading at the right edge too.
    for grid in reversed(out.grids[: out.cells[body[0]].table + 1]):
        if not grid or not grid[0] or -1 in grid[0]:
            return -1
        if _cell_keys(out, grid[0][-1]) in (header, header[1:]):
            break
        if not re.fullmatch(code[1] + r"[0-9]+", out.cells[grid[0][0]].text.strip().strip("*"), re.IGNORECASE):
            return -1
    else:
        return -1
    split = out.cells[base[-1]].text.strip() in (",00", ".00")
    if split and out.cells[body[-1]].text.strip() != out.cells[base[-1]].text.strip():
        return -1
    col = len(body) - 1 - int(split)
    if any(out.cells[c].text.strip() for c in body[2:col]) or any(_merged_cell(out, row[col]) for row in (base, body)):
        return -1
    return body[col]


def _positioned_cell(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """Resolve a named row or a one-based body row in a rectangular table.

    The first header distinguishes tables sharing date or amount columns.
    An omitted row shifts every ordinal below it. Only a fully annotated
    empty last row can be dropped while keeping all populated rows in order.
    """
    if loc.row and loc.body_rows and 1 <= loc.body_row <= loc.body_rows and 1 <= loc.column <= loc.width:
        return _body_code_cell(out, loc)
    if loc.row and loc.anchor and not loc.unit and not loc.column and not loc.number:
        match = _stub_header_cell(out, loc)
        if match is not None:
            return match
    if loc.row and loc.anchor and 1 < loc.column <= loc.width:
        return _horizontal_band_cell(ref, out, loc)
    if loc.body_span < 1 or (loc.body_span > 1 and (loc.row or loc.body_row + loc.body_span - 1 > loc.body_rows)):
        return -1
    if loc.row:
        return _named_row_cell(ref, out, loc)
    return _ordinal_body_cell(ref, out, loc)


def _body_code_cell(out: Out, loc: FieldLocation) -> int | None:
    """Match a printed code elsewhere on the same row under the full column path."""
    # A printed code in a different column anchors an unnumbered field.
    # Require the full row count and header path, including any colspans.
    marker, header = word_keys(loc.row), word_keys(loc.header)
    found: list[int] = []
    for grid in out.grids:
        start = len(grid) - loc.body_rows
        if start not in (1, 2) or any(len(row) != len(grid[0]) or -1 in row for row in grid):
            continue
        col = loc.column - 1
        cells = [ci for row in grid[start:] for ci in row if _cell_keys(out, ci) == marker]
        if len(grid[0]) != loc.width:
            # One unrelated code/value pair may collapse to one cell.
            # Keep only intact pairs and the single column just past one.
            if start != 1 or len(grid[0]) != loc.width - 1 or not cells or not re.fullmatch(r"[A-Za-z]\d+", loc.row):
                continue
            cols = [j for j in range(len(grid[0])) if _header_path(out, grid, start, j) == [header]]
            row = grid[loc.body_row]
            if (
                len(cols) == 2
                and cols[1] == cols[0] + 1
                and cols[1] in (col, col - 1)
                and out.cells[grid[0][cols[1]]].colspanned
                and row[cols[0]] == cells[0]
                and not _merged_cell(out, cells[0])
            ):
                col = cols[1]
            elif not (
                cols == [col]
                and col >= 2
                and row[col - 2] == cells[0]
                and out.cells[grid[0][col - 1]].colspanned
                and not out.cells[grid[0][col - 2]].colspanned
                and not any(_merged_cell(out, ci) for ci in row[col - 2 : col])
            ):
                return -1
        if [key for group in _header_path(out, grid, start, col) for key in group] != header:
            if cells:
                return -1
            continue
        row = grid[start + loc.body_row - 1]
        if len(cells) != 1 or cells[0] not in row[:col] or _merged_cell(out, row[col]):
            return -1
        found.append(row[col])
    return found[0] if len(found) == 1 else -1 if out.grids else None


def _stub_header_cell(out: Out, loc: FieldLocation) -> int | None:
    """Resolve a named column within a repeated stub header band."""
    # A printed stub header can recur in sibling tables. Find the
    # named column in its header band before resolving the row.
    stub, title, label = map(word_keys, (loc.anchor, loc.header, loc.row))
    matches = []
    interrupted = False
    for grid in out.grids:
        for i, head in enumerate(grid):
            if not head or head[0] < 0 or _cell_keys(out, head[0]) != stub:
                continue
            end = i + 1
            while end < len(grid) and grid[end] and grid[end][0] >= 0 and out.cells[grid[end][0]].rowspanned:
                end += 1
            # A blank corner can stand in for the stub's rowspan, but
            # only beneath a merged heading with an explicit subcaption.
            if end == i + 1 and end < len(grid) and (lower := grid[end]):
                if (
                    lower[0] >= 0
                    and not out.cells[lower[0]].text.strip()
                    and any(ci >= 0 and out.cells[ci].colspanned for ci in head)
                    and any(ci >= 0 and _cell_keys(out, ci) == title for ci in lower[1:])
                ):
                    end += 1
            if any(len(line) != len(head) or -1 in line for line in grid[i:end]):
                continue
            # A rowspan sentinel hides the horizontal span of the
            # original header. Compare the body to each visible leaf.
            leaves = [
                next((ci for ci in reversed(band) if not out.cells[ci].rowspanned), band[-1])
                for band in zip(*grid[i:end], strict=True)
            ]
            for j, leaf in enumerate(leaves[1:], 1):
                if out.cells[leaf].rowspanned or _cell_keys(out, leaf) != title:
                    continue
                for row in grid[end:]:
                    if not row or row[0] < 0 or _cell_keys(out, row[0]) == stub:
                        break
                    if _cell_keys(out, row[0]) != label:
                        # A new stub with the same column labels starts
                        # a sibling table, even inside one output grid.
                        if (
                            len(row) == len(head)
                            and -1 not in row
                            and _cell_keys(out, row[0])
                            and all(
                                _cell_keys(out, a) == _cell_keys(out, b)
                                for a, b in zip(row[1:], leaves[1:], strict=True)
                            )
                        ):
                            interrupted = True
                            break
                        continue
                    # A single logical cell can occupy two physical
                    # columns only when the header has the same span.
                    if len(row) != len(head) or -1 in row or any(out.cells[ci].rowspanned for ci in row):
                        return -1
                    # A separately titled final cell stays anchored to the
                    # right edge when earlier columns have different spans.
                    final = j == len(head) - 1 and not out.cells[leaf].colspanned and not _merged_cell(out, row[j])
                    if not final and any(
                        out.cells[a].colspanned != out.cells[b].colspanned for a, b in zip(leaves, row, strict=True)
                    ):
                        return -1
                    matches.append(row[j])
    if matches:
        return matches[0] if len(matches) == 1 else -1
    if interrupted:
        return -1
    return None


def _horizontal_band_cell(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """Resolve repeated horizontal groups against the nearest printed header."""
    if loc.header and len(word_keys(loc.row)) > 1:
        total = _aligned_total(ref, out, loc)
        if total is not None:
            return total
    # A printed ID shares a merged header with the first answer.
    # Repeated horizontal groups belong to their nearest such header.
    col = loc.column - 1
    matches: list[int] = []
    scoped = False
    for grid in out.grids:
        if not grid or -1 in grid[0]:
            continue
        head = grid[0]
        if len(head) != loc.width:
            # A horizontally repeated group can lose the blank after
            # each ID while retaining all other named cells. Account
            # for the missing slot when checking each column number.
            anchors = [j for j, ci in enumerate(head) if _cell_keys(out, ci) == word_keys(loc.anchor)]
            if (
                not anchors
                or anchors[0]
                or len(head) + len(anchors) != loc.width
                or any(_merged_cell(out, ci) for ci in head)
            ):
                continue
            for n, start in enumerate(anchors, 1):
                end = anchors[n] if n < len(anchors) else len(head)
                j = col - n
                if not start < j < end or _cell_keys(out, head[j]) != word_keys(loc.header):
                    continue
                for row in grid[1:]:
                    if len(row) == len(head) and all(ci >= 0 and not _merged_cell(out, ci) for ci in row):
                        if _cell_keys(out, row[start]) == word_keys(loc.row):
                            matches.append(row[j])
                            scoped = True
            continue
        markers = [j for j in range(col) if not out.cells[head[j]].colspanned and out.cells[head[j + 1]].colspanned]
        if not markers or _cell_keys(out, head[markers[-1]]) != word_keys(loc.anchor):
            continue
        scoped = True
        start = markers[-1]
        title = start if col == start + 1 else col
        if _cell_keys(out, head[title]) != word_keys(loc.header) or (title != start and _merged_cell(out, head[title])):
            continue
        for row in grid[1:]:
            if len(row) != loc.width or -1 in row:
                continue
            merged_stub = start > 0 and all(out.cells[ci].colspanned for ci in row[1 : start + 1])
            stub_col = 0 if merged_stub else start
            if _cell_keys(out, row[stub_col]) != word_keys(loc.row):
                continue
            if any(_merged_cell(out, ci) for ci in row[start + 1 :]) or any(out.cells[ci].rowspanned for ci in row):
                return -1
            matches.append(row[col])
    return matches[0] if len(matches) == 1 else -1 if scoped else None


def _named_header_band(ref: Reference, out: Out, loc: FieldLocation, above: list[list[int]], body: list[int]) -> int:
    """Require the reference column and any sibling headers to stay in order."""
    if not 1 <= loc.column <= loc.width or _merged_cell(out, body[0]):
        return -1
    header = word_keys(loc.header)
    col = loc.column - 1
    # A parser may combine a caption and code, or add an empty
    # gutter. Require the complete ordered set of answer headers
    # to survive beside the exact row ID, with no gaps.
    band: dict[int, list[str]] = {}
    shift = len(body) - loc.width
    if shift:
        if abs(shift) != 1 or len(body) < 3 or loc.width < 4:
            return -1
        if shift > 0 and (out.cells[body[2]].text.strip() or _merged_cell(out, body[2])):
            return -1
        for it in ref.items:
            p = it.location
            if p and p.row and p.header and p.width == loc.width and p.column:
                if band.setdefault(p.column, word_keys(p.header)) != word_keys(p.header):
                    return -1
        if sorted(band) != list(range(3, loc.width + 1)):
            return -1
        col += shift
    matches = [
        row
        for row in above[:2]
        if len(row) == len(body)
        and -1 not in row
        and (shift <= 0 or out.cells[row[2]].colspanned)
        and [_cell_keys(out, ci) for ci in row].count(header) == 1
        and _cell_keys(out, row[col]) == header
        and all(
            _cell_keys(out, row[j - 1 + shift]) == title and not _merged_cell(out, row[j - 1 + shift])
            for j, title in band.items()
        )
    ]
    if len(matches) != 1 or _merged_cell(out, matches[0][col]) or _merged_cell(out, body[col]):
        return -1
    # Some summaries have a single writable amount per printed
    # row. Both column headings survive but the body collapses
    # to ID, printed instruction and amount, in that order.
    if shift == -1 and loc.width == 4 and loc.row.isdigit() and not any(_merged_cell(out, ci) for ci in body):
        owners = [it for it in ref.items if it.kind == "text" and word_keys(it.label)[:1] == [loc.row]]
        if len(owners) == 1 and owners[0].location is loc:
            title = word_keys(owners[0].label)[1:]
            caption = _cell_keys(out, body[1])
            if len(title) >= 2 and len(caption) >= 2 and any(k.isalpha() for k in caption):
                if caption[: len(title)] != title:
                    return -1
                if caption != title:
                    paper = " " + " ".join(word_keys(ref.page_text)) + " "
                    if " " + " ".join(caption) + " " not in paper:
                        return -1
                return body[2]
    return body[col]


def _named_row_cell(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """Use a row label and the headers from its own table, even when rows move."""
    # Printed stubs stay attached to their rows even after reordering.
    label = word_keys(loc.row)
    anchor = word_keys(loc.anchor)

    def row_matches(ci: int) -> bool:
        # A checkbox can end the row caption before notes, dates or
        # follow-up answers in the same cell. Require the table heading
        # and the full caption through that first mark.
        if _cell_keys(out, ci) == label:
            return True
        cell = out.cells[ci]
        j = cell.first + len(label)
        return bool(
            anchor
            and label
            and j <= cell.last
            and out.toks[j].box
            and [t.key for t in out.toks[cell.first : j]] == label
        )

    if loc.number and loc.anchor:
        # A banded grid may repeat the row number immediately before
        # the amounts. Require both copies and the full header path.
        path = [word_keys(loc.anchor), word_keys(loc.header)]
        # A matching field for the stub itself can own a description
        # after its caption, before the second copy of the number.
        description = any(it.kind == "text" and _rule_path(it) == f"{loc.number} — {loc.row}" for it in ref.items)
        hits = []
        for grid in out.grids:
            if len(grid) < 3 or len(grid[0]) < 4:
                continue
            cols = [i for i in range(3, len(grid[0])) if _header_path(out, grid, 2, i) == path]
            for body in grid[2:]:
                if not cols or len(body) < 3 or -1 in body[:3] or _cell_keys(out, body[0]) != [loc.number]:
                    continue
                if len(cols) != 1 or len(body) != len(grid[0]) or -1 in body:
                    return -1
                stub = _cell_keys(out, body[1])
                if (stub[: len(label)] if description else stub) != label or _cell_keys(out, body[2]) != [loc.number]:
                    return -1
                if any(_merged_cell(out, ci) for ci in body):
                    return -1
                hits.append(body[cols[0]])
        return hits[0] if len(hits) == 1 else -1 if hits else None
    rows = [
        (grid[:i], row)
        for grid in out.grids
        if not anchor or (grid and grid[0] and grid[0][0] >= 0 and _cell_keys(out, grid[0][0]) == anchor)
        for i, row in enumerate(grid[1:], 1)
        if row and row[0] >= 0 and row_matches(row[0])
    ]
    if not rows:
        return None
    if len(rows) != 1:
        return -1
    above, body = rows[0]
    if -1 in body or out.cells[body[0]].rowspanned:
        return -1
    # A table title may span both value columns above their actual
    # headers. An unrelated span over the stub is harmless.
    if loc.width and loc.column:
        return _named_header_band(ref, out, loc, above, body)
    if not anchor and not loc.body_rows and (total := _coded_total_slot(ref, out, loc, above, body)) >= 0:
        return total
    head = above[0]
    if loc.body_rows:
        # A single title spanning the table may precede the owner headings.
        if (
            loc.body_row
            and len(above) > 1
            and len(head) == len(body)
            and all(ci >= 0 and out.cells[ci].colspanned for ci in head[1:])
        ):
            head = above[1]
        if len(head) != len(body) or any(ci < 0 or _merged_cell(out, ci) for ci in head + body[1:]):
            return -1
        targets = [i for i, ci in enumerate(head) if i and _cell_keys(out, ci) == word_keys(loc.header)]
        return _band_cell(out, out.cells[body[0]], targets[0], loc) if len(targets) == 1 else -1
    if len(head) != len(body) or any(ci < 0 or out.cells[ci].rowspanned for ci in head + body):
        return -1
    # A uniformly tall header may cover an entire empty continuation
    # row. Partial coverage could shift the answer band.
    for band in above[1:]:
        spans = sum(ci >= 0 and out.cells[ci].rowspanned for ci in band)
        if not spans:
            break
        if len(band) != len(head) or spans != len(head):
            return -1
    for ci in body:
        cell = out.cells[ci]
        below = _grid_cell(out, cell.table, cell.row + 1, cell.col)
        if below >= 0 and out.cells[below].rowspanned:
            return -1
    # A summary label can span the initial columns. For the answer
    # band, require matching header and body spans throughout.
    first = 1
    while first < len(body) and out.cells[body[first]].colspanned:
        first += 1
    if any(out.cells[h].colspanned != out.cells[b].colspanned for h, b in zip(head[first:], body[first:], strict=True)):
        # A final summary can leave the detail columns empty, with
        # different spans there. Require its entire registered band
        # to align at the right edge, including all sibling headings.
        headings = [
            word_keys(p.header)
            for item in ref.items
            if (p := item.location) and p.row == loc.row and p.anchor == loc.anchor and p.header
        ]
        first = len(body) - len(headings)
        summary_stub = out.cells[body[0]]
        if (
            len(headings) < 2
            or first < 1
            or summary_stub.row + 1 != len(out.grids[summary_stub.table])
            or any(out.cells[ci].text.strip() for ci in body[1:first])
            or any(_merged_cell(out, ci) for ci in head[first:] + body[first:])
            or [_cell_keys(out, ci) for ci in head[first:]] != headings
        ):
            return -1
    columns = [i for i, ci in enumerate(head) if i and _cell_keys(out, ci) == word_keys(loc.header)]
    return body[columns[0]] if len(columns) == 1 and columns[0] >= first else -1


def _compatible_row_count(ref: Reference, out: Out, loc: FieldLocation, grid: list[list[int]]) -> bool:
    """Only physically present rows with a provable position can survive a row-count difference."""
    if loc.body_span > 1 or loc.body_row >= len(grid):
        return False
    # A sparse reference can leave columns unscored. Require positive
    # evidence for every preceding row and every cell of the blank tail.
    filled = set()
    blanks: dict[int, set[int]] = {}
    for it in ref.items:
        p = it.location
        if not p or (p.anchor, p.width, p.body_rows, p.until) != (loc.anchor, loc.width, loc.body_rows, loc.until):
            continue
        if (
            it.kind != "text"
            or not 1 <= p.column <= loc.width
            or p.blank_tail != loc.blank_tail
            or not 1 <= p.body_row <= p.body_rows
        ):
            return False
        if _cell_keys(out, grid[0][p.column - 1]) != word_keys(p.header):
            return False
        if it.value is not None:
            filled.add(p.body_row)
        else:
            blanks.setdefault(p.body_row, set()).add(p.column)
    empty = {r for r, cols in blanks.items() if len(cols) == loc.width}
    # In a fully annotated empty grid, all rows have the same
    # fields. Count only the rows physically present and reject
    # extra rows containing any data, even beyond the scored area.
    if not filled and len(empty) == loc.body_rows:
        if any(
            any(t.box != 2 for t in out.toks[out.cells[ci].first : out.cells[ci].last + 1])
            for row in grid[loc.body_rows + 1 :]
            for ci in row
        ):
            return False
        return True
    # A surplus blank before the identified subtotal preserves all
    # records only when the complete filled prefix is still in place.
    if loc.until and len(grid) == loc.body_rows + 2 and filled and empty:
        if (
            any(
                not re.fullmatch(r"[$£€¥]?(?:\s*☐)*", text)
                or not any(out.cells[grid[r][col]].text.strip() == text for r in empty)
                for col, ci in enumerate(grid[-1])
                if (text := out.cells[ci].text.strip())
            )
            or empty != set(range(max(filled) + 1, loc.body_rows + 1))
            or filled != set(range(1, max(filled) + 1))
        ):
            return False
        # The surplus line contains only repeated guides. Every cell in
        # the ruled tail is scored independently, including invented data.
        grid = grid[: max(filled) + 1]
    elif len(grid) != loc.body_rows:
        return False
    elif loc.blank_tail:
        # The last populated row can be unscored. Require complete
        # evidence for every preceding row and exact occupancy after
        # removing one trailing blank, independent of the answers.
        last = loc.body_rows - loc.blank_tail
        if last <= 0 or filled & empty or any(r > last for r in filled) or last in empty:
            return False
        if not set(range(1, last)) <= filled | empty:
            return False
        empty.update(range(last + 1, loc.body_rows + 1))
    elif filled != set(range(1, loc.body_rows)) or loc.body_rows not in empty:
        return False
    for r, row in enumerate(grid[1:], 1):
        if (r in empty) != all(_is_blank(_cell_keys(out, ci), out.cells[ci].text) for ci in row):
            return False
    return True


def _ordinal_body_cell(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """Use a complete header signature to select the table before indexing the body."""
    if not (1 <= loc.body_row <= loc.body_rows and 1 <= loc.column <= loc.width and loc.anchor and loc.header):
        return None
    anchor = word_keys(loc.anchor)
    # Some outputs stack sibling tables in one grid. A shared column
    # name alone cannot start a second table. Match every printed header.
    headers: dict[tuple[str, int], dict[int, list[str]]] = {}
    for it in ref.items:
        p = it.location
        if p and p.body_rows and p.width == loc.width and p.anchor and p.header:
            if (
                p is not loc
                and (loc.body_span > 1 or p.body_span > 1)
                and p.column == loc.column
                and p.anchor == loc.anchor
                and max(p.body_row, loc.body_row) < min(p.body_row + p.body_span, loc.body_row + loc.body_span)
            ):
                return -1
            headers.setdefault((p.anchor, p.body_rows), {})[p.column] = word_keys(p.header)
    signatures = [
        [cols[j] for j in range(1, loc.width + 1)]
        for (name, _), cols in headers.items()
        if cols.keys() == set(range(1, loc.width + 1)) and cols[1] == word_keys(name)
    ]
    grids = []
    validated_spans: set[int] = set()
    for table in out.grids:
        if not table or not table[0] or table[0][0] < 0:
            continue
        table = _printed_grid_body(ref, out, table, loc)
        cols = headers.get((loc.anchor, loc.body_rows), {})
        if len(table[0]) > loc.width == len(cols) and not loc.until and not loc.first_row_in_header:
            table = _grouped_grid_columns(ref, out, table, loc, cols)
            if len(table[0]) == loc.width:
                validated_spans.update(c for row in table for c in row)
        first = _cell_keys(out, table[0][0])
        if loc.first_row_in_header and len(table) == loc.body_rows and first[: len(anchor)] == anchor:
            grids.append(table)
            continue
        if first != anchor and not any(first == head[0] for head in signatures):
            continue
        # Identical side-by-side headers can be transcribed as two
        # complete blocks stacked vertically in the same table.
        if (
            len(table) % 2 == 0
            and 2 * len(table[0]) == loc.width
            and all(len(row) == len(table[0]) and -1 not in row for row in table)
        ):
            mid = len(table) // 2
            half_header = [_cell_keys(out, c) for c in table[0]]
            if half_header + half_header in signatures and [
                i for i, row in enumerate(table) if [_cell_keys(out, c) for c in row] == half_header
            ] == [0, mid]:
                table = [a + b for a, b in zip(table[:mid], table[mid:], strict=True)]
        start = 0
        for i, row in enumerate(table[1:], 1):
            if len(row) != loc.width or any(ci < 0 or _merged_cell(out, ci) for ci in row):
                continue
            keys = [_cell_keys(out, ci) for ci in row]
            if keys in signatures or (
                loc.until and -1 not in table[0] and keys == [_cell_keys(out, ci) for ci in table[0]]
            ):
                if _cell_keys(out, table[start][0]) == anchor:
                    grids.append(table[start:i])
                start = i
        if _cell_keys(out, table[start][0]) == anchor:
            grids.append(table[start:])
    if loc.until and loc.number:
        # Distinguish tables with matching headers by their labelled subtotal
        # and printed routing code. The subtotal is outside the data rectangle.
        grids = [
            g[:-1]
            for g in grids
            if len(g) > 1
            and g[-1]
            and -1 not in g[-1]
            and _cell_keys(out, g[-1][0]) == word_keys(loc.until)
            and _cell_keys(out, g[-1][-1]) == word_keys(loc.number)
        ]
    elif len(grids) > 1 and any(len(g[0]) == loc.width for g in grids):
        grids = [g for g in grids if len(g[0]) == loc.width]
    if not grids:
        return None
    if loc.until and not loc.number:
        # Sibling sections can repeat every column heading. Only a
        # complete, distinct closing caption identifies the body.
        footer = word_keys(loc.until)
        closed = [body for g in grids if (body := _before_summary(out, g, footer))]
        if loc.prefix and not closed:
            # In a free-entry list the printed section title can locate
            # the table independently of an omitted or damaged subtotal.
            headings = [
                i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i) == word_keys(loc.prefix)
            ]
            if len(headings) == 1:
                other = [
                    word_keys(p.prefix)
                    for it in ref.items
                    if (p := it.location) and p.prefix and p.until and p.body_rows
                ]
                table_id = -1
                for i in range(headings[0] + 1, len(out.cells)):
                    if out.cells[i].table >= 0:
                        table_id = out.cells[i].table
                        break
                    if _cell_keys(out, i) in other:
                        break
                for g in grids:
                    if (
                        out.cells[g[0][0]].table != table_id
                        or -1 in g[0]
                        or [_cell_keys(out, c) for c in g[0]] not in signatures
                    ):
                        continue
                    tail = g[loc.body_rows + 1 :]
                    if len(tail) == 1 and len(tail[0]) == loc.width and -1 not in tail[0]:
                        label = _cell_keys(out, tail[0][0])
                        if (
                            len(label) >= 2
                            and out.cells[tail[0][0]].text.strip().isupper()
                            and len(label[-1]) >= 4
                            and label[-1] in footer
                            and re.fullmatch(r"\s*[£$€]?\s*\d[\d,.]*\s*", out.cells[tail[0][-1]].text)
                        ):
                            g = g[:-1]
                    closed.append(g)
        grids = closed
    # A shared first caption can introduce different tables, including
    # tables of the same width. Only full headers resolve this collision.
    if not loc.until and sum(name == loc.anchor for name, _ in headers) > 1:
        cols = headers[(loc.anchor, loc.body_rows)]
        grids = [
            g
            for g in grids
            if len(g[0]) == len(cols) == loc.width
            and -1 not in g[0]
            and all(_cell_keys(out, ci) == cols.get(j) for j, ci in enumerate(g[0], 1))
        ]
    if len(grids) != 1:
        return -1
    grid = grids[0]
    if any(len(row) != loc.width for row in grid):
        return -1
    if loc.prefix and loc.until:
        # Extra whitespace in a multiline area is not a numbered slot.
        while len(grid) > loc.body_rows + 1 and all(ci >= 0 and not out.cells[ci].text.strip() for ci in grid[-1]):
            grid = grid[:-1]
    inline_header = loc.first_row_in_header and len(grid) == loc.body_rows
    for ri, row in enumerate(grid):
        for col, ci in enumerate(row, 1):
            if ci < 0:
                return -1
            # A checked mark is not an empty text cell. The generic cell reader
            # only returns words, so reject it before that distinction is lost.
            if ri == loc.body_row - int(inline_header) and col == loc.column:
                c = out.cells[ci]
                if any(t.box == 1 for t in out.toks[c.first : c.last + 1]):
                    return -1
            # A blank, unrelated spanning cell leaves other column
            # positions intact. A merged target remains ambiguous.
            if ci in validated_spans:
                continue
            # A merge in later rows cannot move a complete first record
            # identified by every printed column caption.
            if (
                ri > 1
                and loc.body_row == 1
                and not (loc.until or inline_header)
                and _merged_cell(out, ci)
                and [_cell_keys(out, h) for h in grid[0]] in signatures
                and all(k >= 0 and not _merged_cell(out, k) and _cell_keys(out, k) for k in grid[1])
            ):
                continue
            if _merged_cell(out, ci) and (not loc.until or not ri or col == loc.column or out.cells[ci].text.strip()):
                return -1
    if inline_header:
        # Some forms put the column titles inside the first pair of boxes.
        # Require the full heading and count it exactly once in this layout.
        titles = [_cell_keys(out, ci) for ci in grid[0]]
        if not any(
            all(title[: len(label)] == label for title, label in zip(titles, signature, strict=True))
            for signature in signatures
            if signature[0] == anchor
        ):
            return -1
        return grid[loc.body_row - 1][loc.column - 1]
    # A numbered, single-record header can be followed directly by the
    # next numbered instruction if the whole blank record was dropped.
    if loc.body_rows == 1 and re.fullmatch(r"[0-9]{1,6}", loc.anchor) and len(grid) > 1:
        stub = _cell_keys(out, grid[1][0])
        if stub == [str(int(loc.anchor) + 1)]:
            return -1
    if len(grid) != loc.body_rows + 1 and not _compatible_row_count(ref, out, loc, grid):
        return -1
    col = loc.column - 1
    if not word_keys(loc.header) and out.cells[grid[0][col]].text.strip() != loc.header.strip():
        # A pair of adjacent, equally ruled tables may print a repeated symbol
        # only once in the transcription. Require the complete sibling header
        # and both named owners before using its unit for the empty heading.
        if (
            loc.width != 2
            or col != 1
            or out.cells[grid[0][col]].text.strip()
            or len(grid) != loc.body_rows + 1
            or grid[0][0] <= 0
            or headers.get((loc.anchor, loc.body_rows), {}).get(1) != anchor
        ):
            return -1
        peers = {
            p.anchor
            for it in ref.items
            if (p := it.location)
            and p.anchor != loc.anchor
            and p.header == loc.header
            and (p.column, p.width, p.body_rows) == (loc.column, loc.width, loc.body_rows)
            and headers.get((p.anchor, p.body_rows), {}).get(1) == word_keys(p.anchor)
        }
        sibling = [
            t
            for t in out.grids
            if t and t[0] and t[0][0] >= 0 and any(_cell_keys(out, t[0][0]) == word_keys(name) for name in peers)
        ]
        if len(sibling) != 1:
            return -1
        previous = sibling[0]
        if (
            len(previous) != len(grid)
            or any(len(row) != 2 or any(ci < 0 or _merged_cell(out, ci) for ci in row) for row in previous)
            or out.cells[previous[0][1]].text.strip() != loc.header.strip()
            or previous[-1][-1] >= grid[0][0]
            or any(c.text.strip() for c in out.cells[previous[-1][-1] + 1 : grid[0][0]])
        ):
            return -1
    if "".join(_cell_keys(out, grid[0][col])) != "".join(word_keys(loc.header)):
        return -1
    if loc.body_span > 1:
        for row in grid[loc.body_row : loc.body_row + loc.body_span]:
            cell = out.cells[row[col]]
            if any(t.box for t in out.toks[cell.first : cell.last + 1]):
                return -1
    return grid[loc.body_row][col]


def _suffix_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Match 'Caption — row N' when all named columns cover the same complete body."""
    columns: dict[tuple[str, ...], dict[int, int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.ctx or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(.+) — row ([1-9]\d?)", it.label):
            rows = columns.setdefault(tuple(word_keys(m[1])), {})
            if int(m[2]) in rows:
                return {}
            rows[int(m[2])] = x
    if len(columns) < 2:
        return {}
    n = len(next(iter(columns.values())))
    if n < 2 or any(rows.keys() != set(range(1, n + 1)) for rows in columns.values()):
        return {}
    matches = []
    for grid in out.grids:
        if len(grid) != n + 1 or any(len(row) != len(grid[0]) or -1 in row for row in grid):
            continue
        if any(_merged_cell(out, ci) for row in grid for ci in row):
            continue
        # A printed separator such as "or" may have an empty header.
        heads = [tuple(_cell_keys(out, ci)) for ci in grid[0]]
        if Counter(h for h in heads if h) != Counter(columns.keys()):
            continue
        if any(not h and _cell_keys(out, ci) != ["or"] for row in grid[1:] for h, ci in zip(heads, row, strict=True)):
            continue
        cells = {x: grid[row][heads.index(h)] for h, rows in columns.items() for row, x in rows.items()}
        # A separator folded into an answer cell makes its extent ambiguous.
        if any(_cell_keys(out, ci)[:1] == ["or"] for ci in cells.values()):
            continue
        matches.append(cells)
    return matches[0] if len(matches) == 1 else {}


def _ordinal_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Resolve paths like '3. Dependent 2 — Birth year' when the grid omits row labels."""
    groups: dict[tuple[str, str], dict[str, dict[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+)[.] ([^—]+?) (\d{1,3}) — ([^—]+)", _rule_path(it)):
            # An alternative name after a slash may qualify only some fields.
            columns = groups.setdefault((m[1], m[2].split("/")[0]), {})
            rows = columns.setdefault(m[4], {})
            row = int(m[3])
            rows[row] = -1 if row in rows else x

    slots = _suffix_row_slots(ref, out)
    for (number, _), columns in groups.items():
        n = len(next(iter(columns.values())))
        if (
            n < 2
            or len(columns) < 2
            or any(rows.keys() != set(range(1, n + 1)) or -1 in rows.values() for rows in columns.values())
        ):
            continue
        grids = [
            grid
            for grid in out.grids
            if grid and grid[0] and grid[0][0] >= 0 and _question_grid_id(out, grid[0][0]) == number
        ]
        if len(grids) != 1:
            continue
        grid = grids[0]
        start = len(grid) - n
        if start not in (1, 2) or any(len(row) != len(columns) or -1 in row for row in grid):
            continue
        if any(_merged_cell(out, ci) for row in grid[start:] for ci in row):
            continue

        # Require a bijection of every named column to a distinct leaf.
        # Long instructions can interrupt a title, but numeric thresholds
        # distinguish otherwise identical captions.
        matches: dict[str, list[int]] = {}
        for col in range(len(columns)):
            headers = _header_path(out, grid, start, col)
            if not headers:
                break
            leaf = headers[-1]
            for title in columns:
                parent, _, name = title.rpartition(":")
                words = word_keys(name)
                if not words or words[0] != leaf[0]:
                    continue
                numbers = list(filter(_isdigits, words))
                if numbers and numbers != list(filter(_isdigits, leaf)):
                    continue
                ancestors = iter(k for h in headers[:-1] for k in h)
                keys = iter(leaf)
                if all(k in ancestors for k in word_keys(parent)) and all(k in keys for k in words):
                    matches.setdefault(title, []).append(col)
        if len(matches) != len(columns) or any(len(cols) != 1 for cols in matches.values()):
            continue
        if len({cols[0] for cols in matches.values()}) != len(columns):
            continue
        for title, rows in columns.items():
            for row, x in rows.items():
                slots[x] = grid[start + row - 1][matches[title][0]]
    return slots


def _section_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """'Section (row 2) — B Amount' counts rows between full-width section headings."""
    if not any(len(row) > 1 and row[1] >= 0 and out.cells[row[1]].colspanned for g in out.grids for row in g):
        return {}
    fields: dict[tuple[str, ...], list[tuple[int, int, tuple[str, ...]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        label, sep, header = _rule_path(it).rpartition(" — ")
        if not sep or not re.match(r"[A-Z] ", header):
            continue
        ordinal = re.search(r" \(row ([1-9]\d{0,2})\)$", label)
        title = tuple(word_keys(label[: ordinal.start()] if ordinal else label))
        if len(title) >= 2:
            fields.setdefault(title, []).append((x, int(ordinal[1]) if ordinal else 1, tuple(word_keys(header))))
    if not fields:
        return {}
    slots: dict[int, int] = {}
    seen: set[int] = set()
    for grid in out.grids:
        if not grid or -1 in grid[0]:
            continue
        headers = [tuple(_cell_keys(out, ci)) for ci in grid[0]]
        if len(headers) < 2 or len(set(headers)) != len(headers):
            continue
        bands = [
            i
            for i, row in enumerate(grid)
            if len(row) == len(headers) and -1 not in row and all(out.cells[ci].colspanned for ci in row[1:])
        ]
        bands.append(len(grid))
        for start, end in zip(bands[:-1], bands[1:], strict=True):
            title = tuple(word_keys(out.cells[grid[start][0]].text.partition(" – ")[0]))
            items = fields.get(title, [])
            if not items:
                continue
            count = max(n for _, n, _ in items)
            # Require a full rectangle in both the rules and output: dropping a row
            # or one of its empty slots changes the meaning of every later ordinal.
            if len({(n, h) for _, n, h in items}) != count * len(headers) or {h for _, _, h in items} != set(headers):
                continue
            valid = end - start - 1 == count and all(
                len(row) == len(headers) and -1 not in row and not any(_merged_cell(out, ci) for ci in row)
                for row in grid[start + 1 : end]
            )
            # A nested digit table or a flattened group can add physical
            # rows. Its ordinal layout is unknown, so retain caption matching.
            for x, n, column in items:
                if x in seen:
                    slots[x] = -1
                elif valid:
                    slots[x] = grid[start + n][headers.index(column)]
                seen.add(x)
    return slots


def _repeated_line_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Bind the final amount of rows like 'b | Wages earned | 12b | 345'."""
    fields: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.ctx or it.location or it.indexed_cell:
            continue
        if re.fullmatch(r"\d{1,3}[a-z]? [^—]+", it.label):
            fields.setdefault(tuple(word_keys(it.label)), []).append(x)
    slots: dict[int, int] = {}
    if not fields:
        return slots
    counts = Counter(tuple(_cell_keys(out, i)) for i in range(len(out.cells)))
    for grid in out.grids:
        for row in grid:
            if len(row) < 6 or -1 in row:
                continue
            # A wide caption and trailing gutters can obscure a numbered
            # amount column. Keep the stub, caption, repeated ID and value
            # adjacent, ignoring only slots covered by a colspan.
            cells = [i for i in row if not out.cells[i].colspanned]
            if not cells or out.cells[cells[-1]].text.strip():
                continue
            while cells and not out.cells[cells[-1]].text.strip():
                cells.pop()
            if len(cells) < 4:
                continue
            first, label, code, target = cells[-4:]
            ident, caption = _cell_keys(out, code), tuple(_cell_keys(out, label))
            if code == label + 1 or len(ident) != 1 or counts[caption] != 1:
                continue
            matches = fields.get((*ident, *caption), [])
            if len(matches) != 1 or not re.fullmatch(r"[-+−]?\d+(?:[,.]\d+)*", out.cells[target].text.strip()):
                continue
            short = ident[0][-1] if ident[0][-1].isalpha() else ident[0]
            if _cell_keys(out, first) in (ident, [short]):
                slots[matches[0]] = target
    return slots


def _paired_id_slot(out: Out, path: str) -> int | None:
    """A two-column header band can group a printed ID and its entry cell."""
    rule = re.fullmatch(r"(\d{2,4})\.? ([^—]+?)(?: — (.+))?", path)
    if not rule:
        return None
    caption = word_keys(rule[2])
    owner = word_keys(rule[3] or "")
    targets = []
    for grid in out.grids:
        if len(grid) < 2 or not caption:
            continue
        # A printed ID in the header instead uses a numbered row stub.
        if len(owner) == 2 and _isdigits(owner[1]) and grid[0] and -1 not in grid[0]:
            if _cell_keys(out, grid[0][0]) == owner[:1]:
                for col, head in enumerate(grid[0][1:], 1):
                    if _cell_keys(out, head) != [rule[1], *caption]:
                        continue
                    for row in grid[1:]:
                        if row and row[0] >= 0 and _cell_keys(out, row[0]) == owner[1:]:
                            if len(row) != len(grid[0]) or -1 in row or _merged_cell(out, row[col]):
                                return -1
                            targets.append(row[col])
        for ri, header in enumerate(grid[:2]):
            if len(header) < 3 or len(header) % 2 == 0 or -1 in header:
                continue
            if any(out.cells[h].colspanned != (i > 0 and i % 2 == 0) for i, h in enumerate(header)):
                continue
            for col in range(1, len(header), 2):
                band = _cell_keys(out, header[col])
                if not band:
                    continue
                for row in grid[ri + 1 :]:
                    if len(row) <= col or row[col] < 0 or row[0] < 0:
                        continue
                    words = _cell_keys(out, row[0])
                    printed = _cell_keys(out, row[col])
                    if printed != [rule[1]]:
                        continue
                    # A combined total label can spell out both column formulas.
                    if words[: len(caption)] != caption:
                        if not words or words[0] != caption[0] or caption[1 : 1 + len(band)] != band:
                            continue
                        remaining = iter(words)
                        if not all(key in remaining for key in caption):
                            continue
                    # A span can contain the ID and its amount together.
                    # Only distinct ID and answer cells establish this layout.
                    if (
                        len(row) != len(header)
                        or -1 in row
                        or _merged_cell(out, row[col])
                        or _merged_cell(out, row[col + 1])
                    ):
                        continue
                    if owner and owner != band:
                        return -1
                    targets.append(row[col + 1])
    return targets[0] if len(targets) == 1 else -1 if targets else None


def _tiered_single_row(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve two header levels above a single answer row, optionally under numbered headings."""
    grouped: dict[tuple[str, ...], list[tuple[int, list[str], list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"\d+ ([^—]+ \d+) — ([^()—]+) \(([^()]+)\)", path):
            grouped.setdefault(tuple(word_keys(m[1])), []).append((x, word_keys(m[2]), word_keys(m[3])))
        elif m := re.fullmatch(r"([^—:]+): ([^—:]+)", path):
            grouped.setdefault((), []).append((x, word_keys(m[1]), word_keys(m[2])))
    result: dict[int, Reading | None] = {}
    for grid in out.grids:
        if len(grid) != 3 or not grid[0] or any(len(row) != len(grid[0]) or -1 in row for row in grid):
            continue
        before = next((c for c in reversed(out.cells[: grid[0][0]]) if c.text.strip()), None)
        owner = tuple(word_keys(before.text)) if before and before.table < 0 else ()
        fields = grouped.get((), []) + (grouped.get(owner, []) if owner else [])
        for x, title, sub in fields:
            if not title or not sub:
                continue
            for j, ci in enumerate(grid[2]):
                if _header_path(out, grid, 2, j) != [title, sub]:
                    continue
                c = out.cells[ci]
                if x in result or _merged_cell(out, ci) or any(t.box for t in out.toks[c.first : c.last + 1]):
                    result[x] = None
                else:
                    result[x] = Reading(_cell_tokens(out, ci), c.text)
    return result


def _split_record_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Pair rows using the spanning stub, two distinct unit labels and a shared final field."""
    groups: dict[str, dict[int, list[tuple[int, tuple[str, ...]]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d{1,3}) ([1-9]\d?)\. (.+)", _rule_path(it)):
            groups.setdefault(m[1], {}).setdefault(int(m[2]), []).append((x, tuple(word_keys(m[3]))))
    result: dict[int, Reading | None] = {}
    for grid in out.grids:
        if len(grid) < 6 or any(len(row) != 4 or -1 in row for row in grid):
            continue
        fields = groups.get(_question_grid_id(out, grid[0][0]), {})
        if len(grid) != 2 * len(fields) + 2 or set(fields) != set(range(1, len(fields) + 1)):
            continue
        head, units = grid[:2]
        if not (out.cells[units[0]].rowspanned and out.cells[units[3]].rowspanned and out.cells[head[2]].colspanned):
            continue
        if any(
            out.cells[ci].colspanned or out.cells[ci].rowspanned != (i % 2 == 1 and j == 0)
            for i, row in enumerate(grid[2:])
            for j, ci in enumerate(row)
        ):
            continue
        # The two subrow labels must stay in the same order within every
        # record. A missing or shifted cell invalidates ordinal matching.
        labels = [_cell_keys(out, row[1]) for row in grid[2:]]
        if not all(labels) or labels[0] == labels[1] or labels != labels[:2] * len(fields):
            continue
        mask = _cell_keys(out, units[2])
        captions = [
            tuple(_cell_keys(out, head[0])),
            *(tuple(label + mask) for label in labels[:2]),
            tuple(_cell_keys(out, head[3])),
        ]
        if (
            not mask
            or not all(captions)
            or len(set(captions)) != 4
            or {k for fs in fields.values() for _, k in fs} != set(captions)
        ):
            continue
        for n, names in fields.items():
            top, bottom = grid[2 * n : 2 * n + 2]
            slots = [[top[0]], [top[2]], [bottom[2]], [top[3], bottom[3]]]
            counts = Counter(k for _, k in names)
            for x, k in names:
                if x in result or counts[k] != 1:
                    result[x] = None
                    continue
                cells = slots[captions.index(k)]
                if any(t.box for ci in cells for t in out.toks[out.cells[ci].first : out.cells[ci].last + 1]):
                    result[x] = None
                    continue
                tokens = [t for ci in cells for t in _cell_tokens(out, ci)]
                result[x] = Reading(tokens, " ".join(out.cells[ci].text.strip() for ci in cells).strip())
    return result


def _ordinal_table_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve numbered columns and body rows in a table with a lettered totals band."""
    results: dict[int, Reading | None] = {}
    for grid in out.grids:
        if len(grid) < 4 or len(grid[0]) < 3 or any(len(row) != len(grid[0]) or -1 in row for row in grid):
            continue
        # The printed sequence (1)...(n) separates leaf headers from body rows.
        tiers = [i for i in (1, 2) if all(out.cells[ci].text.strip() == f"({j})" for j, ci in enumerate(grid[i], 1))]
        footer = grid[-1]
        tag = re.search(r"\b([A-Z]) \1(?:\.\d+)?\s*$", out.cells[footer[0]].text)
        if len(tiers) != 1 or not tag or not out.cells[footer[1]].colspanned:
            continue
        start = tiers[0]
        total = _cell_keys(out, footer[0])
        for x, it in enumerate(ref.items):
            if it.kind != "text" or it.location or it.indexed_cell:
                continue
            path = _rule_path(it)
            if field := re.fullmatch(r"([A-Z])\. .+ \w+ ([1-9]\d?) — \(([1-9]\d?)\) (.+)", path):
                if field[1] != tag[1]:
                    continue
                ri, col, keys = start + int(field[2]), int(field[3]) - 1, word_keys(field[4])
            elif summary := re.fullmatch(r"(.+ ([A-Z])) — \(([1-9]\d?)\) (.+)", path):
                if summary[2] != tag[1] or word_keys(summary[1]) != total[:-1]:
                    continue
                ri, col, keys = len(grid) - 1, int(summary[3]) - 1, word_keys(summary[4])
            elif (
                path.startswith(tag[1] + " ") and word_keys(path[2:]) == total[:-1] and out.cells[footer[-2]].colspanned
            ):
                ri, col, keys = len(grid) - 1, len(footer) - 1, []
            else:
                continue
            duplicate = x in results
            results[x] = None
            if duplicate or ri >= len(grid) or (field and ri == len(grid) - 1) or col >= len(footer):
                continue
            ci = grid[ri][col]
            headers = _header_path(out, grid, start, col)
            if _merged_cell(out, ci) or not headers:
                continue
            if not keys or keys == headers[-1]:
                tokens = _cell_tokens(out, ci)
                results[x] = Reading(tokens, _span_text(out, tokens))
            elif field and len(keys) > 1:
                # Two explicitly named entries can share one numbered cell.
                text = out.cells[ci].text
                pair = re.fullmatch(r"\s*(\S+):\s+(\S+)\s+(\S+):\s+(\S+)\s*", text)
                if not pair or word_keys(pair[1]) == word_keys(pair[3]):
                    continue
                for j in (1, 3):
                    name = word_keys(pair[j])
                    width = len(keys) - len(name)
                    if not name or width < 1 or keys != headers[-1][:width] + name:
                        continue
                    a, b = pair.span(j + 1)
                    tokens = [t for t in _cell_tokens(out, ci) if a <= out.toks[t].start < b]
                    results[x] = Reading(tokens, pair[j + 1])
    return results


def _indexed_records(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Resolve repeated records with a printed row-number header and complete column captions."""
    records: dict[tuple[str, ...], dict[str, list[int]]] = {}
    captions: dict[int, list[str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.location or it.indexed_cell:
            continue
        m = re.fullmatch(r"([^\d—]+) ([1-9]\d?) — ([^—]+)", _rule_path(it))
        if m and len(name := tuple(word_keys(m[1]))) >= 2:
            records.setdefault(name, {}).setdefault(m[2], []).append(x)
            captions[x] = word_keys(m[3])
    if not records:
        return {}, {}
    values: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    patterns: set[tuple[tuple[str, ...], frozenset[tuple[str, ...]]]] = set()

    def options(cell: Cell, start: int, title: list[str], xs: list[int]) -> None:
        # Box-first options can contain several words or initials. Bind the
        # complete set by the words between marks, independent of order.
        labels = {tuple(captions[x][len(title) :]): x for x in xs}
        key = (tuple(title), frozenset(labels))
        if not all(labels) or (cell.table < 0 and key not in patterns):
            return
        idx = [j for j in range(start, cell.last + 1) if out.toks[j].box]
        if len(labels) < 2 or len(labels) != len(xs) or len(idx) != len(xs) or idx[0] != start:
            return
        found = {
            tuple(t.key for t in out.toks[i + 1 : j]): i for i, j in zip(idx, [*idx[1:], cell.last + 1], strict=True)
        }
        if found.keys() == labels.keys():
            patterns.add(key)
            for label, x in labels.items():
                marks[x] = found[label] if x not in marks else -1

    for grid in out.grids:
        if len(grid) < 3 or not grid[0] or grid[0][0] < 0:
            continue
        rows = records.get(tuple(_cell_keys(out, grid[0][0])))
        if (
            not rows
            or len(rows) != len(grid) - 1
            or any(len(row) != len(grid[0]) or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid)
        ):
            continue
        nums = [out.cells[row[0]].text.strip() for row in grid[1:]]
        if set(nums) != rows.keys():
            continue
        for col, ci in enumerate(grid[0][1:], 1):
            title = _cell_keys(out, ci)
            # Ignore a separate parenthesized instruction after the caption.
            short = word_keys(re.sub(r"\s+\([^()]*\)\s*$", "", out.cells[ci].text))
            if not title:
                continue
            for num, row in zip(nums, grid[1:], strict=True):
                target = row[col]
                fields = [x for x in rows[num] if ref.items[x].kind == "text" and captions[x] in (title, short)]
                if len(fields) == 1:
                    x = fields[0]
                    ts = _cell_tokens(out, target)
                    values[x] = Reading(ts, _span_text(out, ts)) if x not in values else None
                boxes = [x for x in rows[num] if ref.items[x].kind == "box" and captions[x][: len(title)] == title]
                if boxes:
                    cell = out.cells[target]
                    options(cell, cell.first, title, boxes)
    # A separate owner block can repeat the table's option list. Require
    # a distinct heading suffix and the same complete local prompt.
    if patterns:
        groups: dict[tuple[str, ...], list[int]] = {}
        for x, it in enumerate(ref.items):
            if it.kind != "box" or it.location or it.indexed_cell or x in captions:
                continue
            owner, sep, label = _rule_path(it).partition(" — ")
            if sep and len(words := word_keys(owner)) >= 3:
                captions[x] = word_keys(label)
                groups.setdefault(tuple(words[-3:]), []).append(x)
        heading: tuple[str, ...] = ()
        counts = Counter(tuple(word_keys(c.text)[-3:]) for c in out.cells if c.text.startswith("#"))
        for c in out.cells:
            if c.table >= 0:
                heading = ()
            elif c.text.startswith("#"):
                heading = tuple(word_keys(c.text)[-3:])
            elif heading in groups and counts[heading] == 1 and ":" in c.text:
                title = word_keys(c.text.partition(":")[0])
                boxes = [x for x in groups[heading] if captions[x][: len(title)] == title]
                options(c, c.first + len(title), title, boxes)
    return values, marks


def _owner_matrices(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Match complete sets of owner columns to named rows, independent of rule order."""

    def row_key(text: str) -> str:
        # Keep dotted row numbers distinct (1.23 vs 12.3). Superscript
        # ordinal suffixes are often separated by the Markdown renderer.
        text = re.sub(r"(\d)\s+(er|st|nd|rd|th)\b", r"\1\2", text, flags=re.I)
        text = re.sub(r"\bigual o superior al\b", "≥", text, flags=re.I)
        return " ".join(word_keys(text.replace("≥", " ge ").replace("≤", " le ")))

    fields: dict[tuple[str, str], list[int]] = {}
    boxes: dict[tuple[str, str], dict[str, int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.location or it.indexed_cell:
            continue
        label, sep, owner = _rule_path(it).rpartition(" — ")
        if not sep or " — " in label:
            continue
        column = " ".join(word_keys(owner))
        if it.kind == "text":
            fields.setdefault((row_key(label), column), []).append(x)
        else:
            prompt, _, option = label.rpartition(" ")
            options = boxes.setdefault((row_key(prompt), column), {})
            key = "".join(word_keys(option))
            options[key] = x if key not in options else -1
    readings: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    if not fields:
        return readings, marks
    for grid in out.grids:
        if len(grid) < 3 or not grid[0] or -1 in grid[0]:
            continue
        # A full-width title may precede the column labels. One or two
        # empty stubs leave room for the row caption and its printed code.
        top = int(len(grid[0]) > 1 and all(out.cells[ci].colspanned for ci in grid[0][1:]))
        head = grid[top]
        if -1 in head or len(head) < 3 or any(_merged_cell(out, ci) for ci in head):
            continue
        keys = [" ".join(_cell_keys(out, ci)) for ci in head]
        stub = next((i for i, k in enumerate(keys) if k), 0)
        owners = keys[stub:]
        if stub not in (1, 2) or len(owners) < 2 or "" in owners or len(set(owners)) != len(owners):
            continue
        section = ""
        for cell in reversed(out.cells[: grid[0][0]]):
            if cell.table >= 0 or not cell.text.strip():
                continue
            if m := re.match(r"^#{1,6}\s+(\d+(?:\.\d+)+)\s+", cell.text):
                section = row_key(m[1]) + " "
            break
        matches: list[list[tuple[int, int]]] = []
        options_by_row: list[tuple[dict[str, int], int]] = []
        for row in grid[top + 1 :]:
            if len(row) != len(head) or -1 in row or any(_merged_cell(out, ci) for ci in row):
                continue
            label = " ".join(out.cells[ci].text for ci in row[:stub])
            label = re.sub(r"(?:\s+\(\s*\d\s*\))+\s*$", "", label)
            caption = row_key(label)
            if not caption:
                continue
            candidates = {
                key for key in (caption, section + caption) if (key, owners[0]) in fields or (key, owners[0]) in boxes
            }
            if len(candidates) != 1:
                continue
            key = candidates.pop()
            xs = [fields.get((key, c), []) for c in owners]
            if all(len(ids) == 1 for ids in xs):
                matches.append([(ids[0], ci) for ids, ci in zip(xs, row[stub:], strict=True)])
            choices = [boxes.get((key, c), {}) for c in owners]
            if all(len(opts) == 2 and opts.keys() == choices[0].keys() for opts in choices):
                options_by_row.extend(zip(choices, row[stub:], strict=True))
        if len(matches) < 2:
            continue
        for match in matches:
            for x, ci in match:
                tokens = _cell_tokens(out, ci)
                readings[x] = Reading(tokens, _span_text(out, tokens)) if x not in readings else None
        for opts, ci in options_by_row:
            cell = out.cells[ci]
            # Each option owns one adjacent mark. Mixed mark direction
            # is safe only when the two token pairs stay disjoint.
            if cell.last - cell.first != 3:
                continue
            pairs = [out.toks[j : j + 2] for j in (cell.first, cell.first + 2)]
            if any(sum(bool(t.box) for t in pair) != 1 for pair in pairs):
                continue
            labels = [next(t.key for t in pair if not t.box) for pair in pairs]
            if set(labels) != opts.keys() or -1 in opts.values():
                continue
            for i, option in enumerate(labels):
                x = opts[option]
                marks[x] = cell.first + 2 * i + int(not pairs[i][0].box) if x not in marks else -1
    return readings, marks


def owner_line_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Bind dates and box-first options to a unique heading and a complete local prompt."""
    values: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    if ref.source != "rules" or not any(c.text.startswith("#") for c in out.cells):
        return values, marks

    # Superscript ordinal suffixes are separated by HTML cleanup (1 er enfant).
    def heading(text: str) -> str:
        return re.sub(r"^(\d+) (er|eme|e|st|nd|rd|th)\b", r"\1\2", " ".join(word_keys(text)))

    groups: dict[str, dict[tuple[str, ...], list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.location or it.indexed_cell or it.group >= 0:
            continue
        owner, sep, label = _rule_path(it).partition(" — ")
        if sep and " — " not in label and (title := tuple(word_keys(label))):
            groups.setdefault(heading(owner), {}).setdefault(title, []).append(x)
    if len(groups) < 2:
        return values, marks

    counts = Counter(heading(c.text) for c in out.cells if c.text.startswith("#"))
    active = ""
    for c in out.cells:
        if c.table >= 0:
            active = ""
        elif c.text.startswith("#"):
            active = heading(c.text)
        elif active in groups and counts[active] == 1 and ":" in c.text:
            prompt, _, tail = c.text.partition(":")
            prefix = tuple(word_keys(prompt))
            fields = groups[active]
            if not prefix or c.last < c.first + len(prefix):
                continue
            # The first rule can omit the day suffix when the following
            # two rules explicitly identify the month and year.
            if re.fullmatch(r"\s*\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{4}\s*", tail):
                parts = [
                    (x, _date_unit(label[-1]) if label != prefix else "d")
                    for label, xs in fields.items()
                    if label == prefix or label[:-1] == prefix
                    for x in xs
                    if ref.items[x].kind == "text"
                ]
                parts.sort()
                if [unit for _, unit in parts] == ["d", "m", "y"]:
                    for (x, _), j in zip(parts, range(c.last - 2, c.last + 1), strict=True):
                        values[x] = Reading([j], out.toks[j].key) if x not in values else None
                continue
            idx = [j for j in range(c.first, c.last + 1) if out.toks[j].box]
            if len(idx) < 2 or idx[0] != c.first + len(prefix):
                continue
            labels = [
                tuple(t.key for t in out.toks[i + 1 : j]) for i, j in zip(idx, [*idx[1:], c.last + 1], strict=True)
            ]
            options = {label[len(prefix) :]: xs for label, xs in fields.items() if label[: len(prefix)] == prefix}
            if not all(labels) or set(labels) != options.keys() or len(options) != len(labels):
                continue
            if any(len(xs) != 1 or ref.items[xs[0]].kind != "box" for xs in options.values()):
                continue
            for option, mark in zip(labels, idx, strict=True):
                x = options[option][0]
                marks[x] = mark if x not in marks else -1
    return values, marks


def _lettered_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Bind '6 Amount — B' to the Amount column on printed row B.

    A continuation grid can carry the question number on its subtotal
    rows instead. Require a matching pair of numbered subtotal captions
    covering every column and the complete row axis for each detail field.
    """
    fields: dict[tuple[str, tuple[str, ...]], dict[str, int]] = {}
    totals: dict[tuple[str, ...], list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"(\d+[a-z]?) ([^—]+) — ([A-Z])", path):
            rows = fields.setdefault((m[1], tuple(word_keys(m[2]))), {})
            rows[m[3]] = x if m[3] not in rows else -1
        elif m := re.fullmatch(r"(\d+[ab] [^—]+) — (\([a-z]\) .+)", path):
            totals.setdefault(tuple(word_keys(m[1])), []).append((x, word_keys(m[2])))

    slots: dict[int, int] = {}
    if not fields:
        return slots
    for grid in out.grids:
        if len(grid) < 3 or len(grid[0]) < 2 or any(len(row) != len(grid[0]) or -1 in row for row in grid):
            continue
        start = 2 if any(out.cells[c].colspanned for c in grid[0]) else 1
        head, *body = grid[start - 1 :]
        if len(body) < 2 or any(_merged_cell(out, ci) for row in grid[start - 1 :] for ci in row):
            continue
        stubs = [" ".join(out.cells[row[0]].text.split()) for row in body]
        corner = out.cells[head[0]].text.strip()
        headers = [re.sub(r"\s+\([^()]*\)\s*$", "", out.cells[ci].text.strip()) for ci in head[1:]]
        local: dict[int, int] = {}
        # A short second stub such as "b Totals" inherits only the
        # numeric stem from "9a Totals". Both rules must exist.
        if len(body) >= 4 and (pair := re.fullmatch(r"(\d{1,4})a\s+(.+)", stubs[-2])):
            number, title = pair.groups()
            if corner or stubs[-1] not in (f"b {title}", f"{number}b {title}"):
                continue
            keys = [word_keys(h) for h in headers]
            a, b = [totals.get(tuple(word_keys(f"{number}{letter} {title}")), []) for letter in "ab"]
            if not a or not b or len(a) + len(b) != len(headers):
                continue
            used: set[int] = set()
            for group, row in ((a, body[-2]), (b, body[-1])):
                for x, words in group:
                    cols = [c for c, h in enumerate(keys, 1) if h[: len(words)] == words]
                    if len(cols) == 1:
                        used.add(cols[0])
                        local[x] = row[cols[0]]
            if len(used) != len(headers):
                continue
            stubs = stubs[:-2]
            # Detail rules use either the total's own line number or
            # the preceding line. Only one can match all column titles.
            ids = [number, str(int(number) - 1)]
        else:
            # A numbered corner with (a), (b), ... headings belongs
            # to the stricter single-band _lettered_slot matcher.
            if corner.isdigit() and any(re.match(r"\([a-z]\)", h) for h in headers):
                continue
            if not corner and len(headers) == 1 and (m := re.fullmatch(r"(\d+[a-z]?) (.+)", headers[0])):
                corner, headers[0] = m.groups()
            ids = [corner or _question_grid_id(out, head[0])]

        if stubs != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(stubs)]):
            continue
        captions = [tuple(word_keys(h)) for h in headers]
        matches = [num for num in ids if all((num, h) in fields for h in captions)]
        if len(matches) != 1 or len(set(captions)) != len(headers):
            continue
        for col, header in enumerate(captions, 1):
            rows = fields[matches[0], header]
            if set(rows) != set(stubs) or -1 in rows.values():
                break
            for index, stub in enumerate(stubs):
                local[rows[stub]] = body[index][col]
        else:
            for x, ci in local.items():
                cell = out.cells[ci]
                marks = sum(bool(t.box) for t in out.toks[cell.first : cell.last + 1])
                valid = marks == 1 and cell.first == cell.last if ref.items[x].kind == "box" else not marks
                slots[x] = ci if x not in slots and valid else -1
    return slots


def _section_keys(out: Out, first: int) -> list[str]:
    """Collect a nearby heading, including up to three continuation lines before its grid."""
    for j in range(first - 1, -1, -1):
        if out.cells[j].table >= 0:
            break
        if out.cells[j].text.startswith("#"):
            lines = [c.text for c in out.cells[j:first] if c.text.strip()]
            return word_keys(" ".join(lines[:4]))
    return []


def _section_records(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'Part A — record 2 — Amount' even when only some rows score every column."""
    groups: dict[tuple[str, str], dict[tuple[int, tuple[str, ...]], int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"([^—]+) — (\w+) ([1-9]\d?) — ([^—]+)", _rule_path(it)):
            group = groups.setdefault((m[1], m[2]), {})
            key = int(m[3]), tuple(word_keys(m[4]))
            group[key] = -1 if key in group else x

    slots: dict[int, int] = {}
    for (section, _), fields in groups.items():
        labels = {label for _, label in fields}
        rows = {r for r, _ in fields}
        if len(labels) < 3 or len(rows) < 2 or rows != set(range(1, len(rows) + 1)) or -1 in fields.values():
            continue
        for grid in out.grids:
            if not grid or len(grid[0]) != len(labels) or -1 in grid[0]:
                continue
            heads = [tuple(_cell_keys(out, ci)) for ci in grid[0]]
            if set(heads) != labels:
                continue
            printed = iter(_section_keys(out, grid[0][0]))
            if not all(key in printed for key in word_keys(section)):
                continue
            # Ordinal ownership needs the entire rectangle, including empty
            # rows. A second table with this schema makes the ordinals ambiguous.
            if len(grid) != len(rows) + 1 or any(
                len(row) != len(heads) or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid
            ):
                continue
            for (r, label), x in fields.items():
                slots[x] = grid[r][heads.index(label)] if x not in slots else -1
    return slots


def _rate_id_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'Owner | rate | amount | ID' triples by both the rate and printed ID."""
    codes: dict[str, list[tuple[int, str, list[str], str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d+) [^—]+ — ([^—]+) — (\d+(?:[,.]\d+)?)\s*% \(([A-Z0-9]+)\)", _rule_path(it)):
            codes.setdefault(m[4], []).append((x, m[1], word_keys(m[2]), m[3]))
    slots: dict[int, int] = {}
    if len(codes) < 2:
        return slots
    for grid in out.grids:
        if not grid or not grid[0] or grid[0][0] < 0:
            continue
        section = _section_keys(out, grid[0][0])[:1]
        for row in grid:
            if len(row) < 7 or len(row) % 3 != 1 or -1 in row:
                continue
            label = _cell_keys(out, row[0])
            for j in range(3, len(row), 3):
                matches = codes.get(out.cells[row[j]].text.strip(), [])
                if len(matches) != 1:
                    continue
                [(x, number, owner, rate)] = matches
                if section != [number] or label[: len(owner)] != owner:
                    continue
                rate_cell, amount, code = row[j - 2 : j + 1]
                valid = re.fullmatch(re.escape(rate) + r"\s*%", out.cells[rate_cell].text.strip())
                slots[x] = (
                    amount
                    if valid and x not in slots and not any(_merged_cell(out, c) for c in (rate_cell, amount, code))
                    else -1
                )
    return slots


def _axis_span(out: Out, row: list[int], col: int) -> int:
    """Width of a cell starting here, or zero for a vertical merge or continuation."""
    cell = out.cells[row[col]]
    if cell.colspanned or cell.rowspanned:
        return 0
    end = col + 1
    while end < len(row) and out.cells[row[end]].colspanned:
        end += 1
    grid = out.grids[cell.table]
    if cell.row + 1 < len(grid):
        below = grid[cell.row + 1]
        if any(ci >= 0 and out.cells[ci].rowspanned for ci in below[col:end]):
            return 0
    return end - col


def _coded_axis_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Match a unique printed row code and column title, allowing a category before the code."""
    slots: dict[int, int] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        m = re.fullmatch(r"(\d{3})([a-z]*) ([^—]+)(?: — ([^—]+))? — ([^—]+)", _rule_path(it))
        if not m:
            continue
        column = word_keys(m[5])
        qualifier = re.fullmatch(r"(.+) \(([^()]+)\)", m[3])
        caption = word_keys(m[4] or m[3])
        for grid in out.grids:
            if not grid or not grid[0] or -1 in grid[0]:
                continue
            cols = [j for j, ci in enumerate(grid[0]) if j and _cell_keys(out, ci) == column]
            if len(cols) != 1:
                continue
            # A numbered header starting at column zero leaves no space
            # for the row label. Reading by index would shift every owner.
            first_title = _cell_keys(out, grid[0][0])
            missing_corner = len(column) > 1 and _isdigits(column[-1]) and first_title == [*column[:-1], "1"]
            col = cols[0]
            if m[4] and _section_keys(out, grid[0][0])[1 : 1 + len(word_keys(m[3]))] != word_keys(m[3]):
                continue
            for row in grid[1:]:
                if not row or -1 in row:
                    continue
                if missing_corner and len(row) == len(grid[0]):
                    continue
                stub = _cell_keys(out, row[0])
                first = next((i for i, w in enumerate(stub) if any(c.isdigit() for c in w)), len(stub))
                keys = stub[first:]
                if m[2] and keys[:2] == [m[1], m[2]]:
                    keys = [m[1] + m[2], *keys[2:]]
                if keys[:1] != [m[1] + m[2]]:
                    continue
                if len(keys) == 1 and col > 1 and not _cell_keys(out, grid[0][1]) and len(row) > 1:
                    keys.extend(_cell_keys(out, row[1]))
                # Ordinary code-first rows are handled by the general caption matcher.
                if not (first or m[2] or m[4] or len(caption) == 1 or qualifier):
                    continue
                if qualifier and not m[4]:
                    prefix = word_keys(qualifier[1])
                    context = word_keys(qualifier[2])
                    band = _cell_keys(out, grid[0][0])
                    if not context or not any(_isdigits(w) for w in context):
                        continue
                    if keys[1 : 1 + len(prefix)] == prefix and any(
                        band[j : j + len(context)] == context for j in range(len(band))
                    ):
                        pass
                    elif (
                        len(prefix) < 4
                        or prefix[:2] != keys[1:3]
                        or keys[-len(context) :] != context
                        or prefix[-2:] != keys[-len(context) - 2 : -len(context)]
                    ):
                        continue
                elif not any(keys[j : j + len(caption)] == caption for j in range(1, len(keys))):
                    continue
                # A header and its answer can both span the same physical
                # columns. Unequal spans leave the answer's owner ambiguous.
                width = _axis_span(out, grid[0], col)
                if x in slots or len(row) != len(grid[0]) or not width or _axis_span(out, row, col) != width:
                    slots[x] = -1
                else:
                    slots[x] = row[col]
    return slots


def _rate_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Resolve 'AA2 col. 1 — Stock — Net — 4%' through a separately printed rate column."""
    slots: dict[int, int] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        m = re.fullmatch(r"([A-Za-z]+\d+) col\. (\d+) — ([^—]+) — ([^—]+) — (\d+(?:[,.]\d+)?)%", _rule_path(it))
        if not m:
            continue
        for grid in out.grids:
            if not grid or not grid[0] or -1 in grid[0]:
                continue
            rates = [j for j, ci in enumerate(grid[0]) if out.cells[ci].text.strip() == "%"]
            if len(rates) != 1:
                continue
            heads = [_cell_keys(out, ci) for ci in grid[0]]
            cols = [j for j, keys in enumerate(heads) if keys == [m[2], *word_keys(m[4])]]
            if not any(len(h) >= 2 and _isdigits(h[0]) for h in heads) or _merged_cell(out, grid[0][rates[0]]):
                continue
            section = heads[0] or _section_keys(out, grid[0][0])
            stub: list[str] = []
            seen = False
            for row in grid[1:]:
                if len(row) != len(heads) or -1 in row:
                    continue
                code = _cell_keys(out, row[0])
                if all(out.cells[ci].colspanned for ci in row[1:]):
                    section = code
                    stub = []
                if len(row) > 1 and rates[0] != 1 and not heads[1] and not out.cells[row[1]].rowspanned:
                    stub = _cell_keys(out, row[1])
                if code != [m[1].casefold()]:
                    continue
                if seen or x in slots:
                    slots[x] = -1
                    break
                seen = True
                caption = iter(section + stub)
                if not all(k in caption for k in word_keys(m[3])):
                    continue
                slots[x] = -1
                if len(cols) != 1 or any(_merged_cell(out, row[j]) for j in (0, rates[0], cols[0])):
                    continue
                if out.cells[row[rates[0]]].text.strip() == m[5]:
                    slots[x] = row[cols[0]]
    return slots


def _cjk_option_marks(out: Out, cells: list[Cell]) -> dict[str, int]:
    """Index explicit prefix marks by the local caption before its translation."""
    options: dict[str, int] = {}
    for c in cells:
        marks = [i for i in range(c.first, c.last + 1) if out.toks[i].box]
        if not marks:
            continue
        lead = c.text[: out.toks[marks[0]].start].strip()
        if lead and not lead.endswith((":", "：")):
            continue
        for i in marks:
            if m := re.match(r"\s*([一-鿿ぁ-ヿ]+)(?=\s|・|（|$)", c.text[out.toks[i].end :]):
                options[m[1]] = -1 if m[1] in options else i
    return options


def _numbered_prefix_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'Section 2. Caption [ ]Option' using the section, row number and explicit prefix mark."""
    rows: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\w+) (\d+)\. (.*?)\[ \]\s*(.+)", _rule_path(it)):
            rows.setdefault((m[1], m[2]), []).append((x, m[3].strip(), m[4]))
    marks: dict[int, int] = {}
    if not rows:
        return marks
    section = ""
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            section = c.text.lstrip("# ").partition(" ")[0] if c.table < 0 else ""
            continue
        if not (row := re.match(r"\s*(\d+)\.\s+", c.text)):
            continue
        for x, caption, option in rows.get((section, row[1]), []):
            hits = [
                j
                for j in range(c.first, c.last + 1)
                if out.toks[j].box
                and (not caption or c.text[row.end() : out.toks[j].start].strip() == caption)
                and re.match(r"\s*" + re.escape(option) + r"(?=\s|[:(]|$)", c.text[out.toks[j].end :])
            ]
            marks[x] = hits[0] if x not in marks and len(hits) == 1 else -1
    return marks


def numbered_cjk_marks(ref: Reference, out: Out) -> dict[int, int]:
    """A numbered question scopes translations and repeated yes/no pairs until its next peer."""
    groups: dict[str, list[tuple[int, str, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d+) ([一-鿿ぁ-ヿ]+) ([一-鿿ぁ-ヿ]+)", _rule_path(it)):
            groups.setdefault(m[1], []).append((x, m[2], m[3]))
    marks = _numbered_prefix_marks(ref, out)
    if not groups:
        return marks
    sections: dict[str, list[Cell]] = {}
    section: list[Cell] = []
    for c in out.cells:
        if c.table >= 0:
            section = []
            continue
        if m := re.match(r"(\d+)\s+[一-鿿ぁ-ヿ]", c.text.lstrip("# ")):
            section = []
            sections[m[1]] = [] if m[1] in sections else section
        elif c.text.startswith("#"):
            section = []
        section.append(c)
    for num, group in groups.items():
        cells = sections.get(num, [])
        if not cells:
            continue
        title = re.sub("（[^）]*）", "", cells[0].text.lstrip("# ").split(maxsplit=1)[1])
        choices = _cjk_option_marks(out, cells)
        if len(choices) >= 2:
            for x, label, option in group:
                if re.match(re.escape(label) + r"(?=\s|・|※|:|：|$)", title):
                    marks[x] = choices.get(option, -1)
    return marks


def paired_record_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read two-tier records numbered by a rowspan stub under a matching two-tier heading."""
    fields: dict[int, list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"No\.(\d+) ([一-鿿ぁ-ヿ].*)", _rule_path(it)):
            fields.setdefault(int(m[1]), []).append((x, m[2]))
    values: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    if len(fields) < 2:
        return values, marks
    grids = [
        grid for grid in out.grids if grid and grid[0] and grid[0][0] >= 0 and _cell_keys(out, grid[0][0]) == ["no"]
    ]
    if len(grids) != 1:
        return values, marks
    grid = grids[0]
    start = len(grid) - 2 * len(fields)
    if start not in (2, 3) or any(len(row) != len(grid[0]) or -1 in row for row in grid):
        return values, marks
    if not all(out.cells[row[0]].rowspanned for row in grid[1:start]):
        return values, marks
    # Leaf labels in one column correspond top to bottom to the two data cells.
    # A shared heading instead requires a single data cell spanning both rows.
    slots: dict[str, list[tuple[int, int]]] = {}
    for col in range(1, len(grid[0])):
        labels = []
        for row in grid[:start]:
            c = out.cells[row[col]]
            if c.rowspanned or c.colspanned or (col + 1 < len(row) and out.cells[row[col + 1]].colspanned):
                continue
            labels.append(c.text.strip())
        if len(labels) not in (1, 2) or not all(labels):
            continue
        # A combined bilingual heading may contain both leaves in one cell.
        # Its first word alone cannot identify which one owns the body.
        if any(re.search(r"\s[一-鿿ぁ-ヿ]", label) for label in labels):
            continue
        if any(
            out.cells[row[col]].colspanned or out.cells[row[col]].rowspanned != (len(labels) == 1 and i % 2 == 1)
            for i, row in enumerate(grid[start:])
        ):
            # A split heading over a merged row can shift all following columns.
            return {}, {}
        for offset, label in enumerate(labels):
            name = label.split()[0]
            paths = {name, label}
            if len(labels) == 2 and not offset:
                owner = labels[1].split()[0]
                paths.update({f"{name}（{owner}）", f"{owner} {name}"})
            for path in paths:
                slots.setdefault(path, []).append((col, offset))
    for n, top in enumerate(range(start, len(grid), 2), 1):
        stub = out.cells[grid[top][0]]
        if n not in fields or stub.text.strip() != str(n) or not out.cells[grid[top + 1][0]].rowspanned:
            return {}, {}
        for x, path in fields[n]:
            box = ref.items[x].kind == "box"
            label, option = path.split(" ", 1) if box and " " in path else (path, "")
            hits = slots.get(label, [])
            if len(hits) != 1:
                continue
            col, offset = hits[0]
            ci = grid[top + offset][col]
            cell = out.cells[ci]
            if box:
                choices = _cjk_option_marks(out, [cell])
                if choices:
                    marks[x] = choices.get(option.removesuffix("（○）"), -1)
            else:
                values[x] = Reading(_cell_tokens(out, ci), cell.text.strip())
    return values, marks


def part_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Bind continuation fields and checkbox labels within 'Part 2. 4.a.' question blocks."""
    fields: dict[tuple[str, str], dict[int, str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box", "sig") or it.table >= 0 or it.location or it.indexed_cell or it.group >= 0:
            continue
        if m := re.fullmatch(r"Part (\d+)\. (\d+\.(?:[A-Za-z]\.)?) (.+)", _rule_path(it)):
            fields.setdefault((m[1], m[2].casefold()), {})[x] = m[3]
    if not fields or ref.source != "rules":
        return {}, {}

    # A new item or heading ends the previous question. Repeating an
    # identifier makes both copies ambiguous, even if the labels agree.
    blocks: dict[tuple[str, str], list[Cell]] = {}
    contexts: dict[tuple[str, str], list[str]] = {}
    part = ""
    key = ("", "")
    context: list[str] = []
    for c in out.cells:
        if c.table >= 0:
            key = ("", "")
        elif m := re.match(r"^[#* ]*Part (\d+)[.]\s*[*]*", c.text):
            part = m[1]
            context = []
            key = ("", "")
        elif not part or c.first > c.last:
            continue
        elif m := re.match(r"^[* ]*Section [A-Za-z][.]", c.text):
            context = word_keys(c.text)
            key = ("", "")
        elif c.text.startswith("#"):
            key = ("", "")
        elif m := re.match(r"^[* ]*(\d+\.(?:[a-zA-Z]\.)?)[*]*(?:\s|$)", c.text):
            key = (part, m[1].casefold())
            if key in fields:
                contexts[key] = context
                blocks[key] = [] if key in blocks else [c]
        elif key in blocks and blocks[key]:
            blocks[key].append(c)

    values: dict[int, Reading | None] = {}
    marks = {}
    for key, lines in blocks.items():
        if not lines:
            continue
        group = fields[key]
        options = {}
        for x, title in group.items():
            # The first option may carry the prompt as a parent in the rule.
            name = title.removeprefix("— ").split(" — ")[-1]
            label = tuple(word_keys(name))
            if ref.items[x].kind == "box":
                options[label] = x
            elif ref.items[x].kind == "text" and len(group) >= 2 and len(label) >= 2 and name == title:
                for c in lines[1:]:
                    end = c.first + len(label) - 1
                    if end > c.last or tuple(t.key for t in out.toks[c.first : end + 1]) != label:
                        continue
                    tail = c.text[out.toks[end].end :]
                    # Allow printed parenthetical hints before an isolated value.
                    m = re.fullmatch(
                        r"\)?(?:\s*\((?:if applicable|if any|mm/dd/yyyy)\))?:?\s+"
                        r"(\[_{2,}\]|[\w'’-]+|\d{1,2}/\d{1,2}/\d{4})\s*",
                        tail,
                        re.I,
                    )
                    if m:
                        values[x] = None if x in values else _line_reading(out, c, out.toks[end].end + m.start(1))
        if not options:
            continue
        first = lines[0]
        ids = [t for c in lines for t in range(c.first, c.last + 1) if out.toks[t].box]
        if len(options) == 1 and ids and ids[0] == first.first + len(word_keys(key[1])) and ids[0] <= first.last:
            x = next(iter(options.values()))
            caption = group[x]
            if qualifier := re.match(r"^\((\w+)\) ", caption):
                if qualifier[1].casefold() not in contexts[key]:
                    continue
                caption = caption[qualifier.end() :]
            label = tuple(word_keys(caption.partition("...")[0]))
            if (
                len(label) >= 6
                and ids[0] + len(label) <= first.last
                and tuple(t.key for t in out.toks[ids[0] + 1 : ids[0] + 1 + len(label)]) == label
            ):
                marks[x] = ids[0]
        elif len(options) >= 2 and len(ids) == len(options) == len(group):
            # Require a printed prompt as well as a complete list. Short
            # answers like Yes and No can repeat under adjacent questions.
            prompts = {tuple(word_keys(s.split(" — ")[0])) for s in group.values() if " — " in s}
            if len(prompts) != 1:
                continue
            prompt = next(iter(prompts))
            head = tuple(t.key for t in out.toks[first.first : min(first.last + 1, ids[0])])
            if not prompt or not any(head[i : i + len(prompt)] == prompt for i in range(len(head))):
                continue
            # A complete box-first list may wrap onto subsequent lines.
            found = {}
            for t in ids:
                c = out.cells[out.tcell[t]]
                end = next((j for j in ids if t < j <= c.last), c.last + 1)
                found[tuple(tok.key for tok in out.toks[t + 1 : end])] = t
            if found.keys() == options.keys():
                marks.update({x: found[name] for name, x in options.items()})
    return values, marks


def _anchored_grid_fields(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A named cell can hold multiple amounts, each between a printed caption and unit."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not (loc.row and loc.header and loc.prefix and loc.unit):
            continue
        ci = _positioned_cell(ref, out, loc)
        if ci is None:
            continue
        result[x] = None
        if ci < 0:
            continue
        c = out.cells[ci]
        anchors = list(re.finditer(rf"(?<!\w){re.escape(loc.prefix)}(?!\w)", c.text, re.I))
        if len(anchors) != 1:
            continue
        # A missing answer or a second intervening prompt must not draw
        # the next amount into the preceding slot.
        pattern = (
            r"\s*:?\s*(\[_{2,}\]|_{3,}|[-+−]?\d[\d., ]*)"
            rf"\s+{re.escape(loc.unit)}(?!\w)(?![\s,;:/|=]*[-+−\d\[])"
        )
        if match := re.compile(pattern, re.I).match(c.text, anchors[0].end()):
            tokens = [j for j in range(c.first, c.last + 1) if match.start(1) <= out.toks[j].start < match.end(1)]
            result[x] = Reading(tokens, "" if not tokens else match[1].strip())
    return result


def _repeated_owner_columns(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A name field can also introduce a record of related fields below it."""
    owners: dict[str, dict[str, list[int]]] = {}
    names: dict[str, list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "sig") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        label = " ".join(word_keys(it.label))
        if it.ctx:
            owners.setdefault(" ".join(word_keys(it.ctx)), {}).setdefault(label, []).append(x)
        else:
            names.setdefault(label, []).append(x)
    parents = owners.keys() & names.keys()
    shared = {k for k, n in Counter(k for p in parents for k in owners[p]).items() if n >= 2}
    if not shared:
        return {}
    # Use the same records for columns and for consecutive captioned lines.
    lines = [[i] if c.table < 0 else [] for i, c in enumerate(out.cells) if c.text.strip()]
    titles = shared | owners.keys()
    readings: dict[int, Reading | None] = {}
    seen: set[str] = set()
    for grid in [*out.grids, lines]:
        columns: list[str] = []
        width = 0
        pending = False
        depth = 0
        for row in grid:
            if not row or (
                grid is not lines and (len(row) not in (2, 4) or any(ci < 0 or _merged_cell(out, ci) for ci in row))
            ):
                columns = []
                continue
            # A record occupies one column ("Caption: value") or a pair
            # of columns. Keep this width constant across related fields.
            step = 2 if len(row) == 4 else 1
            # A repeated value may omit the colon or repeat in only one
            # column. Check each owner before requiring a full paired row.
            text = out.cells[row[0]].text
            indent = len(text) - len(text.lstrip()) if grid is lines else 0
            if columns and len(row) == width and indent >= depth:
                for owner, ci in zip(columns, row[::step], strict=True):
                    line = " ".join(_cell_keys(out, ci))
                    for title, xs in [(owner, names.get(owner, [])), *owners[owner].items()]:
                        if line.startswith(title + " ") or (step == 2 and line == title):
                            for x in xs:
                                if x in readings:
                                    readings[x] = None
            if grid is lines and ":" not in out.cells[row[0]].text:
                columns = []
                continue
            labels = []
            values = []
            for col in range(0, len(row), step):
                ci = row[col]
                cell = out.cells[ci]
                text = " ".join(_cell_keys(out, ci))
                heads = [t for t in titles if t == text or (step == 1 and text.startswith(t + " "))]
                if len(heads) != 1:
                    break
                label = heads[0]
                labels.append(label)
                if step == 1:
                    last = _cell_tokens(out, ci)[len(label.split()) - 1]
                    values.append(_line_reading(out, cell, out.toks[last].end))
                else:
                    values.append(_line_reading(out, out.cells[row[col + 1]], 0))
            if columns and pending and not labels and len(row) == 2:
                # A row of bare owner headers can precede the name values.
                for title, ci in zip(columns, row, strict=True):
                    if len(xs := names.get(title, [])) == 1 and readings.get(xs[0]) is not None:
                        readings[xs[0]] = _line_reading(out, out.cells[ci], 0)
                pending = False
                continue
            if len(labels) != len(row) // step:
                columns = []
                continue
            if len(set(labels)) == len(labels) and all(t in owners for t in labels):
                # Immediately restating the name caption as a bare section
                # title does not introduce another name answer.
                if (
                    grid is lines
                    and columns == labels
                    and not values[0].toks
                    and not _BLANK_MARK.search(text)
                    and not any(t.box for t in out.toks[cell.first : cell.last + 1])
                    and all(len(names.get(k, [])) == 1 and readings.get(names[k][0]) for k in labels)
                ):
                    depth = indent
                    continue
                depth = indent
                seen.update(labels)
                columns = labels
                width = len(row)
                matches = [names.get(label, []) for label in columns]
                pending = width == 2 and all(not v.toks and not _BLANK_MARK.search(v.text) for v in values)
            elif columns and indent >= depth and len(set(labels)) == 1 and len(row) == width and labels[0] in shared:
                matches = [owners[c].get(labels[0], []) for c in columns]
                pending = False
            else:
                columns = []
                continue
            if matches and all(len(xs) == 1 for xs in matches):
                for (x,), rd in zip(matches, values, strict=True):
                    checked = ref.items[x].kind == "text" and any(out.toks[j].box == 1 for j in rd.toks)
                    readings[x] = rd if x not in readings and not checked else None
    # Require two complete records under headings which are themselves fields.
    if any(x not in readings for key in parents for xs in owners[key].values() for x in xs):
        return {}
    for key in owners.keys() - seen:
        for title in shared:
            for x in owners[key].get(title, []):
                readings[x] = None
    return readings


def _list_line_pairs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind alternating description/amount lines under both headings and before the unique subtotal."""
    blocks: dict[tuple[str, str, int], dict[tuple[int, int], int]] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.prefix or not p.until or not p.header:
            continue
        if p.width != 2 or p.body_rows < 2 or p.column not in (1, 2):
            continue
        fields = blocks.setdefault((p.prefix, p.until, p.body_rows), {})
        slot = p.body_row, p.column
        fields[slot] = x if slot not in fields else -1
    result: dict[int, Reading | None] = {}
    if not blocks:
        return result
    lines = [i for i, c in enumerate(out.cells) if c.text.strip()]
    words = [_cell_keys(out, i) for i in lines]
    sections = [word_keys(p.prefix) for it in ref.items if (p := it.location) and p.prefix]
    for (title, footer, count), fields in blocks.items():
        if len(fields) != count * 2 or -1 in fields.values():
            continue
        start, stop = word_keys(title), word_keys(footer)
        if words.count(start) != 1 or words.count(stop) != 1:
            continue
        a, b = words.index(start), words.index(stop)
        first = b - count * 2
        if first < a + 3 or any(
            out.cells[lines[i]].text.startswith("#") or words[i] in sections for i in range(a + 1, b)
        ):
            continue
        if any(words[j : j + 2] == words[first - 2 : first] for j in range(a + 1, first - 2)):
            continue
        for (row, col), x in fields.items():
            p = ref.items[x].location
            if not p or words[first - 2] != word_keys(p.anchor) or words[first - 3 + col] != word_keys(p.header):
                break
            if not 1 <= row <= count:
                break
        else:
            body = lines[first:b]
            if not all(any(ch.isalpha() for ch in out.cells[i].text) for i in body[::2]):
                continue
            if not all(re.fullmatch(r"\s*[$£€]?\s*-?\d[\d,.]*\s*", out.cells[i].text) for i in body[1::2]):
                continue
            for (row, col), x in fields.items():
                result[x] = _line_reading(out, out.cells[body[2 * (row - 1) + col - 1]], 0)
    return result


def owner_grid_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read repeated records and numbered sections across a complete set of owners."""
    if not out.grids:
        left, right = owner_line_answers(ref, out)
        if ref.source == "rules":
            left.update(_repeated_owner_columns(ref, out))
            left.update(_list_line_pairs(ref, out))
        values, marks = part_answers(ref, out)
        left.update(values)
        right.update(marks)
        return left, right
    if ref.source != "rules":
        return {}, {}
    records: dict[str, dict[int, list[int]]] = {}
    questions: dict[tuple[str, str], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"(\w+) ([1-9]\d?) — (.+)", path):
            records.setdefault(m[1].casefold(), {}).setdefault(int(m[2]), []).append(x)
        elif m := re.fullmatch(r"(\d+) (.+) \(([^()]+)\)(?: — \w+)?", path):
            questions.setdefault((m[1], m[2].split(" — ")[-1]), {}).setdefault(m[3], []).append(x)

    indexed = _indexed_records(ref, out)
    indexed[0].update(_repeated_owner_columns(ref, out))
    indexed[0].update(_anchored_grid_fields(ref, out))
    indexed[0].update(_split_record_rows(ref, out))
    indexed[0].update(_tiered_single_row(ref, out))
    paired, paired_marks = paired_record_answers(ref, out)
    indexed[0].update(paired)
    indexed[1].update(paired_marks)
    cells, options = _owner_matrices(ref, out)
    indexed[0].update(cells)
    indexed[1].update(options)
    if not records and not questions:
        return indexed
    # Each hit carries the cell and part (0 whole, 1 date, 2 remaining
    # text, 3 named option). Repeated hits are ambiguous.
    hits: dict[int, list[tuple[int, int]]] = {}
    for grid in out.grids:
        if (
            len(grid) < 2
            or len(grid[0]) < 3
            or any(len(row) != len(grid[0]) or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid)
        ):
            continue
        heads = [_cell_keys(out, ci) for ci in grid[0]]
        for name, rows in records.items():
            if len(rows) < 2 or set(rows) != set(range(1, len(grid))) or not any(h and h[0] == name for h in heads):
                continue
            labels = [word_keys(_rule_path(ref.items[x]).split(" — ", 1)[1]) for x in rows[1]]
            if not all(labels) or any(
                [word_keys(_rule_path(ref.items[x]).split(" — ", 1)[1]) for x in xs] != labels for xs in rows.values()
            ):
                continue
            # One combined heading can join a date and its associated text.
            # Both captions share a suffix and the second ends the heading.
            layout: list[tuple[int, int]] = []
            for col, h in enumerate(heads):
                i = len(layout)
                if i < len(labels) and h[: len(labels[i])] == labels[i]:
                    layout.append((col, 0))
                elif (
                    i + 1 < len(labels)
                    and len(labels[i]) >= 2
                    and h[2:] == labels[i + 1]
                    and [h[0], *h[-len(labels[i]) + 1 :]] == labels[i]
                ):
                    layout.extend([(col, 1), (col, 2)])
                else:
                    break
            else:
                if len(layout) == len(labels):
                    for ordinal_row, xs in rows.items():
                        for x, (col, part) in zip(xs, layout, strict=True):
                            hits.setdefault(x, []).append((grid[ordinal_row][col], part))

        # In a sectioned table each owner must map to a distinct header.
        # Repeated headings need a printed column ordinal in the rule.
        if heads[0] or not questions:
            continue
        section = ""
        for row in grid[1:]:
            words = _cell_keys(out, row[0])
            if words and words[0].isdigit():
                section = words[0]
            for (number, caption), owners in questions.items():
                if section != number or len(owners) != len(heads) - 1:
                    continue
                # A trailing pair of acronyms may be expanded in the row.
                # Require the preceding caption and each initial in order.
                title, sep, abbr = caption.rpartition(" ")
                initials = abbr.replace("/", "").lower() if sep and "/" in abbr and abbr.isupper() else ""
                keys = word_keys(title if initials else caption)
                printed = iter(words)
                if len(keys) < 2 or not all(k in printed for k in keys):
                    continue
                remaining = (k[0] for k in printed if k)
                if initials and not all(letter in remaining for letter in initials):
                    continue
                columns = {}
                for owner, xs in owners.items():
                    label, _, ordinal = owner.partition(" col. ")
                    name_keys = word_keys(label)
                    cols = [
                        i
                        for i, h in enumerate(heads)
                        if i
                        and name_keys
                        and (not ordinal or str(i) == ordinal)
                        and (h == name_keys or (len(name_keys) == 1 and name_keys[0] in h))
                    ]
                    if len(cols) == 1:
                        columns[cols[0]] = xs
                if len(columns) == len(owners):
                    for col, xs in columns.items():
                        if len(xs) == 1 and ref.items[xs[0]].kind == "text":
                            hits.setdefault(xs[0], []).append((row[col], 0))
                        elif len(xs) == 2 and all(ref.items[x].kind == "box" for x in xs):
                            for x in xs:
                                hits.setdefault(x, []).append((row[col], 3))

    claims = Counter(hit for candidates in hits.values() for hit in candidates)
    # Some parsers stack several whole question rows in each cell.
    # Such grids have no individual row boundaries for this matcher.
    if any(n > (2 if part == 3 else 1) for (_, part), n in claims.items()):
        return indexed
    readings, marks = indexed
    for x, targets in hits.items():
        ci, part = targets[0]
        cell = out.cells[ci]
        unique = len(targets) == 1
        tokens = _cell_tokens(out, ci)
        if ref.items[x].kind == "box":
            mark = -1
            if not part and unique and cell.first == cell.last and out.toks[cell.first].box:
                mark = cell.first
            elif (
                part == 3 and unique and cell.last - cell.first == 3 and len(tokens) == 2 and tokens[1] - tokens[0] == 2
            ):
                # The two options alternate with marks in either direction.
                option = word_keys(_rule_path(ref.items[x]).split(" — ")[-1])
                candidates = [t for t in tokens if [out.toks[t].key] == option]
                if len(candidates) == 1:
                    mark = candidates[0] + (1 if tokens[0] == cell.first else -1)
            marks[x] = mark
        elif not unique:
            readings[x] = None
        else:
            if part:
                if len(tokens) < 2 or not re.fullmatch(r"\d{8}", out.toks[tokens[0]].key):
                    readings[x] = None
                    continue
                tokens = tokens[:1] if part == 1 else tokens[1:]
            readings[x] = Reading(tokens, _span_text(out, tokens))
    return readings, marks if any(t >= 0 for t in marks.values()) else {}
