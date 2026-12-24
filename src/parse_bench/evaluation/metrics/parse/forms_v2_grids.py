"""Locate answer cells in sparse form tables with multirow headings or repeated owners.

Rows and columns are zero-based in the expanded grid. Each grid entry indexes
out.cells. A missing grid entry or an ambiguous slot carries the sentinel -1.
Table matching uses printed structure and labels before any value comparison.
"""

from __future__ import annotations

import re
from collections import Counter

from .forms_v2 import (
    Cell,
    FieldLocation,
    Out,
    Reading,
    Reference,
    _cell_keys,
    _cell_tokens,
    _date_unit,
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
            elif ref.items[x].kind == "text" and _isdigits(keys[0]):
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
                first = next((r[cols[0]] for r in grid[1:] if out.cells[r[cols[0]]].text.strip()), -1)
                prefix = ci == first and words[:1] == keys[:1] and (len(words) > 1 or "[__" in out.cells[ci].text)
                results[x] = (ci, int(prefix))
    return results


def _positioned_cell(ref: Reference, out: Out, loc: FieldLocation) -> int | None:
    """Resolve a named row or a one-based body row in a rectangular table.

    The first header distinguishes tables sharing date or amount columns.
    An omitted row shifts every ordinal below it. Only a fully annotated
    empty last row can be dropped while keeping all populated rows in order.
    """
    if loc.row:
        # Printed stubs stay attached to their rows even after reordering.
        label = word_keys(loc.row)
        rows = [
            (grid[0], row)
            for grid in out.grids
            for row in grid[1:]
            if row and row[0] >= 0 and _cell_keys(out, row[0]) == label
        ]
        if not rows:
            return None
        if len(rows) != 1:
            return -1
        head, body = rows[0]
        if len(head) != len(body) or any(ci < 0 or _merged_cell(out, ci) for ci in head + body):
            return -1
        columns = [i for i, ci in enumerate(head) if i and _cell_keys(out, ci) == word_keys(loc.header)]
        return body[columns[0]] if len(columns) == 1 else -1
    if not (1 <= loc.body_row <= loc.body_rows and 1 <= loc.column <= loc.width and loc.anchor and loc.header):
        return None
    anchor = word_keys(loc.anchor)
    # Some outputs stack sibling tables in one grid. A shared column
    # name alone cannot start a second table. Match every printed header.
    headers: dict[str, dict[int, list[str]]] = {}
    for it in ref.items:
        p = it.location
        if p and p.body_rows and p.width == loc.width and p.anchor and p.header:
            headers.setdefault(p.anchor, {})[p.column] = word_keys(p.header)
    signatures = [
        [cols[j] for j in range(1, loc.width + 1)]
        for name, cols in headers.items()
        if cols.keys() == set(range(1, loc.width + 1)) and cols[1] == word_keys(name)
    ]
    grids = []
    for table in out.grids:
        if not table or not table[0] or table[0][0] < 0:
            continue
        first = _cell_keys(out, table[0][0])
        if first != anchor and not any(first == head[0] for head in signatures):
            continue
        start = 0
        for i, row in enumerate(table[1:], 1):
            if len(row) != loc.width or any(ci < 0 or _merged_cell(out, ci) for ci in row):
                continue
            if [_cell_keys(out, ci) for ci in row] in signatures:
                if _cell_keys(out, table[start][0]) == anchor:
                    grids.append(table[start:i])
                start = i
        if _cell_keys(out, table[start][0]) == anchor:
            grids.append(table[start:])
    if not grids:
        return None
    if len(grids) != 1:
        return -1
    grid = grids[0]
    if any(len(row) != loc.width for row in grid):
        return -1
    if any(ci < 0 or _merged_cell(out, ci) for row in grid for ci in row):
        return -1
    if len(grid) != loc.body_rows + 1:
        if len(grid) != loc.body_rows or loc.body_row >= len(grid):
            return -1
        # A sparse reference can leave columns unscored. Require positive
        # evidence for every preceding row and every cell of the blank tail.
        filled = set()
        blank = set()
        for it in ref.items:
            p = it.location
            if not p or (p.anchor, p.width, p.body_rows) != (loc.anchor, loc.width, loc.body_rows):
                continue
            if it.kind != "text" or not 1 <= p.column <= loc.width:
                return -1
            if _cell_keys(out, grid[0][p.column - 1]) != word_keys(p.header):
                return -1
            if it.value is not None:
                filled.add(p.body_row)
            elif p.body_row == loc.body_rows:
                blank.add(p.column)
        if filled != set(range(1, loc.body_rows)) or len(blank) != loc.width:
            return -1
        if any(all(_is_blank(_cell_keys(out, ci), out.cells[ci].text) for ci in row) for row in grid[1:]):
            return -1
    col = loc.column - 1
    if _cell_keys(out, grid[0][col]) != word_keys(loc.header):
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


def owner_grid_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read repeated records and numbered sections across a complete set of owners."""
    if not out.grids:
        left, right = owner_line_answers(ref, out)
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
