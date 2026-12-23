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
    Out,
    Reading,
    Reference,
    _cell_keys,
    _cell_tokens,
    _header_path,
    _isdigits,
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

    slots: dict[int, int] = {}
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


def owner_grid_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read repeated records and numbered sections across a complete set of owners."""
    if ref.source != "rules" or not out.grids:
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
