"""Repeated records, printed row identifiers and continuation sections.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .forms_v2 import (
    _BLANK_MARK,
    Cell,
    Out,
    Reading,
    Reference,
    _cell_keys,
    _cell_tokens,
    _date_unit,
    _isdigits,
    _line_reading,
    _merged_cell,
    _next_cell,
    _rule_path,
    _span_text,
    _strip,
    word_keys,
)
from .forms_v2_amounts import _bracketed_amounts


def _lettered_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read '12 Expenses (a) 0 (b) 130' under '(a) Direct (b) Indirect'."""
    rows: dict[str, list[tuple[int, str, list[str], list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+)\(([a-z])\) ([^—]+) — ([^—]+)", _rule_path(it)):
            rows.setdefault(m[1], []).append((x, m[2], word_keys(m[3]), word_keys(m[4])))
    if not rows:
        return {}

    headers: dict[str, list[str]] = {}
    result: dict[int, Reading | None] = {}
    tags = re.compile(r"\(([a-z])\)\s+")
    amount = r"(?:\[_{2,}\]|[-+−]?\d[\d,.]*)"
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            headers = {}
            continue
        if c.last < c.first:
            continue
        line = c.text.strip()
        parts = tags.split(line)
        if len(parts) < 3:
            continue
        fields = rows.get(out.toks[c.first].key, [])
        if not fields:
            # A header may have a preceding instruction listing the letters.
            if len(parts) >= 5 and all(s.strip().isalpha() for title in parts[-3::2] for s in title.split()):
                headers = {parts[-4]: word_keys(parts[-3]), parts[-2]: word_keys(parts[-1])}
            continue
        if len(fields) != 2 or len({letter for _, letter, _, _ in fields}) != 2 or not headers:
            continue
        # An optional parenthesized note is part of the printed form only
        # when the full numbered caption and note occur together on paper.
        label = word_keys(parts[0])
        if parts[0].rstrip().endswith(")") and " ".join(label) in " ".join(word_keys(ref.page_text)):
            label = word_keys(re.sub(r"\([^()]*\)\s*$", "", parts[0]))
        if any(label[1:] != caption for _, _, caption, _ in fields):
            continue
        pair = re.fullmatch(rf"\(([a-z])\)\s+({amount})\s+\(([a-z])\)\s+({amount})", line[len(parts[0]) :])
        for x, letter, _, owner in fields:
            if (
                x in result
                or not pair
                or {pair[1], pair[3]} != headers.keys()
                or headers.get(letter, [])[: len(owner)] != owner
            ):
                result[x] = None
                continue
            index = 2 if pair[1] == letter else 4
            start = c.text.index(line) + len(parts[0]) + pair.start(index)
            toks = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < start + len(pair[index])]
            result[x] = Reading(toks, pair[index])
    return result


def _flat_lettered_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover a complete A/B/... header followed by numbered rows of dates or addends."""
    rows: dict[tuple[str, str, str], dict[str, int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{2,3}) ([^—]+) — ([^—]+) ([A-Z])", _rule_path(it)):
            group = rows.setdefault((m[1], m[2], m[3]), {})
            group[m[4]] = x if m[4] not in group else -1
    headers: dict[tuple[str, ...], dict[str, tuple[list[str], list[int]]]] = {}
    for (number, caption, owner), fields in rows.items():
        letters = sorted(fields)
        if len(letters) < 2 or -1 in fields.values() or "".join(letters) != "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(fields)]:
            continue
        title = tuple(word_keys(" ".join(owner + " " + letter for letter in letters)))
        headers.setdefault(title, {})[number] = (word_keys(caption), [fields[letter] for letter in letters])
    if not headers:
        return {}
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
    active: dict[str, tuple[list[str], list[int]]] = {}
    slots: dict[int, Reading | None] = {}
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            active = {}
            continue
        if not c.text.strip():
            continue
        keys = _cell_keys(out, ci)
        if tuple(keys) in headers:
            active = headers[tuple(keys)]
            continue
        if not keys or keys[0] not in active:
            active = {}
            continue
        label, indices = active[keys[0]]
        boundary = re.search(r"(?<=\s)(?:\[_{2,}\]|[-−]?\d)", c.text)
        if not boundary:
            continue
        head = word_keys(c.text[: boundary.start()])
        if head[1 : 1 + len(label)] != label or (head[1:] != label and " " + " ".join(head) + " " not in paper):
            continue
        tail = c.text[boundary.start() :]
        # Spaces can group thousands only if explicit addition signs delimit the slots.
        if "+" not in tail and "[__" not in tail and re.fullmatch(r"\d{1,3}(?: \d{3})+", tail.strip()):
            continue
        amount = r"[-−]?\d+(?: \d{3})*" if "+" in tail else r"[-−]?\d+"
        sep = r"\s+\+\s+" if "+" in tail else r"\s+"
        parts = list(re.finditer(r"\[_{2,}\]|" + amount, tail))
        valid = (
            len(parts) == len(indices)
            and not parts[0].start()
            and not tail[parts[-1].end() :].strip()
            and all(re.fullmatch(sep, tail[parts[i - 1].end() : parts[i].start()]) for i in range(1, len(parts)))
        )
        for j, x in enumerate(indices):
            if not valid or x in slots:
                slots[x] = None
                continue
            start = boundary.start() + parts[j].start()
            toks = [t for t in range(c.first, c.last + 1) if start <= out.toks[t].start < start + len(parts[j][0])]
            slots[x] = Reading(toks, parts[j][0])
    return slots


def _margin_row_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a margin number followed by a contiguous block of individually captioned lines."""
    groups: dict[str, dict[int, str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{1,3}) ([^—]+)", it.label):
            groups.setdefault(m[1], {})[x] = m[2]
    # A numbered legend can introduce a series of fields in one row.
    # Require the entire run under its own heading before using the number.
    legends: dict[str, str] = {}
    for number, group in groups.items():
        if len(group) != 1:
            continue
        x, title = next(iter(group.items()))
        ctx = ref.items[x].ctx
        if not ctx or not re.match(r"\d+ = ", title):
            continue
        for y in range(x + 1, len(ref.items)):
            peer = ref.items[y]
            if peer.ctx != ctx or peer.kind != "text" or peer.location or peer.indexed_cell or peer.table >= 0:
                break
            if not peer.label or peer.label[0].isdigit():
                break
            group[y] = peer.label
        legends[number] = ctx
    groups = {k: g for k, g in groups.items() if len(set(g.values())) == len(g) >= 2}
    hits: dict[int, Reading | None] = {}
    if not groups:
        return hits
    seen: set[str] = set()
    for i, c in enumerate(out.cells):
        number = c.text.strip(" *")
        if c.table >= 0 or number not in groups:
            continue
        if number in legends:
            heading = next((p.text for p in reversed(out.cells[:i]) if p.text.strip()), "")
            if word_keys(heading) != word_keys(legends[number]):
                continue
        group = groups[number]
        if number in seen:
            for x in group.keys() & hits.keys():
                hits[x] = None
            continue
        seen.add(number)
        block: dict[int, Reading | None] = {}
        for line in out.cells[i + 1 :]:
            if line.table >= 0 or not line.text.strip():
                break
            matches = [(x, title) for x, title in group.items() if line.text.startswith((title + " ", title + ":"))]
            if len(matches) != 1:
                break
            x, title = matches[0]
            cut = len(title)
            # A parenthesized code legend can sit before the answer. Require
            # every entry verbatim on the blank form before skipping it.
            if legend := re.match(r" \((\d+ = [^(),]+(?:, \d+ = [^(),]+)+)\)", line.text[cut:]):
                if all(re.search(rf"\b{re.escape(part)}\b", ref.page_text) for part in legend[1].split(", ")):
                    cut += legend.end()
            if not (sep := re.match(r"[: ]+(?=\S)", line.text[cut:])):
                break
            block[x] = _line_reading(out, line, cut + sep.end()) if x not in block else None
        if block.keys() == group.keys():
            hits.update(block)
    return hits


def _numbered_section_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """'04 Street', '04 Town' may share one heading above separately labelled lines."""
    groups: dict[str, dict[int, list[str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.ctx or it.table >= 0:
            continue
        if (label := re.fullmatch(r"(\d{2}) ([^—]+)", it.label)) and label[2][0].isalpha():
            groups.setdefault(label[1], {})[x] = word_keys(label[2])
    if not any(len(group) >= 2 for group in groups.values()):
        return {}
    section = ""
    found: dict[int, list[Reading | None]] = {}
    headers: Counter[str] = Counter()
    for c in out.cells:
        if c.table >= 0 or c.last < c.first:
            continue
        if c.text.lstrip().startswith("#"):
            heading = re.match(r"^#+\s+(\d{2})\s+", c.text.lstrip())
            section = heading[1] if heading else ""
            headers[section] += 1
            continue
        if section not in groups or len(groups[section]) < 2:
            continue
        keys = [t.key for t in out.toks[c.first : c.last + 1]]
        matches = [(x, k) for x, k in groups[section].items() if k and keys[: len(k)] == k]
        if len(matches) == 1:
            x, caption = matches[0]
            cut = out.toks[c.first + len(caption) - 1].end
            boundary = re.match(r"[.:*]*\s+", c.text[cut:])
            rd = _line_reading(out, c, cut + boundary.end()) if boundary else None
            found.setdefault(x, []).append(rd if rd and rd.text else None)
    return {
        x: found[x][0] if len(found[x]) == 1 and headers[key] == 1 else None
        for key, group in groups.items()
        if len(group) >= 2 and group.keys() <= found.keys()
        for x in group
        if any(found[x])
    }


def _section_code_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match repeated section captions by their printed field codes.

    The same numbered section may use both 'code: answer' lines and
    alternating code/value columns. Dotted subfields also name a local
    caption and inherit the section from their parent code.
    """
    fields: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{3}(?:-[A-Z]|\.\d+)?) — (.+)", _rule_path(it)):
            fields.setdefault(m[1], []).append((x, word_keys(m[2])))
    if len(fields) < 2:
        return {}
    unique = {code: pairs[0] for code, pairs in fields.items() if len(pairs) == 1}
    headings = [i for i, c in enumerate(out.cells) if c.table < 0 and c.text.lstrip().startswith("#")]
    results: dict[int, Reading | None] = {}
    seen: Counter[str] = Counter()
    for i, start in enumerate(headings):
        title = _cell_keys(out, start)
        if title and title[0].isdigit():
            title = title[1:]
        owners = {code: x for code, (x, label) in unique.items() if label == title and "." not in code}
        if len(owners) < 2 or not title:
            continue
        owners.update({code: x for code, (x, _) in unique.items() if "." in code and code.split(".")[0] in owners})
        candidates: dict[str, list[Reading | None]] = {}
        end = headings[i + 1] if i + 1 < len(headings) else len(out.cells)
        cells = out.cells[start + 1 : end]
        # Determine which side of the colon carries the code. A caption
        # can end in a cross-reference ("except field 300: 346 582,00").
        # Require two independent right-side codes to resolve that case.
        right_codes: set[str] = set()
        for c in cells:
            left, colon, right = c.text.rpartition(":")
            if c.table >= 0 or not colon or not left.strip() or not any(ch.isalpha() for ch in left):
                continue
            first = right.lstrip("* ").partition(" ")[0]
            if first in owners and left.split()[-1] not in owners:
                right_codes.add(first)
        for c in cells:
            if c.table >= 0:
                code = c.text.strip()
                if not c.row or code not in owners:
                    continue
                grid = out.grids[c.table]
                top, row = grid[0], grid[c.row]
                # A repeated header identifies the code columns even
                # when an amount happens to be another field's ID.
                if len(row) != len(top) or c.col + 1 >= len(row) or -1 in top or -1 in row:
                    continue
                header = _cell_keys(out, top[c.col])
                columns = [j for j, h in enumerate(top) if _cell_keys(out, h) == header]
                if not header or len(columns) < 2 or columns != list(range(columns[0], len(row) - 1, 2)):
                    continue
                ci = row[c.col + 1]
                if _merged_cell(out, ci) or _merged_cell(out, row[c.col]) or not _cell_keys(out, top[c.col + 1]):
                    continue
                candidates.setdefault(code, []).append(Reading(_cell_tokens(out, ci), _strip(out.cells[ci].text)))
                continue
            before, colon, after = c.text.rpartition(":")
            if not colon or not before.strip():
                continue
            parts = before.split()
            code = parts[-1]
            value = after.lstrip("* ")
            right, _, rest = value.partition(" ")
            if (
                len(right_codes) >= 2
                and right in owners
                and (code not in owners or (len(parts) > 1 and code in right_codes))
            ):
                code, value = right, rest.lstrip()
            elif parts[0] in owners and "." in parts[0]:
                code = parts[0]
                if word_keys(" ".join(parts[1:])) != unique[code][1]:
                    continue
            elif code not in owners or "." in code:
                continue
            rd = (
                _line_reading(out, c, len(c.text) - len(value))
                if re.fullmatch(r"\[_{2,}\]|[+−-]?\d[\d,. ]*", value)
                else None
            )
            candidates.setdefault(code, []).append(rd)
        seen.update(candidates.keys())
        if len(candidates) >= 2:
            for code, x in owners.items():
                if code not in candidates:
                    continue
                reads = candidates[code]
                if any(reads):
                    results[x] = reads[0] if len(reads) == 1 and x not in results else None
    for code, count in seen.items():
        if count > 1:
            results[unique[code][0]] = None
    return results


def _continues_named_grid(out: Out, table: int, paper: str, counts: Counter[str]) -> bool:
    """A printed subtitle can split a numbered grid into adjacent HTML tables."""
    above, grid = out.grids[table - 1 : table + 1]
    if len(above) < 2 or not above[0] or len(above[0]) != len(grid[0]) or -1 in above[0]:
        return False
    if any(out.cells[ci].text.strip() for ci in above[0][:2]):
        return False
    labels = [_cell_keys(out, ci) for ci in above[0][2:]]
    if any(not label for label in labels) or " " + " ".join(k for label in labels for k in label) + " " not in paper:
        return False
    # Carry the header only through a complete rectangle of distinct,
    # consecutive row codes, with the subtitle in its printed position.
    numbers: list[int] = []
    for row in [*above[1:], *grid]:
        if len(row) != len(grid[0]) or -1 in row or any(_merged_cell(out, ci) for ci in row):
            return False
        code = out.cells[row[0]].text.strip()
        if not re.fullmatch(r"[0-9]{2,4}", code) or counts[code] != 1:
            return False
        numbers.append(int(code))
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        return False
    gap = out.cells[above[-1][-1] + 1 : grid[0][0]]
    titles = [word_keys(c.text) for c in gap if c.text.strip()]
    if len(titles) != 1 or len(titles[0]) < 2 or any(_isdigits(k) for k in titles[0]):
        return False
    before = " ".join(out.cells[ci].text for ci in above[-1][:2])
    after = " ".join(out.cells[ci].text for ci in grid[0][:2])
    return " " + " ".join([*word_keys(before), *titles[0], *word_keys(after)]) + " " in paper


def _ordered_grid_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover a rectangular group of rules listed one column at a time."""
    if not out.grids:
        return {}
    paths: dict[str, list[int]] = {}
    named: dict[tuple[str, str, str], dict[tuple[str, ...], list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        paths.setdefault(path, []).append(x)
        pieces = path.split(" — ")
        if len(pieces) == 3 and re.fullmatch(r"\w+ [1-9]\d?", pieces[2]):
            code, _, owner = pieces[0].partition(" ")
            if code.isdigit() and owner:
                named.setdefault((code, owner, pieces[1]), {}).setdefault(tuple(word_keys(pieces[2])), []).append(x)

    sections: dict[int, list[str]] = {}
    counts: Counter[str] = Counter()
    paper = " " + " ".join(word_keys(ref.page_text)) + " " if named else ""
    if named:
        owners = {tuple(word_keys(owner)) for _, owner, _ in named}
        # HTML can flatten an owner into a plain line or a pair
        # of cells. Require its exact printed number and title. A
        # subheading may have a different prefix than its section.
        printed: set[tuple[str, ...]] = set()
        nested: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
        parent: tuple[str, ...] = ()
        for line in ref.page_text.splitlines():
            words = tuple(word_keys(line))
            if not words:
                continue
            printed.add(words)
            if len(words) >= 2 and _isdigits(words[0]) and words[1:] in owners:
                parent = words
                nested[parent] = set()
            elif parent:
                if _isdigits(words[0]) and len(words[0]) <= len(parent[0]):
                    parent = ()
                else:
                    nested[parent].add(words)
        prefixes = {(len(title[0]), title[1]) for title in nested}
        heading: list[str] = []
        for ci, c in enumerate(out.cells):
            if c.table >= 0:
                sections.setdefault(c.table, heading)
                if c.col != 0:
                    continue
            keys = _cell_keys(out, ci)
            if not keys:
                continue
            counts[keys[0]] += 1
            if nested and _isdigits(keys[0]):
                j = ci + 1 if c.table >= 0 else _next_cell(out, ci)
                if len(keys) == 1 and 0 <= j < len(out.cells):
                    nxt = out.cells[j]
                    if nxt.table == c.table and (c.table < 0 or (nxt.row == c.row and nxt.col == 1)):
                        keys = keys + _cell_keys(out, j)
                if len(keys) > 1 and (len(keys[0]), keys[1]) in prefixes:
                    heading = keys
                    continue
                # A peer section ends the previous scope, even when
                # only one owner has annotated fields on this page.
                if (
                    tuple(heading) in nested
                    and len(keys) > 1
                    and len(keys[0]) <= len(heading[0])
                    and (keys[1] == heading[1] or tuple(keys) in printed)
                ):
                    heading = []
            if c.table < 0 and c.text.startswith("#"):
                if tuple(keys) not in nested.get(tuple(heading), ()):
                    heading = keys
            elif c.table < 0 and c.text.startswith("**") and _isdigits(keys[0]):
                if tuple(keys[1:]) in owners or (heading and _isdigits(heading[0]) and len(keys[0]) <= len(heading[0])):
                    heading = keys
    results: dict[int, Reading | None] = {}
    for table, grid in enumerate(out.grids):
        if len(grid) < 2 or len(grid[0]) < 3 or -1 in grid[0]:
            continue
        if (
            named
            and table
            and _isdigits(out.cells[grid[0][0]].text.strip())
            and tuple(sections.get(table, ())) in nested
            and sections[table] == sections.get(table - 1)
            and _continues_named_grid(out, table, paper, counts)
        ):
            grid = [out.grids[table - 1][0], *grid]
        top = [tuple(_cell_keys(out, ci)) for ci in grid[0]]
        width = len(top) - 1
        if not any(top):
            # A continuation grid without column names must reproduce
            # every row of the same distinct caption sequence in every column.
            height = len(grid) - 1
            if height < 2 or any(
                len(row) != width + 1 or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid
            ):
                continue
            labels = [_cell_keys(out, row[0]) for row in grid[1:]]
            if not labels[0] or not labels[0][0].isdigit():
                continue
            starts = [xs[0] for path, xs in paths.items() if len(xs) == width and word_keys(path) == labels[0]]
            if len(starts) != 1:
                continue
            start = starts[0]
            if start + width * height > len(ref.items) or any(
                word_keys(path := _rule_path(ref.items[start + i])) != keys
                or paths.get(path) != [start + i + j * height for j in range(width)]
                for i, keys in enumerate(labels)
            ):
                continue
            targets = {start + i + j * height: ci for i, row in enumerate(grid[1:]) for j, ci in enumerate(row[1:])}
        elif named and all(top) and len(grid) >= 3 and tuple(sections.get(table, ())) in nested:
            # The complete row stubs may follow the table. Require its
            # printed owner, headers, ordered stubs and closing subtitle.
            owner_keys = sections[table][1:]
            if len(set(top)) != len(top) or any(
                len(row) != len(top) or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid
            ):
                continue
            targets = {}
            sequence = [key for col in top for key in col]
            ci = grid[-1][-1]
            for row in grid[1:]:
                ci = _next_cell(out, ci)
                if ci < 0 or out.cells[ci].table >= 0 or not (stub := _cell_keys(out, ci)) or counts[stub[0]] != 1:
                    break
                groups = [
                    cols
                    for (code, owner, label), cols in named.items()
                    if stub[0] == code
                    and word_keys(owner) == owner_keys
                    and stub[1 : 1 + len(word_keys(label))] == word_keys(label)
                ]
                if len(groups) != 1 or groups[0].keys() != set(top) or any(len(xs) != 1 for xs in groups[0].values()):
                    break
                sequence.extend(stub)
                targets.update({groups[0][col][0]: cell for col, cell in zip(top, row, strict=True)})
            if len(targets) != (len(grid) - 1) * len(top):
                continue
            ci = _next_cell(out, ci)
            if (
                ci < 0
                or not out.cells[ci].text.startswith("#")
                or " " + " ".join(sequence + _cell_keys(out, ci)) + " " not in paper
            ):
                continue
        elif len(grid) == 2 and not top[0] and all(len(k) > 1 and k[0].isdigit() for k in top[1:]):
            # A separate totals row can repeat detail headers. Require
            # its stub to enumerate the complete set of column numbers.
            row = grid[1]
            if len(row) != len(top) or -1 in row or any(_merged_cell(out, ci) for ci in grid[0] + row):
                continue
            numbers = [k[0] for k in top[1:]]
            if len(set(numbers)) != width or [k for k in _cell_keys(out, row[0]) if k.isdigit()] != numbers:
                continue
            targets = {
                xs[0]: row[top.index(key)]
                for path, xs in paths.items()
                if len(xs) == 1 and (key := tuple(word_keys(path))) in top[1:]
            }
            if len(targets) != width:
                continue
        else:
            # Named columns can move. Bind the complete set of printed
            # owners under the current section and the exact numbered row.
            if not named or top[0] or any(_merged_cell(out, ci) for ci in grid[0]):
                continue
            # Two unnamed columns can split a code and caption or
            # leave a spacer after the caption. Require an explicit owner.
            start = 2 if not out.cells[grid[0][1]].text.strip() else 1
            header = top[start:]
            section = sections.get(table, [])
            if section and _isdigits(section[0]):
                if printed and tuple(section) not in printed:
                    # For a single stub, an absent section is optional.
                    # A conflicting one must still prevent a match.
                    if start == 2:
                        section = []
                else:
                    section = section[1:]
            targets = {}
            for (code, owner, label), cols in named.items():
                if not set(cols).intersection(top[1:]) or any(len(xs) != 1 for xs in cols.values()):
                    continue
                caption = [code, *word_keys(label)]
                for row in grid[1:]:
                    stub = _cell_keys(out, row[0]) if row and row[0] >= 0 else []
                    split = start == 2 and len(stub) == 1 and _isdigits(stub[0]) and len(row) > 1 and row[1] >= 0
                    if split:
                        stub += _cell_keys(out, row[1])
                    if stub[: len(caption)] != caption:
                        # Both parts of a split stub identify the row. A
                        # different code or caption cannot be used alone.
                        if (
                            start == 2
                            and section == word_keys(owner)
                            and (stub[:1] == [code] or stub[1:] == caption[1:])
                        ):
                            results.update({xs[0]: None for xs in cols.values()})
                        continue
                    if (
                        split
                        and counts[code] == 1
                        and "i" in stub[len(caption) :]
                        and " " + " ".join(stub) + " " not in paper
                    ):
                        # OCR may uppercase a lowercase line reference
                        # as I. Preserve all referenced numbers and words.
                        for i in range(len(caption), len(stub) - 1):
                            if stub[i] == "i" and _isdigits(stub[i + 1]):
                                stub[i] = "l"
                    if (
                        len(cols) != len(header)
                        or set(header) != cols.keys()
                        or (section and section != word_keys(owner))
                        or len(row) != len(top)
                        or -1 in row
                        or any(_merged_cell(out, ci) for ci in row)
                        or (start == 2 and (not section or (not split and out.cells[row[1]].text.strip())))
                        or (
                            start == 2
                            and any(out.toks[j].box for j in range(out.cells[row[0]].first, out.cells[row[1]].last + 1))
                        )
                        or (start == 2 and stub != caption and " " + " ".join(stub) + " " not in paper)
                    ):
                        results.update({xs[0]: None for xs in cols.values()})
                        continue
                    for key, ci in zip(header, row[start:], strict=True):
                        x = cols[key][0]
                        cell = out.cells[ci]
                        if x in targets or (start == 2 and any(t.box for t in out.toks[cell.first : cell.last + 1])):
                            results[x] = None
                        targets[x] = ci
        for x, ci in targets.items():
            results[x] = Reading(_cell_tokens(out, ci), out.cells[ci].text.strip()) if x not in results else None
    return results


def _numbered_sections(out: Out, *, skip_grids: bool = False) -> dict[str, list[Cell]]:
    sections: dict[str, list[Cell]] = {}
    number = ""
    depth = 0
    for c in out.cells:
        if c.table >= 0:
            if skip_grids:
                continue
            number = ""
        elif heading := re.match(r"^[#* ]*(\d+)\s*-\s+", c.text):
            number = heading[1]
            depth = len(c.text) - len(c.text.lstrip("#"))
        elif c.text.startswith("#") and len(c.text) - len(c.text.lstrip("#")) <= depth:
            number = ""
        if number and c.text.strip():
            sections.setdefault(number, []).append(c)
    return sections


def _owner_block_readings(
    out: Out, groups: dict[tuple[str, str, str], dict[str, list[int]]]
) -> dict[int, Reading | None]:
    """Read repeated captions inside numbered owner blocks, or owners below a shared caption."""
    rows: dict[tuple[str, str, str], dict[str, list[int]]] = {}
    for (kind, n, label), fields in groups.items():
        if kind != "column":
            continue
        for owner, xs in fields.items():
            unit = re.search(r" \((DD|MM|YYYY)\)$", owner)
            name = owner[: unit.start()] if unit else owner
            rows.setdefault((n, label, unit[1] if unit else ""), {})[name] = xs
    if not rows:
        return {}
    sections = _numbered_sections(out, skip_grids=True)
    results: dict[int, Reading | None] = {}
    codes = Counter((n, label.partition(")")[0]) for n, label, _ in rows if label.startswith("("))
    for (number, caption, component), siblings in rows.items():
        if len(siblings) < 2 or any(len(xs) != 1 for xs in siblings.values()):
            continue
        cells = sections.get(number, [])
        keys = word_keys(caption)
        if not cells or len(keys) < 2:
            continue
        # A question followed immediately by a list of named answers.
        # The next question starts a new list with the same owners.
        for i, c in enumerate(cells):
            bold = c.text.startswith("**(") and c.text.endswith("**")
            if not (c.text.endswith(":") or bold) or not caption.startswith("("):
                continue
            prefix = word_keys(c.text)
            if prefix != keys and not (len(keys) >= 6 and prefix[: len(keys)] == keys):
                continue
            bullet = "**" if bold else "- "
            if i + 1 >= len(cells) or not cells[i + 1].text.startswith(bullet):
                continue
            answers: dict[int, Reading | None] = {}
            for entry in cells[i + 1 :]:
                label, sep, tail = entry.text.partition(":")
                if not sep or not label.startswith(bullet) or (bold and not tail.startswith("**")):
                    break
                for owner, [x] in siblings.items():
                    if word_keys(label) == word_keys(owner):
                        offset = len(label) + 1 + (2 if bold else 0)
                        rd = _line_reading(out, entry, offset)
                        # A thousands separator between individual digit
                        # boxes belongs to the amount, not the first digit.
                        boxes = re.fullmatch(r"(?:\[_{2,}\]\s+)?(\d(?: \d){0,2}(?: , \d \d \d)+ \.\d\d)", rd.text)
                        if boxes:
                            rd = Reading(rd.toks, boxes[1].replace(" ", ""))
                        answers[x] = rd if x not in answers and entry.text[offset:].strip() else None
            if answers:
                for [x] in siblings.values():
                    results[x] = answers.get(x) if x not in results else None
        # Each printed owner starts one block. The following lines can
        # repeat captions and omit the prose beside a unique letter ID.
        headers = {tuple(word_keys(owner)): xs[0] for owner, xs in siblings.items()}
        if len(headers) != len(siblings) or not all(any(k.isdigit() for k in h) for h in headers):
            continue
        hits: dict[int, list[Reading]] = {}
        active = None
        counts: Counter[int] = Counter()
        full = False
        for c in cells:
            if ":" not in c.text:
                if (header := tuple(word_keys(c.text))) in headers:
                    active = headers[header]
                    counts[active] += 1
                elif c.text.startswith(("#", "**")):
                    active = None
                continue
            if active is None:
                continue
            if component:
                label, _, tail = c.text.partition(":")
                if word_keys(label) != keys:
                    continue
                for part in re.finditer(r"(?:^|/)\s*([DMY](?: *[DMY]){0,3}):\s*(\[_{2,}\]|\d+)\s*(?=/|$)", tail):
                    if part[1].replace(" ", "") == component:
                        start = len(label) + 1 + part.start(2)
                        toks = [j for j in range(c.first, c.last + 1) if out.toks[j].start == start]
                        hits.setdefault(active, []).append(Reading(toks, part[2]))
                        full = True
                continue
            label, _, tail = c.text.rpartition(":")
            if not re.fullmatch(r"\s*(?:\[_{2,}\]|[-+−]?\d[\d.,]*)\s*", tail):
                continue
            words = word_keys(re.sub(r"\s+[.,]00$", "", label.partition(" – ")[0]))
            if words != keys:
                code = caption.partition(")")[0]
                if not caption.startswith("(") or not label.startswith(code + ")") or codes[number, code] != 1:
                    continue
                if len(words) > 1 and not all(k in words for k in keys):
                    continue
            full |= len(words) > 1
            hits.setdefault(active, []).append(_line_reading(out, c, len(label) + 1))
        if full:
            for x in headers.values():
                found = hits.get(x, [])
                results[x] = found[0] if counts[x] == len(found) == 1 and x not in results else None
    return results


def _paired_owner_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two consecutive headings followed by shared captions and explicit slots in owner order."""
    owners: dict[tuple[str, ...], dict[tuple[str, ...], list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        owner, sep, label = _rule_path(it).partition(" — ")
        if sep and " — " not in label and len(key := tuple(word_keys(owner))) >= 2:
            owners.setdefault(key, {}).setdefault(tuple(word_keys(label)), []).append(x)
    if len(owners) < 2:
        return {}
    results: dict[int, Reading | None] = {}
    previous: tuple[str, ...] = ()
    pair: tuple[tuple[str, ...], ...] = ()
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            previous = pair = ()
            continue
        if not c.text.strip():
            continue
        if c.text.startswith("**") and c.text.endswith("**"):
            heading = tuple(word_keys(c.text.partition("(")[0]))
            pair = (previous, heading) if previous and heading != previous and heading in owners else ()
            previous = heading if heading in owners else ()
            continue
        previous = ()
        if not pair:
            continue
        tail = list(re.finditer(r"\S+", c.text))
        start = len(tail)
        while start and re.fullmatch(r"\[_{2,}\]|[-+−]?\d+", tail[start - 1][0]):
            start -= 1
        tail = tail[start:]
        if len(tail) not in (2, 4):
            continue
        prefix = c.text[: tail[0].start()].rstrip(": ")
        prefix = re.sub(r"^\*\*[^*]+\*\*,|\*\([^()]*\)\*$", "", prefix)
        caption = tuple(word_keys(prefix))
        # Two neighboring labels can share a line, printed once per owner.
        common = owners[pair[0]].keys() & owners[pair[1]].keys()
        names = (
            [caption]
            if len(tail) == 2
            else [k for k in common if k and caption[: len(k)] == k and caption[len(k) + 1 :] in common]
        )
        if len(names) != 1 or names[0] not in common:
            continue
        if len(tail) == 4:
            names.append(caption[len(names[0]) + 1 :])
        fields = [owners[owner][k] for owner in pair for k in names]
        if all(len(xs) == 1 for xs in fields):
            for [x], slot in zip(fields, tail, strict=True):
                toks = [j for j in range(c.first, c.last + 1) if slot.start() <= out.toks[j].start < slot.end()]
                results[x] = Reading(toks, slot[0]) if x not in results else None
    return results


def _fragmented_record_fields(ref: Reference, out: Out) -> dict[int, Reading]:
    """Collect characters stacked vertically between captions of a repeated record."""
    if not ref.page_text or not any("  " in line and line.count(":") >= 3 for line in ref.page_text.splitlines()):
        return {}
    fields: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.search(r" (\d+) — ([^—]+)$", _rule_path(it)):
            fields.setdefault(tuple(word_keys(m[2])), []).append((int(m[1]), x))
    if not fields:
        return {}
    result: dict[int, Reading] = {}
    for line, count in Counter(ref.page_text.splitlines()).items():
        if count < 2 or line.count(":") < 3:
            continue
        titles = [tuple(word_keys(s)) for s in re.split(r"\s{2,}", line.strip())]
        if len(titles) < 3 or not all(titles) or len(set(titles)) != len(titles) or titles[0] not in fields:
            continue
        # The first caption starts the records. Earlier parts of the page
        # may already contain an unrelated use of a later caption.
        hits: list[tuple[int, int]] = []
        for ci in range(len(out.cells)):
            keys = tuple(_cell_keys(out, ci))
            for col, title in enumerate(titles):
                if (hits or col == 0) and keys[: len(title)] == title:
                    hits.append((ci, col))
        if [col for _, col in hits] != list(range(len(titles))) * count:
            continue
        # Explicit record headings can contradict implicit row order.
        _, first = fields[titles[0]][0]
        owner = word_keys(_rule_path(ref.items[first]).rpartition(" — ")[0])
        labels = [
            next((word_keys(p.text) for p in reversed(out.cells[:ci]) if p.text.strip()), [])
            for ci, _ in hits[:: len(titles)]
        ]
        if any(
            len(label) >= 2 and label[-2:-1] == owner[-2:-1] and label[-1].isdigit() and label[-1] != str(number)
            for number, label in enumerate(labels, 1)
        ):
            continue
        for j, (ci, col) in enumerate(hits):
            if col == len(titles) - 1:
                continue
            owners = fields.get(titles[col], [])
            if [num for num, _ in owners] != list(range(1, count + 1)):
                continue
            end = hits[j + 1][0]
            c = out.cells[ci]
            if c.last - c.first + 1 != len(titles[col]) or _BLANK_MARK.search(c.text):
                continue
            if any(cell.table >= 0 for cell in out.cells[ci : end + 1]):
                continue
            parts = [cell for cell in out.cells[ci + 1 : end] if cell.text.strip()]
            if len(parts) < 2 or not all(re.fullmatch(r"\s*(?:[-*]\s+:?\s*)?[^\W_]\s*", u.text) for u in parts):
                continue
            if any(u.first != u.last or out.toks[u.first].box for u in parts):
                continue
            _, x = owners[j // len(titles)]
            ts = [u.first for u in parts]
            result[x] = Reading(ts, "".join(out.toks[t].key for t in ts), stacked_code=True)
    return result


def _repeated_line_blocks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match adjacent caption cycles with explicit ordinals under separate headings."""
    rows: dict[str, list[tuple[int, tuple[str, ...], int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"([^—]+) — ([^—]+) \((\d{1,2})\)", _rule_path(it)):
            rows.setdefault(m[1], []).append((x, tuple(word_keys(m[2])), int(m[3])))
    if len(rows) < 2:
        return {}
    # A repeated heading may introduce every block. Require the separate
    # owner in the interval before each full run, with no gaps or duplicate runs.
    sequence = [(keys, i) for _, keys, i in next(iter(rows.values()))]
    captions = [keys for keys, i in sequence if i == 1]
    if len(set(captions)) < 2 or sequence != [(k, i) for i in (1, 2) for k in captions]:
        return {}
    if any([(k, i) for _, k, i in row] != sequence for row in rows.values()):
        return {}
    lines: list[tuple[int, tuple[str, ...], Reading]] = []
    for ci, c in enumerate(out.cells):
        heading, dots, tail = c.text.rpartition("..")
        if dots and c.table < 0 and tail.strip() and (caption := tuple(word_keys(heading))) in captions:
            lines.append((ci, caption, _line_reading(out, c, len(heading) + 2)))
    blocks = []
    for i, (ci, caption, _) in enumerate(lines):
        if caption == captions[0] and (not i or lines[i - 1][0] != ci - 1):
            block = lines[i : i + len(sequence)]
            if i + len(sequence) < len(lines) and lines[i + len(sequence)][0] == ci + len(sequence):
                return {}
            if block[-1][0] - ci == len(sequence) - 1 and [k for _, k, _ in block] == captions * 2:
                blocks.append(block)
    if len(blocks) != len(rows):
        return {}
    results: dict[int, Reading | None] = {}
    start = 0
    for (owner, fields), block in zip(rows.items(), blocks, strict=True):
        title = " " + " ".join(word_keys(owner)) + " "
        if not any(title in " " + " ".join(word_keys(c.text)) + " " for c in out.cells[start : block[0][0]]):
            return {}
        for (x, _, _), (_, _, rd) in zip(fields, block, strict=True):
            results[x] = rd
        # A colon-labelled copy after the dotted run can contradict its
        # final field without interrupting the two complete cycles.
        last, keys, answer = block[-1]
        start = last + 1
        j = _next_cell(out, last)
        if j >= 0 and not any(g.text.strip() for g in out.cells[start:j]):
            claim = out.cells[j]
            name, colon, value = claim.text.partition(":")
            if (
                colon
                and tuple(word_keys(name)) == keys
                and word_keys(value)
                and word_keys(value) != word_keys(answer.text)
            ):
                x = fields[-1][0]
                results[x] = _line_reading(out, claim, len(name) + 1) if not answer.toks else None
    return results


def _numbered_cjk_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve 第N行 by both printed coordinates, and Japanese numbered sections by their own headings."""
    results: dict[int, Reading | None] = {}

    def record(x: int, c: Cell, match: re.Match[str] | None = None, group: int = 1) -> None:
        a, b = match.span(group) if match else (0, len(c.text))
        toks = [j for j in range(c.first, c.last + 1) if a <= out.toks[j].start < b]
        results[x] = None if x in results else Reading(toks, c.text[a:b].strip())

    captions = {_rule_path(it).partition(" ")[2] for it in ref.items if re.match(r"\d+ [一-鿿ぁ-ヿ]", _rule_path(it))}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "sig") or it.table >= 0 or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        if title := re.fullmatch(r"([가-힣 ]+) \( \)(?: [가-힣]+)?", path):
            # A text blank follows a checkbox with the same caption.
            if x and ref.items[x - 1].kind == "box" and ref.items[x - 1].label == title[1]:
                for cell in out.cells:
                    if cell.table < 0 and cell.first <= cell.last and out.toks[cell.first].box:
                        slot = re.fullmatch(r"\s*.\s*" + re.escape(title[1]) + r"\s*\(([^()]*)\)\s*", cell.text)
                        if slot and slot[1].strip():
                            record(x, cell, slot)
        if re.fullmatch(r"[一-鿿ぁ-ヿ]{2,}", path):
            for cell in out.cells:
                note = re.fullmatch(re.escape(path) + r"\s+(（[^）]+）)[:：]\s*(.+)", cell.text)
                if note and cell.table < 0 and note[1] in ref.page_text:
                    record(x, cell, note, 2)
        if block_match := re.fullmatch(r"(\d+) ([一-鿿ぁ-ヿ]+) ([一-鿿ぁ-ヿ]+) \(([1-9]\d?)\)", path):
            # Two identical record blocks sit side by side. The ordinal is
            # unambiguous in the first block when the second one is unused.
            ri = 1 + int(block_match[4])
            for grid in out.grids:
                if len(grid) <= ri or not grid[0] or len(grid[0]) % 2:
                    continue
                half = len(grid[0]) // 2
                if any(len(line) != half * 2 or -1 in line for line in grid):
                    continue
                block_heading = next((c for c in reversed(out.cells[: grid[0][0]]) if c.text.strip()), None)
                if not block_heading or not block_heading.text.lstrip("# ").replace(" ", "").startswith(
                    block_match[1] + block_match[2]
                ):
                    continue
                labels = [out.cells[j].text.strip() for j in grid[0]]
                columns = [j for j, s in enumerate(labels[:half]) if s.startswith(block_match[3] + " ")]
                if len(columns) != 1 or labels[:half] != labels[half:]:
                    continue
                col = columns[0]
                if not out.cells[grid[1][col]].rowspanned or any(
                    out.cells[ci].text.strip() for line in grid[2:] for ci in line[half:]
                ):
                    continue
                if not _merged_cell(out, grid[ri][col]):
                    record(x, out.cells[grid[ri][col]])
        if line := re.fullmatch(r"第(\d+)行 (.+)", path):
            for cell in _cjk_row_values(out, line[1], line[2]):
                record(x, cell)
            continue
        if not re.match(r"\d+ [一-鿿ぁ-ヿ]", path):
            continue
        owner = re.fullmatch(r"(\d+ [一-鿿ぁ-ヿ]+)([1-9]\d*) (?:\((\d+)\)|(\d+)) (.+)", path)
        if not owner:
            number, _, label = path.partition(" ")
            heading = ""
            for i, c in enumerate(out.cells):
                if c.table >= 0 or c.text.startswith("#"):
                    prefix = c.text.lstrip("# ").partition(" ")
                    heading = prefix[2] if c.table < 0 and prefix[0] == number else ""
                    continue
                if not heading:
                    continue
                following = out.cells[i + 1] if i + 1 < len(out.cells) else None
                if following and (
                    following.table >= 0
                    or not re.fullmatch(r"\s*[一-鿿ぁ-ヿ][^:：#]*", following.text)
                    or following.text.split()[0] in captions
                ):
                    following = None
                if m := re.fullmatch(r"(\S+)\s+フリガナ\s+(.+)", c.text):
                    if label == "フリガナ":
                        record(x, c, m, 2)
                    elif m[1] == label and following:
                        record(x, following)
                elif (
                    re.fullmatch(r"\S+\s+〒\s*\d{3}\s*-\s*\d{4}\s*", c.text)
                    and label in heading
                    and label.endswith(c.text.split()[0])
                    and following
                ):
                    record(x, following)
                elif m := re.fullmatch(re.escape(label) + r"\s+([一-鿿ぁ-ヿ][^:：#]*)", c.text):
                    record(x, c, m)
                elif m := re.fullmatch(r"(?:（[^）]+）\s*)+([-\d,]+)\s*円(…\w)", c.text):
                    if label == heading + " " + m[2]:
                        record(x, c, m)
            continue

        field, _, suffix = owner[5].partition("（")
        for grid in out.grids:
            width = 0
            section = ""
            for row in grid:
                if len(row) < 4 or min(row) < 0:
                    width = 0
                    section = ""
                    continue
                first, stub = (out.cells[j] for j in row[:2])
                start = 2
                while start < len(row) and out.cells[row[start]].colspanned:
                    start += 1
                if not first.rowspanned:
                    section = first.text.strip()
                    if section.startswith(owner[1]):
                        width = len(row) - start
                if owner[3]:
                    tag, _, caption = stub.text.strip().partition(" ")
                    if not section.startswith(owner[1]) or tag != "(" + owner[3] + ")":
                        continue
                else:
                    if not section.startswith(owner[4] + " ") or start + 1 >= len(row):
                        continue
                    caption = out.cells[row[start]].text.partition("（")[0].strip()
                    start += 1
                if (
                    width != len(row) - start
                    or not 1 <= int(owner[2]) <= width
                    or any(_merged_cell(out, j) for j in row[start:])
                ):
                    continue
                c = out.cells[row[start + int(owner[2]) - 1]]
                text = c.text
                # Resolve subfields inside a single owner's cell by printed units or component order.
                # A line break can preserve the name's slot even if the
                # phonetic transcription above it contains the wrong script.
                if (
                    c.line_break > 0
                    and (field == "フリガナ" or word_keys(caption) == word_keys(owner[5]))
                    and (phonetic := re.fullmatch(r"\s*フリガナ\s+(\S.*?)\s*", text[: c.line_break]))
                    and (name := re.compile(r"\s*([一-鿿][一-鿿ぁ-ヿ ]*|\[_{2,}\]|)\s*").fullmatch(text, c.line_break))
                ):
                    record(x, c, phonetic if field == "フリガナ" else name)
                    continue
                if (m := re.fullmatch(r"\s*フリガナ\s+([ァ-ヿー ]+?)\s+([^ァ-ヿ\s].*)", text)) and (
                    caption == owner[5] or field == "フリガナ"
                ):
                    record(x, c, m, 1 if field == "フリガナ" else 2)
                elif caption == owner[5] and text.strip().startswith("フリガナ"):
                    results[x] = None
                elif (
                    field in caption
                    and (m := re.fullmatch(r"\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*", text))
                    and m[1] in caption
                    and m[3] in caption
                ):
                    if field.endswith(m[1]) or field.endswith(m[3]):
                        record(x, c, m, 2 if field.endswith(m[1]) else 4)
                elif caption.replace(" ", "") == field.replace(" ", ""):
                    components = (
                        (r"^\s*〒\s*(\d{3})\s*-\s*(\d{4})\s+(.+)", ("〒 前3桁）", "〒 後4桁）", "")),
                        (r"^\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\Z", ("市外局番）", "局番）", "番号）")),
                        (r"(?:^|\s)(\d+)\s*年\s*(\d+)\s*月\s*(\d+)\s*日\s*\Z", ("年）", "月）", "日）")),
                    )
                    for pattern, parts in components:
                        if suffix in parts and (m := re.search(pattern, text)):
                            record(x, c, m, parts.index(suffix) + 1)
                    if suffix.startswith("00円") and (m := re.fullmatch(r"\s*([\d,]+)\s+00\s*円\s*", text)):
                        record(x, c, m)
                    elif not suffix and (m := re.search(r"(?:^|\s)(\d+/\d+)\s*$", text)):
                        record(x, c, m)
                    elif not suffix and text.strip().isdigit():
                        record(x, c)
    return results


def _printed_id_columns(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind amount columns by printed IDs even when a row span shifts the column index."""
    results = _bracketed_amounts(ref, out)
    if not out.grids:
        return results
    labels: dict[str, list[tuple[int, str]]] = {}
    sections: dict[tuple[str, ...], set[str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{3}) (.+)", _rule_path(it)):
            labels.setdefault(m[1], []).append((x, m[2]))
            if m[2].startswith("— "):
                sections.setdefault(tuple(word_keys(m[2][2:])), set()).add(m[1])
    if len(labels) < 3:
        return results
    codes = {code: items[0] for code, items in labels.items() if len(items) == 1}
    titles: dict[tuple[str, ...], list[int]] = {}
    if sections:
        for i in range(len(out.cells)):
            words = _cell_keys(out, i)
            title = tuple(words[1:] if words and _isdigits(words[0]) else words)
            if title in sections:
                titles.setdefault(title, []).append(i)
    active: set[str] = set()
    targets: dict[str, list[int]] = {}
    for grid in out.grids:
        found: list[tuple[str, int]] = []
        for row in grid:
            if len(row) < 3 or -1 in row:
                continue
            row = [ci for ci in row if not out.cells[ci].rowspanned]
            if len(row) < 3:
                continue
            # A continuation grid can omit the column headings. Require
            # complete alternating pairs belonging to a single printed section.
            if len(row) >= 6 and not out.cells[row[0]].text.strip():
                row = row[1:]
            if len(row) >= 5 and len(row) % 2 and _cell_keys(out, row[0]):
                ids = [out.cells[ci].text.strip() for ci in row[1::2]]
                if all(code in codes for code in ids) and not any(_merged_cell(out, ci) for ci in row[1:]):
                    title = tuple(word_keys(codes[ids[0]][1].removeprefix("— ")))
                    heads = titles.get(title, [])
                    if len(heads) == 1 and heads[0] < row[0] and set(ids) <= sections[title]:
                        found.extend(zip(ids, row[2::2], strict=True))
                        continue
            # A single pair ends the row. Its caption must agree with the
            # rule independently of the trailing parenthesized instructions.
            code = out.cells[row[-2]].text.strip()
            if code not in codes or _merged_cell(out, row[-2]) or _merged_cell(out, row[-1]):
                continue
            label = codes[code][1]
            if label.startswith("— "):
                continue
            title_words = word_keys(re.split(r"[\[(]", label, maxsplit=1)[0])
            caption = word_keys(re.split(r"[\[(]", out.cells[row[-3]].text, maxsplit=1)[0])
            # A one-word subtotal may rely on the parenthesized range
            # for its identity. Require that entire range in this case.
            if len(title_words) == 1 and len(word_keys(label)) >= 3:
                title_words = word_keys(label)
                caption = _cell_keys(out, row[-3])
            if len(title_words) >= 2 and title_words == caption and any(k.isalpha() for k in title_words):
                found.append((code, row[-1]))
        if len({code for code, _ in found}) >= 3:
            active.update(code for code, _ in found)
        for code, ci in found:
            targets.setdefault(code, []).append(ci)
    # A shorter copy of an otherwise valid grid may repeat one amount.
    for code in active:
        # A printed peer is a stronger boundary than the alternating
        # grid shape. All occurrences have already been checked above.
        if codes[code][0] in results:
            continue
        candidates = targets[code]
        ci = candidates[0]
        results[codes[code][0]] = (
            Reading(_cell_tokens(out, ci), _strip(out.cells[ci].text)) if len(candidates) == 1 else None
        )
    return results


def _cjk_row_values(out: Out, number: str, title: str) -> list[Cell]:
    """Match a caption, its printed row number and the adjacent value."""

    def compact(text: str) -> str:
        return "".join(unicodedata.normalize("NFKC", text).split())

    # Section ordinals and trailing instructions are optional in rule labels.
    label = re.compile(
        r"(?:[一二三四五六七八九十]+、)?" + re.escape(compact(title)) + r"(?:\(.*\)|\[.*\])?(?:\[_{2,}\])?"
    )
    values = []
    for grid in out.grids:
        for row in grid:
            if len(row) < 2 or min(row) < 0 or any(out.cells[ci].rowspanned for ci in row):
                continue
            # A wide caption can span columns or leave padding before the
            # number. The number and amount must own separate unmerged cells.
            caption = out.cells[row[0]].text
            if len(row) == 2:
                caption, sep, code = caption.rstrip().rpartition(" ")
                if not sep or code != number:
                    continue
                pos = 1
            else:
                pos = next((i + 1 for i in range(1, len(row)) if out.cells[row[i]].text.strip()), len(row))
                if pos >= len(row) or out.cells[row[pos - 1]].text.strip() != number or _merged_cell(out, row[pos - 1]):
                    continue
                if any(out.cells[ci].text.strip() for ci in row[pos + 1 :]):
                    continue
            if not _merged_cell(out, row[pos]) and label.fullmatch(compact(caption)):
                values.append(out.cells[row[pos]])

    # Flattened rows keep all three components on consecutive nonempty lines.
    lines = [c for c in out.cells if c.text.strip()]
    for i, c in enumerate(lines[1:-1], 1):
        if c.table >= 0 or c.text.strip() != number:
            continue
        before, after = lines[i - 1], lines[i + 1]
        # A final bare number can be a page footer under an empty grid.
        if i + 2 == len(lines) and after.text.strip().isdigit():
            continue
        if (
            before.table < 0
            and after.table < 0
            and label.fullmatch(compact(before.text))
            and re.fullmatch(r"[-+]?\d[\d,.]*|\[_{2,}\]", after.text.strip())
        ):
            values.append(after)
    return values


def _repeated_row_ids(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered register may repeat each row ID inside two or more entry cells."""
    if not out.grids:
        return {}
    fields: dict[tuple[int, tuple[str, ...]], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([1-9]\d?) — ([^—]+)", it.label):
            fields.setdefault((int(m[1]), tuple(word_keys(m[2]))), []).append(x)
    results: dict[int, Reading | None] = {}
    for grid in out.grids:
        if len(grid) < 3 or len(grid[0]) < 2 or -1 in grid[0]:
            continue
        titles = [tuple(_cell_keys(out, ci)) for ci in grid[0]]
        if not all(titles) or len(set(titles)) != len(titles):
            continue
        records = [[fields.get((i, title), []) for title in titles] for i in range(1, len(grid))]
        if any(len(xs) != 1 for row in records for xs in row):
            continue
        if any(len(row) != len(titles) or any(ci < 0 or _merged_cell(out, ci) for ci in row) for row in grid):
            continue
        guides: dict[int, str] = {}
        for i, row in enumerate(grid[1:], 1):
            for ci in row:
                if m := re.fullmatch(rf"\s*{i}\s+\[_{{2,}}\]\s*(.*?)\s*", out.cells[ci].text):
                    if not m[1] or sorted(_date_unit(w) for w in m[1].split()) == ["d", "m", "y"]:
                        guides[ci] = m[1]
        # An intact row identifies the columns that repeat its printed ID
        # and the optional date guide following each answer.
        layouts = {tuple((j, guides[ci]) for j, ci in enumerate(row) if ci in guides) for row in grid[1:]}
        layouts = {layout for layout in layouts if len(layout) >= 2}
        if not layouts:
            continue
        for i, (row, record) in enumerate(zip(grid[1:], records, strict=True), 1):
            valid = sum(ci in guides for ci in row) >= 2
            entries: dict[int, Reading] = {}
            if not valid and len(layouts) == 1:
                for j, guide in next(iter(layouts)):
                    ci = row[j]
                    if ci in guides:
                        if guides[ci] != guide:
                            break
                        continue
                    cell = out.cells[ci]
                    suffix = rf"\s+{re.escape(guide)}" if guide else ""
                    m = re.fullmatch(rf"\s*{i}\s+(\S.*?){suffix}\s*", cell.text)
                    if not m or _BLANK_MARK.search(m[1]):
                        break
                    tokens = [t for t in _cell_tokens(out, ci) if m.start(1) <= out.toks[t].start < m.end(1)]
                    if not tokens or any(out.toks[t].box for t in tokens):
                        break
                    entries[ci] = Reading(tokens, m[1])
                else:
                    valid = True
            for ci, (x,) in zip(row, record, strict=True):
                rd = Reading([], "") if ci in guides else entries.get(ci) or _line_reading(out, out.cells[ci], 0)
                results[x] = rd if valid and x not in results else None
    return results


def _section_form_slots(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve short captions under numbered headings with a second, local field ID.

    A row needs its own explicit answer boundary: a date mask, a printed
    cents suffix, an arrow or a blank. Match all caption words in order
    within that section, and refuse collisions between candidate rules.
    """
    fields: dict[str, dict[int, list[str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d{1,2}) ([^—]+)", it.label):
            fields.setdefault(m[1], {})[x] = word_keys(m[2])
    if not fields:
        return {}
    section = ""
    title: list[str] = []
    subheading: list[str] = []
    paper = ""
    seen: Counter[str] = Counter()
    hits: dict[int, list[Reading]] = {}
    codes: Counter[tuple[str, str]] = Counter()
    owners: dict[int, tuple[str, str]] = {}
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            header = re.match(r"#+\s+(\d{2})\s+(.+)", c.text) if c.table < 0 else None
            section = header[1] if header else ""
            acronym = re.match(r"([A-Z]{2,6})\s+\(.+\)", header[2]) if header else None
            title = word_keys(acronym[1]) if acronym else []
            subheading = []
            seen[section] += 1
            continue
        if c.text.startswith("**") and c.text.endswith("**"):
            subheading = word_keys(c.text)
            continue
        if any(out.toks[j].box for j in range(c.first, c.last + 1)):
            continue
        slot = re.search(
            r"\s(\d{1,2})\s+(?:\((\w+ \w+ \w+)\):?\s+)?"
            r"(\[_{2,}\]|[-+−]?\d+(?: +\d+){0,4})(\s+[,\.]00\s*€)?\s*$",
            c.text,
        )
        if not slot:
            continue
        code, mask, answer, cents = slot.groups()
        if mask and sorted(_date_unit(w) for w in mask.split()) != ["d", "m", "y"]:
            continue
        owner = section, code
        codes[owner] += 1
        prefix = c.text[: slot.start()]
        keys = word_keys(prefix)
        choices: set[int] = set()
        if mask:
            choices.update(x for x, label in fields.get(code, {}).items() if label == keys)
        if len(fields.get(section, {})) >= 2:
            if not paper:
                paper = " " + " \n ".join(" ".join(word_keys(line)) for line in ref.page_text.splitlines()) + " "
            for x, label in fields[section].items():
                if not label:
                    continue
                if mask or cents:
                    words = iter(keys)
                    if len(label) < 2 or not all(word in words for word in label):
                        continue
                    # A short title can also prefix a longer row. When the
                    # printed form identifies a unique caption and code,
                    # that other row cannot substitute for a missing answer.
                    if cents and len(label) == 2:
                        pattern = rf" ({label[0]}(?: [^\W\d_]+){{0,3}} {label[1]}) ([1-9]\d?) "
                        printed = re.findall(pattern, paper)
                        if len(printed) == 1:
                            caption, number = printed[0]
                            printed_title = re.sub(r"\s*\([^()]+\)[.\s]*$", "", prefix)
                            if number != code or word_keys(printed_title) != caption.split():
                                hits.setdefault(x, [])
                                continue
                    choices.add(x)
                elif answer.startswith("[") and (keys == label or (len(label) >= 3 and keys[-len(label) :] == label)):
                    choices.add(x)
                elif answer.startswith("[") and subheading and label == [*keys, subheading[-1]]:
                    choices.add(x)
                elif prefix.rstrip().endswith("→") and label == title:
                    choices.add(x)
                elif len(label) == 1 and _date_unit(label[0]) == "y" and len(answer) == 4 and answer.isdigit():
                    if label[0] in keys[-2:] and " " + " ".join([*keys[-4:], code]) + " " in paper:
                        choices.add(x)
        if len(choices) == 1:
            x = choices.pop()
            tokens = [j for j in range(c.first, c.last + 1) if slot.start(3) <= out.toks[j].start < slot.end(3)]
            hits.setdefault(x, []).append(Reading(tokens, answer))
            owners[x] = owner
    return {
        x: rows[0]
        if len(rows) == 1 and codes[owners[x]] == 1 and (not owners[x][0] or seen[owners[x][0]] == 1)
        else None
        for x, rows in hits.items()
    }


def _record_header_matches(caption: str, upper: list[str], lower: list[str]) -> bool:
    """Check a full column path, allowing an abbreviated parent above a subcolumn."""
    if lower:
        title, _, sub = caption.partition(" — ")
        keys = word_keys(title)
        return len(keys) >= 2 and upper[: len(keys)] == keys and lower == word_keys(sub)
    if word_keys(caption) == upper:
        return True
    # A conditional question can end in the field title followed by the date mask.
    date = word_keys(re.sub(r" \(if [^()]+\)$", "", caption, flags=re.I))
    return len(date) >= 4 and upper[-3:] == ["yyyy", "mm", "dd"] and upper[:-3][-len(date) :] == date


def _record_grid_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind 'A) Guest 1 — Name' to a labelled row or a number printed in its first field."""
    groups: dict[tuple[str, str], dict[int, list[tuple[int, str]]]] = {}
    if not out.grids:
        return {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(
            r"(?:[A-Z]\d+ )?([A-Z]\)|\d+\.|[A-Z]\d+) (\w+|table row) ([1-9]\d?) — (.+)", _rule_path(it)
        ):
            groups.setdefault((m[1], m[2]), {}).setdefault(int(m[3]), []).append((x, m[4]))
    result: dict[int, Reading | None] = {}
    marker = re.compile(r"^[* ]*([A-Z]\)|\d+\.|[A-Z]\d+)(?=[* ]|$)")
    for (section, owner), fields in groups.items():
        if len(fields) < 2 or set(fields) != set(range(1, len(fields) + 1)):
            continue
        for grid in out.grids:
            depth = len(grid) - len(fields)
            if depth not in (1, 2) or not grid[0] or any(len(row) != len(grid[0]) or -1 in row for row in grid):
                continue
            head = grid[0]
            # Require the local printed question. A page may start midway
            # through a longer section named in the reference.
            label = ""
            for c in reversed(out.cells[: head[0]]):
                if c.table >= 0 or c.text.startswith("#"):
                    break
                if found := marker.match(c.text):
                    label = found[1]
                    break
            if label != section:
                continue
            # The first column can be a dedicated stub or start with "1. Name".
            # A two-tier heading shares its upper title across subcolumns.
            separate = int(not _cell_keys(out, head[0]))
            headers = []
            upper: list[str] = []
            for j, ci in enumerate(head):
                if not out.cells[ci].colspanned:
                    upper = _cell_keys(out, ci)
                lower = _cell_keys(out, grid[1][j]) if depth == 2 else []
                headers.append((upper, lower))
            slots: dict[int, Reading] = {}
            for n, row in enumerate(grid[depth:], 1):
                if any(_merged_cell(out, i) for i in row):
                    break
                first = out.cells[row[0]]
                offset = 0
                if separate:
                    if word_keys(first.text) != word_keys(f"{owner} {n}"):
                        break
                else:
                    stub = re.match(rf"\s*{n}[.)]\s+", first.text)
                    if not stub or not first.text[stub.end() :].strip():
                        break
                    offset = stub.end()
                if len(fields[n]) < 2 or len(fields[n]) + separate > len(row):
                    break
                if any(
                    not _record_header_matches(caption, *headers[j])
                    for j, (_, caption) in enumerate(fields[n], separate)
                ):
                    break
                for j, (x, _) in enumerate(fields[n], separate):
                    slots[x] = _line_reading(out, out.cells[row[j]], offset if j == 0 else 0)
            else:
                for x, rd in slots.items():
                    result[x] = rd if x not in result else None
    return result


def _record_line_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read '4. Name' under a standalone 4. heading, or numbered slots sharing a caption."""
    groups: dict[str, dict[tuple[str, ...], list[tuple[int, int]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+)\. ([^—]+?)(?: \((\d+)\))?", _rule_path(it)):
            groups.setdefault(m[1], {}).setdefault(tuple(word_keys(m[2])), []).append((int(m[3] or 0), x))
    if not groups:
        return {}
    section = ""
    sections: Counter[str] = Counter()
    result: dict[int, Reading | None] = {}
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            section = ""
            continue
        if m := re.match(r"^\*\*(\d+)\.\*\*(?:\s|$)", c.text):
            section = m[1]
            sections[section] += 1
            continue
        if section not in groups or ":" not in c.text:
            continue
        label, _, tail = c.text.partition(":")
        fields = groups[section].get(tuple(word_keys(label)))
        if not fields or not tail.strip():
            continue
        n = len(fields)
        if n == 1:
            if fields[0][0] or len(groups[section]) < 2:
                continue
            first = _line_reading(out, c, len(label) + 1)
        else:
            if [i for i, _ in fields] != list(range(1, n + 1)):
                continue
            # Permit one free-text answer before the remaining explicit
            # blank slots. Two adjacent unmarked answers are ambiguous.
            parts = re.fullmatch(rf"\s*(\[_{{2,}}\]|[^\[\]]+?)(?:\s+\[_{{2,}}\]){{{n - 1}}}\s*", tail)
            if not parts:
                continue
            first = Reading(list(range(c.first + len(word_keys(label)), c.last + 1)), parts[1])
        for i, (_, x) in enumerate(fields):
            result[x] = (first if i == 0 else Reading([], "")) if x not in result else None
    for num, count in sections.items():
        if count > 1:
            for entries in groups.get(num, {}).values():
                result.update((x, None) for _, x in entries if x in result)
    return result


def _continuation_areas(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """One response starts on a separate line and continues in a multiline field."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items[1:], 1):
        m = re.fullmatch(r"(.+) \(lines 2[–-]([3-9]|[1-9]\d)\)", it.label)
        if not m or ref.items[x - 1].label != m[1]:
            continue
        if any(
            a.kind != "text" or a.table >= 0 or a.ctx or a.location or a.indexed_cell for a in ref.items[x - 1 : x + 1]
        ):
            continue
        title = word_keys(m[1])
        starts = [
            i
            for i, c in enumerate(out.cells)
            if c.table < 0 and word_keys(c.text) == title and not _BLANK_MARK.search(c.text)
        ]
        if len(title) < 3 or not starts or sum(word_keys(a.label) == title for a in ref.items) != 1:
            continue
        if len(starts) > 1:
            result[x - 1] = result[x] = None
            continue
        rows = [c for c in out.cells[starts[0] + 1 :] if c.table >= 0 or c.text.strip()]
        if not rows:
            continue
        # A summary table can repeat the title without its letter or number.
        # Its sole entered value belongs to the first line only.
        if rows[0].table >= 0:
            grid = out.grids[rows[0].table]
            if len(grid) != 2 or any(len(row) != 2 or any(j < 0 or _merged_cell(out, j) for j in row) for row in grid):
                continue
            head, (caption, answer) = grid
            stub = _cell_keys(out, caption)
            if stub != title and not (len(title[0]) == 1 and stub == title[1:]):
                continue
            if all(_cell_keys(out, j) for j in head) and not any(
                t.box for t in out.toks[rows[0].first : rows[3].last + 1]
            ):
                result[x - 1] = _line_reading(out, out.cells[answer], 0)
                result[x] = None
            continue
        # Every printed continuation line must be explicitly empty, up to
        # the next caption or end of the page.
        count = int(m[2])
        if len(rows) < count or rows[0].last < rows[0].first:
            continue
        if len(rows) > count:
            boundary = word_keys(rows[count].text)
            if boundary and boundary[0].isdigit():
                boundary = boundary[1:]
            caption_keys = word_keys(ref.items[x + 1].label) if x + 1 < len(ref.items) else []
            if not caption_keys or boundary[: len(caption_keys)] != caption_keys:
                continue
        if all(c.table < 0 and re.fullmatch(r"\s*\[_{2,}\]\s*", c.text) for c in rows[1:count]):
            result[x] = Reading([], "")
    return result


def _continuation_sizes(values: list[str], rows: list[Reading]) -> list[int]:
    """Recover lost breaks only at complete parts of an already bounded response."""
    sizes = [len(word_keys(value)) for value in values]
    if not all(sizes):
        return []
    actual = " ".join(row.text for row in rows).casefold()
    expected = [value.casefold() for value in values]
    count = sum(len(row.toks) for row in rows)
    # A consistent delimiter preserves the individual positions even
    # when one value is wrong or two values exchange places.
    if len(rows) == 1:
        for sep in (", ", " / "):
            parts = actual.split(sep)
            if len(parts) == len(values) and all(p.strip() and all(w.isalnum() for w in p.split()) for p in parts):
                sizes = [len(word_keys(p)) for p in parts]
                return sizes if sum(sizes) == count else []
    if actual not in (sep.join(expected) for sep in (" ", ", ", " / ")):
        # Recover an error only in plain text. A misplaced separator
        # or conflicting blank cannot disappear during tokenization.
        if not all(word.isalnum() for word in actual.split()) or "".join(actual.split()) == "".join(
            "".join(expected).split()
        ):
            return []

        # If every other line survives verbatim at the two ends, the
        # remaining text belongs to the single unresolved line. Overlap
        # or more than one unknown boundary makes the split ambiguous.
        def edge(text: str, parts: list[str]) -> int:
            for j, part in enumerate(parts):
                if not (text + " ").startswith(part + " "):
                    return j
                text = text[len(part) + 1 :]
            return len(parts)

        left = edge(actual, expected)
        right = edge(actual[::-1], [part[::-1] for part in reversed(expected)])
        if left + right != len(values) - 1:
            return []
        sizes[left] += count - sum(sizes)
        if sizes[left] < 0:
            return []
    # Some, but not all, breaks were lost. A visible break inside a
    # component still conflicts with its physical slot.
    ends = {sum(sizes[:j]) for j in range(1, len(sizes))}
    seen = 0
    for row in rows[:-1]:
        seen += len(row.toks)
        if seen not in ends:
            return []
    return sizes if sum(sizes) == count else []


def _joined_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Accept an entire ruled entry under one printed caption when line breaks disappear."""
    groups: dict[tuple[str, str, str], list[tuple[int, int, int]]] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind == "text" and loc and loc.line_of and loc.until:
            group = loc.line_of, loc.anchor, loc.until
            groups.setdefault(group, []).append((x, loc.body_row, loc.body_rows))
    result: dict[int, Reading | None] = {}
    for (caption, owner, until), lines in groups.items():
        size = len(lines)
        physical = lines[0][2]
        if (
            size < 2
            or size > physical
            or any((j, physical) != (row, rows) for j, (_, row, rows) in enumerate(lines, 1))
        ):
            continue
        members = [x for x, _, _ in lines]
        if members != [x for x in range(members[0], members[-1] + 1) if ref.items[x].kind != "anchor"]:
            continue
        # A repeated prompt needs a unique owner heading. Only an
        # adjacent printed caption can end the entry.
        start, stop = word_keys(caption), word_keys(until)
        labels = [ref.items[x].label.rsplit(" — ", 1)[-1].partition(" (")[0] for x in members]
        if not start or not stop or any(word_keys(label) != start for label in labels):
            continue
        lo, hi = 0, len(out.cells)
        if owner:
            names = (word_keys(owner), word_keys(re.sub(r"^Section \d+ ", "", owner)))
            heads = [i for i, c in enumerate(out.cells) if c.table < 0 and c.text.startswith("#")]
            anchors = [i for i in heads if _cell_keys(out, i) in names]
            if len(anchors) != 1:
                continue
            lo = anchors[0] + 1
            hi = next((i for i in heads if i >= lo), hi)
        hits = [i for i in range(lo, hi) if _cell_keys(out, i)[: len(start)] == start]
        if len(hits) != 1:
            continue
        i = hits[0]
        cell = out.cells[i]
        offset = cell.first + len(start)
        if cell.table >= 0 or any(t.box for t in out.toks[cell.first : offset]):
            continue
        first = cell.text[out.toks[offset - 1].end :].lstrip(" :*").rstrip("* ")
        responses = [Reading(list(range(offset, cell.last + 1)), first)] if first else []
        end = _next_cell(out, i)
        blank_area = size < physical and all(
            (loc := ref.items[x].location) and loc.blank_tail == physical for x in members
        )
        while 0 <= end < hi and _cell_keys(out, end)[: len(stop)] != stop and (blank_area or len(responses) < size):
            responses.append(_line_reading(out, out.cells[end], 0))
            end = _next_cell(out, end)
        if not 0 <= end < hi or _cell_keys(out, end)[: len(stop)] != stop:
            continue
        # An entirely blank section can have extra ruled space after
        # its last annotated input. Any writing there contradicts that
        # blank, without displacing earlier answers or adding a new field.
        if size < physical:
            if not blank_area:
                continue
            slots: list[Reading] = []
            for rd in responses:
                if rd.toks:
                    slots.append(rd)
                elif _BLANK_MARK.search(rd.text) and not _BLANK_MARK.sub("", rd.text).strip(" -*:`"):
                    slots.extend(Reading([], "") for _ in _BLANK_MARK.findall(rd.text))
            if not slots:
                continue
            for j, x in enumerate(members):
                result[x] = slots[j] if j < len(slots) else None
            if len(slots) > size:
                result[members[-1]] = next((rd for rd in slots[size - 1 :] if rd.toks), slots[size - 1])
            continue
        # A complete run of physical rows binds each answer independently,
        # even if it is blank, wrong or moved from the neighbouring row.
        if len(responses) == size:
            result.update(zip(members, responses, strict=True))
            continue
        values = [ref.items[x].value or "" for x in members]
        sizes = _continuation_sizes(values, responses)
        if not sizes:
            continue
        for x, length in zip(members, sizes, strict=True):
            tokens = list(range(offset, offset + length))
            result[x] = Reading(tokens, _span_text(out, tokens))
            offset += length
    return result


def _continuation_blanks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A printed prompt can own consecutive answer lines labelled (line 2), (line 3), ..."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(?:\d+\. )?(.+) \(line (\d{1,2})\)", _rule_path(it)):
            groups.setdefault(m[1], []).append((int(m[2]), x))
        elif (
            x
            and (suffix := re.fullmatch(r"(.+) \(\w+\)", _rule_path(it)))
            and _rule_path(ref.items[x - 1]) == suffix[1]
        ):
            groups.setdefault(suffix[1], []).append((2, x))
    result: dict[int, Reading | None] = {}
    for label, lines in groups.items():
        first = lines[0][1] - 1
        if first < 0 or ref.items[first].kind != "text" or lines != [(n + 2, first + n + 1) for n in range(len(lines))]:
            continue
        title = word_keys(_rule_path(ref.items[first]))
        # A single explicit trailing slot can follow the entered first
        # line on the same line. Require the next caption as a boundary.
        if len(lines) == 1 and first + 2 < len(ref.items) and word_keys(label.rsplit(" — ", 1)[-1]) == title:
            starts = [
                i for i, c in enumerate(out.cells) if c.table < 0 and word_keys(c.text.partition(":")[0]) == title
            ]
            if len(starts) == 1:
                i = starts[0]
                tail = out.cells[i].text.partition(":")[2]
                j = _next_cell(out, i)
                if (
                    j >= 0
                    and word_keys(out.cells[j].text.partition(":")[0]) == word_keys(ref.items[first + 2].label)
                    and word_keys(tail)
                    and re.fullmatch(r"[^:\[\]]+\s\[_{2,}\]\s*", tail)
                ):
                    result[first + 1] = Reading([], "")
                    continue
        # The continuation labels often omit instructions inside the full prompt.
        words = iter(title)
        words_to_match = word_keys(label)
        if not words_to_match or not all(word in words for word in words_to_match):
            continue
        # A two-line response can share a caption with its first answer.
        # The next option mark closes this block. A filled first line must
        # not invalidate a separate explicit blank on the second line.
        if title == words_to_match and len(title) >= 3 and len(lines) == 1:
            candidates = [
                i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i)[: len(title)] == title
            ]
            if len(candidates) == 1:
                [i] = candidates
                j = _next_cell(out, i)
                k = _next_cell(out, j) if j >= 0 else -1
                if (
                    k >= 0
                    and len(_cell_keys(out, i)) > len(title)
                    and re.fullmatch(r"\s*\[_{2,}\]\s*", out.cells[j].text)
                ):
                    boundary = out.cells[k]
                    if re.match(r"^#+ +[^\W\d_]", boundary.text) or any(
                        t.box for t in out.toks[boundary.first : min(boundary.first + 2, boundary.last + 1)]
                    ):
                        result[lines[0][1]] = Reading([], "")
                        continue
        starts = [i for i, c in enumerate(out.cells) if c.table < 0 and word_keys(c.text.partition(":")[0]) == title]
        if len(starts) != 1:
            continue
        i = starts[0]
        tail = out.cells[i].text.partition(":")[2].strip("* ")
        if (
            title == words_to_match
            and len(lines) == 1
            and re.fullmatch(r"[^\[\]:]+?\s+\[_{2,}\]", tail)
            and word_keys(tail)
        ):
            result[lines[0][1]] = Reading([], "")
            continue
        if len(words_to_match) < 3:
            continue
        if ":" not in out.cells[i].text and not re.search(r"\[_{2,}\]\s*$", out.cells[i].text):
            # A standalone title can introduce a written first row and
            # one or more blank lines in separate Markdown paragraphs.
            answers = []
            for row in out.cells[i + 1 :]:
                if row.table >= 0 or ":" in row.text or row.text.startswith(("#", "**")):
                    break
                if row.text.strip():
                    answers.append(row)
                if len(answers) == len(lines) + 1:
                    break
            if (
                len(answers) == len(lines) + 1
                and answers[0].last >= answers[0].first
                and all(re.fullmatch(r"\s*\[_{2,}\]\s*", row.text) for row in answers[1:])
            ):
                for (_, x), row in zip(lines, answers[1:], strict=True):
                    result[x] = _line_reading(out, row, 0)
            continue
        text = out.cells[i].text
        rows = out.cells[i + 1 : i + 1 + len(lines)]
        # A first answer after the colon leaves the following lines
        # empty only when each has its own explicit marker.
        if not (
            re.fullmatch(r"\s*\[_{2,}\]\s*", text.partition(":")[2])
            or (":" not in text and text.count("[") == 1 and re.search(r"\[_{2,}\]\s*$", text))
            or (
                word_keys(tail)
                and re.fullmatch(r"[^:\[\]]+", tail)
                and all(re.fullmatch(r"\s*\[_{2,}\]\s*", row.text) for row in rows)
            )
        ):
            continue
        if len(rows) != len(lines) or any(row.table >= 0 or not row.text.strip() or ":" in row.text for row in rows):
            continue
        stop = i + 1 + len(lines)
        if (
            stop < len(out.cells)
            and out.cells[stop].text.strip()
            and not any(t.box for t in out.toks[out.cells[stop].first : out.cells[stop].first + 2])
        ):
            continue
        if all(not any(t.box for t in out.toks[row.first : row.last + 1]) for row in rows):
            for (_, x), row in zip(lines, rows, strict=True):
                result[x] = _line_reading(out, row, 0)
    return result


def _inline_continuations(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind numbered lines to a complete run of placeholders after their common caption."""
    groups: dict[tuple[str, ...], dict[tuple[str, ...], list[tuple[int, int]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell or not it.ctx:
            continue
        if m := re.fullmatch(r"(.+) \(line (\d+)\)", it.label):
            groups.setdefault(tuple(word_keys(m[1])), {}).setdefault(tuple(word_keys(it.ctx)), []).append(
                (int(m[2]), x)
            )
    result: dict[int, Reading | None] = {}
    for label, owners in groups.items():
        if not label or any(
            len(fields) < 2 or [j for j, _ in fields] != list(range(1, len(fields) + 1)) for fields in owners.values()
        ):
            continue
        hits: dict[tuple[str, ...], list[Cell]] = {}
        owner: tuple[str, ...] = ()
        for c in out.cells:
            if c.table >= 0:
                owner = ()
                continue
            head, colon, _ = c.text.partition(":")
            if colon and tuple(word_keys(head)) == label:
                hits.setdefault(owner, []).append(c)
                continue
            if (title := tuple(word_keys(c.text))) in owners or c.text.startswith("#"):
                owner = title
        if not any(re.search(r"\[_{2,}\]", c.text) for rows in hits.values() for c in rows):
            continue
        for title, fields in owners.items():
            rows = hits.get(title, [])
            result.update({x: None for _, x in fields})
            if len(rows) != 1:
                continue
            c = rows[0]
            start = c.text.index(":") + 1
            slots = list(re.compile(r"[^*\s]+").finditer(c.text, start))
            if len(slots) != len(fields) or not any(re.fullmatch(r"\[_{2,}\]", slot[0]) for slot in slots):
                continue
            for (_, x), slot in zip(fields, slots, strict=True):
                ts = [t for t in range(c.first, c.last + 1) if slot.start() <= out.toks[t].start < slot.end()]
                result[x] = None if any(out.toks[t].box for t in ts) else Reading(ts, slot[0])
    return result


def _numbered_owner_column(
    ref: Reference, out: Out, c: Cell, fields: list[tuple[int, list[str]]]
) -> dict[int, Reading | None]:
    """A numbered record in the first column can wrap into consecutive rows."""
    grid = out.grids[c.table]
    if c.col or not c.row or not grid[0] or grid[0][0] < 0 or _cell_keys(out, grid[0][0]):
        return {}
    boundary = next((j for j, ci in enumerate(grid[0]) if ci >= 0 and _cell_keys(out, ci)), 0)
    if not boundary or len(fields) < 3 or any(ci < 0 or out.cells[ci].colspanned for ci in grid[0][:boundary]):
        return {}
    # Only a separate, named signature column closes the record. A
    # generic answer column could otherwise absorb a blank field's value.
    header = _cell_keys(out, grid[0][boundary])
    if not any(it.kind == "sig" and word_keys(it.label)[-len(header) - 1 : -1] == header for it in ref.items):
        return {}
    # Use the complete literal captions to split a line break dropped
    # between a name and a printed identifier, even inside a word token.
    spans: list[tuple[Cell, int, int]] = []
    for x, _ in fields:
        title = _rule_path(ref.items[x]).partition(") ")[2]
        if not title:
            return {}
        if title not in c.text:
            if c.row + 1 >= len(grid) or not grid[c.row + 1] or grid[c.row + 1][0] < 0:
                return {}
            c = out.cells[grid[c.row + 1][0]]
            if not c.text.lstrip().startswith(title):
                return {}
        a = c.text.find(title)
        if c.text.count(title) != 1 or (spans and c is spans[-1][0] and a < spans[-1][2]):
            return {}
        if a and c.text[a - 1].isalnum() and not re.match(r"[A-Z]{2,}\s+\w+", title):
            return {}
        stop = a + len(title)
        if title[-1].isalnum() and stop < len(c.text) and c.text[stop].isalnum():
            return {}
        spans.append((c, a, stop))
    result: dict[int, Reading | None] = {}
    for j, (x, _) in enumerate(fields):
        c, _, start = spans[j]
        end = spans[j + 1][1] if j + 1 < len(spans) and spans[j + 1][0] is c else len(c.text)
        if any(out.toks[t].box for t in range(c.first, c.last + 1)):
            return {}
        text = c.text[start:end].strip()
        tokens = [t for t in range(c.first, c.last + 1) if start <= out.toks[t].start < end]
        # An answer in a separate column cannot be divided between
        # several captions. Leave the entire ambiguous row unresolved.
        row = grid[c.row]
        if any(
            ci < 0
            or (
                out.cells[ci].text.strip()
                and not (boundary > 2 and k == boundary - 1 and re.fullmatch(r"\(\d\)", out.cells[ci].text.strip()))
            )
            for k, ci in enumerate(row[1:boundary], 1)
        ):
            result[x] = None
            continue
        if (
            c.row + 1 < len(grid)
            and grid[c.row + 1]
            and grid[c.row + 1][0] >= 0
            and out.cells[grid[c.row + 1][0]].rowspanned
        ):
            side = [ci for ci in grid[c.row + 1][1:boundary] if ci >= 0 and out.cells[ci].text.strip()]
            if side:
                result[x] = None
                if len(side) == 1 and not text and sum(z[0] is c for z in spans) == 1:
                    extra = out.cells[side[0]]
                    result[x] = Reading(list(range(extra.first, extra.last + 1)), extra.text.strip())
                continue
        result[x] = Reading(tokens, text, token_fragment=bool(tokens and out.toks[tokens[-1]].end > end))
    return result


def _numbered_cell_fields(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Keep caption sequences under 'Owner(1)', 'Owner(2)', ... inside their respective cells."""
    groups: dict[tuple[str, ...], list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([^()—]+\(\d{1,2}\)) ([^—]+)", _rule_path(it)):
            groups.setdefault(tuple(word_keys(m[1])), []).append((x, word_keys(m[2])))
    result: dict[int, Reading | None] = {}
    if len(groups) < 2:
        return result
    for owner, fields in groups.items():
        if len(fields) < 2 or any(not name for _, name in fields):
            continue
        matches = [
            (c, _cell_keys(out, ci))
            for ci, c in enumerate(out.cells)
            if c.table >= 0 and tuple(_cell_keys(out, ci)[: len(owner)]) == owner
        ]
        if not matches:
            continue
        c, keys = matches[0]
        if keys[len(owner) : len(owner) + len(fields[0][1])] != fields[0][1]:
            continue
        result.update({x: None for x, _ in fields})
        if len(matches) != 1 or len(keys) != c.last - c.first + 1:
            continue
        if record := _numbered_owner_column(ref, out, c, fields):
            result.update(record)
            continue
        starts = []
        for _, name in fields:
            hits = [i for i in range(len(owner), len(keys)) if keys[i : i + len(name)] == name]
            if len(hits) != 1:
                break
            starts.append(hits[0])
        if len(starts) != len(fields) or starts != sorted(set(starts)):
            continue
        starts.append(len(keys))
        for j, (x, name) in enumerate(fields):
            a, b = c.first + starts[j] + len(name), c.first + starts[j + 1]
            text = c.text[out.toks[a - 1].end : out.toks[b].start if b <= c.last else len(c.text)]
            if a < b or re.search(r"\[_{2,}\]", text):
                result[x] = Reading(list(range(a, b)), _strip(text))
    return result


def _checklist_row_inputs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """The text input before two checklist columns may span several cells."""
    result: dict[int, Reading | None] = {}
    if not out.grids and not any(":" in c.text and c.text.startswith(" ") for c in out.cells):
        return result
    key = re.compile(r"( *)[-+*] +(?:\*\*)?([^*:]+)(?:\*\*)?:")
    for x, it in enumerate(ref.items[:-2]):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        box, sibling = ref.items[x + 1 : x + 3]
        p, q = box.location, sibling.location
        if box.kind != "box" or sibling.kind != "box" or not p or not q or not p.row or not p.header:
            continue
        section, _, label = _rule_path(it).rpartition(" — ")
        caption = word_keys(p.row)
        if (
            not section
            or not caption
            or word_keys(label) != caption
            or p.header != q.header
            or not q.other_header
            or not q.row
        ):
            continue
        section = re.sub(r"^[A-Z]\d+ ", "", section)
        # Both neighboring stubs must survive. A second copy of this
        # caption could contradict an apparently empty answer.
        tokens = [t.key for t in out.toks]
        starts = [j for j in range(len(tokens)) if tokens[j : j + len(caption)] == caption]
        ci = next((out.tcell[j] for j in starts if out.cells[out.tcell[j]].table >= 0), None)
        if ci is None:
            # A nested list can present the text answer independently
            # of the mark columns. Require the exact parent and child.
            if not starts or (j := out.tcell[starts[0]]) < 1:
                continue
            parent, child = out.cells[j - 1 : j + 1]
            heading, field = key.fullmatch(parent.text), key.match(child.text)
            if (
                not heading
                or not field
                or len(field[1]) <= len(heading[1])
                or word_keys(heading[2]) != word_keys(section)
                or word_keys(field[2]) != caption
            ):
                continue
            rd = _line_reading(out, child, field.end())
            # Repeated keys are ambiguous unless adjacent copies give
            # conflicting direct answers under the same heading.
            if len(starts) > 1:
                result[x] = None
                k = out.tcell[starts[1]]
                if k == j + 1 or (k == j + 2 and out.cells[k - 1].text == parent.text):
                    copy = out.cells[k]
                    if copy.text.startswith(field[0]):
                        other = _line_reading(out, copy, field.end())
                        if word_keys(rd.text) != word_keys(other.text):
                            result[x] = Reading(rd.toks + other.toks, rd.text + " / " + other.text, contradicted=True)
                continue
            following = _next_cell(out, j)
            while following >= 0 and _BLANK_MARK.fullmatch(out.cells[following].text.strip()):
                following = _next_cell(out, following)
            if following >= 0:
                nxt = out.cells[following]
                peer = key.match(nxt.text)
                # A peer entry or a printed heading ends the answer.
                # Otherwise include a wrapped value after a blank marker.
                title = nxt.text.strip(" -*:")
                if not (
                    (peer and len(peer[1]) <= len(field[1]))
                    or (
                        nxt.text.endswith(":")
                        and title
                        and title in {line.rstrip(":") for line in ref.page_text.splitlines()}
                    )
                ):
                    values = rd.toks + _cell_tokens(out, following)
                    rd = Reading(values, _span_text(out, values))
            result[x] = rd
            continue
        cell = out.cells[ci]
        grid = out.grids[cell.table]
        if cell.col or cell.row < 2 or cell.row + 1 >= len(grid) or _cell_keys(out, ci) != caption:
            continue
        head = grid[0]
        above, row, below = grid[cell.row - 1 : cell.row + 2]
        if len(row) < 4 or any(len(h) != len(row) or -1 in h for h in (head, above, row, below)):
            continue
        if _cell_keys(out, above[0]) != word_keys(section) or any(out.cells[j].text.strip() for j in above[1:]):
            continue
        # The spanning header ends before two named mark columns.
        # A second header or prose in those columns breaks this layout.
        rival = word_keys(q.other_header)
        if (
            not all(out.cells[j].colspanned for j in head[1:-2])
            or _cell_keys(out, head[-2]) != word_keys(p.header)
            or _cell_keys(out, head[-1])[: len(rival)] != rival
        ):
            continue
        result[x] = None
        if len(starts) != 1 or _cell_keys(out, below[0]) != word_keys(q.row) or any(_merged_cell(out, j) for j in row):
            continue
        if any(
            t.key != "x" and not t.box
            for h in grid[1 : cell.row + 1]
            for j in h[-2:]
            if j >= 0
            for t in (out.toks[k] for k in _cell_tokens(out, j))
        ) or any(out.cells[j].text.strip() and out.cells[j].first != out.cells[j].last for j in row[-2:]):
            continue
        slots = [out.cells[j] for j in row[1:-2]]
        if any(
            c.image_stub or (c.first > c.last and c.text.strip() and not _BLANK_MARK.fullmatch(c.text.strip()))
            for c in slots
        ):
            continue
        values = [j for c in slots for j in range(c.first, c.last + 1)]
        if not any(out.toks[j].box for j in values):
            result[x] = Reading(values, _span_text(out, values))
    return result


def _slash_pair(
    ref: Reference, out: Out, owner: tuple[str, ...], title: list[str], rows: set[tuple[str, ...]]
) -> tuple[Reading, Reading] | None:
    """A printed slash separates two inputs within the same numbered line or table row."""
    prefix = [*owner, *title]
    printed = ref.page_text.splitlines()
    if not any(line.rstrip().endswith("/") and word_keys(line) == prefix for line in printed):
        return None
    tokens = tuple(t.key for t in out.toks)
    hits = [j for j in range(len(tokens)) if tokens[j : j + len(owner)] == owner]
    if len(hits) != 1:
        return None
    ci = out.tcell[hits[0]]
    c = out.cells[ci]
    row = out.grids[c.table][c.row] if c.table >= 0 else [ci]
    if not row or c.first != hits[0] or row[0] != ci or any(j < 0 for j in row):
        return None
    # A nested list may preserve both slots as sibling bullets instead
    # of reproducing the printed slash. Require a complete numbered row
    # and a distinct boundary after the second response.
    if (
        c.table < 0
        and (bullet := re.fullmatch(r"( *[-*+] +): *\[[^\]]+\]", c.text))
        and _cell_keys(out, ci) == list(owner)
    ):
        if ci + 2 >= len(out.cells):
            return None
        first, second_bullet = out.cells[ci + 1 : ci + 3]
        key = re.match(re.escape(bullet[1]) + r"\*\*([^*:]+)\*\*: *", first.text)
        if (
            not key
            or word_keys(key[1]) != title
            or not second_bullet.text.startswith(bullet[1])
            or not (value := second_bullet.text[len(bullet[1]) :].strip())
            or not (_BLANK_MARK.fullmatch(value) or (word_keys(value) and ":" not in value and "/" not in value))
            or not (word_keys(first.text[key.end() :]) or _BLANK_MARK.fullmatch(first.text[key.end() :].strip()))
            or any(t.box for t in out.toks[first.first : second_bullet.last + 1])
            or any(z.table >= 0 for z in out.cells[ci + 1 : ci + 4])
        ):
            return None
        if (nxt := _next_cell(out, ci + 2)) >= 0:
            boundary = _cell_keys(out, nxt)
            if tuple(boundary) not in rows and not any(word_keys(h) == boundary for h in printed if h.strip()):
                return None
        return _line_reading(out, first, key.end()), _line_reading(out, second_bullet, len(bullet[1]))
    # A detached response or repeated caption can contradict a marker.
    # Require the next numbered row or a complete printed heading.
    if c.table < 0 and (nxt := _next_cell(out, ci)) >= 0:
        keys = _cell_keys(out, nxt)
        if tuple(keys[: len(owner)]) not in rows and not any(word_keys(h) == keys for h in printed):
            return None
    text = " ".join(out.cells[j].text.strip() for j in row)
    if text.count("/") != 1:
        return None
    left, right = text.split("/")
    words = word_keys(left)
    if words[: len(prefix)] != prefix or bool(_BLANK_MARK.search(left)) != (len(words) == len(prefix)):
        return None
    # An adjacent mark belongs to another column. An empty right side,
    # including a slash followed by a lone cross, supplies no blank.
    right = re.sub(r"(?:\s+[☐☒☑]){1,2}$", "", right.rstrip()).strip()
    if _BLANK_MARK.search(right) or any(out.cells[j].text.strip().casefold() == "x" for j in row[1:]):
        right = re.sub(r"\s+[xX]$", "", right).strip()
    if _BLANK_MARK.fullmatch(right):
        second = []
    elif _BLANK_MARK.search(right) or re.search(r"[☐☒☑:]", right) or right.casefold() == "x" or not word_keys(right):
        return None
    else:
        second = word_keys(right)
    all_words = words + second
    if any(all_words[j : j + len(title)] == title for j in range(len(prefix), len(all_words))):
        return None
    end = c.first + len(all_words)
    if tokens[c.first : end] != tuple(all_words):
        return None
    if c.table >= 0 and any(_merged_cell(out, j) and out.cells[j].text.strip() for j in row):
        return None
    a = list(range(c.first + len(prefix), c.first + len(words)))
    b = list(range(c.first + len(words), end))
    return Reading(a, _span_text(out, a)), Reading(b, _span_text(out, b))


def _paired_row_captions(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two ordered responses follow the same caption in each numbered category."""
    rows: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(?:[A-Z]\d+ )?([^—]+ \d+) — (.+) \(([^()]+) ([12])\)", _rule_path(it)):
            rows.setdefault(tuple(word_keys(m[1])), {}).setdefault(m[4], []).append(x)
    results: dict[int, Reading | None] = {}
    table_titles: set[tuple[str, ...]] = set()
    if len(rows) < 2:
        return results
    for owner, slots in rows.items():
        if set(slots) != {"1", "2"} or any(len(xs) != 1 for xs in slots.values()):
            continue
        a, b = slots["1"][0], slots["2"][0]
        labels = [_rule_path(ref.items[x]).split(" — ")[-1] for x in (a, b)]
        title = word_keys(labels[0].rpartition(" (")[0])
        if labels[0][:-2] != labels[1][:-2] or len(title) < 2:
            continue
        if pair := _slash_pair(ref, out, owner, title, set(rows)):
            results[a], results[b] = pair
            continue
        hits = [ci for ci in range(len(out.cells)) if tuple(_cell_keys(out, ci)) == owner]
        if len(hits) != 1:
            continue
        ci = hits[0]
        c = out.cells[ci]
        if c.table >= 0:
            row = out.grids[c.table][c.row]
            if c.col != 0 or len(row) != 4 or any(j < 0 or _merged_cell(out, j) for j in row):
                continue
            if any(out.toks[j].box for j in range(c.first, out.cells[row[-1]].last + 1)):
                continue
            if _cell_keys(out, row[1]) != title or any(_cell_keys(out, j)[: len(title)] != title for j in row[2:]):
                continue
            table_titles.add(tuple(title))
            for x, j in zip((a, b), row[2:], strict=True):
                cell = out.cells[j]
                end = out.toks[cell.first + len(title) - 1].end
                results[x] = (
                    _line_reading(out, cell, end)
                    if cell.last >= cell.first + len(title) or _BLANK_MARK.search(cell.text[end:])
                    else None
                )
            continue
        # A standalone slash follows the first answer. A missing second
        # answer cannot be read from the next numbered category.
        body = [z for z in out.cells[ci + 1 : ci + 9] if z.text.strip()]
        if len(body) < 2 or any(
            z.table >= 0 or any(out.toks[j].box for j in range(z.first, z.last + 1)) for z in body[:2]
        ):
            continue
        keys = word_keys(body[0].text)
        if keys == title and len(body) >= 3 and re.fullmatch(r"/\s*X?", body[2].text.strip()):
            if body[2].table < 0 and body[1].last >= body[1].first and tuple(word_keys(body[1].text)) not in rows:
                results[a] = _line_reading(out, body[1], 0)
                results[b] = None
        elif keys[: len(title)] == title and len(keys) > len(title) and body[1].text.strip() == "-":
            results[a] = _line_reading(out, body[0], out.toks[body[0].first + len(title) - 1].end)
            results[b] = None
    # A longer caption after the table can end in the same words. Use its
    # own exact heading and line so the last table answer is not read twice.
    if table_titles:
        for x, it in enumerate(ref.items):
            if it.kind != "text" or it.location or it.indexed_cell or x in results:
                continue
            section_title, sep, label = re.sub(r"^[A-Z]\d+ ", "", _rule_path(it)).partition(" — ")
            keys = word_keys(label)
            if not sep or not any(len(keys) > len(t) and tuple(keys[-len(t) :]) == t for t in table_titles):
                continue
            section = word_keys(section_title)
            heads = [j for j, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, j) == section]
            if len(heads) == 1 and (j := _next_cell(out, heads[0])) >= 0 and _cell_keys(out, j)[: len(keys)] == keys:
                c = out.cells[j]
                if not any(t.box for t in out.toks[c.first : c.last + 1]):
                    end = out.toks[c.first + len(keys) - 1].end
                    if c.last >= c.first + len(keys) or _BLANK_MARK.search(c.text[end:]):
                        results[x] = _line_reading(out, c, end)
    return results


RECORDS_READERS = (
    _checklist_row_inputs,
    _paired_row_captions,
    _joined_lines,
    _inline_continuations,
    _numbered_cell_fields,
    _continuation_blanks,
    _continuation_areas,
    _section_form_slots,
    _repeated_row_ids,
    _fragmented_record_fields,
    _repeated_line_blocks,
    _numbered_cjk_readings,
    _printed_id_columns,
    _flat_lettered_rows,
    _section_code_readings,
    _numbered_section_lines,
    _margin_row_readings,
    _ordered_grid_readings,
    _paired_owner_readings,
    _record_grid_readings,
    _record_line_readings,
    _lettered_rows,
)
