"""Read the slots of sparse form rules from printed headings, field codes and row structure.

Each proposal maps reference item indices to readings or checkbox token indices.
A recognized but ambiguous field maps to None (or -1 for a mark). Unrecognized
layouts leave the ordinary caption and grid readers in charge.
"""

from __future__ import annotations

import re
from collections import Counter

from .forms_v2 import (
    _ROW_COLUMN,
    Cell,
    Out,
    Reading,
    Reference,
    Tok,
    _cell_keys,
    _cell_tokens,
    _isdigits,
    _line_reading,
    _merged_cell,
    _next_cell,
    _numbered_option_marks,
    _rating_header,
    _rule_path,
    _strip,
    word_keys,
)


def _printed_tail_readings(ref: Reference, out: Out) -> dict[int, Reading]:
    """Separate an inline printed instruction from a final blank or colon-delimited answer.

    The complete caption and instruction must occur together on the unfilled
    form. A word elsewhere on the page cannot make an entered value disappear.
    """
    if not ref.page_text:
        return {}
    titles: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        keys = word_keys(it.label)
        if keys and any(len(k) >= 3 and k.isalpha() for k in keys):
            titles.setdefault(keys[0], []).append((x, keys))
    paper = ""
    lines: str | None = None
    seen: Counter[int] = Counter()
    result = {}
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last <= c.first or out.toks[c.first].key not in titles:
            continue
        words = _cell_keys(out, ci)
        matches = [(x, len(keys)) for x, keys in titles[out.toks[c.first].key] if words[: len(keys)] == keys]
        for x, _ in matches:
            seen[x] += 1
        if len(matches) != 1 or len(words) != c.last - c.first + 1:
            continue
        x, n = matches[0]
        if len(words) <= n:
            continue
        blank = re.search(r"\[_{2,}\]\s*$", c.text)
        offset = blank.start() if blank else c.text.rfind(":") + 1
        if not offset or "[__" in c.text[:offset]:
            continue
        # Only a self-contained printed example may extend a caption
        # before a populated answer. A date mask or another prompt can
        # identify a different field with the same leading words.
        if not blank and not re.fullmatch(r"[^:;]*\([^():;]+:[^();]*\)\s*", c.text[: offset - 1]):
            continue
        head = word_keys(c.text[:offset])
        if len(head) <= n or head[:n] != words[:n]:
            continue
        if not paper:
            paper = " " + " ".join(word_keys(ref.page_text)) + " "
        if not blank:
            if lines is None:
                lines = "\n".join(" " + " ".join(word_keys(line)) + " " for line in ref.page_text.splitlines())
            if " " + " ".join(head) + " " not in lines:
                continue
        if " " + " ".join(head) + " " not in paper:
            continue
        # A colon inside printed instructions can introduce a list or
        # an example. The printed sentence must end before the answer.
        if not blank and (len(head) >= len(words) or " " + " ".join(words[: len(head) + 1]) + " " in paper):
            continue
        result[x] = _line_reading(out, c, offset)
    return {x: rd for x, rd in result.items() if seen[x] == 1}


def _caption_number_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind 'Net income 3: 120' to '3 Net income' by the complete number and caption."""
    fields: dict[tuple[str, ...], list[int]] = {}
    columns: set[tuple[str, ...]] = set()
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if pair := _ROW_COLUMN.fullmatch(_rule_path(it)):
            columns.add((pair[1].casefold(), *word_keys(pair[4])))
        if re.fullmatch(r"[0-9]{1,3} .+", it.label):
            keys = tuple(word_keys(it.label))
            if any(key.isalpha() for key in keys):
                fields.setdefault(keys, []).append(x)
    if not fields:
        return {}

    results: dict[int, Reading | None] = {}
    seen: Counter[int] = Counter()
    occurrences: Counter[tuple[str, ...]] = Counter()
    shared: dict[int, tuple[str, ...]] = {}
    headings: dict[int, list[str]] = {}
    previous: list[str] = []
    for c in out.cells:
        if c.table >= 0 or c.last < c.first:
            previous = []
            continue
        label, colon, answer = c.text.partition(":")
        words = word_keys(label)
        if heading := re.match(r"^(#{1,6})\s", label):
            level = len(heading[1])
            headings = {n: title for n, title in headings.items() if n < level}
            headings[level] = words
        if not colon or len(words) < 2:
            previous = words if not colon else []
            continue
        # A conflicting copy may put the number back at the start.
        seen.update(fields.get(tuple(words), []))
        number, caption = words[-1], words[:-1]
        if re.match(r"^\*\*[A-Z]+[0-9]+\*\*\s", label):
            caption = caption[1:]
        matches = fields.get((number, *caption), [])
        # In a flattened section a row caption may stand immediately
        # above a repeated column name printed elsewhere in that section.
        section = headings[max(headings)][:1] if headings else []
        if (*section, *caption) in columns:
            key = (*section, number)
            occurrences[key] += 1
            if previous:
                for x in fields.get((number, *previous), []):
                    shared[x] = key
                    matches = [*matches, x]
        previous = []
        if not matches or not re.search(r"\s[0-9]{1,3}$", label):
            continue
        seen.update(matches)
        if len(matches) != 1:
            continue
        x = matches[0]
        scope = word_keys(ref.items[x].ctx)
        scoped = not scope or any(
            scope == h or (h and re.fullmatch(r"[a-z]+[0-9]+", h[0]) and scope == h[1:]) for h in headings.values()
        )
        slot = re.fullmatch(r"\s*(?:[$€£]\s*)?(\[_{2,}\](?:\s+[.,]00)?|[-+−]?\d[\d .,]*)", answer.rstrip())
        if scoped and slot:
            results[x] = _line_reading(out, c, len(label) + 1 + slot.start(1))
    for x, key in shared.items():
        if occurrences[key] != 1:
            results[x] = None
    return {x: rd if seen[x] == 1 else None for x, rd in results.items()}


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


def _line_code_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Pair '5 Box 120 Wages' with a printed row 5 and a local '120: [___]' line."""
    fields: dict[str, list[tuple[int, str, str, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d{1,2}) ([A-Za-z]{2,4}) (\d{3,5}) (.+)", _rule_path(it)):
            fields.setdefault(m[2], []).append((x, m[1], m[3], word_keys(m[4])))
    # A repeated prefix distinguishes a field code from a number in prose.
    rules = [entry for group in fields.values() if len(group) > 1 for entry in group]
    if not rules:
        return {}
    codes = Counter(code for _, _, code, _ in rules)
    headings: dict[str, list[int]] = {}
    titles: dict[tuple[str, ...], list[int]] = {}
    slots: dict[str, list[tuple[str, Reading | None]]] = {}
    row = ""
    for ci, c in enumerate(out.cells):
        text = c.text.strip()
        if c.table >= 0 or not text or text.startswith("#"):
            row = ""
            continue
        if re.match(r"\d+\.\s", text):
            titles.setdefault(tuple(_cell_keys(out, ci)), []).append(ci)
        if heading := re.match(r"\**(\d{1,2})\**\s+", text):
            row = heading[1]
            headings.setdefault(row, []).append(ci)
            # Some single fields end the caption line itself.
            inline = re.search(r"\s(\d{3,5})\s*:", text)
            if not inline:
                continue
            text = text[inline.start(1) :]
        if not (prefix := re.match(r"(\d{3,5})(?=\s|:|$)", text)) or prefix[1] not in codes:
            # A row may include a named blank before its coded amount.
            if not re.fullmatch(r"[^\d:]+:\s*\[_{2,}\]", text):
                row = ""
            continue
        # A printed cents suffix and circled footnote are outside the answer.
        slot = re.fullmatch(
            r"\d{3,5}(?:\s+[A-Z][A-Za-z]{0,4}){0,2}(?:\s*:\s*|\s+)"
            r"(\[_{2,}\]|[-+−]?\d+(?:[.,]\d+)*)(?:\s+[,.]–)?(?:\s+[ⓐ-ⓩ])?",
            text,
        )
        reading = None
        if slot:
            start = c.text.rindex(text) + slot.start(1)
            tokens = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < start + len(slot[1])]
            reading = Reading(tokens, slot[1])
        slots.setdefault(prefix[1], []).append((row, reading))

    # Detached codes in a grid or a different section do not establish
    # a flattened row. Require a local slot before taking over a row.
    active = {row for entries in slots.values() for row, reading in entries if row and reading is not None}
    results: dict[int, Reading | None] = {}
    for x, number, code, keys in rules:
        rows = headings.get(number, [])
        matches = slots.get(code, [])
        if number not in active and not any(owner in active for owner, _ in matches):
            continue
        results[x] = None
        if len(rows) != 1 or len(matches) != 1 or matches[0][0] != number or codes[code] != 1 or not keys:
            continue
        # Labels attributed to a numbered column can name that column
        # instead of the row caption. Require the exact printed title above.
        heading_keys = _cell_keys(out, rows[0])
        if _isdigits(keys[0]):
            owners = titles.get(tuple(keys), [])
            if len(owners) != 1 or owners[0] >= rows[0] or not any(key.isalpha() for key in heading_keys):
                continue
        elif keys[0] not in heading_keys:
            continue
        results[x] = matches[0][1]
    return results


def _echoed_caption_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A value may start by repeating the name at the end of its own caption."""
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not (it.ctx or it.indexed_cell or it.location) and it.table < 0:
            labels.setdefault(tuple(word_keys(it.label)), []).append(x)
    results: dict[int, Reading | None] = {}
    seen: set[int] = set()
    for c in out.cells:
        if c.table >= 0 or ":" not in c.text:
            continue
        caption, _, tail = c.text.partition(":")
        label = tuple(word_keys(caption))
        xs = labels.get(label, [])
        if len(xs) != 1:
            continue
        x = xs[0]
        # An office name followed by a comma and its address can look
        # like another section heading. Keep the whole delimited value.
        name, comma, address = tail.partition(",")
        keys = tuple(word_keys(name))
        if x in results:
            results[x] = None
        elif (
            comma
            and address.strip()
            and ":" not in tail
            and 2 <= len(keys) < len(label)
            and keys == label[-len(keys) :]
        ):
            results[x] = None if x in seen else _line_reading(out, c, len(caption) + 1)
        seen.add(x)
    return results


def _period_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Pair a printed period with its year and currency amount in the same cell or column."""
    if not out.grids:
        return {}
    years: dict[tuple[str, str, str], list[int]] = {}
    amounts: dict[tuple[str, str], list[tuple[int, list[str], str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        section, sep, label = _rule_path(it).partition(" — ")
        if not sep:
            continue
        if m := re.fullmatch(r"(.+): (\w+) \(year\)", label, re.I):
            years.setdefault((section, m[1], m[2].casefold()), []).append(x)
        elif m := re.fullmatch(r"(\w+) (.+) ([$£€])", label):
            amounts.setdefault((section, m[1].casefold()), []).append((x, word_keys(m[2]), m[3]))
    results: dict[int, Reading | None] = {}
    for (section, caption, period), xs in years.items():
        pairs = amounts.get((section, period), [])
        if len(xs) != 1 or len(pairs) != 1:
            continue
        y = xs[0]
        x, title, unit = pairs[0]
        keys = word_keys(caption)
        if not title or keys[-len(title) :] != title:
            continue
        for grid in out.grids:
            if not grid or not grid[0] or grid[0][0] < 0:
                continue
            stub = grid[0][0]
            if word_keys(out.cells[stub].text.partition("(")[0]) != keys:
                continue
            heading = next((c for c in reversed(out.cells[:stub]) if c.first <= c.last), None)
            if (
                heading is None
                or heading.table >= 0
                or word_keys(heading.text)[: len(word_keys(section))] != word_keys(section)
            ):
                continue
            for index, row in enumerate(grid):
                if not row or row[0] < 0 or (index and out.cells[row[0]].text.strip()):
                    break
                for col, ci in enumerate(row[1:], 1):
                    if ci < 0 or _cell_keys(out, ci)[:1] != [period]:
                        continue
                    cell = out.cells[ci]
                    duplicate = y in results or x in results
                    results[y] = results[x] = None
                    year = re.match(r"\s*\w+\s+(\d{4}|\[_{2,}\])", cell.text)
                    if duplicate or not year:
                        continue
                    target = cell
                    start = year.end()
                    # A second physical row can carry the currency values.
                    # Require an aligned, unmerged pair in one column.
                    if not cell.text[start:].strip():
                        below = grid[index + 1] if index + 1 < len(grid) else []
                        if (
                            len(below) != len(row)
                            or -1 in below
                            or out.cells[below[0]].text.strip()
                            or _merged_cell(out, ci)
                            or _merged_cell(out, below[col])
                        ):
                            continue
                        target = out.cells[below[col]]
                        start = 0
                    amount = re.fullmatch(r"\s*([$£€])\s*([-+−]?\d[\d,.]*|\[_{2,}\])\s*", target.text[start:])
                    if not amount or amount[1] != unit:
                        continue
                    results[y] = Reading([] if year[1].startswith("[") else [cell.first + 1], year[1])
                    results[x] = _line_reading(out, target, start + amount.start(2))
    return results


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
    if named:
        heading: list[str] = []
        for c in out.cells:
            if c.table < 0 and c.text.startswith("#"):
                heading = word_keys(c.text)
            elif c.table >= 0:
                sections[c.table] = heading
    results: dict[int, Reading | None] = {}
    for table, grid in enumerate(out.grids):
        if len(grid) < 2 or len(grid[0]) < 3 or -1 in grid[0]:
            continue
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
        else:
            # Named columns can move. Bind the complete set of printed
            # owners under the current section and the exact numbered row.
            if not named or top[0] or any(_merged_cell(out, ci) for ci in grid[0]):
                continue
            section = sections.get(table, [])
            if section and _isdigits(section[0]):
                section = section[1:]
            targets = {}
            for (code, owner, label), cols in named.items():
                if not set(cols).intersection(top[1:]) or any(len(xs) != 1 for xs in cols.values()):
                    continue
                caption = [code, *word_keys(label)]
                for row in grid[1:]:
                    if not row or row[0] < 0 or _cell_keys(out, row[0])[: len(caption)] != caption:
                        continue
                    if (
                        len(cols) != width
                        or set(top[1:]) != cols.keys()
                        or (section and section != word_keys(owner))
                        or len(row) != len(top)
                        or -1 in row
                        or any(_merged_cell(out, ci) for ci in row)
                    ):
                        results.update({xs[0]: None for xs in cols.values()})
                        continue
                    for key, ci in zip(top[1:], row[1:], strict=True):
                        x = cols[key][0]
                        if x in targets:
                            results[x] = None
                        targets[x] = ci
        for x, ci in targets.items():
            results[x] = Reading(_cell_tokens(out, ci), out.cells[ci].text.strip()) if x not in results else None
    return results


def _ordered_line_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind numbered rows whose rules give column ordinals and optional totals."""
    rows: dict[str, dict[int, list[int]]] = {}
    captions: dict[str, list[str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        row, _, owner = path.rpartition(" — ")
        match = re.fullmatch(r"(?:column|colonne) ([1-9]\d?)", owner, re.I)
        if not match and owner.lower() != "total":
            row = path
        code, _, caption = row.partition(" ")
        if not re.fullmatch(r"\d{2,4}", code) or not caption:
            continue
        col = int(match[1]) if match else 0
        rows.setdefault(code, {}).setdefault(col, []).append(x)
        labels = caption.split(" — ")
        if match and code in captions and labels != captions[code]:
            captions[code] = []
        else:
            captions.setdefault(code, labels)
    if not any(max(cols) >= 2 for cols in rows.values()):
        return {}

    # Shortened rule captions may omit printed instructions or a trailing
    # field code. Extend only through words printed on the same form row.
    printed: dict[str, list[str]] = {}
    for line in re.split(r"\n(?=\d{2,4}\b)", ref.page_text):
        code, _, text = line.partition(" ")
        if code in rows:
            printed[code] = word_keys(text)
    candidates: dict[str, list[int]] = {}
    for ci, c in enumerate(out.cells):
        if c.table < 0 and c.first <= c.last:
            candidates.setdefault(out.toks[c.first].key, []).append(ci)
    results: dict[int, Reading | None] = {}
    for code, cols in rows.items():
        lines = candidates.get(code, [])
        if not lines or len(captions[code]) not in (1, 2) or any(len(xs) != 1 for xs in cols.values()):
            continue
        ci = lines[0]
        words = _cell_keys(out, ci)
        title = word_keys(captions[code][0])
        if not title or words[1 : 1 + len(title)] != title:
            continue
        width = max(cols)
        count = 1 + len(title)
        if len(captions[code]) == 2:
            ci = _next_cell(out, ci)
            if len(words) != count or ci < 0 or out.cells[ci].table >= 0:
                continue
            sub = word_keys(captions[code][1])
            if not sub or _cell_keys(out, ci)[: len(sub)] != sub:
                continue
            count = len(sub)
        elif (full := printed.get(code)) and full[: len(title)] == title and words[1 : 1 + len(full)] == full:
            count = 1 + len(full)
        c = out.cells[ci]
        offset = out.toks[c.first + count - 1].end
        tail = c.text[offset:].lstrip("* :")
        offset = len(c.text) - len(tail)
        if not width:
            if len(lines) == 1 and re.fullmatch(r"\[_{2,}\]|[-+−]?\d[\d .,]*", tail):
                results[cols[0][0]] = _line_reading(out, c, offset)
            continue
        # Addition separates grouped amounts. A multiplication sign may
        # precede each rate. In plain rows every slot must be a single word.
        body, eq, total = tail.partition("=")
        if bool(eq) != (0 in cols):
            continue
        if tail.startswith("×"):
            pieces = body.split("×")[1:]
        elif "|" in body:
            pieces = body.split("|")
        elif eq:
            pieces = body.split("+")
        else:
            pieces = body.split()
        if len(pieces) != width:
            continue
        if eq:
            pieces.append(total)
        parts = [part.strip() for part in pieces]
        if not all(re.fullmatch(r"\[_{2,}\]|[^\W\d_]+|[-+−]?\d[\d .,]*(?:%)?", p) for p in parts):
            continue
        # Only a complete inline row establishes this layout. A repeated
        # complete row is ambiguous. Vertical lists retain ordinary matching.
        if len(lines) != 1:
            results.update({xs[0]: None for xs in cols.values()})
            continue
        for col, part in enumerate(parts, 1):
            start = c.text.index(part, offset)
            offset = start + len(part)
            if xs := cols.get(col if col <= width else 0):
                tokens = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < offset]
                results[xs[0]] = Reading(tokens, part)
    return results


def _numbered_sections(out: Out) -> dict[str, list[Cell]]:
    sections: dict[str, list[Cell]] = {}
    number = ""
    depth = 0
    for c in out.cells:
        if c.table >= 0:
            number = ""
        elif heading := re.match(r"^[#* ]*(\d+)\s*-\s+", c.text):
            number = heading[1]
            depth = len(c.text) - len(c.text.lstrip("#"))
        elif c.text.startswith("#") and len(c.text) - len(c.text.lstrip("#")) <= depth:
            number = ""
        if number and c.text.strip():
            sections.setdefault(number, []).append(c)
    return sections


def section_pair_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind the final two box-owner pairs. Instructions may contain an example mark."""
    rows: dict[tuple[str, str], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.group >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+) - ([^—]+) — ([^—]+)", _rule_path(it)):
            rows.setdefault((m[1], m[2]), {}).setdefault(m[3], []).append(x)
    if not rows:
        return {}
    sections = _numbered_sections(out)
    results: dict[int, int] = {}
    for (number, caption), owners in rows.items():
        lines = sections.get(number, [])
        # One option may be labelled by the section and its sibling by
        # the prompt just below it. Require both labels on adjacent lines.
        split = len(owners) == 1
        if split and len(lines) >= 2 and word_keys(lines[0].text) == [number, *word_keys(caption)]:
            prompt_label = word_keys(lines[1].text.partition(":")[0])
            peers = [
                other
                for (sec, title), other in rows.items()
                if sec == number
                and len(other) == 1
                and word_keys(title) == prompt_label
                and other.keys().isdisjoint(owners)
            ]
            if len(peers) == 1:
                owners = owners | peers[0]
        if len(owners) != 2 or any(len(xs) != 1 for xs in owners.values()):
            continue
        labels = {tuple(word_keys(owner)): xs[0] for owner, xs in owners.items()}
        keys = word_keys(caption)
        for i, c in enumerate(lines):
            if split and i != 1:
                continue
            marks = [t for t in range(c.first, c.last + 1) if out.toks[t].box]
            if len(marks) < 2:
                continue
            left, right = marks[-2:]
            if len(marks) > 2:
                # A third mark can illustrate an instruction, but it must
                # not introduce an additional answer for an existing owner.
                lead = tuple(t.key for t in out.toks[marks[0] + 1 : left])
                if len(marks) > 3 or not lead or any(lead[: len(name)] == name for name in labels):
                    continue
            prompt = [t.key for t in out.toks[c.first : left] if not t.box]
            if keys != prompt and not (
                len(keys) >= 5 and any(prompt[j : j + len(keys)] == keys for j in range(len(prompt)))
            ):
                if i != 1 or word_keys(lines[0].text) != [number, *keys]:
                    continue
            names = [tuple(t.key for t in out.toks[a + 1 : b]) for a, b in ((left, right), (right, c.last + 1))]
            if len(labels) != 2 or set(names) != labels.keys():
                continue
            for name, pos in zip(names, (left, right), strict=True):
                x = labels[name]
                results[x] = pos if x not in results else -1
    return results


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
    sections = _numbered_sections(out)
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
            if not c.text.endswith(":") or not caption.startswith("("):
                continue
            prefix = word_keys(c.text)
            if prefix != keys and not (len(keys) >= 6 and prefix[: len(keys)] == keys):
                continue
            if i + 1 >= len(cells) or not cells[i + 1].text.startswith("- "):
                continue
            answers: dict[int, Reading | None] = {}
            for entry in cells[i + 1 :]:
                label, sep, tail = entry.text.partition(":")
                if not sep or not label.startswith("- "):
                    break
                for owner, [x] in siblings.items():
                    if word_keys(label) == word_keys(owner):
                        answers[x] = (
                            _line_reading(out, entry, len(label) + 1) if x not in answers and tail.strip() else None
                        )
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


def _coded_caption(tokens: list[Tok], text: str, label: list[str]) -> bool:
    """A dotted contraction needs matching surrounding words and a retained prefix."""
    if _rating_header(tokens, text, label):
        return True
    if len(tokens) != len(label) or sum(t.key == key for t, key in zip(tokens, label, strict=True)) < 2:
        return False
    return all(
        _rating_header([t], text, [key])
        or (
            len(t.key) >= 4
            and text[t.end : t.end + 1] == "."
            and key.startswith(t.key[:-1])
            and t.key[-1] in key[len(t.key) - 1 :]
        )
        for t, key in zip(tokens, label, strict=True)
    )


def section_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'caption [x] ID' runs to their printed section, independently of order."""
    groups: dict[str, dict[int, list[str]]] = {}
    codes: dict[str, dict[int, tuple[str, ...]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.indexed_cell or it.group >= 0:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"(\d+(?:-[A-Za-z])?) (.+)", path):
            groups.setdefault(m[1].casefold(), {})[x] = word_keys(m[2])
        elif m := re.fullmatch(r"(.+) — ([A-Z]{2,})", path):
            codes.setdefault(m[1], {})[x] = tuple(word_keys(m[2]))

    result: dict[int, int] = {}
    for prompt, choices in codes.items():
        if len(choices) >= 3 and len(word_keys(prompt)) >= 2:
            result.update(_numbered_option_marks(out, word_keys(prompt), choices, heading=True))

    lines: dict[str, list[Cell]] = {}
    headings: Counter[str] = Counter()
    active = ""
    depth = 0
    for c in out.cells:
        if c.table >= 0:
            active = ""
        elif c.text.startswith("#"):
            # A named subheading may split an option list. Another numbered
            # section or a heading at the same or higher level ends its scope.
            level = len(c.text) - len(c.text.lstrip("#"))
            if header := re.match(r"^#{1,6}\s+(\d+(?:-[A-Za-z])?)\s+", c.text):
                active = header[1].casefold()
                depth = level
                headings[active] += 1
            elif level <= depth or re.match(r"^#+\s+\d", c.text):
                active = ""
        elif active in groups and any(t.box for t in out.toks[c.first : c.last + 1]):
            lines.setdefault(active, []).append(c)
    for section, rows in lines.items():
        options = groups[section]
        if len(options) < 2 or headings[section] != 1:
            continue
        ids = Counter(
            out.toks[t + 1].key
            for c in rows
            for t in range(c.first, c.last)
            if out.toks[t].box and out.toks[t + 1].key.isdigit()
        )
        hits: dict[int, list[int]] = {}
        for c in rows:
            marks = [t for t in range(c.first, c.last + 1) if out.toks[t].box]
            start = c.first
            first: list[str] = []
            line: list[tuple[int, int]] = []
            for mark in marks:
                if mark == c.last or not out.toks[mark + 1].key.isdigit():
                    break
                tokens = out.toks[start:mark]
                # A line may share its prompt across all options, as in
                # "Any changes? Yes [ ] 1 No [x] 2". Restore only that prefix.
                matches = []
                for x, label in options.items():
                    if not label or not tokens:
                        continue
                    if start == c.first:
                        if len(marks) == 1 and len(label) != len(tokens):
                            continue
                        if _coded_caption(tokens[-len(label) :], c.text, label):
                            matches.append(x)
                    elif _coded_caption(tokens, c.text, label) or (
                        len(tokens) < len(first)
                        and first[: len(first) - len(tokens)] + [t.key for t in tokens] == label
                    ):
                        matches.append(x)
                if len(matches) != 1:
                    break
                x = matches[0]
                if start == c.first:
                    first = options[x]
                line.append((x, mark))
                start = mark + 2
            # Partial ownership can steal a mark needed by the generic
            # matcher for the next caption on this line.
            if len(line) == len(marks):
                for x, mark in line:
                    hits.setdefault(x, []).append(mark)
        if len(hits) >= 2:
            for x, candidates in hits.items():
                mark = candidates[0]
                result[x] = mark if len(candidates) == 1 and ids[out.toks[mark + 1].key] == 1 else -1
    return result


def structured_readings(
    ref: Reference, out: Out, groups: dict[tuple[str, str, str], dict[str, list[int]]]
) -> dict[int, Reading | None]:
    """Collect independently located slots. Conflicting positions stay unresolved."""
    results: dict[int, Reading | None] = {}
    for proposal in (
        _caption_number_readings(ref, out),
        _section_code_readings(ref, out),
        _numbered_section_lines(ref, out),
        _line_code_readings(ref, out),
        _period_readings(ref, out),
        _echoed_caption_readings(ref, out),
        _ordered_line_readings(ref, out),
        _ordered_grid_readings(ref, out),
        _owner_block_readings(out, groups),
        _printed_tail_readings(ref, out),
    ):
        for x, reading in proposal.items():
            if x not in results or results[x] == reading:
                results[x] = reading
            else:
                results[x] = None
    return results
