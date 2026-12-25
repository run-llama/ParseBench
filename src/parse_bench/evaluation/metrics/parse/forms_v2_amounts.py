"""Amount columns, numbered calculations, currency guides and subtotal lines.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
from collections import Counter

from .forms_v2_inputs import (
    _BLANK_MARK,
    _ROW_COLUMN,
    CHECKED_CHARS,
    Cell,
    FieldLine,
    Out,
    Reading,
    Reference,
    word_keys,
)
from .forms_v2_values import _is_blank


def _lettered_stub(ref: Reference, out: Out, ci: int) -> tuple[int, list[int]] | None:
    """Identify a complete numbered side caption and its own trailing code or boxes."""
    if ci < 0 or out.cells[ci].merged:
        return None
    cell = out.cells[ci]
    tokens = list(cell.tokens)
    keys = [out.toks[j].key for j in tokens]
    fields = [
        (x, tokens[len(label) :])
        for x, it in enumerate(ref.items)
        if it.kind == "text"
        and it.table < 0
        and re.match(r"^\d+[A-Z] ", it.label)
        and (label := word_keys(it.label)) == keys[: len(label)]
    ]
    if len(fields) != 1:
        return None
    _, tail = fields[0]
    if all(out.toks[j].box or out.toks[j].key.isdigit() for j in tail):
        return fields[0]
    # Short codes can be alphanumeric. Keep printed captions and
    # instructions sharing this cell outside the preceding answer.
    suffix = cell.text[out.toks[tail[0] - 1].end :].strip()
    words = [out.toks[j].key for j in tail]
    if not re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)?", suffix) and not _is_blank(words, suffix):
        return None
    for it in ref.items:
        label = word_keys(it.label)
        if label and (label[0] == words[0] or words == label[1:] or (len(label) == 1 and label[0] in words)):
            return None
    if len(words) > 1 and " " + " ".join(words) + " " in ref.printed_words:
        return None
    return fields[0]


def _alternative_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind 'Caption $ [___] or 15 %' to a checkbox heading with a printed abbreviation."""
    fields: dict[tuple[str, tuple[str, ...]], dict[str, list[int]]] = {}
    headings: dict[str, list[tuple[str, ...]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and (abbr := re.search(r"\(([A-Z]{2,})\)$", it.label)):
            headings.setdefault(abbr[1], []).append(tuple(word_keys(it.label)))
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if rule := re.fullmatch(r"([A-Z]{2,}) — ([^—]+) ([$£€%])", it.path):
            key = rule[1], tuple(word_keys(rule[2]))
            fields.setdefault(key, {}).setdefault(rule[3], []).append(x)
    if not fields or not headings:
        return {}

    headers = {labels[0]: code for code, labels in headings.items() if len(labels) == 1}
    amount = r"(\[_{2,}\]|_{3,}|[-+−]?\d+(?:[.,]\d+)*)"
    # Both units must be explicit, either on one line or in two sibling entries.
    pair = re.compile(rf"\s*(.+?)\s+([$£€])\s*:?\s*{amount}(?:\s+or\s+{amount}\s*%)?\s*", re.I)
    percent = re.compile(rf"\s*or\s*%\s*:\s*{amount}\s*", re.I)
    results: dict[int, Reading | None] = {}
    heading: FieldLine | None = None
    owners: dict[str, set[int]] = {}
    owner = ""
    start = -1
    lines = out.field_lines
    for i, line in enumerate(lines):
        if heading and line.child_of(heading) and (row := pair.fullmatch(line.text)):
            units = fields.get((owner, tuple(word_keys(row[1]))), {})
            if set(units) != {row[2], "%"} or any(len(xs) != 1 for xs in units.values()):
                continue
            owners.setdefault(owner, set()).add(start)
            [x], [y] = units[row[2]], units["%"]
            if x in results:
                results[x] = results[y] = None
                continue
            results[x] = line.read(out, row, 3)
            results[y] = None
            if row[4]:
                results[y] = line.read(out, row, 4)
            j = i + 1
            if j < len(lines) and (pct := percent.fullmatch(lines[j].text)):
                nxt = lines[j]
                results[y] = None
                if (
                    not row[4]
                    and nxt.indent == line.indent
                    and nxt.child_of(heading)
                    and not (j + 1 < len(lines) and percent.fullmatch(lines[j + 1].text))
                ):
                    results[y] = nxt.read(out, pct, 1)
            continue
        if heading and percent.fullmatch(line.text):
            continue
        owner = headers.get(tuple(word_keys(line.text)), "")
        heading = line if owner else None
        start = i
    # Once the paired structure is recognized, an absent section or
    # repeated owner cannot borrow answers from another heading.
    if results:
        for (code, _), units in fields.items():
            if code in headings and len(units) == 2 and "%" in units:
                for xs in units.values():
                    for x in xs:
                        if len(owners.get(code, ())) != 1 or x not in results:
                            results[x] = None
    return results


def _anchored_unit_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An explicit numeric answer bounded by its caption and annotated printed unit."""
    results: dict[int, Reading | None] = {}
    for x, loc in ref.positioned_fields:
        if not (loc.anchor and loc.unit) or loc.row or loc.width:
            continue
        lead = re.compile(rf"(?<!\w){re.escape(loc.anchor)}(?!\w)\**\s*")
        suffix = r"\s*" + r"\s+".join(map(re.escape, loc.until.split())) if loc.until else ""
        pattern = re.compile(rf"(\[_{{2,}}\]|[-+−]?\d[\d,.]*)\s+{re.escape(loc.unit)}{suffix}\s*")
        for i, c in out.lines:
            if not (m := lead.search(c.text)):
                continue
            if x in results:
                results[x] = None
                continue
            cut = m.end()
            if cut == len(c.text):
                next_line = out.next_line(i)
                if next_line < 0:
                    continue
                c, cut = out.cells[next_line], 0
            if value := pattern.fullmatch(c.text.replace("*", " "), cut):
                results[x] = out.read(c, *value.span(1))
    return results


def _choice_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A row can have both a choice group and a separate monetary answer."""
    groups = {
        loc.anchor: loc.choices
        for it in ref.items
        if it.kind == "box" and (loc := it.location) and loc.anchor and loc.choices
    }
    result: dict[int, Reading | None] = {}
    if not groups:
        return result
    for x, it in ref.caption_fields:
        if not it.label.endswith(("€", "£", "$")):
            continue
        label = word_keys(re.sub(r"^\d+[.] ", "", it.label))
        for anchor, choices in groups.items():
            parent = word_keys(anchor)
            if not parent or label[: len(parent)] != parent:
                continue
            for c in out.cells:
                if c.table >= 0 or not (m := re.fullmatch(r"(.+)\s+([$€£])\s+(\[_{2,}\]|[-+−]?\d[\d,.]*)", c.text)):
                    continue
                if m[2] != it.label[-1] or word_keys(m[1]) != label + word_keys(choices):
                    continue
                # The last choice must actually end with its own mark.
                marks = c.marks
                if marks and not m[1][out.toks[marks[-1]].end :].strip():
                    result[x] = out.read(c, m.start(3)) if x not in result else None
    return result


def _positioned_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover a full run of delimited amounts under a printed row caption."""
    results: dict[int, Reading | None] = {}
    for x, loc in ref.positioned_fields:
        if not loc.row or loc.header or loc.anchor or not 1 <= loc.column <= loc.width:
            continue
        # A row number may be absent from a flattened table. In that case
        # require the complete caption including all printed instructions.
        title = "".join(word_keys(loc.row))
        for c in out.cells:
            if c.table >= 0 or c.last < c.first:
                continue
            # Inside an explicit sum, a space before a group of three digits
            # separates thousands. Bare columns still require one word each.
            token = r"\S+"
            if loc.width > 1 and ":" in c.text and c.text.rpartition(":")[2].count(" + ") == loc.width - 1:
                token = r"(?<=[:+] )[-+−]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?!\S)|\S+"
            parts = list(re.finditer(token, c.text))
            plus = len(parts) >= 2 and parts[-2][0] == "+"
            n = 2 * loc.width - 1 if plus else loc.width
            if len(parts) <= n:
                continue
            cells = parts[-n:]
            prefix = "".join(word_keys(c.text[: cells[0].start()]))
            if not title or prefix not in (title, loc.number + title):
                continue
            if plus:
                if any(m[0] != "+" for m in cells[1::2]):
                    continue
                cells = cells[::2]
            if not all(re.fullmatch(r"\[_{2,}\]|[-+−]?\d+(?: \d{3})*(?:[.,]\d+)?", m[0]) for m in cells):
                continue
            # Caption normalization removes placeholders and marks. Do
            # not let an extra leading slot shift every column to the left.
            boundary = cells[0].start()
            if re.search(r"\[_{2,}\]|(?<!\w)_{3,}(?!\w)", c.text[:boundary]) or any(
                t.box and t.start < boundary for t in out.toks[c.first : c.last + 1]
            ):
                results[x] = None
                continue
            if x in results:
                results[x] = None
                continue
            match = cells[loc.column - 1]
            tokens = [j for j in c.tokens if match.start() <= out.toks[j].start < match.end()]
            results[x] = Reading(tokens, match[0])
    return results


def _lettered_total_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """'Section Caption (Total A)' can span a heading and a caption | A | amount row."""
    results: dict[int, Reading | None] = {}
    for x, it in ref.caption_fields:
        match = re.fullmatch(r"(?:(\d+\.\d+) )?(.+) \(Total ([A-Z])\)", it.path)
        if not match:
            continue
        caption = word_keys(match[2])
        for grid in out.grids:
            if not grid or not grid[0] or grid[0][0] < 0:
                continue
            if match[1]:
                heading = next(
                    (c for c in reversed(out.cells[: grid[0][0]]) if c.table >= 0 or c.last >= c.first), None
                )
                if (
                    not heading
                    or heading.table >= 0
                    or not re.match(r"[#*\s]*" + re.escape(match[1]) + r"(?=\s|\*)", heading.text)
                ):
                    continue
            # A pipe table can lose its newlines. Recover three-column
            # rows only with intact delimiter and outer pipe boundaries.
            cells = grid[0]
            if (
                len(grid) == 1
                and len(cells) >= 15
                and len(cells) % 4 == 3
                and -1 not in cells
                and all(not out.cells[j].text.strip() for j in cells[3::4])
                and all(re.fullmatch(r":?-{3,}:?", out.cells[j].text.strip()) for j in cells[4:7])
            ):
                grid = [cells[j : j + 3] for j in range(8, len(cells), 4)]
            for row in grid:
                if not 2 <= len(row) <= 4 or -1 in row:
                    continue
                # The reference may be joined to the caption or separated by a spacer.
                # All words before the answer must belong to that caption and its code.
                printed = [key for j in row[:-1] for key in out.cells[j].words]
                if not caption or printed[: len(caption)] != caption or len(printed) > len(caption) + 1:
                    continue
                if (
                    x in results
                    or printed[len(caption) :] != [match[3].lower()]
                    or any(out.cells[j].fill for j in row[:-1])
                    or not out.independent(row)
                ):
                    results[x] = None
                else:
                    results[x] = out.read(out.cells[row[-1]], 0)
    return results


def _spanning_numbered_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two complete numbered captions may span two independently boxed amounts at the right."""
    if not any(c.rowspanned for c in out.cells):
        return {}
    titles: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items[:-1]):
        nxt = ref.items[x + 1]
        if any(t.kind != "text" or t.table >= 0 or t.location or t.indexed_cell for t in (it, nxt)):
            continue
        a, b = word_keys(it.label), word_keys(nxt.label)
        if len(a) > 1 and len(b) > 1 and re.fullmatch(r"[0-9]{1,3}", a[0]) and b[0] == str(int(a[0]) + 1):
            titles.setdefault(tuple(a + b), []).append((x, len(a)))
    if not titles:
        return {}
    starts = Counter(tuple(out.cells[j].words) for j in range(len(out.cells)))
    result: dict[int, Reading | None] = {}
    for j, c in enumerate(out.cells):
        # A long shared caption can have consecutive row IDs in the
        # margin. Require both label texts, a stable amount column, and
        # a boundary before any neighboring panel.
        if c.table >= 0 and not c.col and c.row and c.text.strip().isdigit():
            grid = out.grids[c.table]
            row = grid[c.row]
            block = grid[c.row - 1 : c.row + 2]
            if len(block) != 3 or len(row) < 3 or any(len(v) != len(row) or min(v) < 0 for v in block):
                continue
            above, _, below = block
            if not out.cells[row[1]].rowspanned or not out.cells[below[1]].rowspanned:
                continue
            head = c.row - 1
            while head and len(grid[head]) > 1 and grid[head][1] >= 0 and out.cells[grid[head][1]].rowspanned:
                head -= 1
            if len(grid[head]) < 2 or grid[head][1] < 0:
                continue
            label = " " + " ".join(out.cells[grid[head][1]].words) + " "
            values = [out.cells[idx] for idx in row[2:] if out.cells[idx].text.strip()]
            if len(values) != 1 and not (
                len(values) == 3 and any(it.label == values[1].text.strip() for it in ref.items)
            ):
                continue
            for caption, owners in titles.items():
                if len(owners) != 1 or caption[0] != c.text.strip() or starts[(caption[0],)] != 1:
                    continue
                x, split = owners[0]
                words = " ".join((*caption[1:split], *caption[split + 1 :]))
                if out.cells[below[0]].text.strip() == caption[split] and f" {words} " in label:
                    amount = values[0]
                    if all(
                        re.fullmatch(r"[-+−]?\d[\d,]*\.\d{2}", v.text.strip())
                        for v in (amount, out.cells[above[amount.col]])
                    ):
                        result[x] = out.read(amount)
        if c.table < 0 or c.col + 2 != len(out.grids[c.table][c.row]):
            continue
        heading = tuple(c.words)
        matches = titles.get(heading, [])
        if len(matches) != 1 or _BLANK_MARK.search(c.text):
            continue
        x, split = matches[0]
        if starts[heading] != 1 or starts[heading[:split]] or starts[heading[split:]]:
            result[x] = result[x + 1] = None
            continue
        cells = []
        for row in out.grids[c.table][c.row :]:
            if len(row) != c.col + 2 or min(row[-2:]) < 0:
                break
            if row[-2] != j and not out.cells[row[-2]].rowspanned:
                break
            amount = out.cells[row[-1]]
            if not amount.rowspanned:
                cells.append(amount)
        if len(cells) >= 2:
            result[x] = result[x + 1] = None
            # A retained empty cell still identifies the other row's slot.
            if len(cells) == 2 and not any(v.colspanned for v in cells):
                for owner, value in enumerate(cells, x):
                    if re.fullmatch(r"[-+−]?\d[\d,]*\.\d{2}", value.text.strip()):
                        result[owner] = out.read(value)
    return result


def _panel_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two panels can flatten as a run of numbered captions followed by answers in panel order."""
    decimal = re.compile(r"[-+−]?\d[\d,]*\.\d{2}")
    cells = [c for c in out.cells if c.text.strip()]
    lines = [c.text.strip() for c in cells]
    if not ref.page_text or sum(bool(decimal.fullmatch(line)) for line in lines) < 2:
        return {}
    labels: dict[str, int] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not it.location and not it.indexed_cell and it.table < 0:
            if re.fullmatch(r"\d+[A-Z]? .+", it.label):
                labels[it.label] = x if it.label not in labels else -1
    counts = Counter(line.partition(" ")[0] for line in lines)
    paper = ref.printed_words
    copies: dict[str, set[str]] = {}
    for i, heading in enumerate(lines[:-1]):
        if heading in labels and decimal.fullmatch(lines[i + 1]) and cells[i].table < 0 and cells[i + 1].table < 0:
            copies.setdefault(heading, set()).add(lines[i + 1].replace(",", "").replace("−", "-"))
    # Index a row by the first line of its left panel. The next
    # repeated layout and consecutive right-hand number confirm it.
    results: dict[int, Reading | None] = {}
    runs: dict[int, tuple[int, int, bool, list[int]]] = {}
    incomplete: dict[int, tuple[int, int]] = {}
    for j in range(1, len(lines) - 2):
        right = lines[j]
        code = right.partition(" ")[0]
        if labels.get(right, -1) < 0 or not re.fullmatch(r"\d{1,4}", code):
            continue
        start = j - 1
        left = lines[start]
        number = left.partition(" ")[0]
        if not re.fullmatch(r"\d{1,4}[A-Z]?", number):
            continue
        title = left + " " + lines[j + 1]
        wrapped = bool(decimal.fullmatch(lines[j + 2])) and " " + " ".join(word_keys(title)) + " " in paper
        if wrapped:
            # One printed caption wraps around its neighbor. Both
            # complete captions must be present in the source.
            left = title if title in labels else title.partition(" (")[0]
            names = [left, right]
            if (j + 3 >= len(lines) or not decimal.fullmatch(lines[j + 3])) and left in labels:
                incomplete[start] = (int(code), labels[right])
        else:
            if start and number[-1].isalpha() and lines[start - 1] in labels:
                other = lines[start - 1].partition(" ")[0]
                pair = " ".join(word_keys(lines[start - 1] + " " + left))
                if re.sub(r"[A-Z]$", "", other) != number[:-1] or counts[other] != 1 or " " + pair + " " not in paper:
                    continue
                start -= 1
            names = lines[start : j + 1]
        end = j + len(names) + int(wrapped)
        if (
            end > len(lines)
            or any(c.table >= 0 for c in cells[start : end + 1])
            or any(labels.get(v, -1) < 0 or " " + " ".join(word_keys(v)) + " " not in paper for v in names)
            or len(set(names)) != len(names)
        ):
            continue
        # Duplicate IDs can refer to competing readings. A conflicting
        # standalone amount belongs to its own field, leaving the preceding
        # panel intact.
        if counts[code] != 1 or counts[number] != 1:
            if end < len(lines) and decimal.fullmatch(lines[end]):
                for i, label in enumerate(reversed(names)):
                    original = lines[end - i]
                    if decimal.fullmatch(original) and copies.get(label, set()) - {
                        original.replace(",", "").replace("−", "-")
                    }:
                        results[labels[label]] = None
            continue
        # A complete caption block with one answer missing can confirm
        # the neighbor's layout, but cannot supply answers of its own.
        if end == len(lines) or (
            re.match(r"\d+[A-Z]? [^\d]", lines[end]) and " " + " ".join(word_keys(lines[end])) + " " in paper
        ):
            runs[start] = (end - 1, int(code), wrapped, [])
            continue
        if (
            not decimal.fullmatch(lines[end])
            or (end + 1 < len(lines) and not re.match(r"\d+[A-Z]? [^\d]", lines[end + 1]))
            or (
                not wrapped
                and (
                    not any(k.isalpha() for k in lines[j + 1])
                    or lines[j + 1] in labels
                    or re.search(r"\d[\d,]*\.\d{2}", lines[j + 1])
                )
            )
            or (len(names) == 3 and not lines[end - 1].isdigit())
        ):
            continue
        fields = [labels[v] for v in names]
        runs[start] = (end, int(code), wrapped, fields)
        # Exact adjacent headings on paper fix the panel order even
        # when another row has a damaged code or its values are incomplete.
        left_keys = " ".join(word_keys(title if wrapped else " ".join(names[:-1])))
        right_keys = " ".join(word_keys(right))
        adjacent = f" {left_keys} {right_keys} " in paper or f" {right_keys} {left_keys} " in paper
        # A neighboring left-hand ID can also confirm the boundary.
        # The preceding pair occupies two headings, a text line and an amount.
        first_id = names[0].partition(" ")[0]
        if not wrapped and re.fullmatch(r"\d{1,4}", first_id) and not adjacent:
            neighbors = [(end + 1, int(first_id) + 1)]
            if (
                start >= 4
                and re.match(r"\d+ [^\d]", lines[start - 3])
                and any(ch.isalpha() for ch in lines[start - 2])
                and decimal.fullmatch(lines[start - 1])
            ):
                neighbors.append((start - 4, int(first_id) - 1))
            adjacent = any(
                index < len(lines)
                and labels.get(lines[index], -1) >= 0
                and counts[str(neighbor)] == 1
                and lines[index].startswith(f"{neighbor} ")
                and " " + " ".join(word_keys(lines[index])) + " " in paper
                and all(c.table < 0 for c in cells[min(start, index) : max(end, index) + 1])
                for index, neighbor in neighbors
            )
        if adjacent:
            for i, x in enumerate(reversed(fields)):
                results[x] = out.read(cells[end - i], 0)
    for run in runs.values():
        end, row_number, wrapped, _ = run
        following = runs.get(end + 1)
        if following and following[1:3] == (row_number + 1, wrapped):
            for last, _, _, fields in (run, following):
                for i, x in enumerate(reversed(fields)):
                    results[x] = out.read(cells[last - i], 0)
            if (
                wrapped
                and run[-1]
                and following[-1]
                and (gap := incomplete.get(following[0] + 1))
                and gap[0] == row_number + 2
            ):
                results[gap[1]] = None
    return results


_ROW_MONEY = r"[-+−]?\d[\d,]*\.\d{2}"
_SUBROW = re.compile(r"\s*(?:-\s+)?\**\[?(\d+[A-Z])\]?(?:[.:*]+\s*|\s+|$)")
_DESC = r"\[_{2,}\]|[^\W\d_][^\d\[\]]{0,160}?"
_ROW_PAIR = re.compile(rf"\s*(?:({_DESC})\s+)?({_ROW_MONEY}|\[_{{2,}}\])\s*")


def _subrow_parent(ref: Reference, out: Out, ci: int, code: str, heading: list[str]) -> str:
    """Find a contiguous numbered parent, across cells, lines and preceding sibling rows."""
    c = out.cells[ci]
    parent = code[:-1]
    if c.table >= 0:
        grid = out.grids[c.table]
        rows = [grid[c.row][: c.col]]
        # Only a sibling, including one run into the title, can separate the two.
        for row in reversed(grid[: c.row]):
            rows.append(row)
            if not any(j >= 0 and re.match(rf"^\s*{parent}[A-Z]\b", out.cells[j].text) for j in row):
                break
        matches = []
        for row in rows:
            for i, j in enumerate(row):
                if j < 0 or out.cells[j].words[:1] != [parent]:
                    continue
                title = out.cells[j].text.strip()
                if out.cells[j].words == [parent] and i + 1 < len(row) and row[i + 1] >= 0:
                    title += " " + out.cells[row[i + 1]].text
                if word_keys(title.partition("(")[0]) == heading:
                    matches.append(title)
        if len(matches) == 1:
            return matches[0]
        if not matches and len(rows) > 1 and code.endswith("B"):
            prior = [out.cells[j].text for j in rows[1] if j >= 0 and not out.cells[j].colspanned]
            title = " ".join(prior[-3:-1]).strip()
            if word_keys(title.partition("(")[0]) == [parent + "a", *heading[1:]]:
                return parent + title[len(code) :]
        return ""

    # Interleaved panels can place another printed label and its value
    # between the parent and its subrows. Only skip complete captions.
    prior = []
    for j in range(ci - 1, -1, -1):
        a = out.cells[j]
        if a.table >= 0 or a.text.startswith("#"):
            break
        if not a.text.strip():
            continue
        prior.append(a.text.strip())
        if len(prior) == 7:
            break
    for i, title in enumerate(prior):
        if word_keys(title.partition("(")[0]) == heading:
            return title
        if (
            re.fullmatch(rf"{_ROW_MONEY}(?:\s+{_ROW_MONEY})?", title)
            or re.match(r"^[- ]*:", title)
            or re.match(rf"^(?:-\s+)?\**\[?{parent}[A-Z]\b", title)
        ):
            continue
        name = re.sub(rf"\s+{_ROW_MONEY}$", "", " ".join(title.split()))
        if any(name == it.label for it in ref.items if re.match(r"^\d+[A-Z]? ", it.label)):
            continue
        if i and "  ".join(reversed(prior[i - 1 : i + 1])) in ref.page_text.splitlines():
            continue
        if i + 1 < len(prior) and "  ".join(reversed(prior[i : i + 2])) in ref.page_text.splitlines():
            continue
        if title in ref.page_text.splitlines() and re.match(r"^\d+ ", title):
            continue
        break
    return ""


def _subrow_line(ref: Reference, out: Out, ci: int, offset: int, code: str) -> tuple[Reading | None, Reading | None]:
    """A description slot, then one signed decimal. A missing slot remains missing."""
    c = out.cells[ci]
    tail = c.text[offset:]
    if pair := _ROW_PAIR.fullmatch(tail):
        if (pair[1] or "").rstrip().endswith(("-", "−", "+")):
            return None, None
        if pair[1] or not _BLANK_MARK.fullmatch(pair[2]):
            desc = out.read(c, offset + pair.start(1), offset + pair.end(1)) if pair[1] else None
            return desc, out.read(c, offset + pair.start(2))
    # A detached decimal or unnamed list item must immediately follow
    # the code or its description. Keep the two source locations.
    k = out.next_line(ci)
    if k < 0 or c.table >= 0:
        return None, None
    note = out.read(c, offset)
    if not tail.strip() and re.fullmatch(_DESC, out.cells[k].text.strip()):
        note = out.read(out.cells[k])
        k = out.next_line(k)
    if note.text and not re.fullmatch(_DESC, note.text):
        return None, None
    if k < 0:
        return None, None
    cell = out.cells[k]
    indent = c.text[: len(c.text) - len(c.text.lstrip())]
    bullet = re.escape(indent) + r"-\s*:\s*" if _BLANK_MARK.fullmatch(note.text) else r"\s*"
    after = out.next_line(k)
    if after >= 0 and re.fullmatch(rf"(?:\s*-\s*:\s*.*|\s*{_ROW_MONEY}\s*)", out.cells[after].text):
        return None, None
    if value := re.fullmatch(rf"{bullet}({_ROW_MONEY})\s*", cell.text):
        return note if note.text else None, out.read(cell, value.start(1))
    lines = ref.page_text.splitlines()
    boundary = cell.text.lstrip("# ").rstrip()
    if _BLANK_MARK.fullmatch(note.text):
        # A punctuation-only second list item still represents a slot.
        return (note, None) if re.fullmatch(r"\s*-\s*:\s*", out.cells[ci + 1].text) else (None, note)
    if code in lines and boundary in lines[lines.index(code) + 1 : lines.index(code) + 3]:
        return note, None
    return None, None


def _subrow_cells(out: Out, cells: list[int], offset: int, caption: list[str]) -> tuple[Reading | None, Reading | None]:
    """Read the same pair across columns. A trailing spacer is distinct from a missing description."""
    c = out.cells[cells[0]]
    tail = out.read(c, offset)
    separate = not tail.text
    width = 3 if separate else 2
    if len(cells) == width + 1 and not out.cells[cells[-1]].text.strip():
        cells = cells[:-1]
    if len(cells) not in (2, width):
        return None, None
    desc = out.read(out.cells[cells[1]]) if len(cells) == 3 else tail if tail.text else None
    cell = out.cells[cells[-1]]
    value = out.read(cell)
    if desc:
        prefix, sep, rest = desc.text.partition(" — ")
        if word_keys(prefix.partition("(")[0]) == caption:
            if sep and rest:
                source = out.cells[cells[1]] if len(cells) == 3 else c
                desc = out.read(source, source.text.index(" — ") + 3)
            else:
                desc = None
                if m := re.fullmatch(rf"\s*(?:—|\[_+\]);\s*({_ROW_MONEY})\s*", cell.text):
                    value = out.read(cell, m.start(1))
        elif any(k.isdigit() for k in word_keys(desc.text)):
            return None, None
    return desc, value if re.fullmatch(_ROW_MONEY, value.text) else None


def _panel_title(ref: Reference, out: Out, c: Cell, code: str, title: list[str]) -> bool:
    """Recover a missing heading only from the entire side panel between two printed IDs."""
    if not c.row or not c.col or not code.endswith("B"):
        return False
    first = code[:-1] + "A"
    above, row = out.grids[c.table][c.row - 1 : c.row + 1]
    if len(above) != c.col + 3 or min(above + row) < 0 or not out.independent(above + row):
        return False
    if out.cells[above[c.col]].text.strip() != first or any(out.cells[j].text.strip() for j in above[-2:]):
        return False

    def side(cells: list[int]) -> list[str]:
        prefix = [k for j in cells[: c.col - 1] for k in out.cells[j].words]
        stub = cells[c.col - 1]
        if owner := _lettered_stub(ref, out, stub):
            return prefix + word_keys(ref.items[owner[0]].label)
        return prefix + out.cells[stub].words

    keys = side(above)
    group = [code[:-1], *title, first.lower(), *keys, code.lower()]
    return len(keys) >= 2 and keys == side(row) and " " + " ".join(group) + " " in ref.printed_words


def _lettered_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind each printed subrow code to its parent, description and amount, independent of syntax."""
    amounts: dict[str, int] = {}
    labels: dict[str, int] = {}
    duplicates = set()
    for x, it in ref.caption_fields:
        if m := re.fullmatch(r"(\d+[A-Z]) ([^—]+) — amount", it.path, re.I):
            fields = amounts
        elif m := re.fullmatch(r"(\d+[A-Z]) ([^—]+ \([^)]+\))", it.label):
            fields = labels
        else:
            continue
        if m[1] in fields:
            duplicates.add(m[1])
        fields[m[1]] = x
    if not amounts:
        return {}
    results: dict[int, Reading | None] = {}
    seen: Counter[str] = Counter()
    explicit: dict[int, Reading] = {}
    packed = re.compile(rf"\b(\d+)\s+([^()\d]+\([^()]+\))\s+\1A\s+({_ROW_MONEY})\s+\1B\b")
    for ci, c in enumerate(out.cells):
        # Inside a larger block only a complete parent and both codes
        # can delimit a single amount. No description is implied.
        packed_rows = list(packed.finditer(c.text)) if "(" in c.text else []
        if packed_rows:
            for pair in packed_rows:
                a, b = pair[1] + "A", pair[1] + "B"
                if (
                    a not in labels
                    or a not in amounts
                    or b not in amounts
                    or word_keys(pair[2]) != word_keys(ref.items[labels[a]].label)[1:]
                ):
                    continue
                results[amounts[a]] = out.read(c, *pair.span(3))
                seen[a] += 1
                if last_pair := _ROW_PAIR.fullmatch(c.text, pair.end()):
                    seen[b] += 1
                    results[labels[a]] = None
                    results[amounts[b]] = out.read(c, *last_pair.span(2))
                    if b in labels and last_pair[1]:
                        results[labels[b]] = out.read(c, *last_pair.span(1))
            continue
        head = re.match(r"\s*(\d+)\.?\s+([^\d()]+\([^()]+\))\s+(?=\1[A-Z]\b)", c.text)
        row = _SUBROW.match(c.text, head.end() if head else 0)
        if not row or (code := row[1]) not in amounts or code in duplicates:
            continue
        seen[code] += 1
        x = amounts[code]
        y = labels.get(code)
        caption = word_keys(ref.items[x].path.split(" ", 1)[1].split(" — ")[0])
        title = word_keys(ref.items[y].label)[1:] if y is not None else []
        # Two occurrences of a code require two distinct full captions.
        name, colon, _ = c.text.partition(":")
        if colon and c.table < 0 and y is not None and not c.marks:
            for idx in (x, y):
                if word_keys(name) == word_keys(ref.items[idx].path):
                    explicit[idx] = out.read(c, len(name) + 1)
        heading = [code[:-1], *caption]
        parent = head[0] if head else _subrow_parent(ref, out, ci, code, heading)
        full = word_keys(parent)[1:] == title
        if parent and word_keys(parent.partition("(")[0]) != heading:
            continue
        if c.table < 0:
            if not parent:
                continue
            desc, amount = _subrow_line(ref, out, ci, row.end(), code)
        else:
            grid = out.grids[c.table]
            cells = grid[c.row][c.col :]
            if min(cells) < 0 or any(out.cells[j].rowspanned for j in cells):
                continue
            cells = [j for j in cells if not out.cells[j].colspanned]
            tail = c.text[row.end() :].strip()
            if head:
                # A line break can pack two IDs in a single cell, or
                # split both descriptions from a column of amounts.
                other = code[:-1] + "B"
                if code[-1] != "A" or other not in amounts or not full:
                    continue
                z = amounts[other]
                if (
                    (parts := re.fullmatch(rf"(—|\[_+\])\s+{other}\.?\s+(—|\[_+\]|[^\d]+)", tail))
                    and len(cells) in (2, 3)
                    and not any(out.cells[j].text.strip() for j in cells[1:-1])
                ):
                    seen[other] += 1
                    value = out.cells[cells[-1]]
                    results[x] = results[z] = None
                    cut = value.line_break
                    if cut >= 0:
                        for k, idx, part, start, end in ((code, x, 1, 0, cut), (other, z, 2, cut, len(value.text))):
                            rd = out.read(value, start, end)
                            if re.fullmatch(_ROW_MONEY, rd.text):
                                results[idx] = rd
                            if k in labels:
                                results[labels[k]] = (
                                    out.read(c, row.end() + parts.start(part), row.end() + parts.end(part))
                                    if parts[part] != "—"
                                    else None
                                )
                elif not tail and len(cells) == 2 and c.row + 2 < len(grid):
                    below, last = grid[c.row + 1 : c.row + 3]
                    if (
                        len(below) == len(last) == len(grid[c.row])
                        and min(below[-2:] + last[-2:]) >= 0
                        and out.cells[below[-2]].rowspanned
                        and not out.cells[cells[1]].text.strip()
                        and re.fullmatch(rf"\s*{other}\b[^\d]*", out.cells[last[-2]].text)
                    ):
                        for idx, r in ((x, below), (z, last)):
                            rd = out.read(out.cells[r[-1]])
                            results[idx] = rd if re.fullmatch(_ROW_MONEY, rd.text) else None
                continue
            if not parent:
                first = code[:-1] + "A"
                if code == first and c.col and len(cells) == 3 and _lettered_stub(ref, out, grid[c.row][c.col - 1]):
                    results[x] = None
                inline = tail or (out.cells[cells[1]].text if len(cells) == 3 else "")
                if first in amounts and seen[first] == 1 and title and _panel_title(ref, out, c, code, title):
                    results[amounts[first]] = None
                    if y is not None:
                        results[y] = out.read(c, row.end()) if tail else None
                    amount_cell = out.read(out.cells[cells[1]]) if len(cells) == 3 else None
                    results[x] = (
                        amount_cell
                        if amount_cell
                        and re.fullmatch(_ROW_MONEY, amount_cell.text)
                        and not out.cells[cells[-1]].text.strip()
                        else None
                    )
                    continue
                if word_keys(inline.partition("(")[0]) != caption:
                    continue
            if len(cells) == 1:
                desc, amount = _subrow_line(ref, out, ci, row.end(), code)
            else:
                desc, amount = _subrow_cells(out, cells, row.end(), caption)
        results[x] = amount
        # A bare code and decimal on a row headed elsewhere say nothing
        # about a description. Leave it to independent caption evidence.
        if y is not None and full:
            previous = out.grids[c.table][c.row - 1][-1] if c.table >= 0 and c.row else -1
            if (
                desc is not None
                or not amount
                or head
                or previous >= 0
                and re.fullmatch(_ROW_MONEY, out.cells[previous].text.strip())
            ):
                results[y] = desc
    for code, count in seen.items():
        if count > 1:
            x, y = amounts[code], labels.get(code)
            paired = count == 2 and x in explicit and y in explicit
            results[x] = explicit[x] if paired else None
            if y is not None:
                results[y] = explicit[y] if paired else None
    return results


def _trailing_code_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match 'Caption (printed instruction) | amount | 12A' across cells or lines."""
    titles: dict[tuple[str, ...], list[tuple[int, str]]] = {}
    for x, it in ref.root_fields:
        if m := re.fullmatch(r"(\d+[A-Z]) ([^—]+)", it.label):
            titles.setdefault(tuple(word_keys(m[2])), []).append((x, m[1]))
    if not titles or not ref.page_text:
        return {}
    paper = ref.printed_words
    cells = [c for c in out.cells if not c.colspanned and (c.table >= 0 or c.text.strip())]
    results: dict[int, Reading | None] = {}
    for i, c in enumerate(cells):
        code = c.text.strip()
        if i < 2 or not re.fullmatch(r"\d+[A-Z]", code):
            continue
        caption, amount = cells[i - 2 : i]
        if (caption.table, caption.row) != (c.table, c.row) or (amount.table, amount.row) != (c.table, c.row):
            continue
        if not re.fullmatch(r"[-+−]?\d[\d,]*\.\d{2}", amount.text.strip()):
            continue
        text = caption.text.strip()
        if text.startswith("(") and c.table < 0 and i >= 3 and cells[i - 3].table < 0:
            text = cells[i - 3].text + " " + text
        note = re.search(r"\([^()]+\)[.\s]*$", text)
        if not note:
            continue
        matches = titles.get(tuple(word_keys(text[: note.start()])), [])
        if len(matches) != 1:
            continue
        [(x, expected)] = matches
        if " " + " ".join(word_keys(text + " " + expected)) + " " not in paper:
            continue
        results[x] = out.read(amount) if code == expected and x not in results else None
    return results


def _numbered_amount_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read numbered zł amounts following printed instructions or inside an owner grid."""
    if not any("zł" in c.text for c in out.cells):
        return {}
    fields: dict[str, list[tuple[int, str]]] = {}
    for x, it in ref.caption_fields:
        if m := re.fullmatch(r"(\d{2,3})\. (.+)", it.path):
            fields.setdefault(m[1], []).append((x, m[2]))
    if len(fields) < 3:
        return {}

    results: dict[int, Reading | None] = {}
    slot = re.compile(
        r"(?:^|\s)(?:\*\*)?(\d{2,3})\.(?:\*\*)?\s+(?:zł(?:,\s*gr)?\s*:?\s*)?(\[_{2,}\]|[-+−]?\d+(?:[.,]\d+)*)\s*$"
    )
    heading = caption = ""
    seen: set[str] = set()
    for i, c in enumerate(out.cells):
        m = slot.search(c.text)
        if c.table >= 0 or c.text.startswith("#"):
            caption = ""
            heading = c.text if c.table < 0 else ""
        elif c.text.startswith("**") and not m:
            caption = c.text
        if not m or len(fields.get(m[1], [])) != 1:
            continue
        x, label = fields[m[1]][0]
        if m[1] in seen:
            results[x] = None
            continue
        seen.add(m[1])
        # A rule may abbreviate a long caption, parenthesize its notes, or
        # include a section number followed by an owner after a dash.
        section = re.match(r"([A-Z]\.\d+) — ", label)
        if section:
            if not heading.lstrip("# *").startswith(section[1] + "."):
                continue
            label = label[section.end() :]
        title, _, owner = label.partition(" — ")
        prefix, _, note = title.partition(" (")
        words = word_keys(prefix)
        printed = c.text[: m.start()].strip() or caption
        if c.table >= 0:
            grid = out.grids[c.table]
            row = grid[c.row]
            if m.start() and c.text[: m.start()].strip():
                continue
            if c.row == 0 or -1 in row or c.col >= len(grid[0]) or grid[0][c.col] < 0 or out.cells[i].merged:
                continue
            header = out.cells[grid[0][c.col]].text
            if owner and word_keys(header)[:1] != word_keys(owner):
                continue
            printed = out.cells[row[0]].text if owner else header
        elif m.start() and slot.fullmatch(printed):
            printed = caption
        if not words or not printed:
            continue
        # E.g. a caption and several lines of instructions precede two
        # amounts with distinct printed identifiers. An ID alone is insufficient.
        keys = iter(word_keys(printed))
        if not all(word in keys for word in words):
            # Some rules use the section title and a parenthesized legal
            # reference instead of the full row caption. Require both.
            clause = word_keys(note)
            if len(clause) < 3 or not heading:
                continue
            section_keys = iter(word_keys(heading))
            row_keys = iter(word_keys(printed))
            if not all(w in section_keys for w in words) or not all(w in row_keys for w in clause):
                continue
        results[x] = out.read(c, m.start(2))
    return results


def _bracketed_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A shared title can identify a block whose amounts sit between printed field codes."""
    if not ref.page_text:
        return {}
    fields: dict[str, list[tuple[int, tuple[str, ...]]]] = {}
    for x, it in ref.caption_fields:
        if rule := re.fullmatch(r"(\d{3,5}) — ([^—]+)", it.path):
            heading = tuple(word_keys(rule[2]))
            if len(heading) >= 2:
                fields.setdefault(rule[1], []).append((x, heading))
    if len(fields) < 3:
        return {}

    # Project each source line onto field IDs only. The next ID provides
    # a boundary independent of the value and of the rule ordering.
    unique = {code: xs[0] for code, xs in fields.items() if len(xs) == 1}
    peers: dict[str, str] = {}
    code = re.compile(r"(?<![\w.,])\d{3,5}(?!\w|[.,]\d)")
    for line in ref.page_text.splitlines():
        codes = code.findall(line)
        for a, b in zip(codes, codes[1:], strict=False):
            if a in unique and b in unique and unique[a][1] == unique[b][1]:
                peers[a] = b if a not in peers else ""
    if not peers:
        return {}

    results: dict[int, Reading | None] = {}
    counts = Counter(key for c in out.cells for key in code.findall(c.text))
    copies: dict[int, list[Reading]] = {}
    titles = {unique[key][1] for key in peers}
    active: tuple[str, ...] = ()
    for i, c in enumerate(out.cells):
        words = tuple(c.words)
        if words in titles or (words and words[0].isdigit() and words[1:] in titles):
            active = words if words in titles else words[1:]
        elif c.text.startswith("#") and words and words[0].isdigit():
            active = ()
        if not words or not (peer := peers.get(words[0])) or unique[words[0]][1] != active:
            continue
        x, _ = unique[words[0]]
        j = c.first
        if j + 3 >= len(out.toks) or out.toks[j + 3].key != peer:
            continue
        # The two amount tokens must share a cell. In a grid they can
        # share the first code's cell or occupy its immediate neighbour.
        value, end = out.tcell[j + 1], out.tcell[j + 3]
        if out.tcell[j + 2] != value or end == value or out.cells[end].first != j + 3:
            continue
        if any(cell.table != c.table or cell.row != c.row or cell.rowspanned for cell in out.cells[i : end + 1]):
            continue
        if c.table >= 0 and value > i + 1:
            continue
        raw = " ".join(cell.text.strip() for cell in out.cells[i:end])
        match = re.fullmatch(r"(\d+)\s+([-+−]?\d+\s*[.,]\s*\d{2})\s*(?:(?:\.\s*){1,2},)?\s*", raw)
        if match and match[1] == words[0]:
            reading = Reading([j + 1, j + 2], re.sub(r"\s+", "", match[2]))
            copies.setdefault(x, []).append(reading)
    # A parser can emit a schedule several times. Require every occurrence
    # of the printed code to carry the same amount and the same peer.
    for key, (x, _) in unique.items():
        if rows := copies.get(x):
            complete = len(rows) == counts[key] and all(row.text == rows[0].text for row in rows)
            results[x] = rows[0] if complete else None
    return results


def _coded_grid_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read 'Line 1234 — Caption — Column' from a caption | ID | values grid."""
    if not out.grids:
        return {}
    fields: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    for x, it in ref.caption_fields:
        if rule := re.fullmatch(r"Line (\d+) — ([^—]+) — ([^—]+)", it.path):
            fields.setdefault(rule[1], []).append((x, word_keys(rule[2]), word_keys(rule[3])))
    if not fields:
        return {}
    results: dict[int, Reading | None] = {}
    seen: Counter[str] = Counter()
    for grid in out.grids:
        if len(grid) < 2:
            continue
        header = grid[0]
        if len(header) < 3 or -1 in header or not out.independent(header):
            continue
        columns = [out.cells[i].words for i in header[2:]]
        for row in grid[1:]:
            if len(row) < 2 or row[1] < 0:
                continue
            code = out.cells[row[1]].text.strip()
            if code not in fields:
                continue
            seen[code] += 1
            if len(row) != len(header) or -1 in row or not out.independent(row):
                continue
            # A missing ID header shifts every amount under its neighbour.
            # Require both stubs and a complete set of named answer columns.
            owners = fields[code]
            if len(owners) != len(columns) or any(
                not column or caption != out.cells[row[0]].words or columns.count(column) != 1
                for _, caption, column in owners
            ):
                continue
            for x, _, column in owners:
                target = row[2 + columns.index(column)]
                results[x] = out.read(out.cells[target])
    for code, count in seen.items():
        if count > 1:
            results.update((x, None) for x, _, _ in fields[code] if x in results)
    return results


_ROW_ID = r"(?:\d{1,5}[A-Z]?|[A-Z])"


def _coded_amount_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve 'Caption 7A: amount' and paired lines under a shared heading."""
    fields: dict[str, list[tuple[int, str, str]]] = {}
    for x, it in ref.caption_fields:
        if m := re.fullmatch(rf"(?:Line )?({_ROW_ID}) (?:\((\d+)\) )?(.+)", it.label):
            if any(len(k) >= 2 and k.isalpha() for k in word_keys(m[3])):
                fields.setdefault(m[1], []).append((x, m[2] or "", m[3]))
    unique = {code: rows[0] for code, rows in fields.items() if len(rows) == 1}
    if not unique:
        return {}

    paper = ""
    # A printed margin such as 3B can move before the caption. Bind it
    # to the field code printed alongside it, independently of the answer.
    margins = dict(re.findall(r"(?m)\b(\d{4,5})[ \t]+(\d{1,2}[A-Z])[ \t]*$", ref.page_text))
    coded = {
        k
        for k, (x, n, title) in unique.items()
        if not n
        and " — " not in title
        and re.fullmatch(r"\d{4,5}", k)
        and (k in margins or not ref.page_text or ref.items[x].label.startswith("Line "))
    }

    def fits(code: str, words: list[str]) -> bool:
        nonlocal paper
        x, _, title = unique[code]
        caption = word_keys(title)
        if words == caption:
            return True
        if not ref.items[x].label.startswith("Line ") or words[: len(caption)] != caption:
            return False
        if not ref.page_text:
            return bool(re.fullmatch(r"amount \d+[a-z] (?:minus|plus) line \d{4,5}", " ".join(words[len(caption) :])))
        if not paper:
            paper = ref.printed_words
        return " " + " ".join(words + [code]) + " " in paper

    seen: Counter[str] = Counter()
    echoes: dict[str, set[str]] = {}
    results: dict[int, Reading | None] = {}
    previous: list[str] = []
    heading: list[str] = []
    bound: set[str] = set()
    starts: dict[str, list[list[str]]] = {}
    for ci, c in enumerate(out.cells):
        if coded and c.col == 0:
            words = c.words
            if words and re.fullmatch(r"\d{1,2}[a-z]", words[0]):
                words = words[1:]
            if words:
                starts.setdefault(words[0], []).append(words)
        if c.table >= 0:
            previous = heading = []
            code = c.text.strip(" *\n")
            # A blank or a different control between the caption and code
            # already occupies the answer slot. Only take an adjacent code.
            if code not in coded or c.col != 1:
                continue
            row = out.grids[c.table][c.row]
            if -1 in row or not fits(code, out.cells[row[0]].words):
                continue
            first = out.cells[row[0]]
            if _BLANK_MARK.search(first.text) or first.marks:
                continue
            x = unique[code][0]
            seen[code] += 1
            rest = row[c.col + 1 :]
            if not rest or out.cells[ci].merged or out.cells[rest[0]].merged:
                continue
            margin = [out.cells[j].text.strip(" *\n") for j in rest[1:] if out.cells[j].text.strip()]
            if margin and (
                len(margin) != 1
                or not re.fullmatch(r"\d{1,2}[A-Z]", margin[0])
                or (ref.page_text and margins.get(code) != margin[0])
            ):
                continue
            cell = out.cells[rest[0]]
            value = cell.text.strip()
            if value.startswith("**") and value.endswith("**") and len(value) > 4:
                value = value[2:-2].strip()
            if not value or re.fullmatch(r"\[_{2,}\]|[-+−]?\d[\d,]*\.\d{2}", value):
                bound.add(code)
                results[x] = Reading(out.cells[rest[0]].word_tokens, value)
            continue
        if c.last < c.first:
            continue
        # A bold label can end with both codes before a colon.
        if coded and (
            tag := re.fullmatch(
                r"(.+?)\s+(\d{4,5})(?:\s+(\d{1,2}[A-Z]))?:\*{2}\s+(\[_{2,}\]|[-+−]?\d[\d,]*\.\d{2})\s*", c.text
            )
        ):
            code = tag[2]
            if code in coded and tag[3] == margins.get(code) and fits(code, word_keys(tag[1])):
                seen[code] += 1
                bound.add(code)
                results[unique[code][0]] = out.read(c, tag.start(4))
                continue
        # A conflicting copy may put the code first or omit the cents.
        direct = re.match(rf"\**({_ROW_ID})\**\s+", c.text)
        if direct and direct[1] in unique:
            x, ordinal, label = unique[direct[1]]
            # A code at the left can be printed at the right on paper.
            # Verify the full calculation and code before taking its result.
            if (
                not ordinal
                and ref.items[x].label.startswith("Line ")
                and (answer := re.fullmatch(r".+:\s*(\[_{2,}\]|[-+−]?\d[\d,.]*)\s*", c.text))
            ):
                caption = word_keys(c.text[direct.end() : answer.start(1)])
                key = word_keys(label)
                if not paper:
                    paper = ref.printed_words
                if caption[: len(key)] == key and " " + " ".join(caption + [direct[1].casefold()]) + " " in paper:
                    seen[direct[1]] += 1
                    results[x] = out.read(c, answer.start(1)) if x not in results else None
                    continue
            label_keys = word_keys(ref.items[x].label)
            if word_keys(c.text)[: len(label_keys)] == label_keys:
                seen[direct[1]] += 1
        m = re.fullmatch(
            rf"(.+?)\s+\**({_ROW_ID})\**(?:\s*:\s*|\s+(?:[+=]\s+|[–=]\s+•\s+(\d+)\s+)?)"
            r"(\[_{2,}\]|[-+−]?\d[\d,.]*)(?:\s+\**•?(\d{1,3}|►)\**)?\s*",
            c.text,
        )
        if not m or m[2] not in unique:
            previous = word_keys(c.text)
            heading = []
            continue
        code = m[2]
        x, line, label = unique[code]
        prefix = word_keys(m[1])
        keys = word_keys(label)
        if code in coded and prefix != keys:
            if len(prefix) == len(keys) + 1 and prefix[1:] == keys and re.fullmatch(r"\d{1,2}[a-z]", prefix[0]):
                if ref.page_text and margins.get(code) != prefix[0].upper():
                    continue
                bound.add(code)
                prefix = keys
            elif fits(code, prefix):
                bound.add(code)
                prefix = keys
        # One heading may govern a pair of rows, each with a separate
        # printed code. A second row can put its ordinal at either end.
        if line and ref.items[x].ctx and prefix == keys:
            # One printed heading can span a pair of separately coded amounts.
            # The line number may attach to that heading or to the final amount.
            before = [j for j in range(max(0, ci - 4), ci) if out.cells[j].text.strip()]
            if len(before) >= 2 and all(out.cells[j].table < 0 for j in before[-2:]):
                group, sibling = (out.cells[j].words for j in before[-2:])
                parent = word_keys(ref.items[x].ctx)
                if group == [line, *parent] and any(k in unique and k != code for k in sibling):
                    line = ""
        elif " — " in label:
            *parents, leaf = label.split(" — ")
            keys = word_keys(leaf)
            parent = word_keys(parents[-1])
            if parent == previous:
                heading = previous
            if heading != parent:
                heading = []
                continue
            if line and prefix[:1] == [line]:
                prefix = prefix[1:]
                line = ""
        else:
            heading = []
            # Printed calculations can precede a bold total at the end of the line.
            if (line or m[5] == "►") and (
                total := re.fullmatch(
                    r"(?:Line \d+ (?:plus|minus) line \d+|Add lines \d+ to \d+)"
                    r"(?: \([^()]*\))?\.? \*\*([^*]+)(?:\*\*)?",
                    m[1],
                    re.I,
                )
            ):
                prefix = word_keys(total[1])
        previous = []
        # Printed limits can sit between the caption and its code.
        if prefix != keys and (note := re.fullmatch(r"(.+?)\s+\**\([^()]+\)\**", m[1])) and word_keys(note[1]) == keys:
            if not paper:
                paper = ref.printed_words
            if " " + " ".join(prefix + [code.casefold()]) + " " in paper:
                prefix = keys
        if prefix != keys:
            continue
        # A summary can repeat the total without the line number.
        # Check its value against the complete row in either order.
        if line and not m[3] and not m[5]:
            echoes.setdefault(code, set()).add(m[4])
            continue
        seen[code] += 1
        if m[3] and m[3] != line:
            results[x] = None
        if (m[3] and m[5]) or (m[3] or m[5] or "").rstrip("►") != line:
            continue
        if not re.fullmatch(r"\[_{2,}\]|[-+−]?\d[\d,.]*[.,]\d{2}", m[4]):
            continue
        results[x] = out.read(c, *m.span(4))
    # A second copy can lose its code or amount. Count full caption
    # prefixes even when the malformed copy cannot be read.
    for code in bound:
        x, _, title = unique[code]
        keys_of_title = word_keys(title)
        if sum(words[: len(keys_of_title)] == keys_of_title for words in starts.get(keys_of_title[0], [])) != 1:
            results[x] = None
    for code, count in seen.items():
        x = unique[code][0]
        if x in results and (
            count > 1 or (code in echoes and (rd := results[x]) is not None and echoes[code] != {rd.text})
        ):
            results[x] = None
    return results


def _numbered_row_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a row code and caption followed by a numbered amount with printed cents."""
    fields: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for x, it in ref.caption_fields:
        if (pair := _ROW_COLUMN.fullmatch(it.path)) and pair[2]:
            fields.setdefault((pair[1].casefold(), *word_keys(pair[3])), {}).setdefault(pair[2], []).append(x)
    if not fields:
        return {}
    result: dict[int, Reading | None] = {}
    counts = Counter(out.toks[c.first].key for c in out.cells if c.first <= c.last)
    for i, c in enumerate(out.cells):
        heading = tuple(c.words)
        if c.table >= 0 or heading not in fields or counts[heading[0]] != 1:
            continue
        # The column title may be a description supplied by the annotator.
        # Require a printed column number and a distinct cents placeholder.
        seen: set[str] = set()
        for j in range(i + 1, len(out.cells)):
            row = out.cells[j]
            if row.table >= 0 or ":" not in row.text:
                break
            if row.first <= row.last and re.fullmatch(r"[a-z]+[0-9]+", out.toks[row.first].key):
                break
            key, _, answer = row.text.partition(":")
            number = key.strip()
            xs = fields[heading].get(number, [])
            if len(xs) != 1:
                continue
            x = xs[0]
            if number in seen:
                result[x] = None
                continue
            seen.add(number)
            if m := re.fullmatch(r"\s*(\[_{2,}\]|[-+−]?\d+(?:\.\d{3})*)\s+,00\s*", answer):
                start = len(key) + 1 + m.start(1)
                toks = [t for t in row.tokens if start <= out.toks[t].start < start + len(m[1])]
                result[x] = Reading(toks, m[1])
    return result


def _paired_currency_masks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two side-by-side numbered captions can precede both amounts in the same order."""
    labels: dict[str, int] = {}
    for x, it in ref.root_fields:
        if re.fullmatch(r"\d+ .+", it.label):
            labels[it.label] = x if it.label not in labels else -1
    cells = [c for c in out.cells if c.text.strip()]
    lines = [c.text.strip() for c in cells]
    paper = " ".join(ref.page_text.split())
    ids = Counter(m[1] for line in lines if (m := re.match(r"[#* -]*(\d+)(?=\s|$|[*£$€¥])", line)))
    result: dict[int, Reading | None] = {}
    for j in range(4, len(cells)):
        if lines[j] not in {"£", "$", "€", "¥"} or not lines[j - 4].isdigit() or not lines[j - 2].isdigit():
            continue
        left = " ".join(lines[j - 4 : j - 2])
        right = " ".join(lines[j - 2 : j])
        if min(labels.get(left, -1), labels.get(right, -1)) < 0 or left == right:
            continue
        mask = re.escape(lines[j]) + r" [.,•·] 0 0"
        if not re.search(rf"(?<!\S){re.escape(left + ' ' + right)} {mask} {mask}(?!\S)", paper):
            continue
        a, b = labels[left], labels[right]
        if any(c.table >= 0 for c in cells[j - 4 : j + 4]):
            continue
        result[a] = result[b] = None
        if ids[lines[j - 4]] != 1 or ids[lines[j - 2]] != 1:
            continue
        if j + 4 > len(lines) or lines[j + 2] != lines[j]:
            continue
        if j + 4 < len(lines):
            # A third amount cannot be mistaken for another question number.
            footer = " ".join(lines[j + 4 :])
            # A printed information icon may be absent from the source text layer.
            if lines[j + 4] in {"i", "ⓘ"} and len(footer.split()) >= 5:
                footer = " ".join(lines[j + 5 :])
            closing = footer[0].isalpha() and paper.endswith(" " + footer)
            if not closing and (not lines[j + 4].isdigit() or " ".join(lines[j + 4 : j + 6]) not in labels):
                continue
        for x, i in ((a, j + 1), (b, j + 3)):
            if re.fullmatch(r"[.,•·]\s*00", lines[i]):
                result[x] = Reading([], "")
            elif re.fullmatch(r"[-+−]?\d+\s*[.,]\s*00", lines[i]):
                result[x] = out.read(cells[i], 0)
    return result


def _repeated_currency_frames(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two printed currency masks under a numbered caption can precede one complete amount."""
    if not ref.page_text or not re.search(r"[$£€¥]\s*[.,•·]\s*0\s*0\s*[$£€¥]", ref.page_text):
        return {}
    # Repeated masks must immediately follow this caption in the source,
    # including its printed number. A stray 00 is a conflicting amount.
    frames = re.split(r"([$£€¥])\s*[.,•·]\s*0\s*0\b", ref.page_text)
    pairs = [
        (word_keys(frames[j - 1]), frames[j])
        for j in range(1, len(frames) - 2, 2)
        if not frames[j + 1].strip() and frames[j] == frames[j + 2]
    ]
    keys = [t.key for t in out.toks]
    text = " " + " ".join(keys) + " "
    results: dict[int, Reading | None] = {}
    for x, it in ref.caption_fields:
        if not re.match(r"\d+(?:\.\d+)? ", it.label):
            continue
        name = word_keys(it.label)
        frames_for_label = [symbol for words, symbol in pairs if words[-len(name) :] == name]
        if len(name) < 4 or len(frames_for_label) != 1 or text.count(" " + " ".join(name) + " ") != 1:
            continue
        symbol = frames_for_label[0]
        for j, c in out.lines:
            if c.text.strip() != symbol or c.first < len(name) or keys[c.first - len(name) : c.first] != name:
                continue
            if j < 1 or out.cells[j - 1].last != c.first - 1 or out.cells[j - 1].first > out.cells[j - 1].last:
                continue
            # The first mask contains cents only. The second must show
            # a single complete amount between the symbol and cents.
            if j + 2 >= len(out.cells) or not (
                mask := re.fullmatch(r"[.,•·・]\s*(\d+)", out.cells[j + 1].text.strip())
            ):
                continue
            i = j + 2
            while i < len(out.cells) and not out.cells[i].text.strip():
                i += 1
            if i >= len(out.cells) or not out.cells[i].text.strip().startswith(symbol):
                continue
            split = out.cells[i].text.strip() == symbol
            end = i + int(split)
            if end >= len(out.cells) or any(row.table >= 0 for row in out.cells[j : end + 1]):
                continue
            line = out.cells[end]
            amount = line.text.strip() if split else line.text.strip()[1:].strip()
            results[x] = None
            if mask[1] != "00" or not re.fullmatch(r"\d+\s*[.,]\s*00", amount):
                continue
            tail = out.next_line(end)
            if tail >= 0 and not re.match(r"\d{1,3}(?:\.\d+)?(?:\s+[A-Za-z]|$)", out.cells[tail].text.strip()):
                continue
            if tail >= 0 and re.fullmatch(r"\d{1,3}(?:\.\d+)?", out.cells[tail].text.strip()):
                title = out.next_line(tail)
                if title < 0 or not re.match(r"[A-Za-z]", out.cells[title].text.strip()):
                    continue
            results[x] = out.read(line)
    results.update(_paired_currency_masks(ref, out))
    return results


def _printed_amount_frames(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an explicit answer outside a printed amount mask or a short unit suffix."""
    if not ref.page_text or not any("□□" in c.text or "（" in c.text or "。" in c.text for c in out.cells):
        return {}
    titles: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not it.ctx and it.table < 0 and not it.location and not it.indexed_cell:
            titles.setdefault(tuple(word_keys(it.label)), []).append(x)
    paper = re.sub(r"\s+|□[□,.]*□", "", ref.page_text)
    results: dict[int, Reading | None] = {}
    counts = Counter(c.text.partition("：")[0].strip() for c in out.cells if c.table < 0 and "：" in c.text)
    for c in out.cells:
        if c.table >= 0:
            continue
        # The printed field code, caption, optional formula and unit must
        # agree with the source. Never treat a formula operand as the value.
        if m := re.fullmatch(
            r"\s*([（(][A-Z]\d+[)）])([^:：=]+)([:：]|=[^=]+=)\s*(?:[□,.~]+)?([（(]\w{1,4}[)）])\s*"
            r"(\[_{2,}\]|[-−+]?\d[\d,]*(?:\.\d+)?)\s*(?:[☐☒]\s*\D+)?",
            c.text,
        ):
            if "□□" not in ref.page_text or "".join("".join(m.groups()[:4]).split()) not in paper:
                continue
            label, answer, start = m[2], m[5], m.start(5)
        elif m := re.fullmatch(
            r"([^：]+)：\s*(?:\[_{2,}\]|_{2,})\s*([^\W\d_]{1,3}。)(?:\s*\[_{2,}\])?", c.text.strip()
        ):
            # A unit on the printed form may follow, or sit between, blank markers.
            if "".join((m[1] + "：" + m[2]).split()) not in paper:
                continue
            label, answer, start = m[1], "", 0
        else:
            continue
        xs = titles.get(tuple(word_keys(label)), [])
        if len(xs) != 1:
            continue
        x = xs[0]
        if not answer and counts[label] > 1:
            results[x] = None
            continue
        tokens = [j for j in c.tokens if start <= out.toks[j].start < start + len(answer)]
        results[x] = Reading(tokens, answer) if x not in results else None
    return results


def _joint_amount_heading(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """'A and B fees £10' followed immediately by 'B fees £7' identifies both amounts."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items[:-1]):
        nxt = ref.items[x + 1]
        if not it.ctx or any(t.kind != "text" or t.location or t.table >= 0 or t.indexed_cell for t in (it, nxt)):
            continue
        a, b = word_keys(it.label), word_keys(nxt.label)
        if len(a) < 3 or a == b or a[1:] != b[1:] or (nxt.ctx and nxt.ctx != it.ctx):
            continue
        heading = word_keys(it.ctx)
        if heading[-len(b) - 2 :] != [a[0], "and", *b]:
            continue
        # A separate first caption takes precedence. Require a single
        # combined heading and a single independent second caption.
        keys = " " + " ".join(tok.key for tok in out.toks) + " "
        if [keys.count(" " + " ".join(words) + " ") for words in (heading, a, b)] != [1, 0, 2]:
            continue
        for i, c in out.lines:
            if c.words[: len(heading)] != heading:
                continue
            j = out.next_line(i)
            if j < 0 or out.cells[j].words[: len(b)] != b:
                continue
            tail = out.next_line(j)
            if tail >= 0 and re.fullmatch(r"[£$€¥]?\s*[-+−]?\d[\d.,]*", out.cells[tail].text.strip()):
                result[x] = result[x + 1] = None
                continue
            for y, line, prefix in ((x, c, heading), (x + 1, out.cells[j], b)):
                if line.marks:
                    result[y] = None
                    continue
                start = out.toks[line.first + len(prefix) - 1].end
                rest = line.text[start:]
                result[y] = (
                    out.read(line, start) if re.fullmatch(r"\s*[:* ]*[$£€¥]\s*[-+−]?\d[\d.,]*\s*", rest) else None
                )
            break
    return result


def _question_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """The amount after a numbered question is independent of the options below it."""
    captions: dict[tuple[str, ...], list[int]] = {}
    for x, it in ref.root_fields:
        if re.fullmatch(r"(?:\d+[a-z]?|[a-z]) [^?]+\?", it.label) and len(title := word_keys(it.label)) >= 4:
            captions.setdefault(tuple(title), []).append(x)
    results: dict[int, Reading | None] = {}
    if not captions:
        return results
    repeats: dict[int, int] = {}
    for ci, c in out.lines:
        if "?" not in c.text:
            continue
        question, _, rest = c.text.partition("?")
        title = word_keys(question)
        if not title:
            continue
        if len(title) > 1 and title[0].isdigit() and re.fullmatch("[a-z]", title[1]):
            title[:2] = [title[0] + title[1]]
        xs = captions.get(tuple(title), [])
        if len(xs) != 1:
            continue
        x = xs[0]
        # Some lists repeat the complete prompt for the amount immediately
        # below its checkbox group. Stop at the first non-option line.
        end = ci + 1
        while end < len(out.cells):
            row = out.cells[end]
            if row.table >= 0 or row.first > row.last or not out.toks[row.first].box:
                break
            end += 1
        repeated = repeats.get(x) == ci
        if not repeated and end == ci + 1 and x not in results:
            continue
        answer = re.fullmatch(r"\**\s*[:：]?\**\s*(\[_{2,}\]|_{2,}|[-+−]?\d[\d.,]*)\s*", rest)
        if answer:
            reading = out.read(c, len(question) + 1 + answer.start(1))
            results[x] = reading if repeated or x not in results else None
            repeats.pop(x, None)
        elif not rest.strip("* ：:") and any(
            it.kind == "box" and it.ctx == ref.items[x].label.partition(" ")[2] for it in ref.items
        ):
            if x not in results:
                repeats[x] = end
            results[x] = None
    return results


def _lettered_currency_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An amount may be repeated under its full heading and its lettered row inside one table cell."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind != "text"
            or it.location
            or not it.ctx
            or not (m := re.fullmatch(r"([a-z]\) [^:]+?)\s*:\s*[A-Z]?[$€£]", it.label))
        ):
            continue
        if sum(q.label == it.label for q in ref.items) != 1:
            continue
        label = re.compile(r"^[ \t]*" + re.escape(m[1]) + r"[ \t]*:[ \t]*(.*)$", re.M)
        hits = [(c, v) for c in out.cells for v in label.finditer(c.text)]
        if not hits:
            continue
        c, v = hits[0]
        if c.table < 0 or not re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", v[1].strip()):
            continue
        headings = re.findall(r"^[ \t]*" + re.escape(it.ctx) + r"[ \t]*:[ \t]*(.*)$", c.text, re.M | re.I)
        if len(headings) >= 2 and re.search(r"^" + re.escape(it.ctx) + ":", c.text[: v.start()], re.M | re.I):
            if len(hits) > 1:
                result[x] = None
                continue
            tok = out.read(c, *v.span(1)).toks
            result[x] = Reading(tok, v[1].strip()) if len({h.strip() for h in headings}) == 1 else None
    return result


def _wrapped_amount_notes(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match an empty money box between a wrapped caption and a printed side note."""
    result: dict[int, Reading | None] = {}
    if not ref.page_text:
        return result
    for x, it in enumerate(ref.items[:-1]):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if not (label := re.fullmatch(r"([^—]+) (\d+\.\d+[A-Z]) ([^\d]+)", it.label)):
            continue
        stop = word_keys(ref.items[x + 1].label)
        if len(stop) < 3 or not re.fullmatch(r"[a-z]+\d+", stop[0]):
            continue
        caption, code, title = label.groups()
        # The printed text layer is row-major. The heading sits over
        # the box, with the caption to its left and an instruction to its right.
        rows = [re.split(r"\s{2,}", line.strip()) for line in ref.page_text.splitlines()]
        notes = [
            (c[1], b[1] + " " + c[2])
            for a, b, c in zip(rows, rows[1:], rows[2:], strict=False)
            if (len(a), len(b), len(c)) == (2, 2, 3)
            and a[1] == title
            and b[0] == code
            and c[1] in {"£", "€", "$"}
            and a[0] + " " + c[0] == caption
        ]
        if len(notes) != 1:
            continue
        [(currency, note)] = notes
        cells = [" ".join(c.text.replace("**", "").split()) for c in out.cells if c.text.strip()]
        starts = [i for i, t in enumerate(cells) if t == caption]
        ends = [i for i, t in enumerate(cells) if word_keys(t)[:1] == stop[:1]]
        if len(starts) != 1 or len(ends) != 1:
            continue
        first, end = starts[0], ends[0]
        if first and cells[first - 1] == title:
            first -= 1
        if (
            end <= first
            or not cells[end].lstrip("#* -").casefold().startswith(stop[0])
            or word_keys(" ".join(cells[end : end + 2]))[:3] != stop[:3]
        ):
            continue
        # An option or printed guidance from the following question
        # may precede its number. No digit or currency may be skipped.
        paper = " ".join(ref.page_text.split())
        tail = cells[end - 2 : end]
        if (
            len(tail) == 2
            and sum(t.isalpha() for t in tail) == 1
            and all(re.fullmatch(r"[A-Za-z ,]+", t) and t in paper for t in tail)
        ):
            end -= 2
        body = " " + " ".join(cells[first:end]) + " "
        parts = [f" {v} " for v in (caption, title, code, note)]
        if not all(body.count(part) == 1 for part in parts):
            continue
        for part in parts:
            body = body.replace(part, " ")
        # A detached competing answer can sit before the prompt or
        # beyond the following question. Neither copy has priority.
        outside = " ".join(cells[:first] + cells[end:])
        other = rf"\b{re.escape(code)}\b\s*[:=]?\s*[$€£+−0-9-]"
        if caption in outside or title in outside or re.search(other, outside, re.I):
            result[x] = None
            continue
        if first and re.search(r"[$€£]|(?:^|\[_{2,}\])\s*[-+−]?\d[\d,. ]*$", cells[first - 1]):
            result[x] = None
            continue
        if body.strip() in {currency, "[___]", currency + " [___]"}:
            result[x] = Reading([], "")
        elif any(t in body for t in CHECKED_CHARS):
            result[x] = None
    return result


def _instruction_block_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an answer after an entire printed numbered paragraph and its bullet list."""
    if not ref.page_text:
        return {}
    starts = [
        (i, m[1]) for i, c in enumerate(out.cells) if c.table < 0 and (m := re.match(r"\*\*(\d{1,3})\. ", c.text))
    ]
    if len(starts) < 2:
        return {}
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not it.ctx and not it.location and not it.indexed_cell:
            labels.setdefault(tuple(word_keys(it.label)), []).append(x)
    paper = ref.printed_words
    results: dict[int, Reading | None] = {}
    for (i, line), (end, following) in zip(starts, starts[1:], strict=False):
        if int(following) != int(line) + 1 or end - i < 3:
            continue
        block = [c for c in out.cells[i:end] if c.text.strip()]
        if any(c.table >= 0 for c in block) or not any(c.text.startswith("- ") for c in block):
            continue
        title = tuple(word_keys(block[0].text[2:].partition("**")[0]))
        xs = labels.get(title, [])
        if len(xs) != 1:
            continue
        x = xs[0]
        if x in results:
            results[x] = None
            continue
        last = block[-1]
        answer = re.search(r"\s(\[_{2,}\]|[-−]?\d[\d,]*\.\d{2})\s*$", last.text)
        if not answer:
            continue
        instructions = " ".join([*(c.text for c in block[:-1]), last.text[: answer.start()]])
        # Include the following row number to exclude partial instructions
        # ending in a printed amount which could look like an answer.
        if "[__" not in instructions and " " + " ".join(word_keys(instructions)) + " " + following + " " in paper:
            results[x] = out.read(last, answer.start(1))
    return results


def _equation_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind the amounts before and after the equals sign of a printed formula."""
    if not ref.page_text or "=" not in ref.page_text:
        return {}
    decimal = r"([-−]?\d[\d,]*\.\d{2})"
    scale = re.compile(r"(\d{1,3}) (.+?) ► " + decimal + r" (× \d+%) = " + decimal)
    operand = r"(?:\s+" + decimal + ")?"
    subtract = re.compile(r"(\d{1,3}) ([^:]+:)" + operand + r"\s+[–−-] ([^:]+:)" + operand + r"\s+= " + decimal)
    numbered = re.compile(r"(.+?)\s+=\s+(\d{1,3}) " + decimal)
    split_scale = re.compile(decimal + r" (× \d+%) =" + operand + r"\s*")
    note = re.compile(r"\s*[-* ]*\[(\d+)\]\s+(.+?)\**:\s*")
    result_line = re.compile(r"\s*[-*: ]*\[(\d+)\] = " + decimal)
    fields: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not it.location and not it.indexed_cell and it.table < 0:
            fields.setdefault(tuple(word_keys(it.label)), []).append(x)
    result: dict[int, Reading | None] = {}
    paper = {" ".join(line.split()) for line in ref.page_text.splitlines()}
    for ci, c in out.lines:
        if " =" not in c.text:
            continue
        if m := numbered.fullmatch(c.text):
            # A matching caption with an explicit conflicting margin number
            # must not fall through to a caption-only reading of the amount.
            prefix = " ".join(m[1].split()) + " = "
            rows = [line[len(prefix) :] for line in paper if line.startswith(prefix)]
            if len(rows) == 1 and rows[0].isdigit():
                xs = fields.get(tuple(word_keys(rows[0] + " " + m[1])), [])
                if len(xs) == 1:
                    x = xs[0]
                    result[x] = out.read(c, m.start(3)) if rows[0] == m[2] and x not in result else None
                    continue
        if (
            (m := split_scale.fullmatch(c.text))
            and 0 < ci < len(out.cells) - 1
            and out.cells[ci - 1].table < 0
            and out.cells[ci + 1].table < 0
        ):
            # The scale factor and both entries can be on a line between
            # their printed caption and the right-margin row identifier.
            title, code = out.cells[ci - 1].text.strip(), out.cells[ci + 1].text.strip()
            if not code.isdigit():
                continue
            formula = f"{title} ► {m[2]} = {code}"
            parts = {1: title, 3: f"{code} {m[2]}"}
            # A corrupt operator or margin number spoils the result
            # caption but leaves the separately labelled input intact.
            if " ".join(formula.split()) not in paper:
                prefix = " ".join(title.split()) + " ► "
                rows = [line[len(prefix) :] for line in paper if line.startswith(prefix)]
                if len(rows) != 1 or not (printed := re.fullmatch(r"(× \d+%) = (\d+)", rows[0])):
                    continue
                if m[2] != printed[1] and code != printed[2]:
                    continue
                parts = {1: title}
                formula = prefix + rows[0]
        elif (
            (m := result_line.fullmatch(c.text))
            and ci
            and out.cells[ci - 1].table < 0
            and (foot := note.fullmatch(out.cells[ci - 1].text))
        ):
            # Lists can put a numbered note before its expression and
            # the result on a separate line identified by the row code.
            formula = f"{foot[2]} {foot[1]} = {m[1]}"
            parts = {2: f"{m[1]} {foot[2]} {foot[1]}"}
        elif m := scale.fullmatch(c.text):
            formula = f"{m[2]} ► {m[4]} = {m[1]}"
            parts = {3: m[2], 5: f"{m[1]} {m[4]}"}
        elif m := subtract.fullmatch(c.text):
            formula = f"{m[2]} - {m[4]} = {m[1]}"
            parts = {3: m[2], 5: m[4], 6: f"{m[1]} {m[2]} {m[4]}"}
        else:
            continue
        # The unfilled page has the row number in the margin. Removing the
        # answer slots must leave that exact formula, including the operator.
        if " ".join(formula.split()) not in paper:
            continue
        owners = {g: fields.get(tuple(word_keys(title)), []) for g, title in parts.items()}
        if any(len(xs) != 1 for xs in owners.values()):
            continue
        for g, (x,) in owners.items():
            if m[g] is None:
                result[x] = None
                continue
            tokens = [j for j in c.tokens if m.start(g) <= out.toks[j].start < m.end(g)]
            result[x] = Reading(tokens, m[g]) if x not in result else None
    return result


def _numbered_detail_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered amount may span the caption row and a separate line of details."""
    result: dict[int, Reading | None] = {}
    if not out.grids:
        return result
    for x, it in enumerate(ref.items[:-1]):
        p, q = it.location, ref.items[x + 1].location
        if not p or not q or not p.number or p.after or not q.after or p.anchor != q.anchor or p.number != q.number:
            continue
        if it.kind != "text" or ref.items[x + 1].kind != "text" or len(word_keys(p.anchor)) < 3:
            continue
        ids = [out.tcell[j] for j, t in enumerate(out.toks) if t.key == p.number.casefold()]
        if len(ids) != 1:
            continue
        code = out.cells[ids[0]]
        if code.table < 0 or code.text.strip() != p.number:
            continue
        grid, i, j = out.grids[code.table], code.row, code.col
        if i + 1 >= len(grid) or len(grid[i]) != len(grid[i + 1]) or j + 1 >= len(grid[i]):
            continue
        row, below = grid[i : i + 2]
        if -1 in row or -1 in below or not out.cells[below[j + 1]].rowspanned:
            continue
        # The detail is directly under the caption. Other populated
        # cells or a competing entry under the code break ownership.
        labels = [c for c in row[:j] if out.cells[c].text.strip()]
        if not labels or any(out.cells[c].text.strip() for c in row[j + 2 :]):
            continue
        if word_keys(" ".join(out.cells[c].text for c in labels)) != word_keys(p.anchor):
            continue
        detail = below[row.index(labels[-1])]
        if out.cells[detail].rowspanned or out.cells[detail].colspanned:
            continue
        if any(out.cells[c].text.strip() for c in below if c != detail):
            continue
        if any(out.cells[c].colspanned != out.cells[d].colspanned for c, d in zip(row, below, strict=True)):
            continue
        result[x] = out.read(out.cells[row[j + 1]], 0)
        result[x + 1] = out.read(out.cells[detail])
    return result


def _anchored_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read fields after explicit instructions, bounded by the line end or another printed phrase."""
    results: dict[int, Reading | None] = {}
    for x, loc in ref.positioned_fields:
        if not loc.anchor or loc.header or loc.width or loc.option or not (loc.number or loc.after or loc.inline):
            continue
        if (
            loc.after
            and "/" in loc.anchor
            and not loc.number
            and not loc.until
            and any(word_keys(q.label) == word_keys(loc.anchor.split("/")[0]) for q in ref.items if q.kind == "box")
        ):
            continue
        anchor, until = word_keys(loc.anchor), word_keys(loc.until)
        # A printed prefix and two different box numbers also identify
        # consecutive fields when the second ID starts the next line.
        pair = len(anchor) == 2 and anchor[-1].isdigit() and loc.number.isdigit() and loc.number != anchor[-1]
        if (len(anchor) + len(until) < 3 and not pair) or not any(k.isalpha() for k in anchor):
            continue
        matches = []
        for i, c in out.lines:
            if c.last < c.first:
                continue
            toks = out.cells[i].word_tokens
            keys = [out.toks[j].key for j in toks]
            for j in range(len(keys) - len(anchor) + 1):
                if keys[j : j + len(anchor)] != anchor or (len(anchor) == 1 and j and not until):
                    continue
                start = out.toks[toks[j + len(anchor) - 1]].end
                if until:
                    for m in range(j + len(anchor), len(keys) - len(until) + 1):
                        if keys[m : m + len(anchor)] == anchor:
                            break
                        if keys[m : m + len(until)] == until:
                            matches.append((i, start, out.toks[toks[m]].start))
                else:
                    matches.append((i, start, len(c.text)))
        if not matches:
            continue
        if len(matches) in (2, 3) and not until and len(anchor) >= 3:
            # One printed caption can be repeated once for its checkbox
            # and once for its entry. Never choose between two answers.
            (i, _, _), (j, offset, _) = matches[-2:]
            # A bare heading can introduce both copies. It cannot itself
            # carry an answer or mark.
            h, start, _ = matches[0]
            heading = out.cells[h]
            a, b = out.cells[i], out.cells[j]
            marks = a.marks
            title = [out.toks[t].key for t in out.cells[j].word_tokens if out.toks[t].end <= offset]
            if (
                (
                    len(matches) == 2
                    or (
                        out.next_line(h) == i
                        and out.cells[h].words == title
                        and not heading.marks
                        and not _BLANK_MARK.search(heading.text)
                        and re.fullmatch(r"[.:*\s]+", heading.text[start:])
                    )
                )
                and out.next_line(i) == j
                and marks in ([a.first], [a.last])
                and not _BLANK_MARK.search(a.text)
                and not b.marks
                and title == out.cells[i].words
                and (not loc.number or title[0] == loc.number)
                and sum(q.kind == "box" and word_keys(q.label)[-len(anchor) :] == anchor for q in ref.items) == 1
            ):
                answer = re.fullmatch(r"[.:*\s]+(\[_{2,}\]|[-+−]?\d+(?:[,.]\d+)*)\s*", b.text[offset:])
                if answer:
                    results[x] = out.read(b, offset + answer.start(1))
                    continue
        if len(matches) != 1:
            results[x] = None
            continue
        ci, offset, end = matches[0]
        cell = out.cells[ci]
        tail = cell.text[offset:end]
        if loc.inline and until and not loc.number:
            # Printed text can abut both sides of an inline entry. Only
            # a standalone marker inside these boundaries proves a blank.
            ts = out.read(cell, offset, end).toks
            if re.fullmatch(r"\s*\[_{2,}\]\s*", tail):
                results[x] = Reading([], "")
            else:
                results[x] = Reading(ts, tail.strip()) if ts and not _BLANK_MARK.search(tail) else None
            continue
        if loc.number and loc.after:
            # A colon can introduce details, with the amount on a separate
            # line. Require the exact repeated identifier on that next line.
            after = re.match(r"[.*]*:\s+", tail)
            following = out.next_line(ci)
            code = r"\s*\**" + re.escape(loc.number) + r"\**(?:\s*:\s*|\s+)(?:\[_{2,}\]|[-+−]?\d+(?:[,.]\d+)*)\s*"
            if after and following >= 0 and re.fullmatch(code, out.cells[following].text, re.I):
                results[x] = out.read(cell, offset + after.end())
            continue
        if loc.number:
            # A description may fill the rest of the line after a colon.
            # Only the immediately following, explicitly numbered amount belongs here.
            inline = re.fullmatch(r"\s*:\s+[^:]*?\s+(" + re.escape(loc.number) + r"\s+\S+)", tail, re.I)
            if inline:
                offset += inline.start(1)
                tail = inline[1]
            elif (
                re.fullmatch(r"[\s.):*☐☒—]*(?:\[_{2,}\])?", tail)
                or re.match(r"\s*:\s+", tail)
                or (
                    loc.anchor.endswith(")")
                    and re.match(r"\)\s*:\s+", tail)
                    and loc.number.casefold() not in word_keys(tail)
                )
            ):
                ci = out.next_line(ci)
                if ci < 0:
                    continue
                cell, offset = out.cells[ci], 0
                tail = cell.text
            number_match = re.match(r"[\s.):*☐☒—]*" + re.escape(loc.number) + r"\**(?:\s*:\s*|\s+)", tail, re.I)
            if not number_match:
                continue
            offset += number_match.end()
            following = out.next_line(ci)
            if following >= 0 and out.cells[following].words[:1] == [loc.number]:
                results[x] = None
                continue
            end = len(cell.text)
        else:
            gap = re.match(r"[.:,)*\s]*\s+", tail)
            if not gap:
                continue
            offset += gap.end()
        raw = cell.text[offset:end].strip()
        if until:
            raw = raw.removesuffix(",").strip()
        if re.fullmatch(r"(?:[☐☒]\s*(?:\[_{2,}\]\s+)?)?\[_{2,}\]", raw):
            results[x] = Reading([], "")
        elif until and raw and re.fullmatch(r"[\w.'’ -]+", raw):
            results[x] = Reading([j for j in out.cells[ci].word_tokens if offset <= out.toks[j].start < end], raw)
        elif re.fullmatch(r"[-+−]?\d+(?:[,.]\d+)*", raw):
            results[x] = out.read(cell, offset)
    return results


def _bounded_calculations(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A box code and amount can move together just before their caption."""
    results: dict[int, Reading | None] = {}
    for x, it in ref.root_fields:
        if not it.printed_value_prefix or not (m := re.fullmatch(r"(.+) (\d+\.\d+)", it.label)):
            continue
        caption, code = m.groups()
        if not re.search(r"\d+\.\d+", it.printed_value_prefix):
            continue
        paper = [" ".join(s.split()).replace("’", "'") for s in ref.page_text.splitlines()]
        cells = [c for c in out.cells if c.text.strip()]
        texts = [" ".join(c.text.replace("**", "").strip(" #").split()).replace("’", "'") for c in cells]
        hits = [j for j, t in enumerate(texts) if code in t]
        titles = [j for j, t in enumerate(texts) if caption in t]
        if len(hits) != 1 or len(titles) != 1 or sum(it.label == item.label for item in ref.items) != 1:
            continue
        j, k = hits[0], titles[0]
        if not (amount := re.fullmatch(rf"(.*?){re.escape(code)} ([$£€¥])\s*([+−-]?\d[\d,.]*)", texts[j])):
            continue
        row = f"{it.label} {amount[2]}"
        if paper.count(row) != 1 or paper[-1] == row:
            continue
        start, stop = min(j, k), max(j, k) + 1
        if stop >= len(cells) or texts[stop] != paper[paper.index(row) + 1] or len(word_keys(texts[stop])) < 3:
            continue
        if any((c.table, c.row) != (cells[j].table, cells[j].row) for c in cells[start:stop]):
            continue
        # The subtotal needs its own row or a clearly separate preceding
        # code and amount. A second unowned answer leaves the row ambiguous.
        if cells[j].table >= 0:
            if -1 in out.grids[cells[j].table][cells[j].row] or any(c.rowspanned for c in cells[start:stop]):
                continue
            if any((c.table, c.row) == (cells[j].table, cells[j].row) for c in cells[:start]):
                continue
        else:
            edge = start - int(start > 0 and texts[start - 1] == it.printed_value_prefix)
            if edge:
                previous = texts[edge - 1]
                if edge >= 2 and re.fullmatch(r"\d+\.\d+", texts[edge - 2]):
                    previous = texts[edge - 2] + " " + previous
                if not re.search(r"\d+\.\d+\s*[$£€¥]\s*[+−-]?\d[\d,.]*$", previous):
                    continue
        block = " ".join(texts[start:j] + [amount[1] + code] + texts[j + 1 : stop])
        if block not in (f"{caption} {it.printed_value_prefix} {code}", f"{code} {caption}"):
            continue
        c = cells[j]
        if c.text.rstrip().endswith(amount[3]):
            results[x] = out.read(c, len(c.text.rstrip()) - len(amount[3]))
    return results


def _dotted_amount_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A dotted box ID can precede or follow a printed calculation."""
    titles: dict[tuple[str, ...], list[tuple[int, str, list[str]]]] = {}
    headings: dict[str, list[tuple[int, str]]] = {}
    for x, it in ref.root_fields:
        if m := re.fullmatch(r"(\d+\.\d+) (.+)", it.label):
            code, caption = m[1], m[2]
            if not it.printed_value_prefix and ref.page_text:
                headings.setdefault("# " + caption, []).append((x, code))
        elif m := re.fullmatch(r"(.+) (\d+\.\d+)", it.label):
            code, caption = m[2], m[1]
        else:
            continue
        text = caption + " " + it.printed_value_prefix
        if not re.search(r"\d+\.\d+", text):
            continue
        for title in (text + " " + code, code + " " + text):
            titles.setdefault(tuple(word_keys(title)), []).append((x, code, re.findall(r"\d+\.\d+", title)))
    results: dict[int, Reading | None] = {}
    if not titles and not headings:
        return results
    # A second printing may leave the formula after the amount.
    # Treat a repeated standalone code as ambiguous in either order.
    lead = re.compile(r"\**(\d+\.\d+)\**(?=\s|[$£€¥]|$)")
    printed = Counter(m[1] for c in out.cells if (m := lead.match(c.text.strip())))
    # A block of headings can precede its block of amounts. Require
    # every printed title, dotted code and currency in the same order.
    if headings:
        paper = {" ".join(line.split()) for line in ref.page_text.splitlines()}
        amount_lines = [c for c in out.cells if c.text.strip()]
        seen = Counter(c.text.strip(" #*").partition(":")[0] for c in amount_lines)
        copies = Counter(code for c in amount_lines for code in re.findall(r"\b(\d+\.\d+)\**[:\s]*[$£€¥]", c.text))
        labels: list[str] = []
        for j, c in enumerate(amount_lines):
            text = c.text.strip()
            if c.table < 0 and text in headings:
                labels.append(text)
                continue
            if len(labels) >= 2 and j + len(labels) <= len(amount_lines):
                entries = {}
                for name, amount_row in zip(labels, amount_lines[j : j + len(labels)], strict=True):
                    if seen[name.strip(" #*")] != 1 or len(headings[name]) != 1 or amount_row.table >= 0:
                        break
                    x, code = headings[name][0]
                    amount_match = re.fullmatch(re.escape(code) + r"\s+([$£€¥])\s*([+−-]?\d[\d,.]*)", amount_row.text)
                    if (
                        printed[code] != 1
                        or copies[code] != 1
                        or not amount_match
                        or f"{name[2:]} {code} {amount_match[1]}" not in paper
                    ):
                        break
                    entries[x] = out.read(amount_row, amount_match.start(2))
                else:
                    results.update(entries)
            labels = []
    # The formula may be printed immediately above its code and amount.
    previous = ""
    for c in out.cells:
        text = c.text.strip()
        if c.table >= 0 and c.col:
            continue
        row = out.grids[c.table][c.row] if c.table >= 0 else []
        if row and (-1 in row or not text):
            previous = ""
        if not text or -1 in row:
            continue
        raw = " ".join(out.cells[ci].text.strip() for ci in row).strip() if row else text
        m = re.fullmatch(r"\**(\d+\.\d+)\**\s+[$£€¥]\s*([+−-]?\d[\d,.]*)", raw)
        if m and previous:
            label = previous + " " + m[1]
            matches = titles.get(tuple(word_keys(label)), [])
            if len(matches) == 1 and matches[0][1:] == (m[1], re.findall(r"\d+\.\d+", label)):
                x = matches[0][0]
                last = out.cells[row[-1]] if row else c
                if last.text.rstrip().endswith(m[2]):
                    offset = len(last.text.rstrip()) - len(m[2])
                    results[x] = out.read(last, offset) if x not in results and printed[m[1]] == 1 else None
        previous = raw
    for grid in out.grids:
        for row in grid:
            if -1 in row:
                continue
            cells = [ci for ci in row if out.cells[ci].text.strip()]
            if len(cells) < 2 or out.cells[cells[-1]].rowspanned:
                continue
            amount = out.cells[cells[-1]]
            if not re.fullmatch(r"[$£€¥]?\s*[+−-]?\s*\d[\d,.]*", amount.text.strip()):
                continue
            # A row can end with a separate total. Every preceding
            # term of its caption, formula and code must be present.
            for start in range(max(0, len(cells) - 5), len(cells) - 1):
                prefix = cells[start:-1]
                raw = " ".join(out.cells[ci].text for ci in prefix)
                matches = titles.get(tuple(word_keys(raw)), [])
                if not matches and len(prefix) == 2 and raw.rstrip().casefold().endswith(" total"):
                    matches = titles.get(tuple(word_keys(raw)[:-1]), [])
                if len(matches) == 1 and not re.search(r"[+−-]\s*[$£€¥]?\s*$", raw):
                    x, code, codes = matches[0]
                    if codes != re.findall(r"\d+\.\d+", raw) or not out.cells[prefix[0]].words:
                        continue
                    results[x] = out.read(amount) if x not in results and printed[code] < 2 else None
    return results


AMOUNTS_READERS = (
    _wrapped_amount_notes,
    _instruction_block_amounts,
    _equation_readings,
    _numbered_detail_rows,
    _anchored_amounts,
    _numbered_row_amounts,
    _numbered_amount_readings,
    _coded_grid_rows,
    _coded_amount_lines,
    _lettered_total_readings,
    _panel_amounts,
    _lettered_amounts,
    _spanning_numbered_amounts,
    _trailing_code_amounts,
    _anchored_unit_amounts,
    _choice_amounts,
    _positioned_amounts,
    _bounded_calculations,
    _dotted_amount_rows,
    _repeated_currency_frames,
    _printed_amount_frames,
    _joint_amount_heading,
    _question_amounts,
    _lettered_currency_lines,
    _alternative_amounts,
)
