"""Read the slots of sparse form rules from printed headings, field codes and row structure.

Each proposal maps reference item indices to readings or checkbox token indices.
A recognized but ambiguous field maps to None (or -1 for a mark). Unrecognized
layouts leave the ordinary caption and grid readers in charge.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .forms_v2 import (
    _ROW_COLUMN,
    CHECKED_CHARS,
    UNCHECKED_CHARS,
    Cell,
    Out,
    Reading,
    Reference,
    Tok,
    _cell_keys,
    _cell_tokens,
    _date_unit,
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
from .forms_v2_grids import _ordinal_table_readings


def _alternative_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind 'Caption $ [___] or 15 %' to a checkbox heading with a printed abbreviation."""
    fields: dict[tuple[str, tuple[str, ...]], dict[str, list[int]]] = {}
    headings: dict[str, list[tuple[str, ...]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and (abbr := re.search(r"\(([A-Z]{2,})\)$", it.label)):
            headings.setdefault(abbr[1], []).append(tuple(word_keys(it.label)))
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if rule := re.fullmatch(r"([A-Z]{2,}) — ([^—]+) ([$£€%])", _rule_path(it)):
            key = rule[1], tuple(word_keys(rule[2]))
            fields.setdefault(key, {}).setdefault(rule[3], []).append(x)
    if not fields or not headings:
        return {}

    headers = {labels[0]: code for code, labels in headings.items() if len(labels) == 1}
    seen: Counter[str] = Counter()
    owner = ""
    amount = r"(\[_{2,}\]|[-+−]?\d+(?:[.,]\d+)*)"
    line = re.compile(rf"\s*(.+?)\s+([$£€])\s*{amount}\s+or\s+{amount}\s*%\s*", re.I)
    results: dict[int, Reading | None] = {}
    for ci, cell in enumerate(out.cells):
        if cell.table >= 0:
            owner = ""
            continue
        if not cell.text.strip():
            continue
        if owner and (row := line.fullmatch(cell.text)):
            units = fields.get((owner, tuple(word_keys(row[1]))), {})
            if set(units) == {row[2], "%"} and all(len(xs) == 1 for xs in units.values()):
                for unit, j in ((row[2], 3), ("%", 4)):
                    [x] = units[unit]
                    a, b = row.span(j)
                    ts = [t for t in range(cell.first, cell.last + 1) if a <= out.toks[t].start < b]
                    results[x] = None if x in results else Reading(ts, row[j])
                continue
        owner = headers.get(tuple(_cell_keys(out, ci)), "")
        if owner:
            seen[owner] += 1
    # Once the paired structure is recognized, an absent section or
    # repeated owner cannot borrow answers from another heading.
    if results:
        for (code, _), units in fields.items():
            if code in headings and len(units) == 2 and "%" in units:
                for xs in units.values():
                    for x in xs:
                        if seen[code] != 1 or x not in results:
                            results[x] = None
    return results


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
            # The printed line number can repeat beside a unit after
            # the full caption. The explicit blank must still be present.
            if not (
                blank
                and _isdigits(head[0])
                and len(head) == n + 1
                and head[-1].isalpha()
                and " " + " ".join([*head[:n], head[0], head[-1]]) + " " in paper
            ):
                continue
        # A colon inside printed instructions can introduce a list or
        # an example. The printed sentence must end before the answer.
        if not blank and (len(head) >= len(words) or " " + " ".join(words[: len(head) + 1]) + " " in paper):
            continue
        result[x] = _line_reading(out, c, offset)
    return {x: rd for x, rd in result.items() if seen[x] == 1}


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


def _scoped_numbered_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind 'Agent 2 ...' to a numbered prompt under the correct person's heading."""
    fields: dict[str, list[tuple[int, list[str], list[str], list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{3}) ([^—]+ \d+) — ([^—]+ \d+) \(([^()]+)\)", _rule_path(it)):
            fields.setdefault(m[1], []).append((x, word_keys(m[2]), word_keys(m[3]), word_keys(m[4])))
    if not fields:
        return {}
    heading: list[str] = []
    prompt: list[str] = []
    found: dict[int, Reading | None] = {}
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            heading = _cell_keys(out, ci)[1:] if c.table < 0 else []
            prompt = []
            continue
        if c.last < c.first or not heading:
            continue
        words = _cell_keys(out, ci)
        if words and _isdigits(words[0]):
            prompt = words
            continue
        for x, owner, title, note in fields.get(prompt[0] if prompt else "", []):
            if (
                heading != owner
                or words[: len(title)] != title
                or not any(prompt[j : j + len(note)] == note for j in range(len(prompt)))
            ):
                continue
            # Some tables repeat record titles as headings. Only skip
            # complete sequences so that conflicting answers remain visible.
            peers = [t for _, person, t, _ in fields[prompt[0]] if person == owner and t != title]
            size = len(title)
            if len(words) > size and all(words[i : i + size] in peers for i in range(size, len(words), size)):
                continue
            value = _line_reading(out, c, out.toks[c.first + len(title) - 1].end)
            if not value.text and ci + 1 < len(out.cells):
                # An address may start on the next line. A second numbered
                # caption, a heading or an explicit blank ends this slot.
                nxt = out.cells[ci + 1]
                following = _cell_keys(out, ci + 1)
                if (
                    nxt.table < 0
                    and nxt.line == c.line + 1
                    and following
                    and not nxt.text.startswith("#")
                    and not _isdigits(following[0])
                    and following[: len(title) - 1] != title[:-1]
                    and not re.search(r"_{2,}|\.{4,}", c.text)
                ):
                    value = _line_reading(out, nxt, 0)
            if x in found and not value.text and words == title:
                if any(
                    0 <= j < len(out.cells) and out.cells[j].table < 0 and _cell_keys(out, j) in peers
                    for j in (ci - 1, ci + 1)
                ):
                    continue
            found[x] = value if value.text and x not in found else None
    return found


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


def _margin_row_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a margin number followed by a contiguous block of individually captioned lines."""
    groups: dict[str, dict[int, str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d{1,3}) ([^—]+)", it.label):
            groups.setdefault(m[1], {})[x] = m[2]
    groups = {k: g for k, g in groups.items() if len(set(g.values())) == len(g) >= 2}
    hits: dict[int, Reading | None] = {}
    if not groups:
        return hits
    seen: set[str] = set()
    for i, c in enumerate(out.cells):
        number = c.text.strip(" *")
        if c.table >= 0 or number not in groups:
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


def _dotted_date_ranges(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read paired German from/to dates under a dotted question number."""
    groups: dict[str, dict[int, str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d+(?:\.\d+)+) (.+)", it.label):
            groups.setdefault(m[1], {})[x] = m[2].removeprefix("ja, ")
    if not any(name == "bis" or name.endswith(" bis") for g in groups.values() for name in g.values()):
        return {}
    cells = [c for c in out.cells if c.text.strip()]
    slots: dict[str, dict[str, tuple[int, Reading | None]]] = {}
    headings: Counter[str] = Counter()
    section = ""
    for i, c in enumerate(cells):
        if c.table >= 0 or c.text.startswith("#"):
            section = ""
            continue
        if head := re.match(r"\**(\d+(?:\.\d+)+)\**\s+\w", c.text):
            section = head[1]
            headings[section] += 1
            continue
        if section not in groups:
            continue
        line = re.fullmatch(r"((?:\w+ )?vom|bis) (?:\(Tag Monat Jahr\)|Tag Monat Jahr): (.+)", c.text)
        if not line:
            line = re.fullmatch(r"(\w+): (.+)", c.text)
            if not line or line[1] in {"vom", "bis"}:
                continue
        block = slots.setdefault(section, {})
        block[line[1]] = (i, _line_reading(out, c, line.start(2))) if line[1] not in block else (-1, None)

    hits: dict[int, Reading | None] = {}
    for key, labels in slots.items():
        starts = [title for title in labels if title.split()[-1] == "vom"]
        if len(starts) != 1 or "bis" not in labels or headings[key] != 1:
            continue
        start = starts[0]
        first = labels[start][0]
        if first < 0 or first + 1 != labels["bis"][0]:
            continue
        # The second line may omit a shared qualifier. An additional
        # field must immediately follow the pair and carry its own caption.
        captions = {
            x: "bis" if title == start.removesuffix("vom") + "bis" else title for x, title in groups[key].items()
        }
        if len(set(captions.values())) != len(captions) or "bis" not in captions.values():
            continue
        for x, caption in captions.items():
            if caption in labels and first <= labels[caption][0] <= first + 2:
                hits[x] = labels[caption][1]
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
                if not row or row[0] < 0 or (index and row[0] != stub and out.cells[row[0]].text.strip()):
                    break
                for col, ci in enumerate(row[1:], 1):
                    if ci < 0 or _cell_keys(out, ci)[:1] != [period]:
                        continue
                    cell = out.cells[ci]
                    duplicate = y in results or x in results
                    results[y] = results[x] = None
                    year = re.match(r"\s*\w+(?:\s+(?:year|yr)[:.]?)?\s+(\d{4}|\[_{2,}\])", cell.text, re.I)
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
                            or (below[0] != stub and out.cells[below[0]].text.strip())
                            or _merged_cell(out, ci)
                            or _merged_cell(out, below[col])
                        ):
                            continue
                        target = out.cells[below[col]]
                        start = 0
                    amount = re.fullmatch(
                        r"\s*(?:amount[:.]?\s*)?([$£€])\s*([-+−]?\d[\d,.]*|\[_{2,}\])\s*",
                        target.text[start:],
                        re.I,
                    )
                    if not amount or amount[1] != unit:
                        continue
                    yr_toks = (
                        []
                        if year[1].startswith("[")
                        else [
                            t
                            for t in range(cell.first, cell.last + 1)
                            if year.start(1) <= out.toks[t].start < year.end(1)
                        ]
                    )
                    results[y] = Reading(yr_toks, year[1])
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
        owner_set = {tuple(word_keys(o)) for _, o, _ in named}
        heading: list[str] = []
        for c in out.cells:
            if c.table < 0:
                if c.text.startswith("#"):
                    heading = word_keys(c.text)
                else:
                    ks = word_keys(c.text)
                    tail = ks[1:] if ks and _isdigits(ks[0]) else ks
                    if tuple(tail) in owner_set:
                        heading = ks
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
                    named_pairs = [
                        (key, ci) for key, ci in zip(top[1:], row[1:], strict=True) if key or out.cells[ci].text.strip()
                    ]
                    named_keys = [key for key, _ in named_pairs]
                    if (
                        len(cols) != len(named_pairs)
                        or set(named_keys) != cols.keys()
                        or (section and section != word_keys(owner))
                        or len(row) != len(top)
                        or -1 in row
                        or any(_merged_cell(out, ci) for ci in row)
                    ):
                        results.update({xs[0]: None for xs in cols.values()})
                        continue
                    for key, ci in named_pairs:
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


def _repeated_pair_marks(out: Out, pairs: dict[tuple[str, str], dict[str, int]]) -> dict[int, int]:
    """Resolve repeated 'Prompt (instruction): A [ ] B [x]' lines by heading."""
    if len(pairs) < 2:
        return {}
    headings = [(i, word_keys(c.text)) for i, c in enumerate(out.cells) if c.table < 0 and c.text.startswith("#")]
    results: dict[int, int] = {}
    siblings = Counter((prompt, tuple(sorted(choices))) for (_, prompt), choices in pairs.items())
    recognized: set[tuple[str, tuple[str, ...]]] = set()
    for (owner, prompt), choices in pairs.items():
        name = word_keys(owner)
        key = prompt, tuple(sorted(choices))
        if siblings[key] < 2 or len(name) < 2 or len(choices) != 2 or -1 in choices.values():
            continue
        matches = [
            i
            for i, (_, words) in enumerate(headings)
            if any(words[j : j + len(name)] == name for j in range(len(words)))
        ]
        if len(matches) != 1:
            continue
        i = matches[0]
        end = headings[i + 1][0] if i + 1 < len(headings) else len(out.cells)
        lines = [
            c
            for c in out.cells[headings[i][0] + 1 : end]
            if c.table < 0
            and ":" in c.text
            and word_keys(re.sub(r"\s*\([^()]*\)\s*$", "", c.text.split(":")[0])) == word_keys(prompt)
        ]
        if len(lines) != 1:
            continue
        c = lines[0]
        start = c.last - 3
        if start <= c.first or not c.text[: out.toks[start].start].rstrip().endswith(":"):
            continue
        if any(out.toks[t].box for t in range(c.first, start)):
            continue
        labels = {out.toks[t].key: t + 1 for t in (start, start + 2) if out.toks[t + 1].box}
        if labels.keys() == choices.keys():
            results.update({x: labels[code] for code, x in choices.items()})
            recognized.add(key)
    # Once a repeated pair is located, no missing owner may borrow
    # another heading's identically worded line.
    for (_, prompt), choices in pairs.items():
        if (prompt, tuple(sorted(choices))) in recognized:
            for x in choices.values():
                if x >= 0:
                    results.setdefault(x, -1)
    return results


def _id_column_marks(out: Out, ids: dict[str, int]) -> dict[int, int]:
    """Only explicit checkbox glyphs count in numbered mark-with-X columns."""
    if len(ids) < 2:
        return {}
    hits: dict[str, list[int]] = {}
    for grid in out.grids:
        if not grid:
            continue
        for col, header in enumerate(grid[0]):
            if header < 0 or _merged_cell(out, header):
                continue
            keys = _cell_keys(out, header)
            if len(keys) < 2 or keys[-1] != "x":
                continue
            found: list[tuple[str, int]] = []
            for row in grid[1:]:
                if col >= len(row) or row[col] < 0 or _merged_cell(out, row[col]):
                    continue
                c = out.cells[row[col]]
                if c.last < c.first or (code := out.toks[c.first].key) not in ids:
                    continue
                mark = c.last if c.last == c.first + 1 and out.toks[c.last].box else -1
                found.append((code, mark))
            if len({code for code, _ in found}) >= 2:
                for code, mark in found:
                    hits.setdefault(code, []).append(mark)
    return {ids[code]: marks[0] for code, marks in hits.items() if ids[code] >= 0 and len(marks) == 1 and marks[0] >= 0}


def abbreviated_option_lines(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read a numbered list like '4.b. [ ] Apt. [x] Ste. [ ] Flr. 5A'.

    A slash-joined caption identifies the extra field beside the choices. Its
    value can also appear on the next line under the printed field caption.
    """
    groups: dict[tuple[str, str, str], dict[int, str]] = {}
    tails: dict[tuple[str, str, str], tuple[int, str, str]] = {}
    if ref.source != "rules":
        return {}, {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "box") or it.table >= 0 or it.ctx or it.indexed_cell or it.location:
            continue
        if not (m := re.fullmatch(r"(?:Part (\d+)\. )?(\d+\.(?:[a-z]\.)?) (.+)", it.label)):
            continue
        part, number, path = m.groups("")
        if it.kind == "box":
            title, _, label = path.rpartition(" ")
            if re.fullmatch(r"[a-zA-Z]{2,}\.", label):
                groups.setdefault((part, number, title), {})[x] = label
        elif tail := re.fullmatch(r"((?:[a-zA-Z]{2,}\./){2,}[a-zA-Z]{2,}\.) (\w+)", path):
            tails[part, number, ""] = x, tail[1], tail[2]
            groups.setdefault((part, number, ""), {})
    values: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    for owner, fields in groups.items():
        part, number, title = owner
        field, names, caption = tails.get(owner, (-1, "/".join(fields.values()), ""))
        labels = names.split("/")
        if len(set(labels)) < 3 or len(set(labels)) != len(labels) or (fields and list(fields.values()) != labels):
            continue
        # The heading can repeat the whole list before the individually marked captions.
        terms = [re.escape(label) for label in labels]
        heading = r"\s*".join(terms)
        mark = rf"[{CHECKED_CHARS}{UNCHECKED_CHARS}]\ufe0f?"
        prefix = r"\s+".join(mark + r"\s*" + term for term in terms)
        suffix = r"\s+".join(term + r"\s*" + mark for term in terms)
        line = re.compile(rf"\s*(?:{heading}:?\s*)?(?:{prefix}|{suffix})(?:\s+(\[__+\]|[\w-]+))?\s*", re.I)
        found: list[tuple[list[int], Reading | None]] = []
        copies = 0
        active = heading_text = ""
        in_block = False
        for ci, c in enumerate(out.cells):
            if c.table >= 0:
                heading_text = ""
                in_block = False
                continue
            start = 0
            if h := re.match(r"^[#* ]*Part (\d+)\.", c.text, re.I):
                active = h[1]
                in_block = False
                heading_text = ""
                continue
            if q := re.match(r"^[#* ]*(\d+\.(?:[a-z]\.)?)\**(?:\s+|$)", c.text):
                start = q.end()
                printed = c.text[start:].strip() or heading_text
                heading_text = ""
                in_block = (
                    q[1] == number
                    and (not part or part == active)
                    and (not title or word_keys(title) == word_keys(printed))
                )
            elif c.text.startswith("#"):
                heading_text = c.text
                in_block = False
            if not in_block:
                continue
            # A second, incomplete checklist can contradict a complete one.
            # Count both before binding any mark to the numbered question.
            tokens = [j for j in range(c.first, c.last + 1) if out.toks[j].box]
            if tokens and any(label.casefold() in c.text.casefold() for label in labels):
                copies += 1
            if not (row := line.fullmatch(c.text, start)):
                continue
            if len(tokens) != len(labels):
                continue
            rd = None
            if row[1] and row[1].casefold() != caption.casefold():
                rd = _line_reading(out, c, row.start(1))
            elif caption and (next_ci := _next_cell(out, ci)) >= 0:
                following = out.cells[next_ci]
                if value := re.fullmatch(re.escape(caption) + r":?\s+(\[__+\]|[\w-]+)\s*", following.text):
                    rd = _line_reading(out, following, value.start(1))
            found.append((tokens, rd))
        if found:
            tokens, rd = found[0] if copies == 1 else ([-1] * len(labels), None)
            if fields:
                marks.update(zip(fields, tokens, strict=True))
            if field >= 0:
                values[field] = rd
    return values, marks


def section_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'caption [x] ID' runs to their printed section, independently of order."""
    groups: dict[str, dict[int, list[str]]] = {}
    codes: dict[str, dict[int, tuple[str, ...]]] = {}
    followups: dict[int, int] = {}
    pairs: dict[tuple[str, str], dict[str, int]] = {}
    ids: dict[str, int] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.indexed_cell or it.group >= 0:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"(\d+) — .+", path):
            ids[m[1]] = x if m[1] not in ids else -1
        elif m := re.fullmatch(r"([^—]+) — ([^—]+) ([A-Z])", path):
            pair = pairs.setdefault((m[1], m[2]), {})
            code = m[3].casefold()
            pair[code] = x if code not in pair else -1
        if m := re.fullmatch(r"(\d+)\. \(([a-z])\) ([^☒]+☒[^☒]+)", path):
            token = _followup_mark(out, m[1], m[2], m[3])
            if token is not None:
                followups[x] = token
        elif m := re.fullmatch(r"(\d+(?:-[A-Za-z])?) (.+)", path):
            groups.setdefault(m[1].casefold(), {})[x] = word_keys(m[2])
        elif m := re.fullmatch(r"(.+) — ([A-Z]{2,})", path):
            codes.setdefault(m[1], {})[x] = tuple(word_keys(m[2]))

    result = _repeated_pair_marks(out, pairs)
    result.update(_trailing_option_ids(out, groups))
    result.update(followups)
    result.update(_id_column_marks(out, ids))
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


def _numbered_date_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered question may print DD, MM, YYYY before each entry or placeholder."""
    fields: dict[str, list[tuple[int, list[str], str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.ctx or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d+)\. (.+?)(?: \((DD|MM|YYYY)\))?", it.label):
            fields.setdefault(m[1], []).append((x, word_keys(m[2]), m[3] or ""))
    section = ""
    result: dict[int, Reading | None] = {}
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            section = ""
            continue
        heading = re.match(r"(\d+)\.\s+", c.text)
        if heading:
            section = heading[1]
        if section not in fields or " DD " not in c.text:
            continue
        label, _, tail = c.text.partition(" DD ")
        caption = word_keys(label)[int(bool(heading)) :]
        parts = re.fullmatch(r"(\d{1,2}|\[_{2,}\])\s*/\s*MM (\d{1,2}|\[_{2,}\])\s*/\s*YYYY (\d{4}|\[_{2,}\])", tail)
        for x, keys, unit in fields[section]:
            if keys != caption:
                words = iter(caption)
                if not unit or len(keys) < 8 or not all(k in words for k in keys):
                    continue
            if x in result or not parts:
                result[x] = None
                continue
            indices = [{"DD": 1, "MM": 2, "YYYY": 3}[unit]] if unit else [1, 2, 3]
            starts = {len(label) + 4 + parts.start(i) for i in indices}
            toks = [j for j in range(c.first, c.last + 1) if out.toks[j].start in starts]
            if not unit and parts[2].isdigit() and not 1 <= int(parts[2]) <= 12:
                result[x] = None
                continue
            result[x] = Reading(toks, "/".join(parts[i] for i in indices), date_order="" if unit else "dmy")
    return result


def _signature_date_readings(ref: Reference, out: Out) -> dict[int, Reading]:
    """Bind the Spanish place/date formula 'En …, día … de … de …' within a numbered section."""
    positions: dict[tuple[str, ...], int] = {("en", "lugar"): 0, ("de", "mes"): 2, ("de", "ano"): 3}
    groups: dict[tuple[str, ...], dict[int, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        heading, _, label = _rule_path(it).rpartition(" — ")
        if heading and "(" in label and (key := tuple(word_keys(label))) in positions:
            owner = tuple(word_keys(heading))
            if len(owner) >= 3 and _isdigits(owner[0]):
                groups.setdefault(owner, {}).setdefault(positions[key], []).append(x)
    readings = {}
    for owner, slots in groups.items():
        if not {2, 3} <= slots.keys() or any(len(xs) != 1 for xs in slots.values()):
            continue
        heads = [
            i
            for i, c in enumerate(out.cells)
            if c.table < 0 and c.text.startswith("#") and tuple(_cell_keys(out, i)[: len(owner)]) == owner
        ]
        if len(heads) != 1:
            continue
        # The two identical prepositions acquire meaning from their order.
        # An extra component or a second formula makes the sequence ambiguous.
        lines = []
        for c in out.cells[heads[0] + 1 :]:
            if c.table >= 0 or c.text.startswith("#"):
                break
            if c.first <= c.last:
                lines.append(c)
        keys = [out.toks[c.first].key for c in lines]
        if keys.count("dia") != 1:
            continue
        start = keys.index("dia") - 1
        if start < 0 or keys[start : start + 4] != ["en", "dia", "de", "de"] or keys[start + 4 : start + 5] == ["de"]:
            continue
        date = lines[start : start + 4]
        if any(c.last > c.first + 1 for c in date[1:]):
            continue
        if all(
            re.fullmatch(r":?\s+(?:\[_{2,}\]|[\w'’-]+(?: [\w'’-]+)*)\s*", c.text[out.toks[c.first].end :]) for c in date
        ):
            for offset, xs in slots.items():
                c = date[offset]
                readings[xs[0]] = _line_reading(out, c, out.toks[c.first].end)
    return readings


def printed_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Read 'option (note) 3 [ ]' when the printed order is 'option 3 (note)'."""
    if not ref.page_text:
        return {}
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and it.ctx and it.group < 0 and not it.location:
            labels.setdefault(tuple(word_keys(it.label)), []).append(x)
    result = _letter_marks(ref, out)
    if not labels:
        return result
    paper = ""
    for c in out.cells:
        if c.table >= 0 or c.last - c.first < 3 or not out.toks[c.last].box:
            continue
        code = out.toks[c.last - 1]
        if not _isdigits(code.key) or any(t.box for t in out.toks[c.first : c.last]):
            continue
        if not (note := re.search(r"\(([^()]+)\)[.\s]*$", c.text[: code.start])):
            continue
        label = tuple(word_keys(c.text[: note.start()]))
        if len(label) < 3 or len(labels.get(label, [])) != 1:
            continue
        if not paper:
            paper = " " + " ".join(word_keys(ref.page_text)) + " "
        prefix = " " + " ".join(label) + " "
        if paper.count(prefix) != 1 or prefix + code.key + " " + " ".join(word_keys(note[1])) + " " not in paper:
            continue
        x = labels[label][0]
        result[x] = c.last if x not in result else -1
    return result


def _inline_date_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve dates printed beneath a shorter heading and paired unit labels sharing a prefix."""
    labels: dict[tuple[str, ...], list[int]] = {}
    parts: dict[tuple[str, str], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(r"(.+) — (\w+) \((\w+)\)", path):
            owner, unit = word_keys(m[2]), word_keys(m[3])
            if owner and unit:
                parts.setdefault((m[1], owner[0]), {}).setdefault(unit[0], []).append(x)
        elif " — " not in path and len(keys := word_keys(path)) >= 4:
            labels.setdefault(tuple(keys), []).append(x)
    results: dict[int, Reading | None] = {}
    if not labels and not parts:
        return results
    heading: tuple[str, ...] = ()
    for ci, c in enumerate(out.cells):
        if c.table >= 0:
            heading = ()
            continue
        if c.last < c.first:
            continue
        words = tuple(_cell_keys(out, ci))
        if heading and words[: len(heading)] == heading:
            if m := re.search(r" (\d{8}|\[_{2,}\])$", c.text):
                key = words if m[1].startswith("[") else words[:-1]
                if len(key) > len(heading) and len(xs := labels.get(key, [])) == 1:
                    x = xs[0]
                    results[x] = _line_reading(out, c, m.start(1)) if x not in results else None
        heading = words if c.text.startswith("**") and c.text.endswith("**") and len(words) >= 2 else ()
        if len(words) == 5 and words[1] != words[3] and re.fullmatch(r"\w+ \w+ \d{1,2} \w+ \d{4}", c.text):
            groups = [g for (_, prefix), g in parts.items() if prefix == words[0] and g.keys() == {words[1], words[3]}]
            if len(groups) == 1 and all(len(xs) == 1 for xs in groups[0].values()):
                for j in (2, 4):
                    [x] = groups[0][words[j - 1]]
                    results[x] = Reading([c.first + j], words[j]) if x not in results else None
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


def _followup_mark(out: Out, question: str, letter: str, prompt: str) -> int | None:
    """A lettered option may introduce a second box with an example in its caption."""
    section = ""
    hits = []
    before, _, after = prompt.partition("☒")
    keys = [*word_keys(before), "☒", *word_keys(after)]
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            section = ""
        elif heading := re.match(r"(\d+)\.\s+", c.text):
            section = heading[1]
        elif section == question and (option := re.match(r"\(([a-z])\)\s+", c.text)):
            nxt = _next_cell(out, ci)
            if nxt < 0:
                continue
            line = out.cells[nxt]
            tokens = [t.key for t in out.toks[line.first : line.last + 1]]
            if tokens[: len(keys)] == keys:
                valid = option[1] == letter and len(tokens) == len(keys) + 1 and out.toks[line.last].box
                hits.append(line.last if valid else -1)
    return hits[0] if len(hits) == 1 else -1 if hits else None


def _emphasized_number_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """In '**Caption 72** [___]', closing emphasis separates the printed ID from the slot."""
    fields: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if re.fullmatch(r"\d{1,3} .+", it.label):
            code, *title = word_keys(it.label)
            if any(k.isalpha() for k in title):
                fields.setdefault((*title, code), []).append(x)
    results: dict[int, Reading | None] = {}
    if not fields:
        return results
    copies: set[tuple[str, ...]] = set()
    for c in out.cells:
        if c.table >= 0:
            continue
        if ":" in c.text:
            words = word_keys(c.text.partition(":")[0])
            if words:
                copies.update((tuple(words), (*words[1:], words[0])))
        if match := re.fullmatch(r"\s*\*\*(.+ \d{1,3})\*\*\s+(\[_{2,}\]|[-+−]?\d[\d,.]*)\s*", c.text):
            targets = fields.get(tuple(word_keys(match[1])), [])
            if len(targets) == 1:
                x = targets[0]
                results[x] = None if x in results else _line_reading(out, c, match.start(2))
    for key in copies:
        for index in fields.get(key, []):
            if index in results:
                results[index] = None
    return results


def _inline_date_slots(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read each unit of a numbered date only when the line gives three individual slots."""
    dates: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        m = re.fullmatch(r"(\d{1,3}\. [^:]+): ([A-Z]{2,4})", it.label)
        if m and _date_unit(m[2]):
            dates.setdefault(tuple(word_keys(m[1])), {}).setdefault(m[2], []).append(x)
    results: dict[int, Reading | None] = {}
    if not dates:
        return results
    piece = r"([A-Z]{2,4})\s+(\[_{2,}\]|\d+)"
    for c in out.cells:
        if c.table >= 0 or ":" not in c.text:
            continue
        label, _, tail = c.text.partition(":")
        fields = dates.get(tuple(word_keys(label)), {})
        if (
            len(fields) != 3
            or len({_date_unit(key) for key in fields}) != 3
            or any(len(xs) != 1 for xs in fields.values())
        ):
            continue
        # A combined date mask followed by one answer has no separate positions.
        if not re.match(rf"\**\s*{piece}", tail):
            continue
        group = re.fullmatch(rf"\**\s*{piece}\s+{piece}\s+{piece}\s*", tail)
        if not group or {group[1], group[3], group[5]} != fields.keys():
            results.update({xs[0]: None for xs in fields.values()})
            continue
        for j in (1, 3, 5):
            x = fields[group[j]][0]
            a, b = group.span(j + 1)
            offset = len(label) + 1
            toks = [t for t in range(c.first, c.last + 1) if a <= out.toks[t].start - offset < b]
            results[x] = None if x in results else Reading(toks, group[j + 1])
    return results


def _adjacent_subcaptions(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two parenthesized parts of a caption can each introduce a separate answer line."""
    result: dict[int, Reading | None] = {}
    counts = Counter(it.label.casefold() for it in ref.items if it.kind == "text")
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        label = it.label.casefold()
        parts = re.fullmatch(r"(\([^()]+\)) (\([^()]+\))", label)
        if not parts or counts[label] != 1:
            continue
        for a, b in zip(out.cells, out.cells[1:], strict=False):
            if a.table >= 0 or b.table >= 0 or a.line + 1 != b.line:
                continue
            left, _, first = a.text.partition(":")
            right, _, last = b.text.partition(":")
            if (left.casefold(), right.casefold()) != parts.groups() or not first.strip() or not last.strip():
                continue
            ts = [j for c in (a, b) for j in range(c.first, c.last + 1) if out.toks[j].start > c.text.index(":")]
            result[x] = Reading(ts, first.strip() + " " + last.strip()) if x not in result else None
    return result


def _indexed_caption_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve complete ordinal series under their own heading, independent of answers."""
    series: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"([^—]+) — ([^—]+) \((\d{1,2})(?:/(\d{1,2}))?\)", _rule_path(it)):
            series.setdefault((m[1], m[2], m[4] or ""), []).append((int(m[3]), x))
    results: dict[int, Reading | None] = {}
    for (owner, label, width), fields in series.items():
        n = len(fields)
        if n < 2 or [j for j, _ in fields] != list(range(1, n + 1)):
            continue
        title, caption = word_keys(owner), word_keys(label)
        if not title or not caption:
            continue
        candidates: list[list[Reading]] = []
        if width and int(width) == n:
            # One field split into N groups of digits under an explicit owner.
            active = False
            for c in out.cells:
                if c.table >= 0 or c.text.startswith("#"):
                    active = c.table < 0 and word_keys(re.sub(r"\s*\(\w\)\s*$", "", c.text)) == title
                elif active and word_keys(c.text.partition(":")[0]) == caption:
                    tail = c.text.partition(":")[2]
                    groups = list(range(c.first + len(caption), c.last + 1))
                    if len(groups) == n and re.fullmatch(r"\s*\d+(?:\s+\d+)+\s*", tail):
                        candidates.append([Reading([t], out.toks[t].key) for t in groups])
                    else:
                        candidates.append([])
        elif not width and len(caption) >= 2:
            # Repeated row labels occupy parallel columns, each read top to bottom.
            for grid in out.grids:
                if not grid or not grid[0] or grid[0][0] < 0 or _cell_keys(out, grid[0][0])[: len(title)] != title:
                    continue
                cells = [
                    out.cells[ci]
                    for row in grid[1:]
                    for ci in row
                    if ci >= 0 and _cell_keys(out, ci)[: len(caption)] == caption and not _merged_cell(out, ci)
                ]
                if not cells:
                    continue
                cols = {c.col for c in cells}
                rows = {c.row for c in cells}
                if len(cols) < 2 or len(rows) < 2 or len(cols) * len(rows) != len(cells):
                    continue
                cells.sort(key=lambda c: (c.col, c.row))
                candidates.append([_line_reading(out, c, out.toks[c.first + len(caption) - 1].end) for c in cells])
        if candidates:
            valid = len(candidates) == 1 and len(candidates[0]) == n
            for j, x in fields:
                results[x] = candidates[0][j - 1] if valid else None
    return results


def _leader_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A printed letter beside a count is a field code, also identifying the list below it."""
    fields: dict[tuple[str, ...], list[int]] = {}
    lists: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    unqualified: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"([A-Z]) ([^—]+)", it.label):
            fields.setdefault((m[1], *word_keys(m[2])), []).append(x)
        elif m := re.fullmatch(r"[A-Z] — (.+) \(([A-Z])\) (\d{1,2})", _rule_path(it)):
            lists.setdefault((m[2], *word_keys(m[1])), []).append((int(m[3]), x))
        elif m := re.fullmatch(r"([^—]+) — ([^—]+) (\d{1,2})", _rule_path(it)):
            unqualified.setdefault(tuple(word_keys(m[2])), []).append((int(m[3]), x))
    results: dict[int, Reading | None] = {}
    if not fields:
        return results
    owners = {tuple(word_keys(ref.items[x].ctx)) for xs in fields.values() for x in xs if ref.items[x].ctx}
    owner: tuple[str, ...] = ()
    paper = ""
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            owner = ()
        if owners and c.table < 0 and (title := tuple(_cell_keys(out, ci))) in owners:
            owner = title
        if c.table < 0 and (year := re.search(r" ([A-Z]) (\d{4}): (\[_{2,}\]|\d[\d/ ]*)$", c.text)):
            label = word_keys(c.text[: year.start()])
            xs = fields.get((year[1], *label), [])
            if len(xs) == 1:
                if not paper:
                    paper = " " + " ".join(word_keys(ref.page_text)) + " "
                if " " + " ".join([*label, year[1].lower(), *year[2]]) + " " in paper:
                    x = xs[0]
                    results[x] = None if x in results else _line_reading(out, c, year.start(3))
        heading, dots, tail = c.text.rpartition("..")
        if not dots or c.table >= 0 or not (slot := re.fullmatch(r"\s*([A-Z])\s+(\[_{2,}\]|\d+)\s*", tail)):
            continue
        xs = fields.get((slot[1], *word_keys(heading)), [])
        if len(xs) != 1:
            continue
        x = xs[0]
        scope = ref.items[x].ctx
        if scope and owner != tuple(word_keys(scope)):
            continue
        results[x] = None if x in results else _line_reading(out, c, len(heading) + 2 + slot.start(2))
        if not (lists or unqualified) or ci + 1 >= len(out.cells) or out.cells[ci + 1].table >= 0:
            continue
        below = out.cells[ci + 1]
        heading, dots, tail = below.text.rpartition("..")
        parts = lists.get((slot[1], *word_keys(heading)), [])
        if not parts and ci >= 2:
            fallback = unqualified.get(tuple(word_keys(heading)), [])
            if fallback:
                scope_keys = word_keys(_rule_path(ref.items[fallback[0][1]]).partition(" — ")[0])
                if _cell_keys(out, ci - 2)[: len(scope_keys)] == scope_keys:
                    parts = fallback
        values = list(re.finditer(r"\S+", tail))
        if not parts or not dots or not all(re.fullmatch(r"\d{4}|\[_{2,}\]", v[0]) for v in values):
            continue
        if [j for j, _ in parts] != list(range(1, len(parts) + 1)):
            continue
        for j, y in parts:
            if j > len(values) or y in results or len(values) > len(parts) or results[x] is None:
                results[y] = None
                continue
            start = len(heading) + 2 + values[j - 1].start()
            toks = [t for t in range(below.first, below.last + 1) if out.toks[t].start == start]
            results[y] = Reading(toks, values[j - 1][0])
    return results


def _letter_marks(ref: Reference, out: Out) -> dict[int, int]:
    """A long question can end with a dotted leader, a printed option code and one box."""
    labels: dict[str, list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.group >= 0:
            continue
        if m := re.fullmatch(r"(.+) \(([A-Z])\)", it.label):
            caption = word_keys(m[1].split(" — ")[-1])
            if len(caption) >= 2:
                labels.setdefault(m[2], []).append((x, " " + " ".join(caption) + " "))
    marks: dict[int, int] = {}
    if len(labels) < 2:
        return marks
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last < c.first + 1 or not out.toks[c.last].box:
            continue
        code = out.toks[c.last - 1]
        xs = labels.get(c.text[code.start : code.end], [])
        if len(xs) != 1 or not c.text[: code.start].rstrip().endswith(".."):
            continue
        # The identifying words must occur since the preceding option.
        left = out.cells[max(ci - 4, 0)].first
        start = next((t + 1 for t in range(c.last - 1, left - 1, -1) if out.toks[t].box), left)
        x, title = xs[0]
        if title in " " + " ".join(t.key for t in out.toks[start : c.last - 1]) + " ":
            marks[x] = c.last if x not in marks else -1
    return marks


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
        start = block[-1][0] + 1
    return results


def _adjacent_subfields(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Split adjacent rules only where a printed unit, caption or group count fixes the boundary."""
    fields = [(x, it) for x, it in enumerate(ref.items) if it.kind != "anchor"]
    results: dict[int, Reading | None] = {}
    for pos, ((x, a), (y, b)) in enumerate(zip(fields, fields[1:], strict=False)):
        if any(it.kind != "text" or it.location or it.indexed_cell or it.table >= 0 for it in (a, b)):
            continue
        owner, sep, first = _rule_path(a).partition(" — ")
        other, _, second = _rule_path(b).partition(" — ")
        date = re.fullmatch(r"(.+) \((\w+)\)", b.label)
        amount = re.fullmatch(r"(.+) \((?:euros?|dollars?|pounds?)\)", a.label, re.I)
        continuation = re.fullmatch(r"(.*)\((?:suite|continued)\)", b.label.split(" — ")[-1], re.I)
        # A combined caption can name one component followed by two
        # numbered parts ("Name and surnames" above three text boxes).
        if (
            sep
            and owner == other
            and word_keys(owner)[:1] == word_keys(first)
            and (ordinal := re.fullmatch(r"1\D{0,3} (\w+)", second))
            and pos + 2 < len(fields)
        ):
            z, third = fields[pos + 2]
            if (
                third.kind != "text"
                or third.location
                or third.indexed_cell
                or not re.fullmatch(re.escape(owner) + r" — 2\D{0,3} " + re.escape(ordinal[1]), _rule_path(third))
            ):
                continue
            caption = word_keys(owner)
            for c in out.cells:
                if c.table >= 0 or [t.key for t in out.toks[c.first : c.first + len(caption)]] != caption:
                    continue
                start = c.first + len(caption)
                if start + 2 != c.last or any(not t.key.isalpha() for t in out.toks[start : c.last + 1]):
                    continue
                for index, t in zip((x, y, z), range(start, c.last + 1), strict=True):
                    results[index] = Reading([t], out.toks[t].key) if index not in results else None
        elif date and date[1] == a.label and _date_unit(date[2]) == "m" and pos + 2 < len(fields):
            z, year = fields[pos + 2]
            if (
                year.kind != "text"
                or year.location
                or year.ctx != b.ctx
                or not year.label.startswith(a.label + " (")
                or _date_unit(year.label[len(a.label) :]) != "y"
            ):
                continue
            keys = word_keys(a.label)
            active = not b.ctx
            for c in out.cells:
                if b.ctx and c.text.startswith("#"):
                    active = word_keys(re.sub(r"\s*\(\w\)\s*$", "", c.text)) == word_keys(b.ctx)
                if not active or c.table >= 0 or c.last - c.first != len(keys) + 2:
                    continue
                if [t.key for t in out.toks[c.first : c.last - 2]] != keys:
                    continue
                if re.fullmatch(r"\d{1,2} \d{1,2} \d{4}", c.text[out.toks[c.last - 2].start :].strip()):
                    for index, t in zip((x, y, z), range(c.last - 2, c.last + 1), strict=True):
                        results[index] = Reading([t], out.toks[t].key) if index not in results else None
        elif amount and re.fullmatch(re.escape(amount[1]) + r" \((?:centimes?|cents?|pence)\)", b.label, re.I):
            for c in out.cells:
                m = re.fullmatch(r"([^()€$£]+)(?:\([^()]+\)\s*)?[€$£]\s*(\d+)[.,](\d{2})\s*", c.text)
                if c.table < 0 and m and word_keys(m[1]) == word_keys(amount[1]):
                    results[x] = Reading([c.last - 1], m[2]) if x not in results else None
                    results[y] = Reading([c.last], m[3]) if y not in results else None
        elif continuation and (not continuation[1] or word_keys(continuation[1]) == word_keys(a.label)):
            for c in out.cells:
                if c.table >= 0 or (blank := re.search(r"\[_{2,}\]\s+", c.text)) is None:
                    continue
                if word_keys(c.text[: blank.start()]) == word_keys(a.label) and c.text[blank.end() :].strip():
                    results[x] = Reading([], "") if x not in results else None
                    results[y] = _line_reading(out, c, blank.end()) if y not in results else None
        elif a.ctx and a.label.startswith(b.ctx) and b.ctx and re.search(r"n°$", a.label, re.I):
            caption = word_keys(a.label)
            following = word_keys(b.label)
            active = False
            for ci, c in enumerate(out.cells):
                if c.table >= 0 or c.text.startswith("#"):
                    active = c.table < 0 and word_keys(re.sub(r"\s*\(\w\)\s*$", "", c.text)) == word_keys(a.ctx)
                elif active and following:
                    keys = _cell_keys(out, ci)
                    t = c.first + len(caption)
                    if (
                        keys[: len(caption)] == caption
                        and t <= c.last
                        and out.toks[t].key.isdigit()
                        and keys[len(caption) + 1 :][: len(following)] == following
                    ):
                        results[x] = Reading([t], out.toks[t].key) if x not in results else None
        elif sep and owner == other and re.match(r"^(?:n°|no\.) ", first, re.I):
            for c in out.cells:
                m = re.fullmatch(r"([^()]+)\(([^()]+)\)\s*:\s+(\d+|\d(?: +\d)+)\s+([^\W\d_].*)", c.text)
                if c.table >= 0 or not m or word_keys(m[1])[: len(word_keys(owner))] != word_keys(owner):
                    continue
                pair = re.split(r"\s+(?:and|et|&)\s+", m[2])
                if list(map(word_keys, pair)) == [word_keys(first), word_keys(second)]:
                    toks = [t for t in range(c.first, c.last + 1) if m.start(3) <= out.toks[t].start < m.end(3)]
                    results[x] = Reading(toks, m[3].replace(" ", "")) if x not in results else None
                    results[y] = _line_reading(out, c, m.start(4)) if y not in results else None
    return results


def _translated_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve Japanese captions with an English translation under a numbered heading."""
    fields: dict[str, list[tuple[int, str, str, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        path = _rule_path(it)
        if m := re.fullmatch(
            r"(\d+|※[一-鿿ぁ-ヿ]+) (?:\S+… )?((?:\(\d+\))?[一-鿿ぁ-ヿ]+)"
            r"(?: ([年月日])(?: \((から|まで)\))?)?",
            path,
        ):
            fields.setdefault(m[1], []).append((x, m[2], m[3] or "", m[4] or ""))
    results: dict[int, Reading | None] = {}
    if not fields:
        return results

    printed = set(re.split(r"\n| {2,}", ref.page_text))
    section = ""
    for i, c in enumerate(out.cells):
        text = c.text.lstrip("# ")
        if c.table >= 0:
            section = ""
            continue
        if heading := re.match(r"(\d+|※\s*[一-鿿ぁ-ヿ]+)\s+(?=[一-鿿ぁ-ヿA-Za-z])", text):
            section = heading[1].replace(" ", "")
            text = text[heading.end() :]
        elif c.text.startswith("#"):
            section = ""
        for x, caption, unit, end in fields.get(section, []):
            prefix = r"\s*".join(map(re.escape, caption))
            if not (label := re.match(prefix + r"\s+(?=[A-Z])", text)):
                continue
            if x in results:
                results[x] = None
                continue
            if not unit:
                # Split only at a translation printed on the form. Preserve
                # every following word, including names in the Latin alphabet.
                tail = text[label.end() :]
                translation = re.match(r"[A-Z][A-Za-z.]*(?: [A-Za-z.]+)*(?=\s{2,}\S| [一-鿿ぁ-ヿ\[])", tail)
                if translation and translation[0] in printed:
                    results[x] = _line_reading(out, c, len(c.text) - len(tail) + translation.end())
                continue
            # A range repeats the three unit labels after a printed separator.
            keys = ["年 Year", "月 Month", "日 Day"]
            expected = keys + ["から to"] + keys if end else keys
            lines = out.cells[i + 1 : i + 1 + len(expected)]
            if len(lines) != len(expected) or any(
                line.table >= 0 or not re.fullmatch(key + (r":\s*(?:\d+|\[_{2,}\])\s*" if j != 3 else ""), line.text)
                for j, (key, line) in enumerate(zip(expected, lines, strict=True))
            ):
                continue
            line = lines["年月日".index(unit) + (4 if end == "まで" else 0)]
            results[x] = _line_reading(out, line, line.text.index(":") + 1)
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
        if title := re.fullmatch(r"([가-힣 ]+) \( \) [가-힣]+", path):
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


def _lettered_total_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """'Section Caption (Total A)' can span a heading and a caption | A | amount row."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        match = re.fullmatch(r"(?:(\d+\.\d+) )?(.+) \(Total ([A-Z])\)", _rule_path(it))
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
            for row in grid:
                if not 2 <= len(row) <= 4 or -1 in row:
                    continue
                # The reference may be joined to the caption or separated by a spacer.
                # All words before the answer must belong to that caption and its code.
                printed = [key for j in row[:-1] for key in _cell_keys(out, j)]
                if not caption or printed[: len(caption)] != caption or len(printed) > len(caption) + 1:
                    continue
                if (
                    x in results
                    or printed[len(caption) :] != [match[3].lower()]
                    or any(out.cells[j].fill for j in row[:-1])
                    or any(_merged_cell(out, j) for j in row)
                ):
                    results[x] = None
                else:
                    results[x] = _line_reading(out, out.cells[row[-1]], 0)
    return results


def _lettered_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Under a numbered heading, '12A [___] 0.00' separates a description from an amount."""
    amounts: dict[str, list[tuple[int, str]]] = {}
    labels: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if rule := re.fullmatch(r"(\d+[A-Z]) ([^—]+) — amount", _rule_path(it), re.I):
            amounts.setdefault(rule[1], []).append((x, rule[2]))
        elif rule := re.fullmatch(r"(\d+[A-Z]) ([^—]+ \([^)]+\))", it.label):
            labels.setdefault(rule[1], []).append((x, word_keys(rule[2])))
    if not amounts:
        return {}
    heading = ""
    results: dict[int, Reading | None] = {}
    seen: Counter[str] = Counter()
    number = r"[-+−]?\d[\d,]*\.\d{2}"
    for ci, c in enumerate(out.cells):
        if not c.text.strip():
            continue
        row = re.match(r"\s*(?:-\s+)?\**(\d+[A-Z]):?\**(?:\s+|$)", c.text)
        if c.table >= 0:
            heading = ""
        if not row:
            if c.table < 0:
                heading = c.text if re.match(r"\s*(?:-\s+)?\**\d+\**\s+", c.text) else ""
            continue
        code = row[1]
        if len(amounts.get(code, [])) != 1:
            continue
        seen[code] += 1
        [(x, label)] = amounts[code]
        caption = [code[:-1], *word_keys(label)]
        tail = c.text[row.end() :].strip()
        if c.table >= 0:
            # The heading can span separate number and caption cells.
            # A two-row block may print the caption again beside the ID.
            grid = out.grids[c.table]
            heads = []
            previous = grid[max(0, c.row - 2) : c.row]
            if len(previous) == 2 and not any(
                j >= 0 and re.match(rf"^{code[:-1]}[A-Z]\b", out.cells[j].text.strip()) for j in previous[-1]
            ):
                previous = previous[-1:]
            for cells in previous:
                for j, cell in enumerate(cells):
                    if cell < 0 or _cell_keys(out, cell)[:1] != caption[:1]:
                        continue
                    title = out.cells[cell].text.strip()
                    if _cell_keys(out, cell) == caption[:1] and j + 1 < len(cells) and cells[j + 1] >= 0:
                        title += " " + out.cells[cells[j + 1]].text
                    if word_keys(title.partition("(")[0]) == caption:
                        heads.append(title)
            cells = grid[c.row][c.col :]
            if -1 in cells or any(out.cells[j].rowspanned for j in cells):
                continue
            cells = [j for j in cells if not out.cells[j].colspanned]
            inline = tail or (out.cells[cells[1]].text.strip() if len(cells) == 3 else "")
            named = word_keys(inline.partition("(")[0]) == caption[1:]
            if not named and len(heads) != 1:
                continue
            if len(cells) == 1 and re.fullmatch(number, tail):
                results[x] = _line_reading(out, c, row.end())
                continue
            if len(cells) not in (2, 3) or (len(cells) == 3 and tail) or any(k.isdigit() for k in word_keys(tail)):
                continue
            value = out.cells[cells[-1]]
            if named:
                slot = re.fullmatch(rf"\s*(?:(?:—|\[_+\]);\s*)?({number})\s*", value.text)
                results[x] = _line_reading(out, value, slot.start(1)) if slot else None
                continue
            if len(cells) == 3:
                desc = out.cells[cells[1]]
                if any(k.isdigit() for k in _cell_keys(out, cells[1])):
                    continue
                for y, description in labels.get(code, []):
                    if word_keys(heads[0])[1:] == description:
                        results[y] = _line_reading(out, desc, 0)
            results[x] = _line_reading(out, value, 0) if re.fullmatch(number, value.text.strip()) else None
            continue
        if word_keys(heading.partition("(")[0]) != caption:
            continue
        if not tail and (nxt := _next_cell(out, ci)) >= 0:
            value = out.cells[nxt]
            if re.fullmatch(number, value.text.strip()):
                results[x] = _line_reading(out, value, 0)
                continue
        pair = re.fullmatch(
            rf"(?:(\[_{{2,}}\]|[^\W\d_][^\d\[\]]{{0,160}}?)\s+)?({number}|\[_{{2,}}\])\s*", c.text[row.end() :]
        )
        if not pair or (pair[1] or "").rstrip().endswith(("-", "−", "+")):
            results[x] = None
            for y, _ in labels.get(code, []):
                results[y] = None
            continue
        start = row.end() + pair.start(2)
        results[x] = _line_reading(out, c, start)
        for y, description in labels.get(code, []):
            if pair[1] and word_keys(heading)[1:] == description:
                toks = [j for j in range(c.first + 1, c.last + 1) if out.toks[j].start < start]
                results[y] = Reading(toks, pair[1])
    for code, count in seen.items():
        if count > 1:
            results[amounts[code][0][0]] = None
            for y, _ in labels.get(code, []):
                results[y] = None
    return results


def _printed_id_columns(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind amount columns by printed IDs even when a row span shifts the column index."""
    if not out.grids:
        return {}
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
        return {}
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
            if len(title_words) >= 2 and title_words == caption and any(k.isalpha() for k in title_words):
                found.append((code, row[-1]))
        if len({code for code, _ in found}) >= 3:
            active.update(code for code, _ in found)
        for code, ci in found:
            targets.setdefault(code, []).append(ci)
    # A shorter copy of an otherwise valid grid may repeat one amount.
    results: dict[int, Reading | None] = {}
    for code in active:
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


def _trailing_code_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match 'Caption (printed instruction) | amount | 12A' across cells or lines."""
    titles: dict[tuple[str, ...], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+[A-Z]) ([^—]+)", it.label):
            titles.setdefault(tuple(word_keys(m[2])), []).append((x, m[1]))
    if not titles or not ref.page_text:
        return {}
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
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
        results[x] = _line_reading(out, amount, 0) if code == expected and x not in results else None
    return results


def _numbered_amount_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read numbered zł amounts following printed instructions or inside an owner grid."""
    if not any("zł" in c.text for c in out.cells):
        return {}
    fields: dict[str, list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d{2,3})\. (.+)", _rule_path(it)):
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
            if c.row == 0 or -1 in row or c.col >= len(grid[0]) or grid[0][c.col] < 0 or _merged_cell(out, i):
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
        results[x] = _line_reading(out, c, m.start(2))
    return results


def _coded_grid_rows(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read 'Line 1234 — Caption — Column' from a caption | ID | values grid."""
    if not out.grids:
        return {}
    fields: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if rule := re.fullmatch(r"Line (\d+) — ([^—]+) — ([^—]+)", _rule_path(it)):
            fields.setdefault(rule[1], []).append((x, word_keys(rule[2]), word_keys(rule[3])))
    if not fields:
        return {}
    results: dict[int, Reading | None] = {}
    seen: Counter[str] = Counter()
    for grid in out.grids:
        if len(grid) < 2:
            continue
        header = grid[0]
        if len(header) < 3 or -1 in header or any(_merged_cell(out, i) for i in header):
            continue
        columns = [_cell_keys(out, i) for i in header[2:]]
        for row in grid[1:]:
            if len(row) < 2 or row[1] < 0:
                continue
            code = out.cells[row[1]].text.strip()
            if code not in fields:
                continue
            seen[code] += 1
            if len(row) != len(header) or -1 in row or any(_merged_cell(out, i) for i in row):
                continue
            # A missing ID header shifts every amount under its neighbour.
            # Require both stubs and a complete set of named answer columns.
            owners = fields[code]
            if len(owners) != len(columns) or any(
                not column or caption != _cell_keys(out, row[0]) or columns.count(column) != 1
                for _, caption, column in owners
            ):
                continue
            for x, _, column in owners:
                target = row[2 + columns.index(column)]
                results[x] = _line_reading(out, out.cells[target], 0)
    for code, count in seen.items():
        if count > 1:
            results.update((x, None) for x, _, _ in fields[code] if x in results)
    return results


_ROW_ID = r"(?:\d{1,5}[A-Z]?|[A-Z])"


def _coded_amount_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve 'Caption 7A: amount' and paired lines under a shared heading."""
    fields: dict[str, list[tuple[int, str, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(rf"(?:Line )?({_ROW_ID}) (?:\((\d+)\) )?(.+)", it.label):
            if any(len(k) >= 2 and k.isalpha() for k in word_keys(m[3])):
                fields.setdefault(m[1], []).append((x, m[2] or "", m[3]))
    unique = {code: rows[0] for code, rows in fields.items() if len(rows) == 1}
    if not unique:
        return {}

    seen: Counter[str] = Counter()
    echoes: dict[str, set[str]] = {}
    results: dict[int, Reading | None] = {}
    previous: list[str] = []
    heading: list[str] = []
    for c in out.cells:
        if c.table >= 0:
            previous = heading = []
            continue
        if c.last < c.first:
            continue
        # A conflicting copy may put the code first or omit the cents.
        direct = re.match(rf"\**({_ROW_ID})\**\s+", c.text)
        if direct and direct[1] in unique:
            x, _, _ = unique[direct[1]]
            label_keys = word_keys(ref.items[x].label)
            if word_keys(c.text)[: len(label_keys)] == label_keys:
                seen[direct[1]] += 1
        m = re.fullmatch(
            rf"(.+?)\s+\**({_ROW_ID})\**(?:\s*:\s*|\s+(?:[+=]\s+|[–=]\s+•\s+(\d+)\s+)?)"
            r"(\[_{2,}\]|[-+−]?\d[\d,.]*)(?:\s+(\d{1,3}|►))?\s*",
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
        # One heading may govern a pair of rows, each with a separate
        # printed code. A second row can put its ordinal at either end.
        if " — " in label:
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
        tokens = [j for j in range(c.first, c.last + 1) if m.start(4) <= out.toks[j].start < m.end(4)]
        results[x] = Reading(tokens, m[4])
    for code, count in seen.items():
        x = unique[code][0]
        if x in results and (
            count > 1 or (code in echoes and (rd := results[x]) is not None and echoes[code] != {rd.text})
        ):
            results[x] = None
    return results


def _inline_box_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind whole-pound rows and captions with a trailing dotted box number.

    Some amount columns are flattened into a heading followed by bare
    numbered fields. Their rule paths repeat the heading before a dash
    and name the corresponding row of the first column in parentheses.
    """
    fields: dict[str, tuple[int, list[str]]] = {}
    headings: dict[str, list[str]] = {}
    codes = Counter(it.label.partition(" ")[0] for it in ref.items)
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        code, _, caption = it.label.partition(" ")
        if codes[code] != 1 or not re.fullmatch(r"\d{1,3}(?:\.\d{1,3}[A-Z]?)?", code):
            continue
        if not any(ch.isalpha() for ch in caption):
            continue
        fields[code] = (x, word_keys(caption))
        if m := re.fullmatch(r"(.+) — .+ \(box \d+\)", caption):
            headings[code] = word_keys(m[1])
    if not fields:
        return {}

    seen: Counter[str] = Counter()
    found: dict[str, Reading] = {}
    heading: list[str] = []
    # In calculated totals a printed formula can sit between the pound
    # sign and the amount. Require dotted box numbers on both sides.
    operand = r"(?:box(?:es)?\s+)?\d{1,3}\.\d{1,3}"
    formula = rf"(?=box){operand}(?:\s+(?:to|minus|\+)\s+\(?{operand}\)?)+"
    money = re.compile(rf"£\s*(?:{formula}\s+)?" r"([-+−]?\d[\d,]*|\[_{2,}\])\s*$")
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            heading = [] if c.table >= 0 else _cell_keys(out, ci)
            continue
        # A conflicting copy may put the code first, as in the rule.
        prefix = re.match(r"\**(\d{1,3}(?:\.\d{1,3}[A-Z]?)?)\**(?:\s|:)", c.text)
        if prefix and prefix[1] in fields:
            code = prefix[1]
            seen[code] += 1
            if "£" not in c.text:
                continue
            label, _, tail = c.text.partition("£")
            keys = word_keys(label[prefix.end() :])
            if keys != fields[code][1] and (keys or heading != headings.get(code)):
                continue
            # The printed zero pence may follow the amount or come before
            # a placeholder. Consume an explicit blank or one signed number.
            match = re.fullmatch(r"\s*([-+−]?\d[\d,]*|\[_{2,}\])\s*[•·]\s*00\s*", tail)
            if match:
                start = len(label) + 1 + match.start(1)
                toks = [j for j in _cell_tokens(out, ci) if start <= out.toks[j].start < start + len(match[1])]
                found[code] = Reading(toks, match[1])
            elif re.fullmatch(r"\s*[•·]\s*00\s*\[_{2,}\]\s*", tail):
                found[code] = Reading([], "")
            continue
        for match in re.finditer(r"\s(\d{1,3}\.\d{1,3}[A-Z]?)\s+", c.text):
            code = match[1]
            if code not in fields:
                continue
            caption_keys = fields[code][1]
            pos = c.first + len(caption_keys)
            if (
                pos > c.last
                or out.toks[pos].start != match.start(1)
                or _cell_keys(out, ci)[: len(caption_keys)] != caption_keys
            ):
                continue
            seen[code] += 1
            tail = c.text[match.end() :]
            if re.fullmatch(r"(?:\[_{2,}\]\s*)+", tail):
                found[code] = Reading([], "")
            elif slot := money.fullmatch(tail):
                found[code] = _line_reading(out, c, match.end() + slot.start(1))
            elif "£" not in tail and ";" not in tail and word_keys(tail):
                found[code] = _line_reading(out, c, match.end())
            break
    return {fields[code][0]: reading if seen[code] == 1 else None for code, reading in found.items()}


def _gutter_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read 'Caption | 42 | answer' and lines preserving the same printed order."""
    labels: dict[tuple[str, ...], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([0-9]{2,3}) ([^\d—]+)", it.label):
            title = tuple(word_keys(m[2]))
            if len(title) >= 2:
                labels.setdefault(title, []).append((x, m[1]))
    if len(labels) < 2 or not ref.page_text:
        return {}

    # Require several independent caption/ID pairs on paper. A single
    # trailing number might instead be the first part of a grouped amount.
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
    printed = {
        code for title, items in labels.items() for _, code in items if " " + " ".join((*title, code)) + " " in paper
    }
    if len(printed) < 2:
        return {}
    results: dict[int, Reading | None] = {}
    matched: set[str] = set()
    seen: Counter[int] = Counter()
    for ci, c in enumerate(out.cells):
        if c.col or c.last < c.first:
            continue
        words = _cell_keys(out, ci)
        heading = c.text.startswith("#")
        start = int(bool(words) and _isdigits(words[0]))
        i = next((j for j in range(start, len(words)) if _isdigits(words[j])), len(words))
        fields = labels.get(tuple(words[start:i]), [])
        if len(fields) != 1:
            continue
        [(x, expected)] = fields
        # A conflicting copy may put the same ID before the caption.
        seen[x] += 1
        if (start and not heading) or "[__" in c.text[: out.toks[c.first + i - 1].end]:
            continue
        reading = None
        if c.table >= 0:
            row = out.grids[c.table][c.row]
            if len(row) not in (2, 3) or min(row) < 0 or i != len(words) or any(_merged_cell(out, j) for j in row):
                continue
            code = out.cells[row[1]].text.strip()
            if len(row) == 3:
                reading = _line_reading(out, out.cells[row[2]], 0)
        elif i < len(words) and len(words) == c.last - c.first + 1:
            token = out.toks[c.first + i]
            if not c.text[token.start - 1].isspace():
                continue
            code = c.text[token.start : token.end]
            tail = c.text[token.end :]
            if re.fullmatch(r"\s+(?:\[_{2,}\]|[-+−]?\d+(?: \d{3})*(?:[.,]\d{2})?)\s*", tail):
                reading = _line_reading(out, c, token.end)
            elif heading and not tail.strip() and code in printed:
                # A numbered notes heading can own its whole paragraph.
                end = ci + 1
                while end < len(out.cells) and out.cells[end].table < 0 and not out.cells[end].text.startswith("#"):
                    end += 1
                block = out.cells[ci + 1 : end]
                if block and any(b.text.strip() for b in block):
                    reading = Reading(
                        list(range(c.last + 1, block[-1].last + 1)), " ".join(b.text for b in block).strip()
                    )
            elif tail.strip():
                continue
        else:
            continue
        if code != expected and code not in printed:
            continue
        if code == expected and reading is not None:
            matched.add(code)
        results[x] = reading if code == expected else None
    if len(matched) < 2:
        return {}
    return {x: rd if seen[x] == 1 else None for x, rd in results.items()}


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
        blank: set[int] = set()
        for i, row in enumerate(grid[1:], 1):
            for ci in row:
                if m := re.fullmatch(rf"\s*{i}\s+\[_{{2,}}\]\s*(.*?)\s*", out.cells[ci].text):
                    if not m[1] or sorted(_date_unit(w) for w in m[1].split()) == ["d", "m", "y"]:
                        blank.add(ci)
        # Repeated IDs establish a row. A conflicting or partially
        # omitted copy cannot lend its unnumbered cells to another row.
        complete = [sum(ci in blank for ci in row) >= 2 for row in grid[1:]]
        if not any(complete):
            continue
        for row, record, valid in zip(grid[1:], records, complete, strict=True):
            for ci, (x,) in zip(row, record, strict=True):
                rd = Reading([], "") if ci in blank else _line_reading(out, out.cells[ci], 0)
                results[x] = rd if valid and x not in results else None
    return results


def _trailing_option_ids(out: Out, groups: dict[str, dict[int, list[str]]]) -> dict[int, int]:
    """Bind 'Label 1 [x]' and 'Prompt: Red [ ] 2 Blue [x] 3' by both label and ID."""
    labels: dict[tuple[str, ...], list[int]] = {}
    for number, options in groups.items():
        if number.isdigit():
            for x, label in options.items():
                labels.setdefault((number, *label), []).append(x)
    if not labels:
        return {}
    results: dict[int, int] = {}
    for c in out.cells:
        if c.table >= 0 or c.last - c.first < 2:
            continue
        marks = [i for i in range(c.first, c.last + 1) if out.toks[i].box]
        line: list[tuple[int, int]] = []
        if marks == [c.last] and c.last - c.first >= 4:
            line.append((c.last, c.last - 1))
        elif len(marks) >= 2 and marks[-1] == c.last - 1 and ":" in c.text[: out.toks[marks[0]].start]:
            line = [(m, m + 1) for m in marks]
        hits = []
        start = c.first
        for mark, code in line:
            caption = [t.key for t in out.toks[start : min(mark, code)]]
            if start == c.first and len(line) > 1:
                caption = word_keys(c.text[: out.toks[mark].start].rpartition(":")[2])
            matches = labels.get((out.toks[code].key, *caption), [])
            if len(matches) != 1:
                break
            hits.append((matches[0], mark))
            start = code + 1
        if len(hits) == len(line):
            for x, mark in hits:
                results[x] = mark if x not in results else -1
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


def _dated_signatures(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Date after a signature belongs to that signer, including numbered members of a group."""
    fields: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind == "text"
            and it.table < 0
            and not it.location
            and not it.indexed_cell
            and (m := re.fullmatch(r"([A-Z]) Date \(([^()]+)\)(?: \((DD|MM|YYYY)\))?", _rule_path(it)))
        ):
            fields.setdefault((m[1], m[2].lower()), []).append((x, m[3] or ""))
    results: dict[int, Reading | None] = {}
    if not fields:
        return results
    section = group = owner = ""
    numbers = "one two three four five six seven eight nine ten".split()
    piece = r"(\d+|\[_{2,}\])"
    for c in out.cells:
        text = c.text.strip()
        if not text:
            continue
        if c.table >= 0 or text.startswith("#"):
            heading = re.match(r"#+ Section ([A-Z])\b", text)
            section = heading[1] if heading else ""
            owner = group = ""
        elif m := re.fullmatch(
            r"Signature of (.+?)(?: years of age)?(?: \(if applicable\))?(?: (?:\[signature: [^\]]+\]|\[_{2,}\]))?",
            text,
        ):
            owner = m[1].lower()
            group = owner if " children " in owner else ""
        elif group and (m := re.fullmatch(r"Child (\w+) \[_{2,}\]", text)):
            ordinal = str(numbers.index(m[1]) + 1) if m[1] in numbers else m[1]
            owner = group.replace(" children ", f" child {ordinal} ")
        else:
            if owner and (m := re.fullmatch(rf"\s*Date DD {piece} / MM {piece} / YYYY {piece}\s*", c.text)):
                for x, unit in fields.get((section, owner), []):
                    ids = [("", "DD", "MM", "YYYY").index(unit)] if unit else [1, 2, 3]
                    tokens = [
                        j
                        for j in range(c.first, c.last + 1)
                        if any(m.start(i) <= out.toks[j].start < m.end(i) for i in ids)
                    ]
                    results[x] = None if x in results else Reading(tokens, "/".join(m[i] for i in ids))
            if not text.startswith("Date "):
                group = ""
            owner = ""
    return results


def _numbered_details(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match printed question numbers and nested row ordinals before reading any answers."""
    if not any(
        re.match(r"\d+ (?:How many |\d+\. |.*(?: — Country code| \(Area code\)|address.* \(line 2\))$)", _rule_path(it))
        for it in ref.items
    ):
        return {}
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and it.table < 0 and not it.location and not it.indexed_cell:
            labels.setdefault(tuple(word_keys(_rule_path(it))), []).append(x)
    results: dict[int, Reading | None] = {}

    def record(label: str, rd: Reading) -> None:
        xs = labels.get(tuple(word_keys(label)), [])
        if len(xs) == 1:
            x = xs[0]
            results[x] = None if x in results else rd

    number = ordinal = question = owner = ""
    # A standalone ordinal restarts a record within the current question.
    # A Markdown heading ends the record but may itself identify a phone owner.
    for i, c in enumerate(out.cells):
        text = c.text.strip()
        if c.table < 0 and (m := re.match(r"\*\*(\d+)\*\* (.+)", text)):
            number, question = m.groups()
            ordinal = owner = ""
            # A count may be followed by a printed arrow and the next instruction.
            if count := re.fullmatch(r"\*\*(\d+)\*\* (How many .+?\?) (\d+) ▶ [A-Za-z ]+", c.text):
                start, end = count.span(3)
                toks = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < end]
                record(f"{number} {count[2]}", Reading(toks, count[3]))
        elif c.table < 0 and text.startswith("#"):
            owner = text.lstrip("# ").partition(" (")[0]
            ordinal = ""
        elif not number:
            continue
        elif c.table >= 0:
            ordinal = ""
            grid = out.grids[c.table]
            row = grid[c.row]
            if c.row > 0 and c.col > 0 and len(row) == len(grid[0]) == 4 and -1 not in row + grid[0]:
                if [_cell_keys(out, j) for j in grid[0]] == [
                    [],
                    ["country", "code"],
                    ["area", "code"],
                    ["number"],
                ] and not any(_merged_cell(out, j) for j in row):
                    record(
                        f"{number} {out.cells[row[0]].text} {out.cells[grid[0][c.col]].text}", _line_reading(out, c, 0)
                    )
        elif m := re.fullmatch(r"(\d+)\.", text):
            ordinal = m[1]
        elif ordinal and ":" in text:
            label, _, tail = text.partition(":")
            if tail.strip():
                field = label.removeprefix("Day Month Year ").removesuffix(" (Day Month Year)")
                record(f"{number} {ordinal} {field}", _line_reading(out, c, c.text.index(":") + 1))
        elif text.startswith("Postcode:") and "address" in question.lower() and i >= 3:
            # A complete three-line address block ends immediately before
            # the postal code. Never shift a partial line into a vacant slot.
            if i >= 4 and out.cells[i - 4].text.strip() and not out.cells[i - 4].text.startswith("*"):
                continue
            lines = out.cells[i - 3 : i]
            if all(a.table < 0 and a.text.strip() and not re.search(r"[:*#]", a.text) for a in lines):
                for no, a in enumerate(lines, 1):
                    record(f"{number} {question} line {no}", _line_reading(out, a, 0))
                record(f"{question} Postcode", _line_reading(out, c, c.text.index(":") + 1))
        elif m := re.fullmatch(r"(.+) \(Area code\s*\):? (\d{1,5}|\[_{2,}\]) (\d[ \d]*|\[_{2,}\])", c.text):
            # The first block can have no owner heading, but the declaration
            # following the numbers must then explicitly identify its subject.
            subject = ""
            for after in out.cells[i + 1 :]:
                if after.table >= 0 or after.text.startswith("#") or re.match(r"\*\*\d+\*\*", after.text):
                    break
                if found := re.search(r"\(full name of (?:the )?([^()]+)\)", after.text):
                    subject = found[1]
                    break
            for it in ref.items:
                phone_field = re.fullmatch(
                    r"(\d+) ([^()]+?)(?: \(([^()]+)\))? — (.+) \((Area code|number)\)", _rule_path(it)
                )
                if not phone_field or phone_field[1] != number or m[1] != phone_field[4]:
                    continue
                if phone_field[3]:
                    if phone_field[3] != subject or (re.search(r"\d+$", subject) and owner != subject):
                        continue
                elif not question.startswith(phone_field[2]):
                    continue
                part = 2 if phone_field[5] == "Area code" else 3
                start_offset, end_offset = m.span(part)
                record(
                    _rule_path(it),
                    Reading(
                        [j for j in range(c.first, c.last + 1) if start_offset <= out.toks[j].start < end_offset],
                        m[part],
                    ),
                )
    return results


def _numbered_row_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a row code and caption followed by a numbered amount with printed cents."""
    fields: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if (pair := _ROW_COLUMN.fullmatch(_rule_path(it))) and pair[2]:
            fields.setdefault((pair[1].casefold(), *word_keys(pair[3])), {}).setdefault(pair[2], []).append(x)
    if not fields:
        return {}
    result: dict[int, Reading | None] = {}
    counts = Counter(out.toks[c.first].key for c in out.cells if c.first <= c.last)
    for i, c in enumerate(out.cells):
        heading = tuple(_cell_keys(out, i))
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
                toks = [t for t in range(row.first, row.last + 1) if start <= out.toks[t].start < start + len(m[1])]
                result[x] = Reading(toks, m[1])
    return result


def _owner_dates(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read complete labelled dates below a shared caption and day/month/year mask."""
    groups: dict[tuple[str, ...], dict[tuple[str, ...], dict[str, list[int]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([^—]+) — ([^—]+) \((DD|MM|YYYY)\)", _rule_path(it)):
            group = groups.setdefault(tuple(word_keys(m[1])), {})
            group.setdefault(tuple(word_keys(m[2])), {}).setdefault(m[3], []).append(x)
    result: dict[int, Reading | None] = {}
    for heading, owners in groups.items():
        if not heading or len(owners) < 2:
            continue
        mask = (*heading, "dd", "mm", "yyyy")
        for i, c in enumerate(out.cells):
            if c.table >= 0 or tuple(_cell_keys(out, i)[-len(mask) :]) != mask:
                continue
            for j in range(i + 1, len(out.cells)):
                row = out.cells[j]
                if row.table >= 0 or not (m := re.fullmatch(r"([^:]+):\s*(\d{2})/(\d{2})/(\d{4})\s*", row.text)):
                    break
                parts = owners.get(tuple(word_keys(m[1])), {})
                if parts.keys() != {"DD", "MM", "YYYY"} or any(len(xs) != 1 for xs in parts.values()):
                    continue
                for pos, unit in enumerate(("DD", "MM", "YYYY")):
                    x = parts[unit][0]
                    result[x] = Reading([row.last - 2 + pos], m[pos + 2]) if x not in result else None
    return result


def _continuation_blanks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A printed prompt can own consecutive answer lines labelled (line 2), (line 3), ..."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(?:\d+\. )?(.+) \(line (\d{1,2})\)", _rule_path(it)):
            groups.setdefault(m[1], []).append((int(m[2]), x))
    result: dict[int, Reading | None] = {}
    for label, lines in groups.items():
        first = lines[0][1] - 1
        if first < 0 or ref.items[first].kind != "text" or lines != [(n + 2, first + n + 1) for n in range(len(lines))]:
            continue
        title = word_keys(_rule_path(ref.items[first]))
        # The continuation labels often omit instructions inside the full prompt.
        words = iter(title)
        if len(words_to_match := word_keys(label)) < 3 or not all(word in words for word in words_to_match):
            continue
        starts = [i for i, c in enumerate(out.cells) if c.table < 0 and word_keys(c.text.partition(":")[0]) == title]
        if len(starts) != 1:
            continue
        i = starts[0]
        if not re.fullmatch(r"\s*\[_{2,}\]\s*", out.cells[i].text.partition(":")[2]):
            continue
        rows = out.cells[i + 1 : i + 1 + len(lines)]
        if len(rows) != len(lines) or any(row.table >= 0 or not row.text.strip() or ":" in row.text for row in rows):
            continue
        stop = i + 1 + len(lines)
        if stop < len(out.cells) and out.cells[stop].text.strip():
            continue
        if any(re.fullmatch(r"\s*\[_{2,}\]\s*", row.text) for row in rows):
            for (_, x), row in zip(lines, rows, strict=True):
                result[x] = _line_reading(out, row, 0)
    return result


def structured_readings(
    ref: Reference, out: Out, groups: dict[tuple[str, str, str], dict[str, list[int]]]
) -> dict[int, Reading | None]:
    """Collect independently located slots. Conflicting positions stay unresolved."""
    results: dict[int, Reading | None] = {}
    for proposal in (
        _numbered_row_amounts(ref, out),
        _owner_dates(ref, out),
        _continuation_blanks(ref, out),
        _numbered_amount_readings(ref, out),
        _coded_grid_rows(ref, out),
        _coded_amount_lines(ref, out),
        _section_form_slots(ref, out),
        _repeated_row_ids(ref, out),
        _inline_box_readings(ref, out),
        _gutter_readings(ref, out),
        _adjacent_subcaptions(ref, out),
        _indexed_caption_readings(ref, out),
        _leader_readings(ref, out),
        _repeated_line_blocks(ref, out),
        _adjacent_subfields(ref, out),
        _numbered_cjk_readings(ref, out),
        _translated_readings(ref, out),
        _lettered_total_readings(ref, out),
        _lettered_amounts(ref, out),
        _trailing_code_amounts(ref, out),
        _printed_id_columns(ref, out),
        _caption_number_readings(ref, out),
        _flat_lettered_rows(ref, out),
        _scoped_numbered_lines(ref, out),
        _section_code_readings(ref, out),
        _numbered_section_lines(ref, out),
        _margin_row_readings(ref, out),
        _dotted_date_ranges(ref, out),
        _line_code_readings(ref, out),
        _period_readings(ref, out),
        _echoed_caption_readings(ref, out),
        _ordered_line_readings(ref, out),
        _ordered_grid_readings(ref, out),
        _owner_block_readings(out, groups),
        _printed_tail_readings(ref, out),
        _inline_date_readings(ref, out),
        _paired_owner_readings(ref, out),
        _signature_date_readings(ref, out),
        _emphasized_number_readings(ref, out),
        _inline_date_slots(ref, out),
        _record_grid_readings(ref, out),
        _record_line_readings(ref, out),
        _dated_signatures(ref, out),
        _numbered_details(ref, out),
        _unit_date_readings(ref, out),
        _alternative_amounts(ref, out),
        _lettered_rows(ref, out),
        _numbered_date_readings(ref, out),
        _ordinal_table_readings(ref, out),
        _inline_swapped_code_readings(ref, out),
    ):
        for x, reading in proposal.items():
            if x not in results or results[x] == reading:
                results[x] = reading
            else:
                results[x] = None
    return results


def _unit_date_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read three labelled parts under one caption, on one line or three consecutive lines."""
    groups: dict[tuple[str, ...], dict[str, list[int]]] = {}
    whole: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"([^—]+) — (?:(?:Date|Month|Year) \()?(DD|MM|YYYY|AAAA)\)?", _rule_path(it)):
            groups.setdefault(tuple(word_keys(m[1])), {}).setdefault(_date_unit(m[2]), []).append(x)
        elif not it.ctx and "date" in it.label.casefold():
            whole.setdefault(tuple(word_keys(it.label)), []).append(x)
    if not groups and not whole:
        return {}
    piece = r"(DD|MM|YYYY|AAAA|Date|Month|Year):?\s+(\[_{2,}\]|\d{1,4})"
    inline = re.compile(rf"(.+?)\s+{piece}\s+/?\s*{piece}\s+/?\s*{piece}")
    result: dict[int, Reading | None] = {}
    hits: dict[tuple[str, ...], list[dict[str, Reading]]] = {}
    previous: tuple[str, ...] = ()
    cells = [c for c in out.cells if c.text.strip()]
    for i, c in enumerate(cells):
        if c.table >= 0 or (not groups and "DD" not in c.text):
            previous = ()
            continue
        parts: dict[str, Reading] = {}
        if m := inline.fullmatch(c.text):
            if "[__" in m[1]:
                previous = ()
                continue
            key = tuple(word_keys(m[1]))
            # A second owner may omit the shared suffix just printed
            # on the preceding line ("Registered", "Partner registered").
            if key not in groups and previous and key + previous in groups:
                key += previous
            if (
                "/" not in c.text
                and key not in groups
                and len(xs := whole.get(key, [])) == 1
                and (m[2], m[4], m[6]) == ("DD", "MM", "YYYY")
            ):
                x = xs[0]
                starts = {m.start(j) for j in (3, 5, 7)}
                ts = [t for t in range(c.first, c.last + 1) if out.toks[t].start in starts]
                result[x] = Reading(ts, "/".join((m[3], m[5], m[7])), date_order="dmy") if x not in result else None
            for j in (2, 4, 6):
                ts = [t for t in range(c.first, c.last + 1) if out.toks[t].start == m.start(j + 1)]
                parts[_date_unit(m[j])] = Reading(ts, m[j + 1])
        else:
            if not groups:
                continue
            key = tuple(word_keys(c.text))
            if key in groups:
                for part in cells[i + 1 : i + 4]:
                    if part.table >= 0 or not (m := re.fullmatch(piece, part.text)):
                        break
                    ts = [part.last] if m[2].isdigit() else []
                    parts["d" if m[1] == "Date" else _date_unit(m[1])] = Reading(ts, m[2])
        previous = ()
        if key in groups and set(parts) == {"d", "m", "y"}:
            previous = key
            hits.setdefault(key, []).append(parts)
    for key, dates in hits.items():
        fields = groups[key]
        if set(fields) != {"d", "m", "y"} or any(len(xs) != len(dates) for xs in fields.values()):
            continue
        for unit, xs in fields.items():
            for x, values in zip(xs, dates, strict=True):
                result[x] = values[unit]
    return result


def _inline_swapped_code_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Match '[Line ]8521 Advertising' to printed '<Caption> 8521 <value|[___]>' lines or table rows."""
    rules: list[tuple[int, str, list[str]]] = []
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        m = re.fullmatch(r"(?:Line\s+)?(\d{4,5})\s+(.+)", it.label, re.I)
        if not m or " — " in m[2]:
            continue
        cap = word_keys(m[2])
        if not cap:
            continue
        rules.append((x, m[1], cap))
    if not rules:
        return {}
    code_counts = Counter(code for _, code, _ in rules)
    slot_re = re.compile(
        r"(?:^|\s)(?:\*\*)?(\d{4,5})(?:\*\*)?\s+(?:[$£€]\s*)?"
        r"(\[_{2,}\]|[-+−]?\d+(?:[.,]\d+)*(?:\s*%)?)\s*$"
    )
    prose_re = re.compile(r"^(?:report|enter|see|add|if|note|for|do not|line\s+\d+)\b", re.I)
    # Each candidate: (prefix_keys, Reading)
    candidates: dict[str, list[tuple[list[str], Reading]]] = {}

    # 1. Non-table lines: '<Caption> 8521 1,457.29' or '<Caption> 8590 [___]'
    for c in out.cells:
        if c.table >= 0:
            continue
        text = c.text.strip()
        if not text or text.startswith("#") or prose_re.match(text):
            continue
        m = slot_re.search(text)
        if not m or m[1] not in code_counts:
            continue
        prefix_keys = word_keys(text[: m.start(1)])
        if not prefix_keys:
            continue
        val_str = m[2].strip()
        if val_str.startswith("["):
            rd = Reading([], val_str)
        else:
            val_off = c.text.rindex(m[2])
            toks = [t for t in range(c.first, c.last + 1) if val_off <= out.toks[t].start < val_off + len(m[2])]
            rd = Reading(toks, val_str)
        candidates.setdefault(m[1], []).append((prefix_keys, rd))

    # 2. Table rows: <td>Advertising</td><td>8521</td><td>1,457.29</td>
    for grid in out.grids:
        for row in grid:
            for c_i in range(1, len(row) - 1):
                ci_code = row[c_i]
                ci_val = row[c_i + 1]
                ci_cap = row[c_i - 1]
                if ci_code < 0 or ci_val < 0 or ci_cap < 0:
                    continue
                if ci_code == ci_cap or ci_code == ci_val:
                    continue
                code_txt = out.cells[ci_code].text.strip().strip("*")
                if code_txt not in code_counts:
                    continue
                prefix_keys = _cell_keys(out, ci_cap)
                if not prefix_keys:
                    continue
                val_cell = out.cells[ci_val]
                val_txt = val_cell.text.strip()
                if not val_txt or re.fullmatch(r"\[_{2,}\]", val_txt):
                    rd = Reading([], val_txt)
                elif re.fullmatch(r"(?:[$£€]\s*)?[-+−]?\d+(?:[.,]\d+)*(?:\s*%)?", val_txt):
                    rd = _line_reading(out, val_cell, 0)
                else:
                    continue
                candidates.setdefault(code_txt, []).append((prefix_keys, rd))

    results: dict[int, Reading | None] = {}
    for x, code, cap in rules:
        if code_counts[code] != 1:
            continue
        hits = candidates.get(code, [])
        if len(hits) != 1:
            continue
        prefix_keys, rd = hits[0]
        pos = 0
        matched = 0
        for kw in cap:
            try:
                pos = prefix_keys.index(kw, pos) + 1
                matched += 1
            except ValueError:
                break
        if matched < min(len(cap), 2) or (len(cap) >= 3 and matched < len(cap) * 0.6):
            continue
        results[x] = rd
    return results
