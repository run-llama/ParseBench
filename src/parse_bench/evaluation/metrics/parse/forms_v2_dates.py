"""Date components, date ranges and signatures under printed headings.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator

from .forms_v2 import (
    _BLANK_MARK,
    CHECKED_CHARS,
    DATE_ORDERS,
    DATE_UNITS,
    Cell,
    FieldLine,
    Out,
    Reading,
    Reference,
    _cell_tokens,
    _date_unit,
    _isdigits,
    _label_order,
    _next_cell,
    _span_text,
    word_keys,
)
from .forms_v2_fields import _following_fragment, _partial_date


def _ordinal_date_blocks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read '2.1 (2) Start (DD MM YYYY)' in repeated blocks without printed ordinals."""
    groups: dict[str, dict[int, dict[str, int]]] = {}
    for x, it in ref.root_fields:
        if m := re.fullmatch(r"(\d+(?:\.\d+)+) \(([1-9]\d?)\) (.+)", it.label):
            block = groups.setdefault(m[1], {}).setdefault(int(m[2]), {})
            block[m[3]] = x if m[3] not in block else -1
    if not groups:
        return {}
    hits: dict[int, Reading | None] = {}
    cells = [c for c in out.cells if c.text.strip()]
    for number, rows in groups.items():
        if len(rows) < 2 or set(rows) != set(range(1, len(rows) + 1)):
            continue
        # A sparse row may omit a rule. The fullest record defines all
        # required captions, including those omitted elsewhere.
        template = max(rows.values(), key=len)
        if len(template) < 2 or any(not row.keys() <= template.keys() or -1 in row.values() for row in rows.values()):
            continue
        patterns: dict[str, re.Pattern[str]] = {}
        for title in template:
            mask = re.fullmatch(r"(.+) \((\w+) (\w+) (\w+)\)", title)
            if mask and [_date_unit(mask[k]) for k in (2, 3, 4)] == ["d", "m", "y"]:
                parts = [re.escape(mask[j]) + r": (\d{2})" for j in (2, 3)]
                parts.append(re.escape(mask[4]) + r": (\d{4})")
                patterns[title] = re.compile(re.escape(mask[1]) + " " + " ".join(parts))
            else:
                patterns[title] = re.compile(re.escape(title) + r": (.+)")
        if not any(pattern.groups == 3 for pattern in patterns.values()):
            continue
        section = False
        found = []
        for i, c in enumerate(cells):
            if c.table >= 0 or c.text.startswith("#"):
                section = False
            elif heading := re.match(r"\**(\d+(?:\.\d+)+)\**\s+", c.text):
                section = heading[1] == number
            elif section:
                for title, pattern in patterns.items():
                    if match := pattern.fullmatch(c.text):
                        found.append((i, title, match))
        if [t for _, t, _ in found] != list(template) * len(rows) or found[-1][0] - found[0][0] != len(found) - 1:
            continue
        for j, (i, title, match) in enumerate(found):
            target = rows[j // len(template) + 1].get(title)
            if target is None:
                continue
            c = cells[i]
            if match.re.groups == 1:
                hits[target] = out.read(c, match.start(1))
            else:
                starts = {match.start(k) for k in (1, 2, 3)}
                tokens = [j for j in c.tokens if out.toks[j].start in starts]
                hits[target] = Reading(tokens, "".join(match.groups()))
    return hits


def _footnoted_signatures(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A signature panel can contain a separate entry beside a footnote symbol."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or not (m := re.fullmatch(r"(.+) ([*†‡])(?: \([^)]+\)|: .+)", it.label)):
            continue
        owner = word_keys(m[1])
        sig = [
            i
            for i, f in enumerate(ref.items)
            if f.kind == "sig" and f.table < 0 and word_keys(f.label.rsplit(":", 1)[-1]) == owner
        ]
        if len(sig) != 1 or not owner:
            continue
        # Both entries must survive on consecutive lines. The symbol
        # identifies the auxiliary answer in either reading order.
        for c, d in zip(out.cells, out.cells[1:], strict=False):
            if c.table >= 0 or d.table >= 0 or not c.text.startswith(m[1] + " "):
                continue
            entries = [c.text[len(m[1]) :].strip(), d.text.strip()]
            if sum(text.startswith(m[2]) for text in entries) != 1:
                continue
            order = (x, sig[0]) if entries[0].startswith(m[2]) else (sig[0], x)
            fields = [text.removeprefix(m[2]).lstrip(": ") for text in entries]
            if not all(re.fullmatch(r"\[[^\]]+\]|\d+", field) for field in fields):
                continue
            for y, line, field in zip(order, [c, d], fields, strict=True):
                result[y] = out.read(line, line.text.index(field)) if y not in result else None
    return result


def _date_labels_below(out: Out, prompt: list[str], units: list[str]) -> list[int]:
    """Read three values over matching unit captions, preserving the printed order."""
    titles = [(i, c) for i, c in enumerate(out.cells) if out.cells[i].words[: len(prompt)] == prompt]
    if len(titles) != 1:
        return []
    [(i, c)] = titles
    if c.table < 0:
        # A new line partway through the date can put the first two
        # unit captions between their values and the year.
        start = c.first + len(prompt)
        if c.last + 1 != start + 6 or not re.fullmatch(
            r"[:.\s*]*\w+(?:\s+\w+){5}\s*", c.text[out.toks[start - 1].end :]
        ):
            return []
        numbers = [j for j in range(start, c.last + 1) if out.toks[j].key.isdecimal()]
        labels = [out.toks[j].key for j in range(start, c.last + 1) if j not in numbers]
        if labels != units or numbers not in ([start, start + 1, start + 4], [start, start + 1, start + 2]):
            return []
        return numbers
    grid = out.grids[c.table]
    if c.col or c.row + 1 >= len(grid) or c.last - c.first + 1 != len(prompt):
        return []
    row, below = grid[c.row : c.row + 2]
    if len(row) < 4 or len(row) != len(below) or not out.independent(row + below):
        return []
    if any(out.cells[t].text.strip() for t in [below[0], *below[4:], *row[4:]]):
        return []
    if [out.cells[t].text.strip().casefold() for t in below[1:4]] != units:
        return []
    if any(not out.cells[t].text.strip().isdecimal() for t in row[1:4]):
        return []
    return [out.cells[t].first for t in row[1:4]]


def _captioned_date_parts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind three separate date entries when a heading repeats their labels in order."""
    groups: dict[str, list[int]] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind == "text"
            and it.table < 0
            and not it.location
            and not it.indexed_cell
            and it.ctx
            and it.label.isalpha()
        ):
            groups.setdefault(it.ctx, []).append(x)
    results: dict[int, Reading | None] = {}
    for ctx, xs in groups.items():
        if len(xs) != 3 or xs[-1] - xs[0] != 2:
            continue
        owner, _, name = ctx.rpartition(" > ")
        units = [ref.items[x].label for x in xs]
        if len(set(units)) != 3:
            continue
        if not owner:
            if name and {_date_unit(u) for u in units} == {"d", "m", "y"} and (prompt := word_keys(name)):
                slots = _date_labels_below(out, prompt, [u.casefold() for u in units])
                if slots:
                    for x, t in zip(xs, slots, strict=True):
                        results[x] = Reading([t], out.toks[t].key)
            continue
        # The complete prompt and every unit label have to precede the
        # three components. Preserve their order even for invalid dates.
        title = word_keys(" ".join([name, *units]))
        for i, c in out.lines:
            if c.last - c.first + 1 != len(title) + 3 or c.words[:-3] != title:
                continue
            if not re.search(r":\s*(?:\d{2}\s+\d{2}\s+\d{4}|\d{4}\s+\d{2}\s+\d{2})\s*$", c.text):
                continue
            heads = [
                j for j in range(max(0, i - 24), i) if out.cells[j].table < 0 and out.cells[j].words == word_keys(owner)
            ]
            if len(heads) != 1 or any(line.text.startswith("#") for line in out.cells[heads[0] + 1 : i]):
                continue
            for x, t in zip(xs, range(c.last - 2, c.last + 1), strict=True):
                results[x] = Reading([t], out.toks[t].key) if x not in results else None
    return results


def _inline_date_range(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind two named endpoints on the same line, with optional units or field IDs."""
    names: dict[tuple[tuple[str, ...], str], list[int]] = {}
    for x, it in ref.caption_fields:
        if it.label.isalpha():
            names.setdefault((tuple(word_keys(it.ctx)), it.label.casefold()), []).append(x)
    if len(names) < 2:
        return {}
    part = r"(\w+)\s+(?:(\d+\.\d+)\s+)?(\d{4}/\d{2}/\d{2}|\d{2}\s*/\s*\d{2}\s*/\s*\d{4})"
    units = r"(\w+)\s+(\w+)\s+(\d{1,2})\s+(\w+)\s+(\d{1,2})\s+(\w+)\s+(\d{4})"
    seen: Counter[tuple[str, str]] | None = None
    result: dict[int, Reading | None] = {}
    previous: tuple[str, ...] = ()
    for i, c in enumerate(out.cells):
        context = previous
        if c.text.strip() or c.table >= 0:
            previous = tuple(c.words) if c.table < 0 else ()
        if c.table >= 0:
            continue
        direct = re.fullmatch(rf"(?:\d+\s+)?{part}\s+{part}", c.text)
        if direct:
            if bool(direct[2]) != bool(direct[5]):
                continue
            context = ()
            match = direct
        else:
            if len(context) < 2 or len(out.line_positions.get(context, ())) != 1:
                continue
            labelled = re.fullmatch(rf"\s*(?:date\s+)?{units}\s+{units}\s*", c.text, re.I)
            if not labelled or any(
                _date_unit(labelled[j]) != u for j, u in zip((2, 4, 6, 9, 11, 13), "dmydmy", strict=True)
            ):
                continue
            match = labelled
        half = len(match.groups()) // 2
        left, right = [names.get((context, match[j].casefold()), []) for j in (1, half + 1)]
        if len(left) != 1 or right != [left[0] + 1]:
            continue
        for x, j in ((left[0], 0), (right[0], half)):
            if direct:
                if code := match[j + 2]:
                    if code != ref.items[x].printed_value_prefix:
                        continue
                    if seen is None:
                        seen = Counter(
                            (q[1].casefold(), q[2])
                            for line in out.cells
                            for q in re.finditer(r"\b(\w+)\s+(\d+\.\d+)\b", line.text)
                        )
                    if seen[ref.items[x].label.casefold(), code] != 1:
                        result[x] = None
                        continue
                reading = out.read(c, *match.span(j + 3))
            else:
                nxt = _next_cell(out, i)
                if nxt >= 0 and out.cells[nxt].words[:2] == c.words[:2]:
                    result[x] = None
                    continue
                parts = [out.read(c, *match.span(j + k)) for k in (3, 5, 7)]
                reading = Reading([t for p in parts for t in p.toks], "/".join(p.text for p in parts), date_order="dmy")
            result[x] = reading if x not in result else None
    return result


def _dotted_date_ranges(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An exact question number and two adjacent, masked dates delimit a range."""
    groups: dict[str, dict[int, str]] = {}
    for x, it in ref.caption_fields:
        if m := re.fullmatch(r"(\d+(?:\.\d+)+) (.+)", it.label):
            groups.setdefault(m[1], {})[x] = m[2].split(", ")[-1]
    if not groups:
        return {}
    blocks: dict[str, list[Cell]] = {}
    counts: Counter[str] = Counter()
    number = ""
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            number = ""
        elif head := re.match(r"\**(\d+(?:\.\d+)+)\**\s+\w", c.text):
            number = head[1]
            counts[number] += 1
        elif number in groups and c.text.strip():
            blocks.setdefault(number, []).append(c)
    result: dict[int, Reading | None] = {}
    mask = re.compile(r"((?:\w+ )?\w+) \(?(\w+) (\w+) (\w+)\)?: (.+)")
    for code, block in blocks.items():
        dates = [
            (i, m)
            for i, c in enumerate(block)
            if (m := mask.fullmatch(c.text)) and [_date_unit(u) for u in m.group(2, 3, 4)] == list("dmy")
        ]
        if counts[code] != 1 or len(dates) != 2 or dates[1][0] != dates[0][0] + 1:
            continue
        (i, start), (j, end) = dates
        # A qualifier on the first caption can apply to both endpoints.
        prefix = start[1].rpartition(" ")[0]
        labels = {x: label.removeprefix(prefix + " ") for x, label in groups[code].items()}
        names = [start[1].split()[-1], end[1]]
        if names[1] not in labels.values() or names[0] == names[1] or len(set(labels.values())) != len(labels):
            continue
        slots = {name: out.read(block[k], m.start(5)) for name, (k, m) in zip(names, dates, strict=True)}
        if j + 1 < len(block) and (extra := re.fullmatch(r"(\w+): (.+)", block[j + 1].text)):
            if extra[1] in slots:
                continue
            slots[extra[1]] = out.read(block[j + 1], extra.start(2))
        result.update({x: slots[key] for x, key in labels.items() if key in slots})
    return result


def _period_columns(
    ref: Reference, out: Out, section: str, caption: str
) -> Iterator[tuple[FieldLine, FieldLine | None]]:
    """A labelled series consists of table columns or list entries under one caption.

    Only aligned cells can supply the second half of a split entry.
    A deeper list item belongs to the preceding answer, so a continuation
    there invalidates a supposedly complete entry.
    """
    group, stub = word_keys(section), word_keys(caption)
    lines = out.field_lines
    for i, head in enumerate(lines):
        if not i or word_keys((head.cell.text if head.cell.table >= 0 else head.text).partition("(")[0]) != stub:
            continue
        parent = lines[i - 1]
        if parent.cell.table >= 0 or word_keys(parent.text)[: len(group)] != group:
            continue
        if head.cell.table < 0:
            if not head.child_of(parent):
                continue
            printed = " ".join(word_keys(parent.text))
            if ref.page_text and printed != " ".join(group) and f" {printed} " not in ref.printed_words:
                continue
            for j in range(i + 1, len(lines)):
                entry = lines[j]
                if not entry.child_of(head):
                    break
                if not re.match(r"\s*\w+\s+(?:\d|\[|year|yr)", entry.text, re.I):
                    break
                if head.indent >= 0 and entry.indent - head.indent != head.indent - parent.indent:
                    continue
                if j + 1 < len(lines) and lines[j + 1].indent > entry.indent:
                    continue
                yield entry, None
            continue
        if head.cell.row or head.cell.col:
            continue
        grid = out.grids[head.cell.table]
        for r, row in enumerate(grid):
            if not row or row[0] < 0 or (r and out.cells[row[0]].text.strip()):
                break
            below = grid[r + 1] if r + 1 < len(grid) else []
            for col, ci in enumerate(row[1:], 1):
                if ci < 0:
                    continue
                cell = out.cells[ci]
                second = None
                if (
                    len(below) == len(row)
                    and -1 not in below
                    and not out.cells[below[0]].text.strip()
                    and not out.cells[ci].merged
                    and not out.cells[below[col]].merged
                ):
                    value = out.cells[below[col]]
                    second = FieldLine(value, 0, value.text, -1)
                yield FieldLine(cell, 0, cell.text, -1), second


def _period_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Associate year and amount by the printed period, independent of presentation and order."""
    years: dict[tuple[str, str], dict[str, list[int]]] = {}
    amounts: dict[tuple[str, str], list[tuple[int, list[str], str]]] = {}
    for x, it in ref.caption_fields:
        section, sep, label = it.path.partition(" — ")
        if not sep:
            continue
        if m := re.fullmatch(r"(.+): (\w+) \(year\)", label, re.I):
            years.setdefault((section, m[1]), {}).setdefault(m[2].casefold(), []).append(x)
        elif m := re.fullmatch(r"(\w+) (.+) ([$£€])", label):
            amounts.setdefault((section, m[1].casefold()), []).append((x, word_keys(m[2]), m[3]))
    results: dict[int, Reading | None] = {}
    if not years:
        return results
    year = re.compile(r"\s*(\w+)\s+(?:(?:year|yr)[:.]?\s+)?(\d{4}|\[_{2,}\])\s*:?\s*", re.I)
    amount = re.compile(r"\s*(?:amount[:.]?\s*)?([$£€])\s*:?\s*([-+−]?\d[\d,.]*|\[_{2,}\])\s*", re.I)
    for (section, caption), periods in years.items():
        keys = word_keys(caption)
        for entry, below in _period_columns(ref, out, section, caption):
            if not (words := word_keys(entry.text)):
                continue
            xs = periods.get(words[0], [])
            pairs = amounts.get((section, words[0]), [])
            if len(xs) != 1 or len(pairs) != 1:
                continue
            y = xs[0]
            x, title, unit = pairs[0]
            if not title or keys[-len(title) :] != title:
                continue
            duplicate = y in results or x in results
            results[x] = results[y] = None
            if duplicate or not (date := year.match(entry.text)):
                continue
            target = below if date.end() == len(entry.text) else entry
            if (
                target
                and (money := amount.fullmatch(target.text, 0 if target is below else date.end()))
                and money[1] == unit
            ):
                results[y] = entry.read(out, date, 2)
                results[x] = target.read(out, money, 2)
    return results


def _signature_panels(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Separate an explicit signature from optional company details in its panel.

    A complete heading can describe all optional entries even when none apply.
    Once any are given, their line positions matter. The following printed
    section bounds the panel so a later signature cannot fill it.
    """
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "sig" or not p or not p.after or not p.anchor or not p.until or not p.body_rows:
            continue
        rows = sorted(
            (q.body_row, j)
            for j, other in enumerate(ref.items)
            if other.kind == "text"
            and (q := other.location)
            and q.after
            and (q.anchor, q.until, q.body_rows) == (p.anchor, p.until, p.body_rows)
        )
        if [r for r, _ in rows] != list(range(1, p.body_rows + 1)):
            continue
        title, stop = word_keys(p.anchor), word_keys(p.until)
        if not title or not stop:
            continue
        heads = [i for i, c in enumerate(out.cells) if c.table < 0 and out.cells[i].words[: len(title)] == title]
        if not heads:
            continue
        result[x] = None
        result.update(dict.fromkeys(j for _, j in rows))
        if len(heads) != 1:
            continue
        i = heads[0]
        end = next((j for j in range(i + 1, len(out.cells)) if out.cells[j].words == stop), -1)
        if end < 0 or any(c.table >= 0 for c in out.cells[i:end]):
            continue
        c = out.cells[i]
        offset = out.toks[_cell_tokens(out, i)[len(title) - 1]].end
        if _BLANK_MARK.search(c.text[:offset]) or c.marks:
            continue
        # The signature may be inline or on the last line after the details.
        parts = [(c, offset)] if c.text[offset:].strip(" ):*.") else []
        parts.extend((a, 0) for a in out.cells[i + 1 : end] if a.text.strip())
        if parts:
            last, at = parts[-1]
            mark = last.text[at:].strip(" ):*.")
            if re.fullmatch(r"\[signature:\s*[^\W\d_][^\[\]]*\]|\[signed\]", mark, re.I) or _BLANK_MARK.fullmatch(mark):
                parts.pop()
                result[x] = out.read(last, at)
        if not parts:
            for _, j in rows:
                result[j] = Reading([], "")
        elif len(parts) == len(rows) and not any(at or "[signature:" in c.text.casefold() for c, at in parts):
            for (_, j), (cell, _) in zip(rows, parts, strict=True):
                result[j] = out.explicit_slot(cell, 0, cell.text)
    return result


def _signed_lines(ref: Reference, out: Out) -> dict[int, Reading]:
    """A signature follows its block's place and date on a separate line."""
    result: dict[int, Reading] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "sig" or it.table >= 0 or x < 2:
            continue
        a, b = ref.items[x - 2 : x]
        heading = word_keys(it.label)
        if (
            not a.ctx
            or a.ctx != b.ctx
            or a.kind != "text"
            or b.kind != "text"
            or heading[: len(word_keys(a.ctx))] != word_keys(a.ctx)
        ):
            continue
        hits = [ci for ci, c in enumerate(out.cells) if c.table < 0 and out.cells[ci].words == heading]
        if len(hits) != 1:
            continue
        ci = hits[0]
        for field in (a, b):
            ci = _next_cell(out, ci)
            title = word_keys(field.label)
            if ci < 0 or not title:
                break
            if word_keys(out.cells[ci].text.partition(":")[0]) != title:
                # A shared heading also scopes values written directly after each caption.
                if heading != word_keys(field.ctx) or out.cells[ci].words[: len(title)] != title:
                    break
        else:
            ci = _next_cell(out, ci)
            if ci < 0:
                continue
            text = out.cells[ci].text.strip()
            # A collective panel can be transcribed with an added signer
            # number. Require the existing title words and an explicit mark
            # so a witness or the next field cannot sign this panel.
            if heading == word_keys(a.ctx) and heading and sum(t.kind == "sig" for t in ref.items) == 1:
                claim = _next_cell(out, ci) if _BLANK_MARK.fullmatch(text) else ci
                if claim >= 0 and (
                    m := re.fullmatch(r"(.*?)\[(?:(signed)|signature:\s*([^\[\]]*))\]\s*", out.cells[claim].text, re.I)
                ):
                    prefix = word_keys(m[1])
                    titles = {key.removesuffix("s") for key in heading}
                    if prefix[:1] == heading[:1] and all(
                        key.removesuffix("s") in titles or key.isdigit() for key in prefix
                    ):
                        offset = m.start(2) if m[2] else m.start(3)
                        result[x] = out.read(out.cells[claim], offset)
                        continue
            # An undivided panel may contain a blank line and a signature.
            # Stop at the next caption or a separately scored signer.
            if (
                heading == word_keys(a.ctx)
                and _BLANK_MARK.fullmatch(text)
                and (x + 1 == len(ref.items) or ref.items[x + 1].kind != "sig")
                and (nxt := _next_cell(out, ci)) >= 0
                and re.fullmatch(r"\[signature:\s*[^\[\]]+\]|\[signed\]", out.cells[nxt].text.strip(), re.I)
            ):
                ci, text = nxt, out.cells[nxt].text.strip()
            if re.fullmatch(r"\[signature:\s*[^\[\]]+\]", text, re.I):
                result[x] = Reading(_cell_tokens(out, ci)[1:], text)
            elif _BLANK_MARK.fullmatch(text) or text.casefold() == "[signed]":
                result[x] = Reading(_cell_tokens(out, ci), text)
    return result


def _signature_date_readings(ref: Reference, out: Out) -> dict[int, Reading]:
    """Bind the Spanish place/date formula 'En …, día … de … de …' within a numbered section."""
    positions: dict[tuple[str, ...], int] = {("en", "lugar"): 0, ("de", "mes"): 2, ("de", "ano"): 3}
    groups: dict[tuple[str, ...], dict[int, list[int]]] = {}
    for x, it in ref.unpositioned:
        if it.kind != "text":
            continue
        heading, _, label = it.path.rpartition(" — ")
        if heading and "(" in label and (key := tuple(word_keys(label))) in positions:
            owner = tuple(word_keys(heading))
            if len(owner) >= 3 and _isdigits(owner[0]):
                groups.setdefault(owner, {}).setdefault(positions[key], []).append(x)
    readings = {}
    # Some sparse references score just the place before a written date.
    # Require the printed formula and a complete date in the same line.
    cities = [x for x, it in enumerate(ref.items) if it.kind == "text" and not it.ctx and it.label == "En"]
    if len(cities) == 1 and sum(word_keys(line) == ["en", "a", "de", "de"] for line in ref.page_text.splitlines()) == 1:
        matches = []
        for _, c in out.lines:
            form = re.fullmatch(
                r"En\s+([\w'.’-]+(?: [\w'.’-]+)*)\s*,?\s+a\s+\d{1,2} de (?:\d{1,2}|[^\W\d_]+) de \d{4}\s*", c.text
            )
            if form:
                tokens = [j for j in range(c.first + 1, c.last + 1) if out.toks[j].end <= form.end(1)]
                matches.append(Reading(tokens, form[1]))
        if len(matches) == 1:
            readings[cities[0]] = matches[0]
    for owner, slots in groups.items():
        if not {2, 3} <= slots.keys() or any(len(xs) != 1 for xs in slots.values()):
            continue
        heads = [
            i
            for i, c in enumerate(out.cells)
            if c.table < 0 and c.text.startswith("#") and tuple(out.cells[i].words[: len(owner)]) == owner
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
                readings[xs[0]] = out.read(c, out.toks[c.first].end)
    return readings


def _inline_date_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve dates printed beneath a shorter heading and paired unit labels sharing a prefix."""
    labels: dict[tuple[str, ...], list[int]] = {}
    parts: dict[tuple[str, str], dict[str, list[int]]] = {}
    for x, it in ref.caption_fields:
        path = it.path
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
        words = tuple(c.words)
        if len(xs := labels.get(words, [])) == 1:
            [x] = xs
            block = [row for row in out.cells[ci + 1 : ci + 5] if row.text.strip()]
            if (
                block
                and block[0].table < 0
                and (m := re.fullmatch(r"(\d{1,2}[./-]\d{1,2}[./-]\d{4}) \[signature: [^]]+\]", block[0].text))
            ):
                tokens = [j for j in range(block[0].first, block[0].last + 1) if out.toks[j].start < m.end(1)]
                results[x] = Reading(tokens, m[1]) if x not in results else None
        if heading and words[: len(heading)] == heading:
            if m := re.search(r" (\d{8}|\[_{2,}\])$", c.text):
                key = words if m[1].startswith("[") else words[:-1]
                if len(key) > len(heading) and len(xs := labels.get(key, [])) == 1:
                    x = xs[0]
                    results[x] = out.read(c, m.start(1)) if x not in results else None
        heading = words if c.text.startswith("**") and c.text.endswith("**") and len(words) >= 2 else ()
        if len(words) == 5 and words[1] != words[3] and re.fullmatch(r"\w+ \w+ \d{1,2} \w+ \d{4}", c.text):
            groups = [g for (_, prefix), g in parts.items() if prefix == words[0] and g.keys() == {words[1], words[3]}]
            if len(groups) == 1 and all(len(xs) == 1 for xs in groups[0].values()):
                for j in (2, 4):
                    [x] = groups[0][words[j - 1]]
                    results[x] = Reading([c.first + j], words[j]) if x not in results else None
    return results


def _numbered_date_block(ref: Reference, out: Out, x: int) -> dict[int, Reading | None]:
    """The next printed question closes an inline date, including an empty Year cell."""
    title = ref.items[x].ctx
    m = re.match(r"(\d+\.)(\d{1,4}) ", title)
    prompts = [t.label for t in ref.items[x + 3 :] if t.kind == "anchor"][:2]
    if not m or not prompts or not prompts[0].endswith("?"):
        return {}
    number = m[1] + m[2]
    boundary = m[1] + str(int(m[2]) + 1) + " " + prompts[0]
    caption = word_keys(title)
    hits = [
        c
        for c in out.cells
        if c.text.strip().startswith(number) and [t.key for t in out.toks[c.first : c.first + len(caption)]] == caption
    ]
    if not hits:
        return {}
    first = hits[0]
    if first.table < 0:
        # A first component on its own line can repeat the numbered
        # parent immediately above the two remaining components.
        j = _next_cell(out, out.tcell[first.first])
        if len(hits) != 2 or j < 0 or out.cells[j] is not hits[1] or out.cells[j].text.strip() != title + ":":
            return {}
        lines = [first, *out.cells[j + 1 : j + 3]]
        if len(lines) != 3 or any(c.table >= 0 for c in lines):
            return {}
        end = _next_cell(out, j + 2)
        extra = None
        # A conflicting copy of the last unit leaves earlier units
        # with this owner, even if a different date also has a Month.
        if (
            end >= 0
            and out.cells[end].table < 0
            and lines[2].text.strip().startswith("Year:")
            and out.cells[end].text.strip().startswith("Year:")
        ):
            extra = out.cells[end]
            end = _next_cell(out, end)
        if end < 0 or out.cells[end].text.strip() != boundary:
            return {}
        result: dict[int, Reading | None] = {}
        for n, (c, label) in enumerate(zip(lines, [title + " (Date)", "Month", "Year"], strict=True)):
            slot = re.fullmatch(re.escape(label) + r":\s*(\[_{2,}\]|_{2,}|\d{1,4})", c.text.strip())
            result[x + n] = None
            if slot:
                result[x + n] = Reading([c.last], slot[1]) if slot[1].isdigit() else Reading([], "")
        if extra and lines[2].text.strip() != extra.text.strip():
            result[x + 2] = Reading([], lines[2].text.strip() + " / " + extra.text.strip(), contradicted=True)
        return result

    # A grid may put the number in a separate margin cell and combine
    # two question numbers before the two prompts in the next column.
    grid = out.grids[first.table]
    row = grid[first.row]
    if first.col or -1 in row:
        return {}
    cells = [out.cells[ci].text.strip() for ci in row]
    offset = 2 if cells[0] == number else 1
    if " ".join(cells[:offset]) != title or len(cells) < offset + 2:
        return {}
    # An answer in the day or month cell does not move the boundary
    # between Year and the next numbered question.
    day = re.fullmatch(r"Date(?:\s+\d{1,4})?", cells[offset])
    month = re.fullmatch(r"Month(?:\s+\d{1,4})?", cells[offset + 1])
    if not day or not month:
        return {}
    bounds = [boundary]
    if len(prompts) == 2:
        bounds.append(m[1] + str(int(m[2]) + 2) + " " + boundary + " " + prompts[1])
    tail = cells[offset + 2 :]
    if " ".join(tail).startswith(tuple(bounds)):
        # Without a Year label the next question abuts Month. Only
        # a distinct cell below that header can supply its answer.
        if len(hits) == 1 and month[0] == "Month" and first.row + 1 < len(grid):
            below = grid[first.row + 1]
            if len(below) > offset + 1 and (ci := below[offset + 1]) >= 0 and not out.cells[ci].merged:
                value = out.cells[ci].text.strip()
                if not value or value.isdigit():
                    return {x + 1: Reading(_cell_tokens(out, ci), value), x + 2: None}
        return {x + 2: None}
    if not tail or tail[0] != "Year":
        return {}
    if len(tail) > 1 and len(tail[1]) == 1 and tail[1] in CHECKED_CHARS:
        return {x + 2: None}
    if not " ".join(tail[1:]).startswith(tuple(bounds)):
        return {}
    # A duplicate transcript can expand a single Date stub into all
    # three units. Keep any answers between the exact printed prompts.
    conflicts: dict[int, Reading | None] = {}
    for c in hits[1:]:
        text = " ".join(c.text.split())
        if c.table >= 0 or not text.startswith(title + " "):
            return {}
        copy, stop, _ = text[len(title) + 1 :].partition(" " + boundary)
        if not stop:
            return {}
        if copy == "Date":
            continue
        entry_pattern = rf"(?::? ([0-9{CHECKED_CHARS}]+(?: [0-9{CHECKED_CHARS}]+)*))?"
        units = re.fullmatch(rf"Date{entry_pattern} Month{entry_pattern} Year{entry_pattern}", copy)
        if not units or day[0] != "Date" or month[0] != "Month":
            return {}
        for j, value in enumerate(units.groups(), x):
            if value:
                conflicts[j] = Reading([], value, contradicted=True)
    if first.row + 1 < len(grid):
        below = grid[first.row + 1]
        # A repeated number and Date stub may span a single answer
        # across the three units. Only Year can own four digits.
        if (
            offset == 2
            and len(below) >= 6
            and -1 not in below[:6]
            and all(ref.items[j].value is None for j in range(x, x + 3))
            and not any(out.cells[ci].rowspanned for ci in below[:6])
            and [out.cells[ci].text.strip() for ci in below[:2]] == [number, "Date"]
            and all(out.cells[ci].colspanned for ci in below[3:5])
            and not out.cells[below[5]].colspanned
            and re.fullmatch(r"\d{4}", (answer := out.cells[below[2]]).text.strip())
        ):
            dates: dict[int, Reading | None] = {x + 2: Reading([answer.first], answer.text.strip())}
            if cells[2] == "Date":
                dates[x] = Reading([], "")
            return dates | conflicts
        if any(ci < 0 or out.cells[ci].text.strip() for ci in below[offset : offset + 3]):
            return {}
    return {x + 2: Reading([], ""), **conflicts}


def partial_date_answers(ref: Reference, out: Out) -> dict[int, Reading | None]:
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "anchor" or not it.label:
            continue
        group = ref.items[x + 1 : x + 4]
        if any(u.kind != "text" or u.ctx != it.label or u.location or u.table >= 0 for u in group):
            continue
        units = [u.label for u in group]
        if units != ["Date", "Month", "Year"] and [_date_unit(u) for u in units] != ["d", "m", "y"]:
            continue
        caption = tuple(word_keys(it.label))
        if not caption or sum(tuple(word_keys(a.label)) == caption for a in ref.items if a.kind == "anchor") != 1:
            continue
        if units == ["Date", "Month", "Year"]:
            results.update(_numbered_date_block(ref, out, x + 1))
            continue
        labels = [tuple(word_keys(c.text.partition(":")[0])) for c in out.cells]
        hits = [i for i, label in enumerate(labels) if label == caption]
        if len(hits) > 1 or (x and len(caption) == 1):
            # A second date in a different section requires the preceding
            # field to identify the right copy of the date caption.
            prev = tuple(word_keys(ref.items[x - 1].label)) if x else ()
            owners = [_next_cell(out, j) for j, label in enumerate(labels) if prev and label == prev]
            hits = [i for i in hits if owners == [i] and _next_cell(out, i) not in hits]
        # A standalone printed mask may lose a slash between adjacent
        # unit guides. Require both neighbouring captions and the source mask.
        if len(hits) == 1 and x and len(caption) == 1 and x + 4 < len(ref.items) and units == ["DD", "MM", "YYYY"]:
            here = hits[0]
            guide = _next_cell(out, here)
            end = _next_cell(out, guide) if guide >= 0 else -1
            next_caption = word_keys(ref.items[x + 4].label)
            if (
                end >= 0
                and out.cells[here].table < 0
                and out.cells[here].text.strip() == it.label
                and out.cells[end].words == next_caption
                and (
                    mask := re.fullmatch(
                        r"\s*(DD|\d{2})\s*/?\s*(MM|\d{2})\s*/?\s*(YYYY|\d{4})\s*", out.cells[guide].text
                    )
                )
                and sum(part.isdigit() for part in mask.groups()) <= 1
                and any(
                    re.sub(r"\s", "", line).endswith(it.label + "DD/MM/YYYY") for line in ref.page_text.splitlines()
                )
            ):
                # Joined guides like MM2025 are one token but only
                # their numeric segment belongs to a written answer.
                for j, part in enumerate(mask.groups(), 1):
                    ts = [t for t in _cell_tokens(out, guide) if out.toks[t].start <= mask.start(j) < out.toks[t].end]
                    results[x + j] = Reading(ts, part, token_fragment=True) if part.isdigit() else Reading([], "")
        if len(hits) == 1 and (parts := _partial_date(ref, out, hits[0], caption)):
            if _label_order(it.label) == "mdy":
                parts[0], parts[1] = parts[1], parts[0]
            results.update(enumerate(parts, x + 1))
    return results


def _dated_signatures(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Date after a signature belongs to that signer, including numbered members of a group."""
    fields: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind == "text"
            and it.table < 0
            and not it.location
            and not it.indexed_cell
            and (m := re.fullmatch(r"([A-Z]|\d+) Date \(([^()]+)\)(?: \((DD|MM|YYYY)\))?", it.path))
        ):
            role = m[2].lower().replace("’", "'")
            # Numbered date rules can abbreviate the preceding signature role.
            # Expand it only from the adjacent complete caption in the reference.
            if m[1].isdigit() and x and ref.items[x - 1].kind == "sig":
                full = ref.items[x - 1].label.lower().replace("’", "'").removeprefix("signature of ")
                if full.endswith(" " + role) and len(word_keys(role)) >= 2:
                    role = full
            fields.setdefault((m[1], role), []).append((x, m[3] or ""))
    results: dict[int, Reading | None] = {}
    if not fields:
        return results
    section = group = owner = ""
    numbers = "one two three four five six seven eight nine ten".split()
    piece = r"(\d+|\[_{2,}\])"
    for c in out.cells:
        text = c.text.strip()
        if text.startswith("**Signature of "):
            text = text.replace("**", "")
        if not text:
            continue
        if c.table >= 0 or text.startswith("#"):
            heading = re.match(r"#+ (?:Section ([A-Z])|(\d+))\b", text.replace("**", ""))
            section = (heading[1] or heading[2]) if heading else ""
            owner = group = ""
        elif m := re.fullmatch(
            r"Signature of (.+?)(?: years of age)?(?: \(if applicable\))?(?: (?:\[signature: [^\]]+\]|\[_{2,}\]))?",
            text,
        ):
            owner = m[1].lower().replace("’", "'")
            group = owner if " children " in owner else ""
        elif group and (m := re.fullmatch(r"Child (\w+) \[_{2,}\]", text)):
            ordinal = str(numbers.index(m[1]) + 1) if m[1] in numbers else m[1]
            owner = group.replace(" children ", f" child {ordinal} ")
        else:
            if (
                owner
                and section.isdigit()
                and (date := re.fullmatch(r"Date Day Month Year:\s*(\d{2}/\d{2}/\d{4}|\[_{2,}\])\s*", c.text))
            ):
                for x, unit in fields.get((section, owner), []):
                    if not unit:
                        results[x] = None if x in results else out.read(c, date.start(1))
            if owner and (m := re.fullmatch(rf"\s*Date DD {piece} / MM {piece} / YYYY {piece}\s*", c.text)):
                for x, unit in fields.get((section, owner), []):
                    ids = [("", "DD", "MM", "YYYY").index(unit)] if unit else [1, 2, 3]
                    tokens = [j for j in c.tokens if any(m.start(i) <= out.toks[j].start < m.end(i) for i in ids)]
                    results[x] = None if x in results else Reading(tokens, "/".join(m[i] for i in ids))
            if not text.startswith("Date "):
                group = ""
            owner = ""
    return results


def _blank_date_guides(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an explicit blank between a unique question and its printed digit guide."""
    readings: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or not re.search(r"(?: [A-Z]){8}$", it.label):
            continue
        keys = word_keys(it.label)
        title, guide = keys[:-8], keys[-8:]
        if len(title) < 3 or len(set(guide)) != 3 or guide != [guide[0]] * 2 + [guide[2]] * 2 + [guide[4]] * 4:
            continue
        ends = [
            i + len(title) - 1
            for i, t in enumerate(out.toks)
            if t.key == title[0] and [u.key for u in out.toks[i : i + len(title)]] == title
        ]
        if len(ends) != 1:
            continue
        ci = out.tcell[ends[0]]
        if out.cells[ci].last != ends[0] or out.cells[ci].table >= 0:
            continue
        j = next((k for k in range(ci + 1, len(out.cells)) if out.cells[k].table >= 0 or out.cells[k].text.strip()), -1)
        if j < 0:
            continue
        slot = out.cells[j]
        if slot.table >= 0:
            # One trailing blank column can pad both rows without
            # displacing any of the eight printed digit positions.
            grid = out.grids[slot.table]
            if len(grid) != 2 or len(grid[0]) not in (8, 9) or len(grid[0]) != len(grid[1]):
                continue
            if any(k < 0 or out.cells[k].merged for row in grid for k in row):
                continue
            if any(out.cells[k].text.strip() for k in grid[0] + grid[1][8:]):
                continue
            g = grid[1][-1]
            if any(out.cells[k].first != out.cells[k].last for k in grid[1][:8]):
                continue
            if [out.cells[k].words for k in grid[1][:8]] != [[key] for key in guide]:
                continue
        else:
            g = _next_cell(out, j)
            if g < 0 or out.cells[g].last - out.cells[g].first != 7 or out.cells[g].words != guide:
                continue
            boxes = out.toks[slot.first : slot.last + 1]
            if not (len(boxes) == 8 and all(t.box == 2 for t in boxes)) and not re.fullmatch(
                r"\[(?:(?:blank|empty) date(?: field)?|_{2,})\]", slot.text.strip(), re.I
            ):
                if slot.text.strip().startswith("["):
                    readings[x] = out.read(slot)
                continue
        following = _next_cell(out, g)
        if following < 0 or not re.fullmatch(r"[\s0-9./-]+", out.cells[following].text):
            readings[x] = Reading([], "")
    return readings


def _owner_dates(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read complete labelled dates below a shared caption and day/month/year mask."""
    groups: dict[tuple[str, ...], dict[tuple[str, ...], dict[str, list[int]]]] = {}
    for x, it in ref.caption_fields:
        if m := re.fullmatch(r"([^—]+) — ([^—]+) \((DD|MM|YYYY)\)", it.path):
            group = groups.setdefault(tuple(word_keys(m[1])), {})
            group.setdefault(tuple(word_keys(m[2])), {}).setdefault(m[3], []).append(x)
    result: dict[int, Reading | None] = {}
    for heading, owners in groups.items():
        if not heading or len(owners) < 2:
            continue
        mask = (*heading, "dd", "mm", "yyyy")
        for i, c in out.lines:
            if tuple(c.words[-len(mask) :]) != mask:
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


def _paired_date_endpoints(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Printed Y M D suffixes can be shared by two endpoints on one line."""
    groups: dict[str, list[tuple[str, str, int]]] = {}
    for x, it in ref.unpositioned:
        if it.kind != "text" or it.ctx:
            continue
        if m := re.fullmatch(r"(\S+) (\S+) (\S+)", it.label):
            if _date_unit(m[3]):
                groups.setdefault(m[1], []).append((m[2], m[3], x))

    result: dict[int, Reading | None] = {}
    for title, parts in groups.items():
        if [_date_unit(u) for _, u, _ in parts] != ["y", "m", "d"] * 2:
            continue
        start, end = parts[0][0], parts[3][0]
        if start == end or [owner for owner, _, _ in parts] != [start] * 3 + [end] * 3:
            continue
        pattern = re.escape(title) + r"[:：]\s*(?:" + re.escape(start) + r")?\s*"
        for j, (_, unit, _) in enumerate(parts):
            if j == 3:
                pattern += re.escape(end) + r"\s*"
            pattern += r"(\[_{2,}\]|\d{1,4})\s*" + re.escape(unit) + r"\s*"
        for c in out.cells:
            if c.table >= 0 or not (slot := re.fullmatch(pattern, c.text)):
                continue
            for i, (_, _, x) in enumerate(parts, 1):
                ts = [j for j in c.tokens if out.toks[j].start == slot.start(i)]
                result[x] = Reading(ts, slot[i]) if x not in result else None
    return result


def _anchored_years(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered bilingual date can put the year before or after its unit."""
    result: dict[int, Reading | None] = {}
    for x, loc in ref.positioned_fields:
        it = ref.items[x]
        if not loc.number or not loc.anchor or _date_unit(it.label) != "y":
            continue
        anchor, title, units = map(word_keys, (loc.anchor, it.ctx, it.label))
        if len(anchor) < 3 or anchor[0] != loc.number or title[: len(anchor)] != anchor:
            continue
        keys = [t.key for t in out.toks]
        result[x] = None
        starts = [i for i, k in enumerate(keys) if k == loc.number and keys[i : i + len(anchor)] == anchor]
        if len(starts) != 1:
            continue
        i = starts[0]
        pos = i + (len(title) if keys[i : i + len(title)] == title else len(anchor))
        a = pos
        while a < len(keys) and keys[a] in units:
            a += 1
        if a >= len(keys):
            continue
        end = a + (4 if len(keys[a]) == 1 else 1)
        if end > len(keys):
            continue
        value = "".join(keys[a:end])
        if not re.fullmatch(r"\d{4}", value) or out.tcell[a] != out.tcell[end - 1]:
            continue
        owner, cell = out.cells[out.tcell[i]], out.cells[out.tcell[a]]
        if (owner.table, owner.row) != (cell.table, cell.row) or cell.line - owner.line > 3:
            continue
        if a == pos and not any(k in units for k in keys[end : end + 1]):
            if not re.match(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d)", cell.text[out.toks[a].start :]):
                continue
        if _BLANK_MARK.search(cell.text[: out.toks[a].start]) or any(
            _BLANK_MARK.search(c.text) for c in out.cells[out.tcell[i] : out.tcell[a]]
        ):
            continue
        # A second year in a translated caption or a component line must agree.
        tail = end
        while tail < len(keys) and (_date_unit(keys[tail]) or keys[tail].isdigit()):
            tail += 1
        translation = title[len(anchor) :]
        if translation and keys[tail : tail + len(translation)] == translation:
            tail += len(translation) + 3
        if any(k != value and re.fullmatch(r"\d{4}", k) for k in keys[end:tail]):
            continue
        result[x] = Reading(list(range(a, end)), value)
    return result


def _detached_signatures(out: Out, words: list[str], code: str, label: str) -> dict[int, list[int]] | None:
    """A detached signature on a unique strip may include its own caption or margin code."""
    name = label.partition(" ")[2]
    labels = (word_keys(name), word_keys(re.sub(r"\(\w+\)$", "", name)))
    marker = r"\[(?:signed|signature:\s*[^\]]*[^\W_][^\]]*)\]"
    detached: dict[int, list[int]] = {}
    for c in out.cells:
        if c.first > c.last:
            continue
        key, _, body = c.text.partition(":")
        cue = word_keys(key)
        if re.fullmatch(rf"\s*(?:{code}\s+)?{marker}\s*", c.text, re.I):
            first = c.first + int(words[c.first] == code)
        elif (cue[1:] if cue[:1] == [code] else cue) in labels:
            # A second date on this line could also contradict the date slot.
            if any(ch.isdigit() for ch in body):
                return None
            if body.strip().casefold() in {"not signed", "no signature", "nicht unterschrieben"}:
                continue
            parts = body.split()
            signed = len(parts) == 2 and all(w.isalpha() and w[0].isupper() for w in parts)
            if not signed and not re.fullmatch(marker, body.strip(), re.I):
                continue
            first = c.first + len(cue)
        else:
            continue
        begin = c.first
        if begin and words[begin - 1] == code and out.cells[out.tcell[begin - 1]].first == begin - 1:
            begin -= 1
        if first <= c.last:
            detached[begin] = list(range(first, c.last + 1))
    return detached


def _joint_signature_strips(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A blank numbered strip has a date, a signature and one shared signing instruction."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items[:-1]):
        loc = it.location
        sig = ref.items[x + 1]
        if (
            it.kind != "text"
            or not loc
            or not loc.shared_signature
            or not loc.until
            or sig.kind != "sig"
            or it.value
            or sig.state
        ):
            continue
        left, right, stop = word_keys(it.label), word_keys(sig.label), word_keys(loc.until)
        if len(left) < 2 or len(right) < 2 or not _isdigits(left[0]) or left[0] != right[0] or len(stop) < 4:
            continue
        code = left[0]
        title = left[1:] + right[1:]
        paper = word_keys(ref.page_text)
        printed = [code, *title, *stop]
        owners = [i for i, w in enumerate(paper) if w == code and paper[i : i + len(printed)] == printed]
        words = [t.key for t in out.toks]
        hits = [i for i, w in enumerate(words) if w == title[0] and words[i : i + len(title)] == title]
        if not hits or len(owners) != 1:
            continue
        result[x] = result[x + 1] = None
        if len(hits) != 1:
            continue
        start = hits[0]
        after = start + len(title)
        # Either the printed instruction or the next numbered field
        # can close the entry. Require the actual prompt after a number.
        following = word_keys(ref.items[x + 2].label)[:4] if x + 2 < len(ref.items) else []
        if not following or not _isdigits(following[0]):
            following = []
        ends = [j for j in range(after, min(after + 15, len(words))) if words[j : j + len(stop)] == stop]
        head = owners[0]
        tail = head + len(printed)
        before = [j for j in range(max(0, start - 12), start) if words[j] == code]
        detached = (
            _detached_signatures(out, words, code, sig.label) if sum(t.kind == "sig" for t in ref.items) == 1 else {}
        )
        if detached is None:
            continue
        row = before[-1] if before else start
        if any(
            c.first != row
            and c.first not in detached
            and c.first <= c.last
            and words[c.first] == code
            and (c.last > c.first or words[c.first + 1 : c.first + 2] in (left[1:2], right[1:2]))
            for c in out.cells
        ):
            continue
        if not before and start and (not head or words[start - 1] != paper[head - 1]):
            continue
        if not ends and len(following) == 4 and before:
            ends = [j for j in range(after, min(after + 15, len(words))) if words[j : j + 4] == following]
        elif len(ends) == 1:
            end = ends[0] + len(stop)
            if (
                end < len(words)
                and not (end in detached and detached[end][-1] == len(words) - 1)
                and words[end : end + 1] != following[:1]
                and words[end : end + 2] != paper[tail : tail + 2]
            ):
                continue
        if len(ends) != 1:
            continue
        # A response above the caption can carry its own signature key.
        tokens = list(range(after, ends[0]))
        if before and before[-1] + 1 < start:
            leading = list(range(before[-1] + 1, start))
            if words[leading[0]] == right[1] and ":" in out.cells[out.tcell[leading[0]]].text:
                leading = leading[1:]
            if tokens and leading:
                continue
            tokens = leading or tokens
        # A leading calendar date belongs to the first prompt. Signatures
        # are presence-only, even for joint filers with two signed names.
        size = 0
        if tokens and words[tokens[0]].isdigit():
            size = 3 if len(tokens) >= 3 and all(words[t].isdigit() for t in tokens[:3]) else 1
        signed = tokens[size:]
        if not signed and detached:
            signed = next(iter(detached.values()))
        for y, span in ((x, tokens[:size]), (x + 1, signed)):
            result[y] = Reading(span, _span_text(out, span))
    return result


def _signed_declarations(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A signed name may be inline between a complete declaration and the printed signature label."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "sig" or it.ctx or it.location or not ref.page_text or len(word_keys(it.label)) < 3:
            continue
        printed = [line for line in ref.page_text.splitlines() if line.endswith(it.label)]
        if len(printed) != 1:
            continue
        prefix = printed[0].removesuffix(it.label).rstrip(". :")
        if not prefix or not any(q.kind == "text" and q.label == prefix for q in ref.items):
            continue
        cells = [c for c in out.cells if it.label in c.text]
        if len(cells) != 1 or cells[0].table >= 0:
            continue
        c = cells[0]
        pattern = (
            r"(.{24,}\.)\s+([A-Z][a-z]+(?: [A-Z][a-z]+){1,3}) "
            + re.escape(it.label + " " + prefix)
            # The separately captioned date can be incomplete or blank.
            + r":?(?: (?:\d{1,4}(?:[-/]\d{0,2}(?:[-/]\d{0,4})?)?|\[_{2,}\]))? *"
        )
        if m := re.fullmatch(pattern, c.text):
            if re.search(r"\b(?:Not|No|Missing|Signature|Unsigned|Blank)\b", m[2]):
                continue
            # Require an independent verbatim transcription of the name.
            context = word_keys(m[1]) + word_keys(printed[0])
            if " ".join(context) in " ".join(word_keys(ref.page_text)) and any(
                other is not c and f'"{m[2]}"' in other.text for other in out.cells
            ):
                result[x] = out.read(c, *m.span(2))
    return result


def _signature_conflicts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Reject contradictory explicit answers to a single signature prompt."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "sig" or not it.ctx or sum(t.label == it.label for t in ref.items) != 1:
            continue
        answers = set()
        for c in out.cells:
            if c.table < 0 and (m := re.fullmatch(r"([^:：]+)[:：]\**\s*(.+)", c.text.strip())):
                if word_keys(m[1]) == word_keys(it.label):
                    answers.add(bool(word_keys(m[2])))
        if len(answers) > 1:
            results[x] = None
    return results


def _single_dated_row(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered one-record section may split the middle column into date units."""
    fields: dict[str, dict[int, str]] = {}
    for x, it in ref.caption_fields:
        if m := re.fullmatch(r"(\d+\.\d+) (.+)", it.path):
            fields.setdefault(m[1], {})[x] = m[2]
    result: dict[int, Reading | None] = {}
    for section, group in fields.items():
        if len(group) != 5:
            continue
        first, day, month, year, last = group.values()
        name = re.fullmatch(r"([^—]+) — ([^—]+) \(([^()]+ 1)\)", first)
        stamp = re.fullmatch(r"([^—]+) — ([^—]+) — Date", day)
        if not name or not stamp or name[3].casefold() != stamp[1].casefold():
            continue
        owner = stamp[1] + " — "
        prefix = owner + stamp[2] + " — "
        if (
            month not in {prefix + "Month", prefix + "Month (MM)"}
            or year not in {prefix + "Year", prefix + "Year (YYYY)"}
            or not last.startswith(owner)
        ):
            continue
        lines = [i for i, c in enumerate(out.cells) if c.text.strip()]
        title = word_keys(name[1])
        heads = [
            j
            for j, i in enumerate(lines)
            if out.cells[i].table < 0
            and re.match(rf"[ #*-]*{re.escape(section)}\s", out.cells[i].text)
            and title
            and out.cells[i].words[-len(title) :] == title
        ]
        if len(heads) > 1:
            result.update(dict.fromkeys(group))
        if len(heads) != 1:
            continue
        start = heads[0]
        following = lines[start + 1 : start + 13]
        if len(following) != 12 or not re.match(r"[ #*-]*\d+\.\d+\s", out.cells[following[-1]].text):
            continue
        headers = [name[2], stamp[2], last[len(owner) :], "Date", "Month", "Year"]
        actual = [out.cells[ci].words for ci in following[:6]]
        if actual != [word_keys(h) for h in headers]:
            if actual[0] == word_keys(headers[0]) and actual[2] == word_keys(headers[2]):
                result.update(dict.fromkeys(list(group)[1:4]))
            continue
        cells = following[6:11]
        table = out.cells[following[0]].table
        if table >= 0:
            grid = out.grids[table]
            if len(grid) != 3 or any(len(row) != 5 or -1 in row for row in grid):
                continue
            top, units, body = grid
            if (
                following[:6] != [top[0], top[1], top[4], *units[1:4]]
                or any(not out.cells[i].colspanned for i in top[2:4])
                or any(not out.cells[i].rowspanned for i in (units[0], units[4]))
                or body != cells
                or not out.independent(following[3:11])
            ):
                continue
        elif any(out.cells[i].table >= 0 for i in following):
            continue
        if not all(out.cells[i].text.strip().isdecimal() for i in cells[1:4]):
            continue
        for x, i in zip(group, cells, strict=True):
            result[x] = out.read(out.cells[i])
    return result


def _date_bands(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Associate three date units with their own printed heading and column span."""
    dates: dict[tuple[str, ...], list[tuple[int, str]]] = {}
    for x, it in ref.caption_fields:
        heading, _, unit = it.path.rpartition(" — ")
        if re.match(r"\d+\.\d+ ", heading) and unit in {"Date", "Month", "Year", "Year (YYYY)"}:
            dates.setdefault(tuple(word_keys(heading)), []).append((x, unit.split()[0].lower()))
    dates = {key: parts for key, parts in dates.items() if [p[1] for p in parts] == ["date", "month", "year"]}
    if not dates:
        return {}
    result: dict[int, Reading | None] = {}
    keys = [tok.key for tok in out.toks]
    text = " " + " ".join(keys) + " "
    for grid in out.grids:
        if len(grid) != 2 or not grid[0] or len(grid[0]) != len(grid[1]) or len(grid[0]) % 3 or -1 in grid[0] + grid[1]:
            continue
        first = out.cells[grid[0][0]].first
        if not first or out.cells[out.tcell[first - 1]].table >= 0:
            continue
        prefix = tuple(out.cells[out.tcell[first - 1]].words)
        for col in range(0, len(grid[0]), 3):
            title = grid[0][col : col + 3]
            slots = grid[1][col : col + 3]
            if (
                [out.cells[ci].colspanned for ci in title] != [False, True, True]
                or any(out.cells[ci].rowspanned for ci in title)
                or not out.independent(slots)
            ):
                continue
            owner = tuple(out.cells[title[0]].words)
            parts = dates.get(prefix + owner)
            if not parts or len(owner) < 3 or text.count(" " + " ".join(owner) + " ") != 1:
                continue
            for (x, unit), ci in zip(parts, slots, strict=True):
                c = out.cells[ci]
                match = re.fullmatch(rf"{unit}\s*:?\s*(\d{{0,4}}|\[_{{2,}}\])", c.text.strip(), re.I)
                result[x] = None
                if match:
                    value = match[1] if match[1].isdigit() else ""
                    result[x] = Reading(
                        [c.last] if value else [], value, token_fragment=bool(value and c.first == c.last)
                    )
    # In a line-by-line transcription the complete date caption must
    # be immediately followed by three explicit unit and answer pairs.
    for caption, parts in dates.items():
        hits = [j for j, k in enumerate(keys) if k == caption[0] and tuple(keys[j : j + len(caption)]) == caption]
        if len(hits) != 1:
            continue
        first = hits[0]
        start = first + len(caption)
        if start >= len(keys) or out.cells[out.tcell[first]].table >= 0:
            continue
        # A flattened series of headings ending in an unlabelled owner
        # and a single date gives no evidence for assigning its column.
        line = out.cells[out.tcell[first]]
        prefix = tuple(keys[first : line.last + 1])
        j = out.tcell[start]
        related = dates.get(prefix + tuple(out.cells[j].words))
        if related and related != parts and line.first == first and out.cells[j].table < 0:
            following = _next_cell(out, j)
            if following < 0 or len(out.cells[following].words) < 3:
                continue
            pos = out.cells[following].last + 1
            if (
                pos + 6 < len(keys)
                and keys[pos : pos + 6 : 2] == ["date", "month", "year"]
                and all(k.isdigit() for k in keys[pos + 1 : pos + 6 : 2])
                and re.match(r"[ #*-]*\d+\.\d+\s", out.cells[out.tcell[pos + 6]].text)
            ):
                result.update(dict.fromkeys(x for x, _ in parts + related))
            continue
        if keys[start : start + 6 : 2] != ["date", "month", "year"] or start + 6 > len(keys):
            continue
        run = range(start, start + 6)
        if not all(
            out.cells[out.tcell[j]].first == j == out.cells[out.tcell[j]].last and out.cells[out.tcell[j]].table < 0
            for j in run
        ):
            continue
        digits = list(run)[1::2]
        if start + 7 < len(keys) and keys[start + 6] == "date" and keys[start + 7].isdigit():
            continue
        if all(out.cells[out.tcell[t]].text.strip().isdigit() for t in digits) and not _following_fragment(
            out, out.tcell[digits[-1]]
        ):
            for (x, _), t in zip(parts, digits, strict=True):
                result[x] = Reading([t], keys[t])
    return result


def _repeated_date_grids(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind three date boxes to the distinct labelled record immediately above them."""
    groups: dict[tuple[str, str], dict[int, list[int]]] = {}
    for x, it in ref.caption_fields:
        if " — " not in it.label:
            continue
        title, unit = it.label.rsplit(" — ", 1)
        if _date_unit(unit) and (name := re.fullmatch(r"(.+) ([1-9]\d*)", it.ctx)):
            groups.setdefault((name[1], title), {}).setdefault(int(name[2]), []).append(x)
    results: dict[int, Reading | None] = {}
    for (_, title), owners in groups.items():
        if len(owners) < 2 or list(owners) != list(range(1, len(owners) + 1)):
            continue
        # Each owner follows a different, fully printed field caption.
        # The filled value below that caption and the date share a column.
        records = {}
        for xs in owners.values():
            if [_date_unit(ref.items[x].label.split(" — ")[-1]) for x in xs] != ["d", "m", "y"]:
                continue
            j = xs[0] - 2
            if j < 0 or ref.items[j + 1].kind != "anchor" or ref.items[j].kind != "text" or ref.items[j].ctx:
                continue
            records[tuple(word_keys(ref.items[j].label))] = (j, xs)
        if len(records) != len(owners):
            continue
        # A complete date may be placed on the line directly below a
        # named owner instead. Every owner needs one distinct heading.
        cells = [c for c in out.cells if c.text.strip()]
        captions = [i for i, c in enumerate(cells) if word_keys(c.text.partition(":")[0]) == word_keys(title)]
        if len(captions) != len(records):
            continue
        inline: dict[int, Reading] = {}
        for pos in captions:
            prev, c = cells[pos - 1], cells[pos]
            owner, _, value = prev.text.partition(":")
            record = records.get(tuple(word_keys(owner)))
            if not pos or not record or not value.strip() or prev.table != c.table or prev.col != c.col:
                break
            if c.table >= 0 and prev.row + 1 != c.row:
                break
            match = re.fullmatch(
                r"\s*(\d{2})\s*/\s*(\d{2})\s*/\s*(\d{4})(?:\s*\(Day / Month / Year\))?\s*",
                c.text.partition(":")[2],
                re.I,
            )
            if not match:
                break
            for n, x in enumerate(record[1], 1):
                start = c.text.index(":") + 1 + match.start(n)
                ts = [t for t in c.tokens if out.toks[t].start == start]
                inline[x] = Reading(ts, match[n])
        if len(inline) == 3 * len(records):
            results.update(inline)
            continue
        hits = [
            (grid, i, col)
            for grid in out.grids
            for i, row in enumerate(grid)
            for col, ci in enumerate(row)
            if ci >= 0 and out.cells[ci].words == word_keys(title)
        ]
        if len(hits) != len(owners):
            continue
        for grid, i, col in hits:
            if i == col == 0 and len(grid) == 3 and all(len(row) == 3 for row in grid):
                # The record heading and its answer may occupy a separate
                # single-column table immediately before the date grid.
                tid = out.cells[grid[0][0]].table
                prev_grid = out.grids[tid - 1] if tid else []
                if (
                    len(prev_grid) == 2
                    and all(len(row) == 1 and -1 not in row for row in prev_grid)
                    and not any(c.text.strip() for c in out.cells[prev_grid[-1][0] + 1 : grid[0][0]])
                    and -1 not in grid[1]
                    and [len("".join(out.cells[ci].words)) for ci in grid[1]] == [2, 2, 4]
                ):
                    grid = prev_grid + grid
                    i = 2
            if i < 2 or i + 1 >= len(grid) or any(-1 in row or len(row) <= col for row in grid[i - 2 : i + 3]):
                continue
            record = records.get(tuple(out.cells[grid[i - 2][col]].words))
            if not record:
                continue
            j, xs = record
            end = next(
                (k for k in range(col + 1, len(grid[i])) if out.cells[grid[i][k]].words),
                max(len(r) for r in grid[i : i + 3]),
            )
            if any(out.cells[ci].words for row in grid[i - 2 : i] for ci in row[col + 1 : end]):
                continue
            # The unit legend is either in the answer row or beneath it.
            unit_cells = grid[i + 1][col:end]
            if not any(_date_unit(k) for ci in unit_cells for k in out.cells[ci].words) and i + 2 < len(grid):
                unit_cells += grid[i + 2][col:end]
            if any(
                re.search(r"[+−-]", out.cells[ci].text) or _BLANK_MARK.search(out.cells[ci].text) for ci in unit_cells
            ):
                continue
            ts = [t for ci in unit_cells for t in range(out.cells[ci].first, out.cells[ci].last + 1)]
            if [_date_unit(out.toks[t].key) for t in ts[-3:]] != ["d", "m", "y"]:
                continue
            ds = ts[:-3]
            widths = [len(out.toks[t].key) for t in ds]
            if widths not in ([2, 2, 4], [1] * 8) or not all(out.toks[t].key.isdigit() for t in ds):
                continue
            edges = [0, 1, 2, 3] if len(ds) == 3 else [0, 2, 4, 8]
            results[j] = out.read(out.cells[grid[i - 1][col]], 0) if j not in results else None
            for pos, x in enumerate(xs):
                part = ds[edges[pos] : edges[pos + 1]]
                results[x] = Reading(part, "".join(out.toks[t].key for t in part)) if x not in results else None
    return results


def month_year_answers(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind month and year independently under an exact shared month/year prompt."""
    result: dict[int, Reading | None] = {}

    def compact(text: str) -> str:
        # Footnote digits may be superscript or circled and touch the preceding word.
        return "".join(str(unicodedata.digit(c, c)) for c in "".join(word_keys(text)))

    for x, month in enumerate(ref.items[:-1]):
        if month.kind != "text" or "/" not in month.ctx or _date_unit(month.label) != "m":
            continue
        year = ref.items[x + 1]
        if year.ctx != month.ctx or year.kind != "text" or _date_unit(year.label) != "y":
            continue
        if any(it.location or it.indexed_cell or it.table >= 0 for it in (month, year)):
            continue
        if sum(it.ctx == month.ctx for it in ref.items) != 2:
            continue
        words = word_keys(month.ctx)
        if len(words) < 3 or [_date_unit(w) for w in words[:2]] != ["m", "y"]:
            continue
        owner = compact(month.ctx)
        masked = any(compact(line) == owner + "xxmmyyyy" for line in ref.page_text.splitlines())
        hits = []
        captions = 0
        for i, c in enumerate(out.cells):
            label, sep, answer = c.text.partition(":")
            if "/" not in label:
                continue
            key = compact(label)
            if key.startswith(owner.rstrip("0123456789")):
                captions += 1
            if key != owner or any(t.box and t.start < len(label) for t in out.toks[c.first : c.last + 1]):
                continue
            if c.table >= 0:
                row = out.grids[c.table][c.row]
                if c.col or len(row) != 2 or not out.independent(row) or answer.strip():
                    continue
                cell, start = out.cells[row[1]], 0
            elif sep:
                cell, start = c, len(label) + 1
            else:
                continue
            tail = cell.text[start:]
            date = re.fullmatch(r"\s*(\d{1,2})\s*/\s*(\d{4})\s*", tail)
            if masked and not date:
                # Accept the source's two crossed boxes with either bare
                # digits or every MMYYYY guide letter in its printed position.
                mask = r"\s*(?:X\s*X|☒\s*☒)\s+"
                date = re.fullmatch(mask + r"(\d\s*\d)\s+(\d\s*\d\s*\d\s*\d)\s*", tail, re.I)
                if not date:
                    date = re.fullmatch(mask + r"((?:m\s*\d\s*){2})((?:y\s*\d\s*){4})", tail, re.I)
            hits.append((i, cell, start, date))
        if not any(date for _, _, _, date in hits):
            continue
        result[x] = result[x + 1] = None
        i, cell, start, date = hits[0]
        if captions != 1 or len(hits) != 1 or not date or _following_fragment(out, i):
            continue
        nxt = _next_cell(out, i)
        if nxt >= 0:
            tail = out.cells[nxt].text.strip(" *")
            if re.match(r"(?:X\s*X|☒\s*☒)\s*", tail, re.I) or _date_unit(tail.partition(":")[0]) in {"m", "y"}:
                continue
        for k in (1, 2):
            ts = [j for j in cell.tokens if date.start(k) <= out.toks[j].start - start < date.end(k)]
            result[x + k - 1] = Reading(ts, re.sub(r"\D", "", date[k]), token_fragment=True)
    return result


# Units identify the answers regardless of their position or the order in
# which the rules were recorded. A bare mask (DD MM YYYY) has no entries.
_UNIT_NAMES = "|".join([k for k in DATE_UNITS if len(k) > 1] + ["date"])
_DATE_ENTRY = re.compile(rf"\b({_UNIT_NAMES})\s*:?\s+(\[_{{2,}}\]|\d(?:[ \t]?\d)*)", re.I)
_DATE_PART_LABEL = re.compile(r"(.+?)(?: — (?:(?:Date|Month|Year) \()?|: | \()([A-Z]{2,4})\)?")


def _date_entries(out: Out, start: int) -> tuple[str, dict[str, Reading], int] | None:
    """A complete sequence of labelled date entries can span up to three lines."""
    caption = ""
    parts: dict[str, Reading] = {}
    i = start
    for _ in range(3):
        c = out.cells[i]
        if c.table >= 0:
            return None
        pos = 0
        for match in _DATE_ENTRY.finditer(c.text):
            unit = "d" if match[1].casefold() == "date" else _date_unit(match[1])
            if not unit:
                return None
            before = c.text[pos : match.start()]
            if not parts:
                caption = before.strip(" *:\t")
                if _BLANK_MARK.search(caption):
                    return None
            elif before.strip(" /\t"):
                return None
            if unit in parts:
                return None
            pos = match.end()
            end = None if len(parts) == 2 and c.text[pos:].strip(" /\t") else pos
            parts[unit] = out.read(c, match.start(2), end)
        # Keep a suffix in the last unit. A blank cannot hide a typed correction.
        if len(parts) == 3:
            return caption, parts, i
        if not pos or c.text[pos:].strip(" /\t"):
            break
        i = _next_cell(out, i)
        if i < 0:
            break
    # Two positions on the caption line leave the third unreported.
    # Detached components can belong to a separate date mask.
    return (caption, {}, start) if caption and len(parts) == 2 else None


def _unit_date_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind the same date to one field or to its individually labelled components."""
    if not any(c.table < 0 and _DATE_ENTRY.search(c.text) for c in out.cells):
        return {}
    fields: dict[tuple[str, ...], dict[str, list[int]]] = {}
    for x, it in ref.caption_fields:
        name, unit = it.label, ""
        if match := _DATE_PART_LABEL.fullmatch(it.path):
            name, unit = match[1], _date_unit(match[2])
            if not unit:
                continue
        elif it.ctx:
            continue
        if key := tuple(word_keys(name)):
            fields.setdefault(key, {}).setdefault(unit, []).append(x)
    if not fields:
        return {}
    result: dict[int, Reading | None] = {}
    groups: dict[tuple[str, ...], list[dict[str, Reading]]] = {}
    section = ""
    previous: tuple[str, ...] = ()
    end = -1
    for i, c in enumerate(out.cells):
        if i <= end or not c.text.strip():
            continue
        if c.table >= 0 or c.text.startswith("#"):
            section = ""
        elif heading := re.match(r"(\d+)\.\s+", c.text):
            section = heading[1]
        prior, previous = previous, ()
        if not (entry := _date_entries(out, i)):
            continue
        caption, parts, end = entry
        if not caption:
            parent = next((p for p in reversed(out.cells[:i]) if p.text.strip() or p.table >= 0), None)
            if not parent or parent.table >= 0 or _BLANK_MARK.search(parent.text):
                continue
            caption = parent.text
        key = tuple(word_keys(caption))
        # Prefer the scoped component labels to a bare prompt. Some
        # forms abbreviate a long prompt on the month and year boxes.
        if (section, *key) in fields:
            key = section, *key
        elif prior and key not in fields:
            key += prior
        if section and len(key) >= 8 and (key not in fields or "" in fields[key]):
            scoped = []
            for group_name, units in fields.items():
                if len(group_name) < 9 or group_name[0] != section or "" in units:
                    continue
                words = iter(key)
                if all(k in words for k in group_name[1:]):
                    scoped.append(group_name)
            if len(scoped) == 1:
                key = scoped[0]
        if key not in fields:
            continue
        owners = fields[key]
        if len(owners.get("", [])) == 1:
            [x] = owners[""]
            prefix = ref.items[x].printed_value_prefix
            if prefix:
                if "".join(parts) == "dmy" and prefix == parts["d"].text:
                    result[x] = (
                        Reading(parts["m"].toks + parts["y"].toks, parts["m"].text + parts["y"].text)
                        if x not in result
                        else None
                    )
                continue
            values = [rd.text for rd in parts.values()]
            tokens = [j for rd in parts.values() for j in rd.toks]
            order = "".join(parts)
            after = _next_cell(out, end)
            conflict = after >= 0 and _date_unit(out.cells[after].text.partition(":")[0])
            if x in result or conflict or _following_fragment(out, end) or order not in DATE_ORDERS:
                result[x] = None
            elif not tokens:
                result[x] = Reading([], "")
            else:
                result[x] = Reading(tokens, "/".join("".join(v.split()) for v in values), date_order=order)
        else:
            previous = key
            groups.setdefault(key, []).append(parts)
    for key, entries in groups.items():
        for unit, xs in fields[key].items():
            if len(entries) < len(xs):
                continue
            if len(entries) > len(xs):
                result.update(dict.fromkeys(xs))
                continue
            for x, components in zip(xs, entries, strict=True):
                result[x] = components.get(unit)
    return result


DATES_READERS = (
    _blank_date_guides,
    _owner_dates,
    _ordinal_date_blocks,
    _footnoted_signatures,
    _captioned_date_parts,
    _inline_date_range,
    _dotted_date_ranges,
    _period_readings,
    _signature_panels,
    _signed_lines,
    _inline_date_readings,
    _signature_date_readings,
    _dated_signatures,
    _unit_date_readings,
    _single_dated_row,
    _date_bands,
    _repeated_date_grids,
    _paired_date_endpoints,
    _joint_signature_strips,
    _signed_declarations,
    _signature_conflicts,
    _anchored_years,
)
