"""Date components, date ranges and signatures under printed headings.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .forms_v2 import (
    _BLANK_MARK,
    CHECKED_CHARS,
    Out,
    Reading,
    Reference,
    _cell_keys,
    _cell_tokens,
    _date_unit,
    _isdigits,
    _label_order,
    _line_reading,
    _merged_cell,
    _next_cell,
    _rule_path,
    _span_text,
    word_keys,
)
from .forms_v2_fields import _explicit_slot, _following_fragment, _partial_date


def _ordinal_date_blocks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read '2.1 (2) Start (DD MM YYYY)' in repeated blocks without printed ordinals."""
    groups: dict[str, dict[int, dict[str, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or it.location or it.indexed_cell:
            continue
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
                hits[target] = _line_reading(out, c, match.start(1))
            else:
                starts = {match.start(k) for k in (1, 2, 3)}
                tokens = [j for j in range(c.first, c.last + 1) if out.toks[j].start in starts]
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
                result[y] = _line_reading(out, line, line.text.index(field)) if y not in result else None
    return result


def _date_labels_below(out: Out, prompt: list[str], units: list[str]) -> list[int]:
    """Read three values over matching unit captions, preserving the printed order."""
    titles = [(i, c) for i, c in enumerate(out.cells) if _cell_keys(out, i)[: len(prompt)] == prompt]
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
    if len(row) < 4 or len(row) != len(below) or any(t < 0 or _merged_cell(out, t) for t in row + below):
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
        for i, c in enumerate(out.cells):
            if c.table >= 0 or c.last - c.first + 1 != len(title) + 3 or _cell_keys(out, i)[:-3] != title:
                continue
            if not re.search(r":\s*(?:\d{2}\s+\d{2}\s+\d{4}|\d{4}\s+\d{2}\s+\d{2})\s*$", c.text):
                continue
            heads = [
                j for j in range(max(0, i - 24), i) if out.cells[j].table < 0 and _cell_keys(out, j) == word_keys(owner)
            ]
            if len(heads) != 1 or any(line.text.startswith("#") for line in out.cells[heads[0] + 1 : i]):
                continue
            for x, t in zip(xs, range(c.last - 2, c.last + 1), strict=True):
                results[x] = Reading([t], out.toks[t].key) if x not in results else None
    return results


def _labelled_date_range(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A two-ended range can repeat explicit date units after each endpoint label."""
    if not any(t.key == "day" for t in out.toks):
        return {}
    result: dict[int, Reading | None] = {}
    part = r"(\w+)\s+day\s+(\d{1,2})\s+month\s+(\d{1,2})\s+year\s+(\d{4})"
    for x, it in enumerate(ref.items[:-1]):
        nxt = ref.items[x + 1]
        if not it.ctx or it.ctx != nxt.ctx or it.label == nxt.label:
            continue
        if any(f.kind != "text" or f.table >= 0 or f.location or not f.label.isalpha() for f in (it, nxt)):
            continue
        title = word_keys(it.ctx)
        if len(title) < 2:
            continue
        heads = [i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i) == title]
        if len(heads) != 1 or (i := _next_cell(out, heads[0])) < 0:
            continue
        c = out.cells[i]
        m = re.fullmatch(rf"\s*(?:date\s+)?{part}\s+{part}\s*", c.text, re.I)
        if not m or [m[1].casefold(), m[5].casefold()] != [it.label.casefold(), nxt.label.casefold()]:
            continue
        j = _next_cell(out, i)
        if j >= 0 and _cell_keys(out, j)[:2] == _cell_keys(out, i)[:2]:
            result[x] = result[x + 1] = None
            continue
        for field, start in ((x, 2), (x + 1, 6)):
            tokens = [
                k
                for k in _cell_tokens(out, i)
                if m.start(start) <= out.toks[k].start < m.end(start + 2) and out.toks[k].key.isdecimal()
            ]
            result[field] = Reading(tokens, "/".join(m.group(start, start + 1, start + 2)), date_order="dmy")
    return result


def _inline_date_range(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two one-word labels can delimit a date range on a single line."""
    names: dict[str, list[int]] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind == "text"
            and not it.ctx
            and it.table < 0
            and not it.location
            and not it.indexed_cell
            and it.label.isalpha()
        ):
            names.setdefault(it.label.casefold(), []).append(x)
    if len(names) < 2:
        return {}
    result: dict[int, Reading | None] = {}
    part = r"(\w+)\s+(\d{4}/\d{2}/\d{2})"
    coded = r"(\w+)\s+(\d+\.\d+)\s+(\d{2}\s*/\s*\d{2}\s*/\s*\d{4})"
    seen: Counter[tuple[str, str]] | None = None
    for c in out.cells:
        if c.table >= 0:
            continue
        m = re.fullmatch(rf"(?:\d+\s+)?{part}\s+{part}", c.text)
        if not m:
            m = re.fullmatch(rf"{coded}\s+{coded}", c.text)
            if not m:
                continue
        half = len(m.groups()) // 2
        left, right = names.get(m[1].casefold(), []), names.get(m[half + 1].casefold(), [])
        if len(left) == len(right) == 1 and right[0] == left[0] + 1:
            for x, j in ((left[0], half), (right[0], 2 * half)):
                if half == 3:
                    # Each endpoint carries its own printed field number.
                    if m[j - 1] != ref.items[x].printed_value_prefix:
                        continue
                    if seen is None:
                        seen = Counter(
                            (q[1].casefold(), q[2])
                            for line in out.cells
                            for q in re.finditer(r"\b(\w+)\s+(\d+\.\d+)\b", line.text)
                        )
                    if seen[ref.items[x].label.casefold(), m[j - 1]] != 1:
                        result[x] = None
                        continue
                ts = [t for t in range(c.first, c.last + 1) if m.start(j) <= out.toks[t].start < m.end(j)]
                result[x] = Reading(ts, m[j]) if x not in result else None
    return result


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
                    year = re.match(r"\s*\w+\s+(?:(?:year|yr)[:.]?\s+)?(\d{4}|\[_{2,}\])", cell.text, re.I)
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
                    amount = re.fullmatch(
                        r"\s*(?:amount[:.]?\s*)?([$£€])\s*([-+−]?\d[\d,.]*|\[_{2,}\])\s*", target.text[start:], re.I
                    )
                    if not amount or amount[1] != unit:
                        continue
                    year_tokens = [j for j in range(cell.first, cell.last + 1) if out.toks[j].start == year.start(1)]
                    results[y] = Reading(year_tokens, year[1])
                    results[x] = _line_reading(out, target, start + amount.start(2))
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
        heads = [i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i)[: len(title)] == title]
        if not heads:
            continue
        result[x] = None
        result.update(dict.fromkeys(j for _, j in rows))
        if len(heads) != 1:
            continue
        i = heads[0]
        end = next((j for j in range(i + 1, len(out.cells)) if _cell_keys(out, j) == stop), -1)
        if end < 0 or any(c.table >= 0 for c in out.cells[i:end]):
            continue
        c = out.cells[i]
        offset = out.toks[_cell_tokens(out, i)[len(title) - 1]].end
        if _BLANK_MARK.search(c.text[:offset]) or any(t.box for t in out.toks[c.first : c.last + 1]):
            continue
        # The signature may be inline or on the last line after the details.
        parts = [(c, offset)] if c.text[offset:].strip(" ):*.") else []
        parts.extend((a, 0) for a in out.cells[i + 1 : end] if a.text.strip())
        if parts:
            last, at = parts[-1]
            mark = last.text[at:].strip(" ):*.")
            if re.fullmatch(r"\[signature:\s*[^\W\d_][^\[\]]*\]|\[signed\]", mark, re.I) or _BLANK_MARK.fullmatch(mark):
                parts.pop()
                result[x] = _line_reading(out, last, at)
        if not parts:
            for _, j in rows:
                result[j] = Reading([], "")
        elif len(parts) == len(rows) and not any(at or "[signature:" in c.text.casefold() for c, at in parts):
            for (_, j), (cell, _) in zip(rows, parts, strict=True):
                result[j] = _explicit_slot(out, cell, 0, cell.text)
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
        hits = [ci for ci, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, ci) == heading]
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
                if heading != word_keys(field.ctx) or _cell_keys(out, ci)[: len(title)] != title:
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
                        result[x] = _line_reading(out, out.cells[claim], offset)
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
    # Some sparse references score just the place before a written date.
    # Require the printed formula and a complete date in the same line.
    cities = [x for x, it in enumerate(ref.items) if it.kind == "text" and not it.ctx and it.label == "En"]
    if len(cities) == 1 and sum(word_keys(line) == ["en", "a", "de", "de"] for line in ref.page_text.splitlines()) == 1:
        matches = []
        for c in out.cells:
            if c.table >= 0:
                continue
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
            # A printed day can precede the entered month and year.
            prefix = ref.items[x].printed_value_prefix
            if re.fullmatch(r"\d{2}", prefix) and len(block) >= 3:
                rows = block[:3]
                if all(row.table < 0 and re.fullmatch(r"\w+: \d+", row.text) for row in rows):
                    units = [_date_unit(row.text.partition(":")[0]) for row in rows]
                    values = [out.toks[row.last].key for row in rows]
                    if units == ["d", "m", "y"] and values[0] == prefix and list(map(len, values)) == [2, 2, 4]:
                        results[x] = (
                            Reading([row.last for row in rows[1:]], "".join(values[1:])) if x not in results else None
                        )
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
            if len(below) > offset + 1 and (ci := below[offset + 1]) >= 0 and not _merged_cell(out, ci):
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
                and _cell_keys(out, end) == next_caption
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


def _dated_signatures(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Date after a signature belongs to that signer, including numbered members of a group."""
    fields: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if (
            it.kind == "text"
            and it.table < 0
            and not it.location
            and not it.indexed_cell
            and (m := re.fullmatch(r"([A-Z]|\d+) Date \(([^()]+)\)(?: \((DD|MM|YYYY)\))?", _rule_path(it)))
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
                        results[x] = None if x in results else _line_reading(out, c, date.start(1))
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
            if any(k < 0 or _merged_cell(out, k) for row in grid for k in row):
                continue
            if any(out.cells[k].text.strip() for k in grid[0] + grid[1][8:]):
                continue
            g = grid[1][-1]
            if any(out.cells[k].first != out.cells[k].last for k in grid[1][:8]):
                continue
            if [_cell_keys(out, k) for k in grid[1][:8]] != [[key] for key in guide]:
                continue
        else:
            g = _next_cell(out, j)
            if g < 0 or out.cells[g].last - out.cells[g].first != 7 or _cell_keys(out, g) != guide:
                continue
            boxes = out.toks[slot.first : slot.last + 1]
            if not (len(boxes) == 8 and all(t.box == 2 for t in boxes)) and not re.fullmatch(
                r"\[(?:(?:blank|empty) date(?: field)?|_{2,})\]", slot.text.strip(), re.I
            ):
                if slot.text.strip().startswith("["):
                    readings[x] = _line_reading(out, slot, 0)
                continue
        following = _next_cell(out, g)
        if following < 0 or not re.fullmatch(r"[\s0-9./-]+", out.cells[following].text):
            readings[x] = Reading([], "")
    return readings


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


def _paired_date_endpoints(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Printed Y M D suffixes can be shared by two endpoints on one line."""
    groups: dict[str, list[tuple[str, str, int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.location or it.indexed_cell:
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
                ts = [j for j in range(c.first, c.last + 1) if out.toks[j].start == slot.start(i)]
                result[x] = Reading(ts, slot[i]) if x not in result else None
    return result


def _anchored_years(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered bilingual date can put the year before or after its unit."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not loc.number or not loc.anchor or _date_unit(it.label) != "y":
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
                tok = [j for j in range(c.first, c.last + 1) if m.start(2) <= out.toks[j].start < m.end(2)]
                result[x] = Reading(tok, m[2])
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
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        if m := re.fullmatch(r"(\d+\.\d+) (.+)", _rule_path(it)):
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
            and _cell_keys(out, i)[-len(title) :] == title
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
        actual = [_cell_keys(out, ci) for ci in following[:6]]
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
                or any(_merged_cell(out, i) for i in following[3:11])
            ):
                continue
        elif any(out.cells[i].table >= 0 for i in following):
            continue
        if not all(out.cells[i].text.strip().isdecimal() for i in cells[1:4]):
            continue
        for x, i in zip(group, cells, strict=True):
            result[x] = _line_reading(out, out.cells[i], 0)
    return result


def _date_bands(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Associate three date units with their own printed heading and column span."""
    dates: dict[tuple[str, ...], list[tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0:
            continue
        heading, _, unit = _rule_path(it).rpartition(" — ")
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
        prefix = tuple(_cell_keys(out, out.tcell[first - 1]))
        for col in range(0, len(grid[0]), 3):
            title = grid[0][col : col + 3]
            slots = grid[1][col : col + 3]
            if (
                [out.cells[ci].colspanned for ci in title] != [False, True, True]
                or any(out.cells[ci].rowspanned for ci in title)
                or any(_merged_cell(out, ci) for ci in slots)
            ):
                continue
            owner = tuple(_cell_keys(out, title[0]))
            parts = dates.get(prefix + owner)
            if not parts or len(owner) < 3 or text.count(" " + " ".join(owner) + " ") != 1:
                continue
            for (x, unit), ci in zip(parts, slots, strict=True):
                c = out.cells[ci]
                match = re.fullmatch(rf"{unit}\s*:?\s*(\d{{0,4}})", c.text.strip(), re.I)
                result[x] = None
                if match:
                    value = match[1]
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
        related = dates.get(prefix + tuple(_cell_keys(out, j)))
        if related and related != parts and line.first == first and out.cells[j].table < 0:
            following = _next_cell(out, j)
            if following < 0 or len(_cell_keys(out, following)) < 3:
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
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0 or " — " not in it.label:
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
                ts = [t for t in range(c.first, c.last + 1) if out.toks[t].start == start]
                inline[x] = Reading(ts, match[n])
        if len(inline) == 3 * len(records):
            results.update(inline)
            continue
        hits = [
            (grid, i, col)
            for grid in out.grids
            for i, row in enumerate(grid)
            for col, ci in enumerate(row)
            if ci >= 0 and _cell_keys(out, ci) == word_keys(title)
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
                    and [len("".join(_cell_keys(out, ci))) for ci in grid[1]] == [2, 2, 4]
                ):
                    grid = prev_grid + grid
                    i = 2
            if i < 2 or i + 1 >= len(grid) or any(-1 in row or len(row) <= col for row in grid[i - 2 : i + 3]):
                continue
            record = records.get(tuple(_cell_keys(out, grid[i - 2][col])))
            if not record:
                continue
            j, xs = record
            end = next(
                (k for k in range(col + 1, len(grid[i])) if _cell_keys(out, grid[i][k])),
                max(len(r) for r in grid[i : i + 3]),
            )
            if any(_cell_keys(out, ci) for row in grid[i - 2 : i] for ci in row[col + 1 : end]):
                continue
            # The unit legend is either in the answer row or beneath it.
            unit_cells = grid[i + 1][col:end]
            if not any(_date_unit(k) for ci in unit_cells for k in _cell_keys(out, ci)) and i + 2 < len(grid):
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
            results[j] = _line_reading(out, out.cells[grid[i - 1][col]], 0) if j not in results else None
            for pos, x in enumerate(xs):
                part = ds[edges[pos] : edges[pos + 1]]
                results[x] = Reading(part, "".join(out.toks[t].key for t in part)) if x not in results else None
    return results


def _labelled_date_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """The first of three labelled date components may share its owner's line."""
    result: dict[int, Reading | None] = {}
    if not any(c.table < 0 and c.text.count(":") >= 2 for c in out.cells):
        return result
    owners: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and not it.ctx and it.table < 0 and not it.location and not it.indexed_cell:
            owners.setdefault(tuple(word_keys(it.label)), []).append(x)
    text = " " + " ".join(t.key for t in out.toks) + " "
    for i, c in enumerate(out.cells[:-2]):
        owner, sep, first = c.text.partition(":")
        if not sep or ":" not in first or any(row.table >= 0 for row in out.cells[i : i + 3]):
            continue
        caption = tuple(word_keys(owner))
        xs = owners.get(caption, [])
        if not caption or len(xs) != 1 or text.count(" " + " ".join(caption) + " ") != 1:
            continue
        lines = [first, out.cells[i + 1].text, out.cells[i + 2].text]
        parts = [line.partition(":") for line in lines]
        if [_date_unit(a) for a, _, _ in parts] != ["d", "m", "y"] or not all(b for _, b, _ in parts):
            continue
        x = xs[0]
        result[x] = None
        tail = _next_cell(out, i + 2)
        if _following_fragment(out, i + 2):
            continue
        if tail >= 0:
            label, colon, _ = out.cells[tail].text.partition(":")
            if _date_unit(label) or (colon and word_keys(label) == [caption[-1]]):
                continue
        values = [v.strip() for _, _, v in parts]
        digits = [t for t in range(c.first + len(caption), out.cells[i + 2].last + 1) if out.toks[t].key.isdigit()]
        if all(_BLANK_MARK.fullmatch(v) for v in values):
            result[x] = Reading([], "")
        elif all(re.fullmatch(r"\d\s*\d" if j < 2 else r"\d(?:\s*\d){3}", v) for j, v in enumerate(values)):
            result[x] = Reading(digits, " ".join(values), date_order="dmy")
        elif digits and sum(len(out.toks[t].key) for t in digits) < 8:
            # Partial entries still constitute a value in an empty date.
            result[x] = Reading(list(range(c.first + len(caption), out.cells[i + 2].last + 1)), " ".join(values))
    return result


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
                if c.col or len(row) != 2 or any(j < 0 or _merged_cell(out, j) for j in row) or answer.strip():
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
            ts = [
                j for j in range(cell.first, cell.last + 1) if date.start(k) <= out.toks[j].start - start < date.end(k)
            ]
            result[x + k - 1] = Reading(ts, re.sub(r"\D", "", date[k]), token_fragment=True)
    return result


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


DATES_READERS = (
    _blank_date_guides,
    _owner_dates,
    _ordinal_date_blocks,
    _footnoted_signatures,
    _captioned_date_parts,
    _inline_date_range,
    _labelled_date_range,
    _dotted_date_ranges,
    _period_readings,
    _signature_panels,
    _signed_lines,
    _inline_date_readings,
    _signature_date_readings,
    _inline_date_slots,
    _dated_signatures,
    _labelled_date_lines,
    _unit_date_readings,
    _single_dated_row,
    _date_bands,
    _repeated_date_grids,
    _paired_date_endpoints,
    _joint_signature_strips,
    _signed_declarations,
    _signature_conflicts,
    _anchored_years,
    _numbered_date_readings,
)
