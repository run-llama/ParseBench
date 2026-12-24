"""Reading explicitly located components of a single input, including grouped blanks and repeated captions.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
from collections import Counter

from .forms_v2 import (
    _BLANK_MARK,
    MONTHS,
    Cell,
    FieldLocation,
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
    _section_caption,
    _span_text,
    word_keys,
)


def _explicit_slot(out: Out, c: Cell, start: int, value: str) -> Reading | None:
    """A text slot needs a word or explicit blank. Punctuation and marks are not blank answers."""
    tokens = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < start + len(value)]
    if not tokens:
        return Reading([], "") if _BLANK_MARK.fullmatch(value.strip()) else None
    return None if any(out.toks[j].box for j in tokens) else Reading(tokens, value.strip())


def _boxes_before_captions(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A row of character boxes may be transcribed immediately above all its captions.

    Each column is the one-based starting box. The final field occupies
    one unit and may contain several digits. Require both printed boundaries.
    """
    groups: dict[str, list[tuple[int, int]]] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind == "text" and loc and loc.prefix and loc.column and not (loc.width or loc.row or loc.header):
            groups.setdefault(loc.prefix, []).append((x, loc.column))
    results: dict[int, Reading | None] = {}
    for prefix, fields in groups.items():
        starts = [col - 1 for _, col in fields]
        if len(starts) < 3 or starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:], strict=False)):
            continue
        captions = [word_keys(ref.items[x].label) for x, _ in fields]
        labels = [word for name in captions for word in name]
        paper = [" ".join(line.split()) for line in ref.page_text.splitlines()]
        lines = [" ".join(c.text.split()) for c in out.cells]
        if not all(captions) or len(word_keys(prefix)) < 4 or paper.count(prefix) != 1 or lines.count(prefix) != 1:
            continue
        i, j = lines.index(prefix), paper.index(prefix)
        if j + 2 >= len(paper) or word_keys(paper[j + 1]) != labels or len(word_keys(paper[j + 2])) < 3:
            continue
        if lines[i + 2 : i + 4] != paper[j + 1 : j + 3] or any(c.table >= 0 for c in out.cells[i : i + 4]):
            continue
        results.update({x: None for x, _ in fields})
        # The same short caption can also occur in another printed
        # section. Reject added copies without ignoring legitimate ones.
        source = " " + " ".join(word_keys(ref.page_text)) + " "
        document = " " + " ".join(t.key for t in out.toks) + " "
        names = [" " + " ".join(name) + " " for name in captions]
        if any(document.count(name) != source.count(name) for name in names):
            continue
        data = out.cells[i + 1]
        if data.last - data.first != starts[-1]:
            continue
        shape = re.compile(r"(?:[^\W_] ){" + str(starts[-1]) + r"}\d+")
        if not shape.fullmatch(lines[i + 1]) or sum(bool(shape.fullmatch(line)) for line in lines) != 1:
            continue
        for (x, col), end in zip(fields, [*starts[1:], starts[-1] + 1], strict=True):
            tokens = list(range(data.first + col - 1, data.first + end))
            results[x] = Reading(tokens, _span_text(out, tokens))
    return results


def _pair_copy(
    ref: Reference, out: Out, end: int, first: Reading | None, last: Reading | None, slot: str, separator: str
) -> tuple[Reading | None, Reading | None]:
    """A second answer-only line must not conceal a filled side of the same pair."""
    j = _next_cell(out, end)
    if j < 0:
        return first, last
    c = out.cells[j]
    extra = re.fullmatch(rf"\s*({slot})?\s*{separator}\s*({slot})?\s*", c.text)
    if not extra or not (extra[1] or extra[2]) or (separator == "@" and c.text.strip() in ref.page_text):
        return first, last
    if first is None or last is None:
        return None, None
    # Compare each side independently. An identical second pair leaves
    # the occurrence ambiguous, while a changed side contradicts its owner.
    pair = [first, last]
    for col, value in enumerate(extra.groups()):
        if value and (other := _explicit_slot(out, c, extra.start(col + 1), value)):
            current = pair[col]
            if other.text.casefold() != current.text.casefold():
                pair[col] = other if other.toks else current
                pair[col].contradicted = True
    if not any(rd.contradicted for rd in pair):
        return None, None
    return pair[0], pair[1]


def _anchored_line_columns(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover a run of numbered amounts or answer lines from its annotated printed delimiters."""
    lines: dict[str, dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if (
            it.kind == "text"
            and p
            and p.anchor
            and p.width
            and not p.row
            and not p.body_row
            and not p.after
            and not p.unit
        ):
            lines.setdefault(p.anchor, {}).setdefault(p.number, []).append(x)
    results: dict[int, Reading | None] = {}
    if not lines:
        return results
    # Keep offsets stable when ignoring emphasis around printed captions.
    bodies = [c.text.replace("*", " ") if c.table < 0 else "" for c in out.cells]
    for anchor, groups in lines.items():
        fields = []
        pattern = ""
        if list(groups) == [""]:
            xs = groups[""]
            loc = ref.items[xs[0]].location
            if loc and loc.inline and loc.until:
                # A checkbox can introduce a row of write-ins. Bound its
                # answer by the next printed caption on this or the next line.
                first = xs[0]
                if not first or ref.items[first - 1].kind != "box" or ref.items[first - 1].label != anchor:
                    continue
                if any(
                    not (q := ref.items[x].location) or (q.column, q.width, q.until) != (j, len(xs), loc.until)
                    for j, x in enumerate(xs, 1)
                ):
                    continue
                title = r"\s+".join(map(re.escape, anchor.split()))
                owner = re.compile(r"[☒☐]\s+" + title + r"(?!\w):?", re.I)
                rows = [(i, m.end()) for i, line in enumerate(bodies) for m in owner.finditer(line)]
                if len(rows) != 1:
                    if rows:
                        results.update(dict.fromkeys(xs))
                    continue
                i, cut = rows[0]
                tail, mark, next_label = bodies[i][cut:].replace("☒", "☐").partition("☐")
                following = _next_cell(out, i)
                stop = word_keys(loc.until)
                continuation = word_keys(next_label) if mark else _cell_keys(out, following) if following >= 0 else []
                if stop and continuation[: len(stop)] == stop:
                    slots = list(re.finditer(r"\S+", tail))
                    results.update(dict.fromkeys(xs))
                    if len(slots) == len(xs):
                        for x, v in zip(xs, slots, strict=True):
                            results[x] = _explicit_slot(out, out.cells[i], cut + v.start(), v[0])
                continue
            # Width describes the printed run, even when only some of
            # those positions are annotated. Each entry must be explicit.
            positions = {p.column: x for x in groups[""] if (p := ref.items[x].location)}
            widths = {p.width for x in groups[""] if (p := ref.items[x].location)}
            if len(widths) == 1 and len(positions) == len(groups[""]):
                width = next(iter(widths))
                if 1 < width and 1 <= min(positions) <= max(positions) <= width:
                    hits = [
                        (ci, line.partition(":"))
                        for ci, line in enumerate(bodies)
                        if ":" in line and word_keys(line.partition(":")[0]) == word_keys(anchor)
                    ]
                    # A list of unlabelled responses can follow the caption.
                    # Require one complete run, even if the empty title is
                    # repeated later in the instructions.
                    if hits and len(positions) == width and all(not h[2].strip() for _, h in hits):
                        runs = []
                        for i, _ in hits:
                            row = []
                            for j in range(i + 1, len(bodies)):
                                slot = re.fullmatch(r"\s*-\s*:\s*(\S.*?)\s*", bodies[j])
                                if not slot:
                                    break
                                row.append(_explicit_slot(out, out.cells[j], slot.start(1), slot[1]))
                            if row:
                                runs.append(row)
                        if runs:
                            complete = len(runs) == 1 and len(runs[0]) == width
                            for col, x in positions.items():
                                results[x] = runs[0][col - 1] if complete else None
                            continue
                    # A list can repeat the entire caption for each printed slot.
                    # Require every column in one contiguous run, one answer per line.
                    if len(hits) == len(positions) == width and hits[-1][0] - hits[0][0] == width - 1:
                        if all(re.fullmatch(r"\s*(?:\[_{2,}\]|[-+−]?\d[\d,.]*)\s*", h[2]) for _, h in hits):
                            for col, x in positions.items():
                                ci, (lead, _, _) = hits[col - 1]
                                results[x] = _line_reading(out, out.cells[ci], len(lead) + 1)
                            continue
                    if len(hits) == 1 and hits[0][1][2].strip():
                        ci, (lead, _, tail) = hits[0]
                        # Two independently styled outer entries preserve
                        # the middle slot even if an answer is missing.
                        cell = out.cells[ci]
                        if width == 3 and cell.span_gap:
                            a, b = cell.span_gap
                            bounds = [(len(lead) + 1, a), (a, b), (b, len(cell.text))]
                            for col, x in positions.items():
                                lo, hi = bounds[col - 1]
                                value = cell.text[lo:hi]
                                reading = _explicit_slot(out, cell, lo, value)
                                # A standalone string of digits between these spans
                                # is a response even if it resembles printed cents.
                                if reading and value.strip().isdecimal():
                                    reading.stacked_code = True
                                results[x] = reading
                            continue
                        values = list(re.finditer(r"\S+", tail))
                        if (
                            width == 2
                            and len(values) == 3
                            and values[1][0] in {"-", "–", "—"}
                            and re.search(r"\s[-–—]\s", anchor)
                        ):
                            values = values[::2]
                        if len(values) == width and any(_BLANK_MARK.fullmatch(v[0]) for v in values):
                            for col, x in positions.items():
                                slot = values[col - 1]
                                start = len(lead) + 1 + slot.start()
                                results[x] = _explicit_slot(out, out.cells[ci], start, slot[0])
                            continue
        for code, xs in groups.items():
            locations = [ref.items[x].location for x in xs]
            if any(not p or (p.column, p.width) != (j, len(xs)) for j, p in enumerate(locations, 1)):
                break
            if len(xs) > 1 and code:
                headings = [p.header for p in locations if p]
                if not all(headings) or len(set(headings)) != len(xs):
                    break
                if not any([h.strip() for h in text.split("|")] == headings for text in bodies):
                    break
            if code:
                pattern += r"\s+" + r"\s+".join(map(re.escape, code.split()))
            pattern += r"\s+(\[_{2,}\]|[-+−]?\d[\d,.]*)" * len(xs)
            fields.extend(xs)
        else:
            title = r"\s+".join(map(re.escape, anchor.split()))
            starts = [
                (i, m.end())
                for i, line in enumerate(bodies)
                if (m := re.match(r"\s*(?:-\s+)?(?:[☒☐]\s+\w+\s+[^\w\s]\s+)?" + title + r"(?!\w)(?!\s+—):?", line))
            ]
            if len(starts) != 1:
                if starts:
                    results.update(dict.fromkeys(fields))
                continue
            i, cut = starts[0]
            text = bodies[i][cut:]
            # A numeric range printed in the instruction is an example.
            # Only the endpoints after that caption are answer slots.
            if len(fields) == 2 and not any(groups) and re.search(r"\d+\s*[-–—]\s*\d+$", anchor):
                results.update(dict.fromkeys(fields))
                endpoint = rf"(?:{_BLANK_MARK.pattern}|\d+)"
                dash = r"[-–—]"
                if not text.strip() and i + 1 < len(bodies):
                    i, cut, text = i + 1, 0, bodies[i + 1]
                pair = re.fullmatch(rf"\s*({endpoint})?\s*(?:({dash})\s*({endpoint})?)?\s*", text)
                if pair and any(pair.groups()):
                    first_slot = _explicit_slot(out, out.cells[i], cut + pair.start(1), pair[1]) if pair[1] else None
                    last_slot = _explicit_slot(out, out.cells[i], cut + pair.start(3), pair[3]) if pair[3] else None
                    if not last_slot and i + 1 < len(bodies):
                        # A wrapped endpoint needs the printed delimiter on either line.
                        prefix = "" if pair[2] else dash
                        if prefix and i + 2 < len(bodies) and re.fullmatch(dash, bodies[i + 1].strip()):
                            i += 1
                            prefix = ""
                        if right := re.fullmatch(rf"\s*{prefix}\s*({endpoint})\s*", bodies[i + 1]):
                            i += 1
                            last_slot = _explicit_slot(out, out.cells[i], right.start(1), right[1])
                    results[fields[0]], results[fields[1]] = _pair_copy(
                        ref, out, i, first_slot, last_slot, endpoint, dash
                    )
                    continue
            if not text.strip() and not any(groups):
                # Multiple explicit placeholders may each occupy a line.
                following_lines = bodies[i + 1 : i + 1 + len(fields)]
                end = i + len(fields) + 1
                if end < len(bodies) and bodies[end].strip():
                    continue
                if (
                    len(following_lines) == len(fields)
                    and all(v.strip() for v in following_lines)
                    and any(re.fullmatch(r"\s*\[_{2,}\]\s*", v) for v in following_lines)
                ):
                    for j, x in enumerate(fields, 1):
                        results[x] = _explicit_slot(out, out.cells[i + j], 0, following_lines[j - 1])
                continue
            match = re.fullmatch(pattern + r"\s*", text)
            if not match:
                if len(fields) == 2 and not any(groups) and bodies[i][:cut].endswith(":"):
                    results.update(dict.fromkeys(fields))
                continue
            c = out.cells[i]
            for j, x in enumerate(fields, 1):
                tokens = [
                    k
                    for k in range(c.first, c.last + 1)
                    if cut + match.start(j) <= out.toks[k].start < cut + match.end(j)
                ]
                results[x] = Reading(tokens, match[j] if tokens else "")
    return results


def _dotted_row(ref: Reference, out: Out, start: int, label: list[str], count: int) -> list[Reading | None]:
    """Recover a flattened line of parallel dotted fields bounded by the next printed line."""
    if len(label) < 2:
        return []
    paper = [word_keys(line) for line in ref.page_text.splitlines()]
    stops = [paper[j + 1] for j, line in enumerate(paper[:-1]) if line == label * count]
    if len(stops) != 1 or len(stops[0]) < 4:
        return []
    words = [t.key for t in out.toks]
    starts = [i for i in range(start, len(words)) if words[i : i + len(label)] == label]
    if len(starts) != count:
        return []
    # Only the first heading of the following row delimits this one.
    # An answer in that later row cannot invalidate the earlier blanks.
    boundary = stops[0]
    unit = len(boundary) // count
    repeated = unit >= 2 and boundary[:unit] * count == boundary
    if repeated:
        boundary = boundary[:unit]
    ends = [i for i in range(starts[-1] + len(label), len(words)) if words[i : i + len(boundary)] == boundary]
    if len(ends) != (count if repeated else 1) or ends[0] - starts[0] > count * (len(label) + 4):
        return []
    readings: list[Reading | None] = []
    for a, b in zip(starts, [*starts[1:], ends[0]], strict=True):
        last = a + len(label) - 1
        ci = out.tcell[last]
        if out.cells[ci].table >= 0 or ci != out.tcell[a] or b <= last:
            return []
        end = out.toks[b].start if out.tcell[b] == ci else len(out.cells[ci].text)
        gap = out.cells[ci].text[out.toks[last].end : end]
        if not re.search(r"(?:\.[\s*_]*){3,}", gap):
            return []
        answer = list(range(last + 1, b))
        # A separate group of answers (for example one complete
        # person at a time) belongs to the ordinary record reader.
        if answer and out.tcell[b - 1] != ci:
            return []
        if any(out.toks[t].box for t in answer):
            readings.append(None)
        else:
            readings.append(Reading(answer, _span_text(out, answer)))
    return readings


def _repeated_caption_row(
    ref: Reference, out: Out, title: list[str], label: list[str], count: int
) -> list[Reading | None]:
    """A section's repeated options can run across a row of parallel form columns."""
    anchors: list[int] = []
    for ci in range(len(out.cells)):
        keys = _cell_keys(out, ci)
        anchors.extend(ci for j in range(len(keys) - len(title) + 1) if keys[j : j + len(title)] == title)
    if len(anchors) != 1:
        return []
    if dotted := _dotted_row(ref, out, out.cells[anchors[0]].last + 1, label, count):
        return dotted
    ci = anchors[0] + 1
    while ci < len(out.cells) and out.cells[ci].table < 0 and not out.cells[ci].text.strip():
        ci += 1
    if ci == len(out.cells) or (tid := out.cells[ci].table) < 0 or out.grids[tid][0][0] != ci:
        return []
    rows = []
    for row in out.grids[tid]:
        starts = [i for i, j in enumerate(row) if j >= 0 and _cell_keys(out, j)[: len(label)] == label]
        if starts:
            rows.append((row, starts))
    if not rows:
        return []
    row, starts = rows[0]
    if any(j < 0 or _merged_cell(out, j) for j in row):
        return []
    if len(row) > count * 2 and len(rows) == 1 and len(starts) == count and starts[0] == 0:
        # A blank answer may span two empty cells between consecutive
        # captions. Any content in that band rules out an explicit blank.
        bands = list(zip(starts, [*starts[1:], len(row)], strict=True))
        if all(2 <= b - a <= 3 for a, b in bands):
            blanks: list[Reading | None] = []
            for a, b in bands:
                cell = out.cells[row[a]]
                keys = [t.key for t in out.toks[cell.first : cell.last + 1]]
                empty = keys == label and all(not out.cells[ci].text.strip() for ci in row[a + 1 : b])
                blanks.append(Reading([], "") if empty else None)
            return blanks
    if len(row) not in (count, count * 2):
        return []
    width = len(row) // count
    if len(rows) != 1 or starts != list(range(0, len(row), width)):
        return [None] * count
    readings: list[Reading | None] = []
    for start in starts:
        caption = out.cells[row[start]]
        if any(t.box for t in out.toks[caption.first : caption.last + 1]):
            readings.append(None)
            continue
        answer = _line_reading(out, caption, out.toks[caption.first + len(label) - 1].end)
        # A separate response cell is a blank in its own right. An inline
        # response needs either a value or a visible fill line.
        if width == 2 and not answer.toks:
            slot = out.cells[row[start + 1]]
            readings.append(_explicit_slot(out, slot, 0, slot.text) if slot.text.strip() else Reading([], ""))
        elif width == 1 and (answer.toks or re.search(r"\.{3,}|_{3,}", caption.text)):
            readings.append(answer)
        else:
            readings.append(None)
    return readings


def _record_owner(ref: Reference, out: Out, loc: FieldLocation, start: int, stop: int, hit: int) -> int:
    """Two records separated by identical choice lines can survive one missing caption."""
    lines = [i for i in range(start, stop) if out.cells[i].text.strip()]
    heads = [i for i in lines if sum(bool(t.box) for t in out.toks[out.cells[i].first : out.cells[i].last + 1]) >= 2]
    if len(heads) != 2 or lines[0] != heads[0] or len(_cell_keys(out, heads[0])) < 2:
        return 0
    if _cell_keys(out, heads[0]) != _cell_keys(out, heads[1]):
        return 0
    # Every other caption must survive in the same order beneath both headings.
    records: dict[int, list[str]] = {1: [], 2: []}
    for item in ref.items:
        p = item.location
        if p and p.anchor == loc.anchor and p.body_rows == 2 and p.body_row in records and p.option:
            records[p.body_row].append(p.option)
    if records[1] != records[2] or len(records[1]) < 2 or records[1].count(loc.option) != 1:
        return 0
    owner = 1 if hit < heads[1] else 2
    records[3 - owner].remove(loc.option)
    split = lines.index(heads[1])
    if split != 1 + len(records[1]) or len(lines) < split + 1 + len(records[2]):
        return 0
    for row, offset in ((1, 1), (2, split + 1)):
        for j, caption in enumerate(records[row], offset):
            words = word_keys(caption)
            if _cell_keys(out, lines[j])[: len(words)] != words or (lines[j] == hit) != (caption == loc.option):
                return 0
    return owner


def _expanded_caption(out: Out, hits: list[tuple[int, int]], loc: FieldLocation, label: str, printed: str) -> bool:
    """A shared caption can repeat empty after each additional numbered code in its group."""
    pos, extra = loc.body_row - 1, len(hits) - loc.body_rows
    if extra < 1 or not 0 < pos < loc.body_rows - 1:
        return False
    group = hits[pos - 1 : pos + extra + 2]
    first = group[1][0]
    # The group has its own printed owner, flanked by a different code
    # family on both sides. Every numbered code must remain consecutive.
    owner = _cell_keys(out, first - 2) if first >= 2 else []
    prefix = word_keys(loc.anchor)[:1] + word_keys(loc.option)
    if len(owner) < 2 or word_keys(label) != prefix + owner[-1:] or group[0][0] != first - 3:
        return False
    words = word_keys(printed)
    if len(word_keys(loc.option)) != 1 or words.count(prefix[-1]) != loc.body_rows:
        return False
    source = " " + " ".join(words) + " "
    if " " + " ".join(owner) + " " not in source:
        return False
    codes = []
    for j, (i, start) in enumerate(group):
        if i < 1 or (j and i != first + 2 * (j - 1)):
            return False
        code = re.fullmatch(r"\s*([^\W\d_]+):\s*(\d{1,4})(?: +[\d ]+)?\s*", out.cells[i - 1].text)
        if not code or not out.cells[i].text[out.toks[start - 1].end :].strip().startswith(":"):
            return False
        codes.append((code[1].casefold(), int(code[2])))
        if 1 < j < len(group) - 1 and out.cells[i].text[out.toks[start - 1].end :].strip() != ":":
            return False
    return (
        out.cells[first].last >= group[1][1]
        and codes[0][0] == codes[-1][0] != codes[1][0]
        and all(f" {name} {n} " in source for name, n in (codes[0], codes[-1]))
        and any(f" {name} {n} " in source for name, n in codes[1:-1])
        and all(k == codes[1][0] for k, _ in codes[1:-1])
        and all(n == codes[0][1] + j for j, (_, n) in enumerate(codes))
    )


def _mail_pair(ref: Reference, out: Out, ci: int, start: int) -> tuple[Reading | None, Reading | None] | None:
    """Locate two responses around the printed @, on the caption line or just below it."""
    c = out.cells[ci]
    line = c.text[start:]
    nxt = _next_cell(out, ci)
    slot = r"(?:[\w.+-]+|\[_{2,}\])"
    left, sep, right = line.partition("@")
    a, b = ci, ci
    pos = start + len(left) + 1
    if not sep and nxt >= 0:
        extra = out.cells[nxt].text
        if not left.strip(" *:\t") and nxt == ci + 1 and re.fullmatch(slot, extra.strip()):
            # A caption may occupy a separate line above the two responses.
            if nxt + 1 < len(out.cells) and out.cells[nxt + 1].text.strip() == "@":
                a, start, left = nxt, 0, extra
        if a + 1 < len(out.cells) and out.cells[a + 1].table < 0 and out.cells[a + 1].text.strip() == "@":
            b, pos = a + 1, 0
            right, sep = "", "@"
        elif not left.strip(" *:\t") and "@" in extra:
            a = b = nxt
            start = 0
            left, sep, right = extra.partition("@")
            pos = len(left) + 1
        elif re.fullmatch(r"[\s*-]*@[\s*:]*" + slot, extra):
            b = nxt
            pos = extra.index("@") + 1
            right, sep = extra[pos:], "@"
    if not sep:
        # Without the separator a lone marker cannot identify a side.
        # Leave other layouts to the independent caption and table readers.
        tail = left.strip(" *:\t")
        if (
            c.table < 0
            and (not tail or _BLANK_MARK.fullmatch(tail))
            and (nxt < 0 or re.match(r"^\s*#|^\W*[^\W\d_][^:@]*:", out.cells[nxt].text))
        ):
            return None, None
        return None
    local = re.fullmatch(rf"[\s*:]*({slot})?\s*", left)
    domain = re.fullmatch(rf"[\s*:]*({slot})?\s*", right)
    if not local or not domain:
        return None
    first = _explicit_slot(out, out.cells[a], start + local.start(1), local[1]) if local[1] else None
    last = _explicit_slot(out, out.cells[b], pos + domain.start(1), domain[1]) if domain[1] else None
    # Keep a detached domain with its separator. A conflicting second mailbox
    # cannot be silently discarded even when the first one was complete.
    j = _next_cell(out, b)
    if not domain[1] and j == b + 1 and _BLANK_MARK.fullmatch(out.cells[j].text.strip()):
        last = Reading([], "")
        b, j = j, _next_cell(out, j)
    if j >= 0:
        extra = out.cells[j].text.strip()
        if re.fullmatch(r"(?:[\w-]+\.)+[A-Za-z]{2,}", extra) and extra not in ref.page_text:
            if last and last.toks:
                return None, None
            last = Reading(_cell_tokens(out, j), extra)
            b = j
    return _pair_copy(ref, out, b, first, last, slot, "@")


def _numbered_owner_inputs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A numbered input can put the owner in parentheses before or after the response."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not loc.anchor or loc.option != it.label:
            continue
        owner = re.fullmatch(r"(\d+)\.\s*\(([^()]+)\)", it.label)
        if not owner:
            continue
        number, name = owner[1], re.escape(owner[2])
        title = word_keys(loc.anchor)
        # Another numbered prompt closes the current slot, including
        # when both people share a single line of output.
        entry = re.compile(
            rf"(?<!\w)(?:{number}\.\s*([^()]*)\({name}\)|\({number}\.\s*{name}\))"
            r"([^()]*?)(?=\s+\d+\.\s*[^()]*\(|$)",
            re.I,
        )
        active = False
        for ci, c in enumerate(out.cells):
            if c.table >= 0 or c.text.startswith("#"):
                active = False
            if c.table >= 0:
                continue
            keys = _cell_keys(out, ci)
            active |= any(keys[j : j + len(title)] == title for j in range(len(keys) - len(title) + 1))
            if not active:
                continue
            for hit in entry.finditer(c.text.replace("*", " ").replace(":", " ")):
                sides = [j for j in (1, 2) if hit[j] and hit[j].strip()]
                if x in result or len(sides) > 1:
                    result[x] = None
                elif sides:
                    part = sides[0]
                    if answer := _explicit_slot(out, c, hit.start(part), hit[part]):
                        if not answer.toks and hit.end() == len(c.text) and _following_fragment(out, ci):
                            result[x] = None
                        else:
                            result[x] = answer
    return result


def _anchored_text(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an explicit field between two printed labels, or within a unique section."""
    result = _numbered_owner_inputs(ref, out)
    for x, it in enumerate(ref.items):
        loc = it.location
        if x in result or (loc and (loc.inline or _section_caption(it))):
            continue
        if (
            it.kind != "text"
            or not loc
            or not loc.anchor
            or loc.body_span > 1
            or loc.header
            or loc.row
            or loc.number
            or (loc.unit and loc.unit != "@")
            or (loc.width and loc.unit != "@" and (loc.width != 3 or loc.after))
            or (loc.until and not loc.option and (loc.after or loc.until.startswith(",")))
        ):
            continue
        title = word_keys(loc.anchor)
        label = word_keys(loc.option)
        until = word_keys(loc.until)
        if title and label and loc.body_rows > 1 and 1 <= loc.body_row <= loc.body_rows and not (loc.after or until):
            if answers := _repeated_caption_row(ref, out, title, label, loc.body_rows):
                result[x] = answers[loc.body_row - 1]
                continue
        found = []
        for ci, c in enumerate(out.cells):
            if c.last < c.first or not title:
                continue
            start = c.first + bool(out.toks[c.first].box)
            first = start + len(title)
            if first <= c.last + 1 and [t.key for t in out.toks[start:first]] == title:
                found.append((ci, first))
        if len(found) != 1:
            continue
        # A unique caption can omit a margin number. If the numbered
        # caption also appears, let the ordinary matcher own that copy.
        full = word_keys(it.label)
        if full and full[0].isdigit() and full[1:] == title and not label:
            if any(_cell_keys(out, j)[: len(full)] == full for j in range(len(out.cells))):
                continue
        ci, first = found[0]
        c = out.cells[ci]
        if c.table >= 0 and not label and first > c.last and loc.width == 3 and 1 <= loc.column <= loc.width:
            # One printed caption can introduce stacked cells. A missing
            # row must not shift a later answer into the middle slot.
            block = out.grids[c.table][c.row :]
            if (
                len(block) == loc.width
                and all(len(row) == 2 and not any(_merged_cell(out, j) for j in row) for row in block)
                and block[0][0] == ci
                and all(not out.cells[row[0]].text.strip() for row in block[1:])
            ):
                cell = block[loc.column - 1][1]
                result[x] = Reading(_cell_tokens(out, cell), out.cells[cell].text)
                continue
        # A numbered amount row can share its printed stub with the
        # preceding row. Match every numbered cents mask in column order.
        if c.table >= 0 and not c.col and loc.option.isdigit() and re.fullmatch(r"[A-Z]+[0-9]+", loc.anchor):
            numbers = sorted(
                (
                    p.option
                    for sibling in ref.items
                    if (p := sibling.location) and p.anchor == loc.anchor and p.option.isdigit()
                ),
                key=int,
            )
            hits: list[tuple[int, int]] = []
            for row in out.grids[c.table][c.row :]:
                if not row or -1 in row or (row[0] != ci and not out.cells[row[0]].rowspanned):
                    break
                slots = []
                for j in row[1:]:
                    text = out.cells[j].text
                    if m := re.fullmatch(r"\s*(\d+)\s+(?:\S+\s*)?[,.]00\s*", text):
                        slots.append((m[1], j, m.end(1)))
                if len(numbers) < 2 or [k for k, _, _ in slots] != numbers:
                    continue
                cells = [j for _, j, _ in slots]
                if [j for j in row[row.index(cells[0]) :] if out.cells[j].text.strip()] != cells:
                    continue
                if not any(_merged_cell(out, j) for j in cells):
                    hits.extend((j, offset) for k, j, offset in slots if k == loc.option)
            if hits:
                result[x] = _line_reading(out, out.cells[hits[0][0]], hits[0][1]) if len(hits) == 1 else None
                continue
        if len(label) >= 3 and until and not loc.after and first > c.last and c.table < 0:
            # One detached response can be a single-cell grid or an
            # explicit blank line. Both printed boundaries must survive.
            stop = next((j for j in range(ci + 1, len(out.cells)) if _cell_keys(out, j)[: len(until)] == until), -1)
            section = [
                j
                for j in range(ci + 1, stop)
                if out.cells[j].table >= 0 or out.cells[j].blank_tag or out.cells[j].text.strip()
            ]
            if len(section) >= 2:
                index, slot = section[-2:]
                q, a = out.cells[index], out.cells[slot]
                if (
                    q.table < 0
                    and _cell_keys(out, index) == label
                    and not _BLANK_MARK.search(q.text)
                    and not any(re.match(r"^\s*#*\s*\d+[.]\s+", out.cells[j].text) for j in section[:-2])
                    and sum(_cell_keys(out, j)[: len(label)] == label for j in section) == 1
                    and (a.blank_tag or (a.table >= 0 and out.grids[a.table] == [[slot]]))
                ):
                    result[x] = Reading(_cell_tokens(out, slot), a.text)
                    continue
        if label:
            # Search only this section. A subsequent heading or a grid is
            # a boundary even when another person has the same field.
            inline = bool(it.ctx) and not (until or loc.after or loc.width or loc.body_rows)
            repeated = loc.body_rows > 1 and loc.body_row > 0 and len(label) >= 2 and not (loc.after or until)
            hits = []
            nested = ""
            parent, _, owner = it.ctx.partition(" > ")
            depth = len(c.text) - len(c.text.lstrip("#"))
            scope_end = ci + 1
            for j in range(ci, len(out.cells)):
                line = out.cells[j]
                if j > ci and (line.table >= 0 or line.first - first > 160):
                    break
                if j > ci and line.text.startswith("#"):
                    # A printed subsection can precede an inline address.
                    # Require its full owner path as well as a deeper heading.
                    if (
                        inline
                        and owner
                        and depth
                        and line.text.startswith("#" * (depth + 1))
                        and word_keys(parent) == title
                        and (subheading := _cell_keys(out, j))
                        and any(word_keys(h) == subheading for h in ref.page_text.splitlines())
                    ):
                        nested = r"(?<!\w)" + re.escape(owner.rstrip(": ")) + r"\s*:"
                        continue
                    break
                if j > ci and line.first <= line.last:
                    # An adjacent block with its own alphanumeric code or a
                    # repeated numbered heading closes the previous scope.
                    first_key = out.toks[line.first].key
                    if inline and re.fullmatch(r"\s*\d+\s*/\s*\d+\s*", line.text):
                        break
                    if inline and title[0].isdigit() and first_key.isdigit() and first_key != title[0]:
                        keys = _cell_keys(out, j)
                        if len(keys) >= 3 and any(word_keys(h) == keys for h in ref.page_text.splitlines()):
                            break
                    if re.fullmatch(r"[a-z]+[0-9]+", title[0]) and re.fullmatch(r"[a-z]+[0-9]+", first_key):
                        break
                    if len(title) > 1 and title[-1].isdigit() and line.last - line.first + 1 == len(title):
                        keys = _cell_keys(out, j)
                        if keys[:-1] == title[:-1] and keys[-1].isdigit():
                            break
                scope_end = j + 1
                starts = range(first, line.last + 1) if j == ci else [line.first]
                parallel = repeated and j > ci and _cell_keys(out, j)[: len(label)] == label
                if parallel or (inline and j > ci and line.text.count(":") >= 2):
                    starts = range(line.first, line.last + 1)
                for pos in starts:
                    if pos > line.last or out.toks[pos].key != label[0]:
                        continue
                    if nested and not re.search(nested, line.text[: out.toks[pos].start], re.I):
                        continue
                    end = pos + len(label)
                    if (
                        j > ci
                        and pos > line.first
                        and not parallel
                        and (
                            end > line.last + 1
                            or ":" not in line.text[: out.toks[pos].start]
                            or not line.text[out.toks[end - 1].end :].lstrip("* ").startswith(":")
                        )
                    ):
                        continue
                    if end <= line.last + 1 and [t.key for t in out.toks[pos:end]] == label:
                        hits.append((j, end))
                    elif end <= line.last and "".join(t.key for t in out.toks[pos : end + 1]) == "".join(label):
                        hits.append((j, end + 1))
            if _expanded_caption(out, hits, loc, it.label, ref.page_text):
                ci, first = hits[loc.body_row - 1]
            elif repeated and loc.body_rows == 2 and len(hits) == 1 and c.table < 0:
                if _record_owner(ref, out, loc, ci + 1, scope_end, hits[0][0]) != loc.body_row:
                    result[x] = None
                    continue
                ci, first = hits[0]
            elif len(hits) != (loc.body_rows or 1) or not 1 <= (loc.body_row or 1) <= len(hits):
                if hits or c.text.startswith("#"):
                    result[x] = None
                continue
            else:
                ci, first = hits[(loc.body_row or 1) - 1]
            c = out.cells[ci]
            if repeated and len(hits) > 1 and c.table < 0 and all(j == ci for j, _ in hits):
                # A line can combine several captioned inputs. Stop before the
                # following caption and require a response or visible fill line.
                start = out.toks[first - 1].end
                stop = len(c.text)
                if loc.body_row < len(hits) and hits[loc.body_row][0] == ci:
                    stop = out.toks[hits[loc.body_row][1] - len(label)].start
                raw = c.text[start:stop]
                marker = raw.strip(" *")
                if marker == "..." or _BLANK_MARK.fullmatch(marker):
                    # Only the last slot can have a continuation on the next line.
                    if loc.body_row < len(hits):
                        result[x] = Reading([], "")
                        continue
                elif hits[0][1] == c.first + len(label):
                    result[x] = _explicit_slot(out, c, start, raw)
                    continue
            if inline and c.text.count(":") >= 2:
                # The next printed subcaption closes this slot, even when
                # no words or underscores separate two labelled colons.
                start = out.toks[first - 1].end
                if not c.text[start:].lstrip("* ").startswith(":"):
                    continue
                sibling = ref.items[x + 1] if x + 1 < len(ref.items) else None
                next_caption = word_keys(sibling.label) if sibling and sibling.ctx == it.ctx else []
                for j in range(first, c.last + 1):
                    if not c.text[out.toks[j].end :].lstrip("* ").startswith(":"):
                        continue
                    if (
                        next_caption
                        and j - len(next_caption) + 1 >= first
                        and [t.key for t in out.toks[j - len(next_caption) + 1 : j + 1]] == next_caption
                    ):
                        slot = j - len(next_caption) + 1
                    elif " " + " ".join([*label, out.toks[j].key]) + " " in (
                        " " + " ".join(word_keys(ref.page_text)) + " "
                    ):
                        slot = j
                    else:
                        break
                    raw = c.text[start : out.toks[slot].start].split(":", 1)[1]
                    tokens = list(range(first, slot))
                    if tokens and any(out.toks[t].box for t in tokens):
                        squares = len(tokens) > 1 and all(out.toks[t].box == 2 for t in tokens)
                        result[x] = Reading([], "") if squares else None
                    elif tokens:
                        result[x] = Reading(tokens, _span_text(out, tokens))
                    elif not raw.strip(" *\t_"):
                        result[x] = Reading([], "")
                    break
                if x in result:
                    continue
                if first > c.last and not _BLANK_MARK.search(c.text[start:]):
                    following = _next_cell(out, ci)
                    if following >= 0 and re.fullmatch(r"\s*\d+\s*", out.cells[following].text):
                        result[x] = Reading(_cell_tokens(out, following), out.cells[following].text)
                        continue
                if c.text[start:].count(":") > 1:
                    continue
        start = out.toks[first - 1].end
        if c.text[start:].lstrip().startswith("—"):
            continue
        if loc.after:
            if first <= c.last or _BLANK_MARK.search(c.text[start:]) or (ci := _next_cell(out, ci)) < 0:
                continue
            if loc.body_rows and not label:
                # A signature can terminate a stack of text fields. Count
                # every line so a missing one cannot shift the next answer.
                lines: list[int] = []
                while ci >= 0 and len(lines) <= loc.body_rows and not out.cells[ci].text.startswith("[signature:"):
                    lines.append(ci)
                    ci = _next_cell(out, ci)
                if ci < 0 or len(lines) != loc.body_rows or not 1 <= loc.body_row <= len(lines):
                    result[x] = None
                    continue
                ci = lines[loc.body_row - 1]
            c = out.cells[ci]
            if c.image_stub:
                result[x] = None
                continue
            if c.text.startswith("#"):
                continue
            first, start = c.first, 0
        last = c.last + 1
        end = len(c.text)
        if until:
            stops = [
                j for j in range(first, last - len(until) + 1) if [t.key for t in out.toks[j : j + len(until)]] == until
            ]
            if len(stops) != 1:
                continue
            last = stops[0]
            end = out.toks[last].start
        # A combined caption may be followed by the date, signer and
        # form identifier. Require the exact identifier printed beside it.
        if (
            not (label or until or loc.after)
            and x + 1 < len(ref.items)
            and ref.items[x + 1].kind == "sig"
            and word_keys(it.label) == [*title, title[0]]
        ):
            signer = word_keys(ref.items[x + 1].label)
            dated = re.match(r"\s*:?\s*(\d(?:\s*\d){7})\s+(?:[^\W\d_]+\s+){2,4}([A-Z]+-\d+)\b", c.text[start:])
            if dated and signer and title[-len(signer) :] == signer:
                if any(word_keys(h) == word_keys(dated[2]) + title for h in ref.page_text.splitlines()):
                    result[x] = _explicit_slot(out, c, start + dated.start(1), dated[1])
                    continue
        tokens = list(range(first, last))
        if any(out.toks[t].box for t in tokens):
            continue
        if loc.width == 3 and loc.column in (1, 2, 3):
            if c.span_gap:
                continue
            # In a flattened three-line block the explicit middle blank
            # separates the first and last text entries.
            blanks = list(re.finditer(r"\[_{2,}\]", c.text[start:end]))
            if len(blanks) != 1:
                continue
            left = [t for t in tokens if out.toks[t].end <= start + blanks[0].start()]
            right = [t for t in tokens if out.toks[t].start >= start + blanks[0].end()]
            if not left or not right:
                continue
            tokens = (left, [], right)[loc.column - 1]
        if loc.unit == "@" and loc.width == 2 and loc.column in (1, 2):
            if pair := _mail_pair(ref, out, ci, start):
                result[x] = pair[loc.column - 1]
            continue
        # A blank on a repeated multi-part caption can be followed by a
        # labelled component value. Keep it with this occurrence only.
        active_blank = _BLANK_MARK.search(c.text[start:end]) or (
            loc.body_rows > 1 and len(label) > 1 and c.table < 0 and c.text[start:end].strip(" *") == "..."
        )
        if (
            loc.body_rows > 1
            and len(label) > 1
            and not tokens
            and active_blank
            and (j := _next_cell(out, ci)) >= 0
            and not any(g.text.strip() for g in out.cells[ci + 1 : j])
        ):
            name, sep, answer = out.cells[j].text.partition(":")
            part = word_keys(name)
            if (
                sep
                and 0 < len(part) < len(label)
                and (
                    (len(part) == 1 and len(part[0]) >= 3 and part[0] in label)
                    or (len(part) > 1 and (label[: len(part)] == part or label[-len(part) :] == part))
                )
                and word_keys(answer)
                and out.cells[j].text.strip() not in ref.page_text
                and not any(
                    word_keys(item.label) == part or (item.location and word_keys(item.location.option) == part)
                    for item in ref.items
                )
            ):
                result[x] = _line_reading(out, out.cells[j], len(name) + 1)
                continue
        if tokens or active_blank:
            result[x] = Reading(tokens, _span_text(out, tokens))
    return result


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


def _paired_leaders(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two named owner columns follow a dotted leader in the caption column."""
    rows: dict[tuple[str, ...], dict[int, list[int]]] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind == "text" and p and p.anchor and p.row and not p.header and p.width == 3 and p.column in (2, 3):
            rows.setdefault(tuple(word_keys(p.row)), {}).setdefault(p.column, []).append(x)
    results: dict[int, Reading | None] = {}
    if not rows:
        return results
    headings: list[tuple[str, ...]] = []
    previous_heading = False
    for c in out.cells:
        if c.table >= 0 or c.text.startswith("#"):
            headings.clear()
            previous_heading = False
            continue
        if not c.text.strip():
            continue
        if c.text.startswith("**") and c.text.endswith("**"):
            if not previous_heading:
                headings.clear()
            headings.append(tuple(word_keys(c.text)))
            previous_heading = True
            continue
        previous_heading = False
        title, sep, _ = c.text.partition(":")
        fields = rows.get(tuple(word_keys(title)))
        if not sep or not fields or set(fields) != {2, 3} or any(len(xs) != 1 for xs in fields.values()):
            continue
        pair = [fields[i][0] for i in (2, 3)]
        owners = [tuple(word_keys(p.anchor)) for x in pair if (p := ref.items[x].location)]
        if len(set(owners)) != 2 or headings[-2:] != owners or any(h in owners for h in headings[:-2]):
            continue
        # The leader may be omitted. Require a visible slot for each owner,
        # with at least one marker separating a free-text answer from its peer.
        slots = list(re.compile(r"\S+").finditer(c.text, len(title) + 1))
        marked = [bool(re.fullmatch(r"\[_{2,}\]", m[0])) for m in slots]
        if marked != [True, True] and not (len(slots) == 3 and marked[0] and any(marked[1:])):
            results.update(dict.fromkeys(pair))
            continue
        for x, m in zip(pair, slots[-2:], strict=True):
            tokens = [k for k in range(c.first, c.last + 1) if m.start() <= out.toks[k].start < m.end()]
            results[x] = Reading(tokens, m[0]) if x not in results else None
    return results


def _year_first_slots(
    ref: Reference, out: Out, keys: list[tuple[str, ...]], caption: tuple[str, ...], first: int
) -> list[Reading | None]:
    """A numbered date may place its three explicit answers after or between the printed units."""
    owner, units = caption[:-3], caption[-3:]
    if len(owner) < 2 or not owner[0].isdigit() or units not in {("aaaa", "mm", "dd"), ("yyyy", "mm", "dd")}:
        return []
    if any(tuple(word_keys(ref.items[first + j].label)) != (*owner, u) for j, u in enumerate(units)):
        return []
    rows = [i for i, words in enumerate(keys) if words[: len(owner)] == owner]
    # Separate labelled lines remain independent. A complete mask plus
    # another copy of this prompt gives two competing answers.
    if not any(all(u in keys[i] for u in units) for i in rows):
        return []
    if len(rows) != 1:
        return [None] * 3
    i = rows[0]
    c = out.cells[i]
    if c.table >= 0:
        return []
    nxt = _next_cell(out, i)
    if _following_fragment(out, i, ref) or (nxt >= 0 and keys[nxt][:1] and keys[nxt][0] in units):
        return [None] * 3
    start = out.toks[c.first + len(owner) - 1].end
    if _BLANK_MARK.search(c.text[:start]):
        return [None] * 3
    year = r"(\[_{2,}\]|\d{4})"
    short = r"(\[_{2,}\]|\d{1,2})"
    labelled = rf"{units[0]}\s+{year}\s+mm\s+{short}\s+dd\s+{short}"
    ordered = rf"{units[0]}\s+mm\s+dd[:*]*\s+{year}(?:\s+|\s*/\s*){short}(?:\s+|\s*/\s*){short}"
    body = c.text[start:]
    for pattern in (labelled, ordered):
        if date := re.fullmatch(rf"[:*\s]*{pattern}[*\s]*", body, re.I):
            return [_explicit_slot(out, c, start + date.start(j), date[j]) for j in (1, 2, 3)]
    return []


def _partial_date(
    ref: Reference, out: Out, i: int, caption: tuple[str, ...], *, ordered: bool = False
) -> list[Reading | None]:
    """A complete date layout can retain explicit blank units beside an entered number."""
    c = out.cells[i]
    label, _, answer = c.text.partition(":")
    if c.table >= 0 or tuple(word_keys(label)) != caption or _BLANK_MARK.search(label):
        return []
    # Some transcriptions prefix the entire illustrated mask with one blank.
    mask = re.fullmatch(r"\s*\[_{2,}\]\s*\(([^()]+)\)\s*", answer)
    start = len(label) + 1 + (mask.start(1) if mask else 0)
    body = mask[1] if mask else answer
    slot = r"(\[_{2,}\]|_{2,}|__ +__|\d{1,2})"
    year = r"(\[_{2,}\]|_{2,}|__(?: +__){3}|\d{4})"
    date = re.fullmatch(rf"\s*{slot}\s*/\s*{slot}\s*/\s*{year}\s*", body)
    # Without slash separators, require a single marker per blank.
    # Split underscores can belong to individual digits of a single unit.
    if ordered and not date and not mask:
        short = r"(\[_{2,}\]|\d{1,2})"
        date = re.fullmatch(rf"\s*{short}\s+{short}\s+(\[_{{2,}}\]|\d{{4}})\s*", body)
    if not date or (not ordered and "_" not in body) or not re.search(r"\d", body):
        return []
    following = _next_cell(out, i)
    keys = _cell_keys(out, following) if following >= 0 else []
    if ordered and caption[0].isdigit() and keys[:1] == [caption[0]]:
        keys = keys[1:]
        if keys and keys[0].isdigit():
            return [None] * 3
    if _following_fragment(out, i, ref) or (keys and (_date_unit(keys[0]) or (ordered and keys[0] in caption[-3:]))):
        return [None] * 3
    return [
        _explicit_slot(out, c, start + date.start(j), date[j]) if date[j].isdigit() else Reading([], "")
        for j in (1, 2, 3)
    ]


def _wrapped_digit_caption(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An exact two-line caption ending in a parenthesis can own a row of digits."""
    result: dict[int, Reading | None] = {}
    titles = Counter(it.label.casefold() for it in ref.items if it.kind == "text")
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.table >= 0 or it.ctx:
            continue
        label = it.label.casefold()
        parts = re.fullmatch(r"(\w+) (\([^()]+\))", label)
        if not parts or titles[label] != 1:
            continue
        for i, c in enumerate(out.cells[:-1]):
            b = out.cells[i + 1]
            if c.table >= 0 or b.table >= 0 or c.text.casefold().strip() != parts[1]:
                continue
            right, _, value = b.text.partition(":")
            if right.casefold().strip() != parts[2] or not re.fullmatch(r"\s*\d(?:\s+\d){2,}\s*", value):
                continue
            # A second printing may use a shortened caption on one line.
            key = word_keys(parts[1])
            if len(key) == 1 and sum(t.key == key[0] for t in out.toks) == 1:
                result[x] = None if _following_fragment(out, i + 1) else _line_reading(out, b, len(right) + 1)
    return result


def _trailing_input_series(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind the unlabelled final slot after a full run of captioned address components."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not loc.anchor or loc.width < 4 or loc.column != loc.width:
            continue
        first = x + 1 - loc.width
        if first < 0 or any(q.kind != "text" or q.table >= 0 for q in ref.items[first : x + 1]):
            continue
        # The complete labels and the exact slot count distinguish a last
        # detail line from another field or a missing component.
        labels = [re.escape(q.label).replace("）", r"\s*）") for q in ref.items[first:x]]
        anchor = word_keys(loc.anchor)
        for ci, c in enumerate(out.cells):
            if c.table >= 0 or not (header := re.match(r"([^:：]+)[:：]", c.text)) or word_keys(header[1]) != anchor:
                continue
            lines = [c]
            if not c.text[header.end() :].strip():
                lines = out.cells[ci + 1 : ci + loc.width + 1]
            if len(lines) not in (1, loc.width) or any(row.table >= 0 for row in lines):
                continue
            value = r"(\[_{2,}\]|[^\s:：]+)"
            patterns = [value + r"\s+" + caption for caption in labels] + [value]
            if len(lines) == 1:
                patterns = [re.escape(header[0]) + r"\s*" + r"\s+".join(patterns)]
            elif not re.match(value + r"\s+", lines[0].text):
                patterns = [caption + r"[:：]\s*" + value for caption in labels] + [value]
            matches = []
            for line, pattern in zip(lines, patterns, strict=True):
                if not (m := re.fullmatch(pattern + r"\s*", line.text)):
                    break
                for j, text in enumerate(m.groups(), 1):
                    ts = [t for t in range(line.first, line.last + 1) if m.start(j) <= out.toks[t].start < m.end(j)]
                    matches.append(Reading(ts, text))
            if len(matches) == loc.width:
                for i, rd in enumerate(matches, first):
                    result[i] = rd if i not in result else None
    return result


def _segmented_record_ids(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Two-line records may put segmented identifiers under their own lower heading."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or loc.unit != "-" or not loc.header or not loc.row:
            continue
        if loc.number not in ("1", "2", "3") or not 1 < loc.column <= loc.width:
            continue
        for grid in out.grids:
            start = len(grid) - 2 * loc.body_rows
            if (
                not 1 <= loc.body_row <= loc.body_rows
                or start < 2
                or any(len(row) != loc.width or -1 in row for row in grid)
            ):
                continue
            col = loc.column - 1
            if _cell_keys(out, grid[0][0]) != word_keys(loc.anchor) or _cell_keys(
                out, grid[start - 1][col]
            ) != word_keys(loc.header):
                continue
            # A rowspan binds the lower slot to the same printed record.
            fields = grid[start::2]
            j = loc.body_row - 1
            lower = grid[start + 2 * j + 1]
            cell = out.cells[lower[col]]
            labels = [_cell_keys(out, row[0]) for row in fields]
            if (
                labels[j] != word_keys(loc.row)
                or labels.count(labels[j]) != 1
                or not out.cells[lower[0]].rowspanned
                or _merged_cell(out, lower[col])
            ):
                results[x] = None
                continue
            # Keep both separators. A lone hyphen or two punctuation marks
            # with no explicit component do not establish three answers.
            match = re.fullmatch(r"\s*(\d+|\[_{2,}\])?\s*-\s*(\d+|\[_{2,}\])\s*-\s*(\d+|\[_{2,}\])?\s*", cell.text)
            if not match or x in results:
                results[x] = None
                continue
            index = int(loc.number)
            a, b = match.span(index)
            tokens = [j for j in range(cell.first, cell.last + 1) if a <= out.toks[j].start < b]
            results[x] = Reading(tokens, match[index] or "")
    return results


def _compact_id_columns(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover the printed column index when every row joins a code to its answer."""
    results: dict[int, Reading | None] = {}
    if not out.grids:
        return results
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.header or not p.body_row or not re.fullmatch(r"[A-Z]\d+", p.row):
            continue
        for grid in out.grids:
            if len(grid) != p.body_rows + 1 or not 1 <= p.body_row < len(grid) or len(grid[0]) >= p.width:
                continue
            if any(len(row) != len(grid[0]) or -1 in row or any(_merged_cell(out, ci) for ci in row) for row in grid):
                continue
            # Expand each code back to one printed column. All records must
            # have the same code positions, and each code must occur once.
            markers = [[re.match(r"\s*([A-Z]\d+)\s+(?=\S)", out.cells[ci].text) for ci in row] for row in grid[1:]]
            shape = [bool(m) for m in markers[0]]
            if sum(shape) + len(shape) != p.width or any([bool(m) for m in row] != shape for row in markers):
                continue
            codes = [m[1] for row in markers for m in row if m]
            if len(codes) != len(set(codes)) or p.row not in codes:
                continue
            marker = ""
            column = 0
            for j, m in enumerate(markers[p.body_row - 1]):
                if m:
                    marker = m[1]
                    column += 1
                column += 1
                if column == p.column and marker == p.row and _cell_keys(out, grid[0][j]) == word_keys(p.header):
                    c = out.cells[grid[p.body_row][j]]
                    start = m.end() if m else 0
                    rd = _explicit_slot(out, c, start, c.text[start:]) if c.text.strip() else Reading([], "")
                    results[x] = rd if x not in results else None
    return results


def _flat_grid_blanks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover named grid rows printed as a row code followed by explicit markers."""
    rows: dict[str, dict[int, tuple[int, str]]] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.row or not p.header or not 1 <= p.column <= p.width:
            continue
        row = rows.setdefault(p.row, {})
        if p.column in row:
            return {}
        row[p.column] = (x, p.header)
    results: dict[int, Reading | None] = {}
    for code, columns in rows.items():
        width = len(columns)
        if width < 2 or columns.keys() != set(range(1, width + 1)):
            continue
        fields = [columns[j] for j in range(1, width + 1)]
        if any(not (p := ref.items[x].location) or p.width != width for x, _ in fields):
            continue
        headers = [field for _, field in fields]
        if len(set(headers)) != width:
            continue
        title = word_keys(" ".join(headers))
        active = False
        for i, c in enumerate(out.cells):
            if c.table >= 0 or not c.text.strip():
                active = False
                continue
            row_id, sep, values = c.text.partition(":")
            if row_id.strip() not in rows or not sep:
                active = _cell_keys(out, i) == title
                continue
            if row_id.strip() != code:
                continue
            # Explicit markers can delimit one free-text answer. A duplicate
            # row or shortened sequence leaves the intended slots ambiguous.
            slots = [m for m in re.finditer(r"\[_{2,}\]|[^\[]+|\[(?!_{2,}\])", values) if m[0].strip()]
            valid = active and len(slots) == width and sum(not re.fullmatch(r"\[_{2,}\]", m[0]) for m in slots) <= 1
            for j, (x, _) in enumerate(fields):
                if not valid or x in results:
                    results[x] = None
                    continue
                start = len(row_id) + 1 + slots[j].start()
                results[x] = _explicit_slot(out, c, start, slots[j][0])
    return results


def _segmented_entries(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Collect fixed-width entries split into digit boxes or short lists.

    A header with a width but no column describes one entry spanning all
    printed positions. An optional literal separator occupies positions too.
    """
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.header or not p.width or p.column or p.anchor or p.row or p.body_row:
            continue
        header = word_keys(p.header)
        if len(header) < 2:
            continue
        seen: set[str] = set()
        # A date split into day, month and year may repeat its complete
        # title once per part. Require all three adjacent, distinct slots.
        if p.width == 8 and not p.unit:
            matches = [i for i in range(len(out.cells)) if _cell_keys(out, i)[: len(header)] == header]
            if len(matches) == 3 and all(_next_cell(out, a) == b for a, b in zip(matches, matches[1:], strict=False)):
                parts = [_cell_tokens(out, i)[len(header) :] for i in matches]
                if all(
                    len(ts) == 1 and re.fullmatch(r"\d{" + str(length) + "}", out.toks[ts[0]].key)
                    for ts, length in zip(parts, (2, 2, 4), strict=True)
                ):
                    indices = [ts[0] for ts in parts]
                    result[x] = Reading(indices, " ".join(out.toks[j].key for j in indices))
                    continue
        part = "(?:" + re.escape(p.unit) + r"\s*)?" if p.unit else ""
        fragment = re.compile(r"\s*(?:[-*]\s*:?)?\s*" + part + r"/?\s*\d[\d\s/]*")
        for ci, c in enumerate(out.cells):
            keys = _cell_keys(out, ci)
            size = len(header)
            # A TeX command around the complete title adds a word token.
            # Only a standalone caption can own the following split date.
            wrapped = (
                c.table < 0
                and p.width == 8
                and not p.unit
                and len(keys) == c.last - c.first + 1
                and keys == ["textbf", *header]
                and re.fullmatch(r"\s*(\$?)\s*\\textbf\{[^{}]+\}\s*\1\s*", c.text)
            )
            if wrapped:
                size += 1
            elif keys[:size] != header:
                # A numbered row may put the number in its own stub cell.
                if (
                    not _isdigits(header[0])
                    or c.table < 0
                    or c.col != 1
                    or keys != header[1:]
                    or _cell_keys(out, ci - 1) != header[:1]
                ):
                    continue
                size -= 1
            ts = _cell_tokens(out, ci)[size:]
            if c.table < 0 and not ts:
                j = _next_cell(out, ci)
                while j >= 0 and len(ts) <= p.width:
                    row = out.cells[j]
                    if not fragment.fullmatch(row.text):
                        break
                    ts.extend(_cell_tokens(out, j))
                    j = _next_cell(out, j)
            elif c.table >= 0:
                grid = out.grids[c.table]
                cols = grid[c.row][c.col + 1 :]
                trailing = [t for j in cols if j >= 0 for t in _cell_tokens(out, j)]
                # When the caption covers the final two columns, its two
                # inputs can also be on the row immediately beneath them.
                if (
                    p.unit
                    and not trailing
                    and len(cols) == 1
                    and cols[0] >= 0
                    and (len(ts) == 1 or (not ts and out.cells[cols[0]].colspanned))
                    and c.row + 1 < len(grid)
                ):
                    trailing = [t for j in grid[c.row + 1][c.col :] if j >= 0 for t in _cell_tokens(out, j)]
                ts.extend(trailing)
            chunks = [out.toks[j].key for j in ts]
            if wrapped and [len(chunk) for chunk in chunks] != [2, 2, 4]:
                result[x] = None
                break
            if len(ts) == 6 and [_date_unit(k) for k in chunks[::2]] == ["d", "m", "y"]:
                ts, chunks = ts[1::2], chunks[1::2]
                # Compact comparison cannot distinguish 11/07 from 1/107.
                # Explicit unit labels establish the component boundaries.
                if p.width == 8 and not p.unit and (len(chunks[0]) > 2 or len(chunks[1]) > 2 or len(chunks[2]) > 4):
                    result[x] = None
                    break
            text = "".join(chunks)
            seen.add(text)
            if len(seen) > 1:
                result[x] = None
                break
            literal = re.escape(p.unit.casefold())
            if len(text) != p.width or not re.fullmatch(r"\d+" + literal + r"\d+", text):
                continue
            result[x] = Reading(ts, " ".join(chunks))
    return result


def _separate_details(ref: Reference, out: Out, x: int, amount: int, anchor: str) -> Reading | None:
    """One response line between a detached amount and the next printed instruction."""
    detail = _next_cell(out, amount)
    following = _next_cell(out, detail) if detail >= 0 else -1
    if following < 0 or any(out.cells[i].text.strip() for i in range(amount + 1, following) if i != detail):
        return None
    # In the source the full prompt and the following printed text are
    # adjacent. In the output exactly two answers may intervene.
    title, boundary = word_keys(anchor), _cell_keys(out, following)
    printed = " " + " ".join(word_keys(ref.page_text)) + " "
    if not title or len(boundary) < 6 or printed.count(" " + " ".join(title + boundary) + " ") != 1:
        return None
    if sum(_cell_keys(out, i)[: len(title)] == title for i in range(len(out.cells))) != 1:
        return None
    c = out.cells[detail]
    if c.text.lstrip().startswith("#") or any(t.box for t in out.toks[c.first : c.last + 1]):
        return None
    name, sep, body = c.text.partition(":")
    if sep:
        # A local caption must name this particular part of the prompt.
        keys = word_keys(name)
        part = word_keys(ref.items[x].label.partition("(")[0])
        if not keys or keys != part[-len(keys) :] or any(k not in title for k in keys) or not body.strip():
            return None
    value = body if sep else name
    if _BLANK_MARK.search(value) and not _BLANK_MARK.fullmatch(value.strip()):
        return None
    return _explicit_slot(out, c, len(name) + 1 if sep else 0, value)


def _anchored_tail_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Use a printed caption to bound a signature marker or an amount followed by details."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if not p or not p.anchor or p.header or p.number or p.row or p.until:
            continue
        if it.kind == "sig" and not p.width:
            pattern = r"\s*:\s*(\[signature:\s*[^\W\d_][^\[\]]*\]|\[_{2,}\])"
            group = 1
        elif it.kind == "text" and p.unit and p.unit != "@" and p.width == 2 and p.column in (1, 2):
            # A second caption can repeat just the amount. An omitted or
            # wrapped description cannot hide a contradictory amount.
            pattern = re.escape(p.unit) + r"\s*([-+−]?\d[\d,.]*|\[_{2,}\])(?:\s+(\S.*?))?"
            group = p.column
        else:
            continue
        caption = r"\**\s+\**".join(map(re.escape, p.anchor.split()))
        lead = r"\s*\**" + caption + r"\**"
        for i, c in enumerate(out.cells):
            if c.table >= 0 or not c.text.strip():
                continue
            j = i
            if it.kind == "text" and re.fullmatch(lead + r"\s*:?\s*", c.text, re.I):
                j = _next_cell(out, i)
                if j < 0 or out.cells[j].table >= 0:
                    continue
                c = out.cells[j]
                prefix = r"\s*"
            else:
                prefix = lead + (r"(?:\s*:\s*|\s+)" if it.kind == "text" else "")
            m = re.fullmatch(prefix + pattern + r"\s*", c.text, re.I)
            if m and group == 2 and not m[2] and j != i:
                if rd := _separate_details(ref, out, x, j, p.anchor):
                    result[x] = rd if x not in result else None
            if not m or not m[group]:
                continue
            offset = m.start(group)
            tokens = [j for j in range(c.first, c.last + 1) if offset <= out.toks[j].start < offset + len(m[group])]
            result[x] = Reading(tokens, m[group]) if x not in result else None
    return result


def _repeated_unit_inputs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An option with a dotted write-in can repeat its unit and caption before an explicit blank."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.anchor or p.width or p.number or p.until or not p.unit or not x:
            continue
        peer = ref.items[x - 1]
        if peer.kind != "box" or not peer.label.rstrip(".").endswith(p.anchor.rstrip(".")):
            continue
        for i, c in enumerate(out.cells[:-1]):
            if c.table >= 0 or c.last < c.first or not out.toks[c.first].box:
                continue
            title = c.text[out.toks[c.first].end :].strip()
            gap = re.search(r"\.{3,}|…", title)
            if not gap or p.anchor != " ".join((title[: gap.start()] + " " + title[gap.end() :]).split()):
                continue
            if not (title[: gap.start()].rstrip().endswith(p.unit) or title[gap.end() :].lstrip().startswith(p.unit)):
                continue
            child = out.cells[i + 1]
            if child.table >= 0 or not (m := re.fullmatch(r"(.+?)\s+\[_{2,}\]", child.text)):
                continue
            if len(word_keys(m[1])) >= 3 and p.unit in m[1].split() and p.anchor.startswith(m[1] + " "):
                matches = sum(r.text.startswith(m[1] + " ") for r in out.cells if r.table < 0)
                result[x] = Reading([], "") if x not in result and matches == 1 else None
    return result


def _listed_digits(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Collect indented, unlabelled digit boxes owned by one list heading."""
    results: dict[int, Reading | None] = {}
    child = re.compile(r"( +)[-+*] +: +(\d|\[_{2,}\])\s*")
    if not any(" : " in c.text and child.fullmatch(c.text) for c in out.cells):
        return results
    titles = [word_keys(it.label) for it in ref.items]
    labels = [word_keys(c.text.partition(":")[0]) for c in out.cells]
    for i, c in enumerate(out.cells[:-1]):
        head = re.fullmatch(r"( *)[-+*] +\**[^:*]+:\**\s*", c.text)
        if c.table >= 0 or not head or not (first := child.fullmatch(out.cells[i + 1].text)):
            continue
        name = labels[i]
        if len(first[1]) <= len(head[1]) or not name or titles.count(name) != 1:
            continue
        if sum(label[: len(name)] == name for label in labels) != 1 or _BLANK_MARK.search(c.text):
            continue
        x = titles.index(name)
        it = ref.items[x]
        loc = it.location
        if it.kind != "text" or it.ctx or it.table >= 0 or it.indexed_cell or x + 1 == len(titles):
            continue
        j = i + 1
        digits = []
        while j < len(out.cells) and out.cells[j].table < 0:
            slot = child.fullmatch(out.cells[j].text)
            if not slot or slot[1] != first[1]:
                break
            if slot[2].isdigit():
                if out.cells[j].first != out.cells[j].last:
                    break
                digits.append(out.cells[j].first)
            j += 1
        count = j - i - 1
        if count < 2 or len(digits) not in (0, count):
            continue
        # The next named sibling, optionally preceded by a printed
        # separator, must close the entire run without any other response.
        while j < len(labels) and not out.cells[j].text.strip():
            j += 1
        if j == len(labels) or out.cells[j].table >= 0:
            continue
        if loc:
            if not loc.anchor or not loc.until or word_keys(loc.option or loc.anchor) != name or loc.after:
                continue
            if loc.number or loc.unit or loc.header or loc.width or loc.body_rows or loc.row:
                continue
            if loc.option:
                prior = word_keys(loc.anchor)
                prev = next((p for p in range(i - 1, -1, -1) if out.cells[p].text.strip()), -1)
                if (
                    labels.count(prior) != 1
                    or labels.index(prior) >= prev
                    or _cell_keys(out, prev) != word_keys(loc.until)
                ):
                    continue
                if any(labels[h] for h in range(labels.index(prior) + 1, prev)):
                    continue
            elif _cell_keys(out, j) + titles[x + 1] == word_keys(loc.until):
                j = _next_cell(out, j)
            else:
                continue
        if j >= 0 and labels[j] and labels[j] == titles[x + 1] and re.match(r"\s*[-+*] +\S", out.cells[j].text):
            results[x] = Reading(digits, "".join(out.toks[t].key for t in digits))
    return results


def _anchored_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a subcaption in a bounded section, or N adjacent slots below a printed heading."""
    results = _listed_digits(ref, out)
    for x, it in enumerate(ref.items):
        if x in results:
            continue
        loc = it.location
        if it.kind != "text" or not loc or not loc.anchor or loc.header or loc.row:
            continue
        if loc.number or not ((loc.width and loc.after) or (loc.option and loc.until)):
            continue
        heading, caption, end = map(word_keys, (loc.anchor, loc.option, loc.until))
        if not heading or (end and not caption):
            continue
        starts = [i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i) == heading]
        # A numbered heading and its digit caption can share the input row.
        inline = not starts and bool(caption) and not end and loc.width > 1
        if inline:
            caption = heading + caption
            starts = [
                i for i, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, i)[: len(caption)] == caption
            ]
        # The heading may be repeated as a list item with its own
        # fill line, followed immediately by the second labelled slot.
        if len(starts) == 2 and end and not loc.after and _next_cell(out, starts[0]) == starts[1]:
            slot = _next_cell(out, starts[1])
            if (
                slot >= 0
                and not _BLANK_MARK.search(out.cells[starts[0]].text)
                and _BLANK_MARK.search(out.cells[starts[1]].text)
                and _cell_keys(out, slot) in (caption, caption + end)
                and re.search(r"\[_{2,}\]\s*$", out.cells[slot].text)
                and not any(t.box for t in out.toks[out.cells[slot].first : out.cells[slot].last + 1])
                and sum(_cell_keys(out, i)[: len(caption)] == caption for i in range(len(out.cells))) == 1
            ):
                results[x] = Reading([], "")
                continue
        if len(starts) != 1:
            if starts:
                results[x] = None
            continue
        first = starts[0]
        if end:
            stops = [i for i in range(first + 1, len(out.cells)) if _cell_keys(out, i)[: len(end)] == end]
            if not stops or any(c.table >= 0 for c in out.cells[first + 1 : stops[0]]):
                continue
            # A repeated alternative separator can bracket a single
            # caption on its own line, as in "Phone / or Fax: / or".
            if len(stops) == 2 and len(end) == 1 and not loc.after and _cell_keys(out, stops[1]) == end:
                rows = [out.cells[i] for i in range(*stops) if out.cells[i].text.strip()]
                if (
                    1 <= len(rows) <= 2
                    and all(c.table < 0 and not c.fill and not c.blank_tag for c in rows)
                    and not any(_cell_keys(out, j)[: len(caption)] == caption for j in range(first + 1, stops[0]))
                    and rows[-1].text.rstrip().endswith(":")
                    and word_keys(" ".join(c.text for c in rows)) == end + caption
                    and not any(t.box for t in out.toks[rows[0].first : rows[-1].last + 1])
                ):
                    results[x] = Reading([], "")
                    continue
            section = [i for i in range(first + 1, stops[0]) if out.cells[i].text.strip()]
            if loc.after:
                # The last unlabelled blank belongs to this numbered record only
                # when every preceding caption in the record has its own slot.
                if (
                    len(section) >= 3
                    and re.fullmatch(r"\s*\[_{2,}\]\s*", out.cells[section[-1]].text)
                    and all(re.search(r"\[_{2,}\]\s*$", out.cells[i].text) and _cell_keys(out, i) for i in section[:-1])
                    and [k for i in section[:-1] for k in _cell_keys(out, i)] == caption
                ):
                    results[x] = Reading([], "")
                continue
            lines = []
            for i in section:
                keys = _cell_keys(out, i)
                if keys[: len(caption)] != caption:
                    continue
                # A standalone checkbox with the same label has its own mark.
                if keys == caption and out.toks[out.cells[i].first].box and not out.cells[i].fill:
                    continue
                lines.append(i)
            # A repeated heading can place both endpoints after its printed
            # instruction. Only a single complete pair establishes ownership.
            if (
                not lines
                and x
                and len(heading) >= 2
                and len(caption) == 1
                and len(stops) == 1
                and ref.items[x - 1].kind == "text"
                and word_keys(ref.items[x - 1].label) == heading
            ):
                index = _next_cell(out, stops[0])
                if index >= 0 and out.cells[index].table < 0 and _cell_keys(out, index)[: len(heading)] == heading:
                    cell = out.cells[index]
                    start = out.toks[cell.first + len(heading) - 1].end
                    pair = re.fullmatch(r"\s*:\s*+(?:(\S+)\s+)?(\w+)\s*:\s*(\S*)\s*", cell.text[start:])
                    if (
                        pair
                        and word_keys(pair[2]) == caption
                        and [k for j in section for k in _cell_keys(out, j)] in ([], end)
                        and not any(t.box for t in out.toks[out.cells[first].first : cell.last + 1])
                        and sum(_cell_keys(out, j)[: len(heading)] == heading for j in range(len(out.cells))) == 2
                        and not any(_cell_keys(out, j)[:1] == caption for j in range(len(out.cells)))
                    ):
                        results[x - 1] = _explicit_slot(out, cell, start + pair.start(1), pair[1]) if pair[1] else None
                        results[x] = _explicit_slot(out, cell, start + pair.start(3), pair[3])
                        continue
            # The next heading can precede a detached pair of measurements.
            # Both units must be unique and printed with their own numbers.
            if not section and x and len(caption) == 1 and word_keys(it.label) == caption:
                before = ref.items[x - 1]
                prior = word_keys(before.label)
                if (
                    before.kind == "text"
                    and before.ctx == it.ctx
                    and len(prior) == 1
                    and prior != caption
                    and all(sum(word_keys(q.label) == [k] for q in ref.items) == 1 for k in prior + caption)
                    and all(sum(t.key == k for t in out.toks) == 1 for k in prior + caption)
                ):
                    pattern = re.escape(before.label) + r"\s+`?\d+`?\s+" + re.escape(it.label) + r"\s+`?(\d+)`?"
                    for c in out.cells[stops[0] + 1 :]:
                        if c.table < 0 and (m := re.fullmatch(pattern, c.text.strip(), re.I)):
                            results[x] = Reading([c.last], m[1])
                            break
                    if x in results:
                        continue
            if not lines and it.ctx and len(caption) == 1 and x + 1 < len(ref.items):
                # A nested subcaption can follow a section number or a
                # preceding blank. A label beside it must be its sibling.
                hits = [j for i in section for j in _cell_tokens(out, i) if out.toks[j].key == caption[0]]
                if len(hits) == 1:
                    [j] = hits
                    cell = out.cells[out.tcell[j]]
                    previous = cell.text[: out.toks[j].start].rstrip()
                    sibling_item = ref.items[x + 1]
                    sibling = word_keys(sibling_item.label)
                    tail = cell.text[out.toks[j].end : out.toks[j + 1].start if j < cell.last else None]
                    numbered = (
                        j == cell.last and j > cell.first and heading[0].isdigit() and out.toks[j - 1].key == heading[0]
                    )
                    adjacent = (
                        previous.endswith("___")
                        and sibling_item.ctx == it.ctx
                        and sibling
                        and j + len(sibling) <= cell.last
                        and [t.key for t in out.toks[j + 1 : j + 1 + len(sibling)]] == sibling
                    )
                    if (numbered or adjacent) and re.fullmatch(r"\s*:\s*_{3,}\s*", tail):
                        results[x] = Reading([], "")
                        continue
            if len(lines) != 1:
                results[x] = None
                continue
            ci = lines[0]
        else:
            ci = first if inline else _next_cell(out, first)
            if ci < 0 or _cell_keys(out, ci)[: len(caption)] != caption:
                continue
        c = out.cells[ci]
        tokens = _cell_tokens(out, ci)
        offset = out.toks[tokens[len(caption) - 1]].end if caption else 0
        if caption:
            gap = re.match(r"[:)*.]*\s+", c.text[offset:])
            if not gap:
                continue
            offset += gap.end()
        raw = c.text[offset:].strip()
        if not loc.width:
            if raw:
                results[x] = _line_reading(out, c, offset)
            continue
        if not 1 <= loc.column <= loc.width:
            continue
        # Digit boxes can be compact or spaced. For parenthesized
        # codes the tokenizer maps some empty parentheses to ☐.
        ix = loc.column - 1
        group = r"(?:\s*(?:\(\s*\w*\s*\)|☐))+\s*"
        if caption:
            digits = raw.replace(" ", "")
            if not digits.isdigit() or len(digits) != loc.width or len(tokens) - len(caption) not in (1, loc.width):
                continue
            t = tokens[len(caption) + ix] if len(tokens) == len(caption) + loc.width else c.last
            value = Reading([t], digits[ix], token_fragment=True)
        else:
            if not re.fullmatch(group, raw):
                continue
            parts = re.findall(r"\(\s*(\w*)\s*\)|☐", raw)
            if len(parts) != loc.width or sum(bool(x) for x in parts) != len(tokens):
                continue
            pos = sum(bool(x) for x in parts[:ix])
            value = Reading([tokens[pos]], parts[ix]) if parts[ix] else Reading([], "")
        following = _next_cell(out, ci)
        if following >= 0 and (
            _cell_keys(out, following)[: len(caption)] == caption
            if caption
            else re.fullmatch(group, out.cells[following].text)
        ):
            results[x] = None
        else:
            results[x] = value
    return results


def _following_fragment(out: Out, i: int, composite: Reference | None = None) -> bool:
    """A second numeric answer can be wrapped in Markdown or a closing parenthesis."""
    following = _next_cell(out, i)
    if following < 0:
        return False
    tail = out.cells[following].text.strip(" -*\t:`")
    # A wrapped date or ID can contradict a single blank for a grouped input.
    # Require the entire adjacent line and preserve printed examples and form codes.
    if composite is not None and following == i + 1 and tail not in composite.page_text:
        if re.fullmatch(r"\d{1,2}\. *\d{1,2}\. *\d{4}", tail):
            return True
        if re.fullmatch(r"\d{1,2} [^\W\d_]+ \d{4}", tail) and any(k in MONTHS for k in word_keys(tail)):
            return True
        if code := re.fullmatch(r"([A-Za-z]{1,3}) ?\d{5,}[A-Za-z]?", tail):
            prefix = word_keys(code[1])
            if all(word_keys(it.label) != prefix for it in composite.items):
                return True
    # Leave the next printed question number with its own answer.
    if re.match(r"\d+\.(?:\s|$)", tail):
        return False
    return bool(re.fullmatch(r"[\s\d./(),*+_\[\]−–-]+|[A-Za-z]+\d{4,}\)?|[☐☒]", tail))


def _blank_parts(text: str, size: int) -> bool:
    """One explicit blank covers the composite, or each component needs its own slot."""
    markers = re.split(r"\[ *_{2,} *\]|_{3,}", text.strip())
    return (
        len(markers) - 1 in (1, size)
        and not markers[0]
        and not markers[-1].strip(" )")
        and all(re.fullmatch(r"[\s/–-]*", gap) for gap in markers[1:-1])
    )


def _numbered_decimal_parts(
    out: Out, keys: list[tuple[str, ...]], amounts: dict[tuple[str, ...], tuple[int, int]]
) -> dict[int, Reading | None]:
    """A numbered amount with a printed decimal comma has two components but one outer box."""
    rows: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for title in amounts:
        for i, words in enumerate(keys):
            c = out.cells[i]
            if c.table >= 0 or words[: len(title)] != title or c.last - c.first + 1 != len(words):
                continue
            end = out.toks[c.first + len(title) - 1].end
            if c.text[end:].startswith("."):
                rows.setdefault(title, []).append((i, end))
    if not any(
        re.match(r"\.\s*:?\s*(?:\[_{2,}\]|,?\d+)", out.cells[i].text[end:])
        for cells in rows.values()
        for i, end in cells
    ):
        return {}
    # Repeated, missing or malformed IDs cannot borrow either component
    # from a sibling caption. Match the complete line before using any part.
    result: dict[int, Reading | None] = {x: None for pair in amounts.values() for x in pair}
    for title, hits in rows.items():
        if len(hits) != 1:
            continue
        [(i, end)] = hits
        c = out.cells[i]
        if _following_fragment(out, i):
            continue
        parts = re.fullmatch(r"\.\s*:?\s*(\d+|\[_{2,}\])?\s*(?:,\s*(\d{1,2}|\[_{2,}\]))?\s*", c.text[end:])
        if not parts:
            continue
        if parts[1] and parts[1].startswith("[") and not parts[2]:
            a, b = amounts[title]
            result[a] = result[b] = Reading([], "")
            continue
        for j, x in enumerate(amounts[title], 1):
            if parts[j]:
                tokens = [t for t in _cell_tokens(out, i) if out.toks[t].start == end + parts.start(j)]
                result[x] = Reading(tokens, parts[j] if tokens else "")
    return result


def _listed_parts(
    ref: Reference, out: Out, hits: list[int], caption: tuple[str, ...], first: int, size: int
) -> list[Reading | None]:
    """A parser may repeat a prompt for every digit group or list each below it."""
    if len(hits) not in (1, size) or any(out.cells[h].table >= 0 for h in hits):
        return []
    i = hits[0]
    repeated = len(hits) == size
    units: list[str] = []
    if not repeated:
        c = out.cells[i]
        if _cell_keys(out, i) != list(caption) or not c.text.rstrip(" *").endswith(":") or _BLANK_MARK.search(c.text):
            return []
        i = _next_cell(out, i)
        if size == 3 and i >= 0 and ":" in out.cells[i].text and word_keys(out.cells[i].text.partition(":")[0]):
            # A date split into named children must retain every unit in
            # the annotated order. A bare list may use an empty key instead.
            units = [_date_unit(it.label.rsplit(" — ", 1)[-1]) for it in ref.items[first : first + size]]
            if set(units) != {"d", "m", "y"}:
                return []
    parts: list[Reading | None] = []
    for pos in range(size):
        if i < 0 or (repeated and i != hits[pos]):
            return []
        cell = out.cells[i]
        if cell.table >= 0:
            return []
        if repeated:
            if cell.last < cell.first + len(caption) - 1:
                return []
            start = out.toks[cell.first + len(caption) - 1].end
            if _BLANK_MARK.search(cell.text[:start]):
                return []
            match = re.fullmatch(r"[.:*\s☏)]*(\d+|\[_{2,}\]|_{3,})\s*\)?\s*", cell.text[start:])
        elif units:
            name, sep, _ = cell.text.partition(":")
            if not sep or _date_unit(name) != units[pos]:
                return []
            start = len(name) + 1
            match = re.fullmatch(r"\s*(\d+|\[_{2,}\]|_{3,})\s*", cell.text[start:])
        else:
            start = 0
            match = re.fullmatch(r"\s*[-*+]\s+(?::\s*)?(\d+|\[_{2,}\]|_{3,})\s*", cell.text)
        if not match or any(t.box for t in out.toks[cell.first : cell.last + 1]):
            return []
        parts.append(_explicit_slot(out, cell, start + match.start(1), match[1]))
        last = i
        i = _next_cell(out, i)
    if units and i >= 0 and _date_unit(out.cells[i].text.partition(":")[0]) in units:
        return []
    return [] if _following_fragment(out, last, ref) else parts


def _bounded_parts(
    out: Out,
    keys: list[tuple[str, ...]],
    hits: list[int],
    caption: tuple[str, ...],
    boundary: str,
) -> list[Reading | None]:
    """Two prompts share one undivided input before a separate labelled control."""
    missing: list[Reading | None] = [None, None]
    until = tuple(word_keys(boundary))
    if len(caption) != 2 or len(until) < 2:
        return missing
    # A parser can label each component separately. Require consecutive
    # prompts and the closing control, including for the rendered reference.
    prefix = caption if hits else ()
    left_key, right_key = prefix + caption[:1], prefix + caption[1:]
    if len(hits) in (0, 2):
        for i, words in enumerate(keys):
            if words[: len(left_key)] != left_key or out.cells[i].table >= 0:
                continue
            j = _next_cell(out, i)
            if j < 0 or keys[j][: len(right_key)] != right_key or hits and hits != [i, j]:
                continue
            k = _next_cell(out, j)
            if k >= 0 and keys[k][: len(until)] == until:
                return []
    if not hits:
        return missing
    for i in hits:
        c = out.cells[i]
        if c.last < c.first + 1 or any(t.box for t in out.toks[c.first : c.first + 2]):
            return missing
        end = out.toks[c.first + 1].end
        if _BLANK_MARK.search(c.text[:end]):
            return missing
        tail = c.text[end:]
        stops = [j for j in range(2, len(keys[i])) if keys[i][j : j + len(until)] == until]
        if len(stops) == 1 and c.table < 0:
            tail = c.text[end : out.toks[c.first + stops[0]].start].rstrip(" |")
        elif c.table < 0:
            # Even one line between prompts can contain a wrapped answer.
            j = _next_cell(out, i)
            if j < 0 or keys[j][: len(until)] != until:
                return missing
        else:
            grid = out.grids[c.table]
            j = next((k for row in grid[c.row :] for k in row if k > i and keys[k]), -1)
            if j < 0 or keys[j][: len(until)] != until:
                return missing
            # A two-column table can show answers below their headers.
            if out.cells[j].row + 1 < len(grid):
                if len(grid) != 2 or len(grid[0]) != 2 or len(grid[1]) != 2 or c.col or grid[1][0] < 0:
                    return missing
                c = out.cells[grid[1][0]]
                if tail.strip() or c.colspanned or c.rowspanned:
                    return missing
                tail = c.text
                end = 0
        body = tail.lstrip(" :*\t|")
        if not body.strip() or _blank_parts(body, 2):
            continue
        # A comma in the answer separates the two entered components.
        if len(hits) != 1 or body.count(",") != 1:
            return missing
        left, right = body.split(",")
        pos = end + len(tail) - len(body)
        return [_explicit_slot(out, c, pos, left), _explicit_slot(out, c, pos + len(left) + 1, right)]
    return [Reading([], ""), Reading([], "")]


def _whole_input_blanks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An explicit blank for one printed input can cover its individual digit groups.

    The annotation lists every component, in order, and the complete printed caption.
    Distinct prompts (even day, month and year) have no such common input. A partial
    sequence of answers must still be read one component at a time.
    """
    parts: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[int, int, int]]] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind == "text" and loc and loc.part_of:
            owner = tuple(word_keys(loc.part_of)), tuple(word_keys(loc.header))
            parts.setdefault(owner, []).append((x, loc.column, loc.width))
    if not parts:
        return {}

    result: dict[int, Reading | None] = {}
    amounts: dict[tuple[str, ...], tuple[int, int]] = {}
    keys = [tuple(_cell_keys(out, i)) for i in range(len(out.cells))]
    for (caption, header), members in parts.items():
        first = members[0][0]
        size = len(members)
        if not caption or size < 2 or any(row != (first + j, j + 1, size) for j, row in enumerate(members)):
            continue
        if (
            size == 2
            and not header
            and caption[-1].isdigit()
            and all((p := ref.items[x].location) and p.unit == "," for x, _, _ in members)
        ):
            amounts[caption] = (first, first + 1)
            continue
        if size == 3 and not header and (answers := _year_first_slots(ref, out, keys, caption, first)):
            result.update(enumerate(answers, first))
            continue
        hits = [i for i, words in enumerate(keys) if words[: len(caption)] == caption]
        if size == 2 and not header and (loc := ref.items[first].location) and loc.until:
            following = ref.items[first + 1].location
            if not following or following.until != loc.until:
                continue
            result.update(enumerate(_bounded_parts(out, keys, hits, caption, loc.until), first))
            continue
        if not hits:
            continue
        if not header and (answers := _listed_parts(ref, out, hits, caption, first, size)):
            result.update(enumerate(answers, first))
            continue
        if len(hits) > 1:
            if any(keys[i] == caption or _BLANK_MARK.search(out.cells[i].text) for i in hits):
                result.update(dict.fromkeys(range(first, first + size)))
            continue
        i = hits[0]
        c = out.cells[i]
        if (
            not header
            and size == 3
            and caption[-3:] in {("dd", "mm", "yyyy"), ("giorno", "mese", "anno")}
            and (answers := _partial_date(ref, out, i, caption, ordered=True))
        ):
            result.update(enumerate(answers, first))
            continue
        if not header and len(c.tagged_parts) == size and not _following_fragment(out, i, ref):
            result.update(dict.fromkeys(range(first, first + size)))
            digits = tuple(part for part in c.tagged_parts if part.isdigit())
            if keys[i] == caption + digits and c.last - c.first + 1 == len(keys[i]):
                pos = c.first + len(caption)
                for x, value in enumerate(c.tagged_parts, first):
                    if value.startswith("<"):
                        result[x] = Reading([], "")
                    elif value.isdigit():
                        result[x] = Reading([pos], value)
                        pos += 1
            continue
        if keys[i] != caption:
            continue
        if header:
            if c.table < 0 or c.col != 0 or c.row == 0:
                continue
            # Once the row is identified a missing or ambiguous column must not
            # fall back to matching the caption as an implicit blank.
            result.update(dict.fromkeys(range(first, first + size)))
            grid = out.grids[c.table]
            head, row = grid[0], grid[c.row]
            if len(head) != len(row) or any(t < 0 or _merged_cell(out, t) for t in head + row):
                continue
            columns = [j for j, t in enumerate(head) if j and keys[t] == header]
            if len(columns) != 1:
                continue
            value = out.cells[row[columns[0]]].text.strip()
            if value and not _blank_parts(value, size):
                continue
        else:
            if c.table >= 0:
                continue
            result.update(dict.fromkeys(range(first, first + size)))
            if any(
                t.box and not (j == c.first and c.text[t.start : t.end] == "○")
                for j, t in enumerate(out.toks[c.first : c.last + 1], c.first)
            ):
                continue
            end = out.toks[c.last].end
            if _BLANK_MARK.search(c.text[:end]):
                continue
            tail = c.text[end:].lstrip(" .:)\t*☏")
            if (c.blank_parts not in (1, size) and not _blank_parts(tail, size)) or _following_fragment(out, i, ref):
                continue
        for x, _, _ in members:
            result[x] = Reading([], "")
    result.update(_numbered_decimal_parts(out, keys, amounts))
    return result


FIELDS_READERS = (
    _boxes_before_captions,
    _whole_input_blanks,
    _compact_id_columns,
    _flat_grid_blanks,
    _segmented_entries,
    _anchored_tail_readings,
    _repeated_unit_inputs,
    _anchored_lines,
    _wrapped_digit_caption,
    _anchored_line_columns,
    _anchored_text,
    _ordered_line_readings,
    _paired_leaders,
    _trailing_input_series,
    _segmented_record_ids,
)
