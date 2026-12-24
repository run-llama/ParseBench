"""Collect sparse-rule field readings and resolve competing claims to the same input.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping

from .forms_v2 import (
    _BLANK_MARK,
    _ROW_COLUMN,
    Cell,
    Out,
    Reading,
    Reference,
    _cell_keys,
    _date_unit,
    _isdigits,
    _line_reading,
    _merged_cell,
    _next_cell,
    _rule_path,
    _span_text,
    word_keys,
)
from .forms_v2_amounts import AMOUNTS_READERS
from .forms_v2_dates import DATES_READERS
from .forms_v2_fields import FIELDS_READERS, _explicit_slot, _following_fragment
from .forms_v2_grids import _ordinal_table_readings
from .forms_v2_options import OPTIONS_READERS
from .forms_v2_records import RECORDS_READERS, _owner_block_readings


def _printed_tail_readings(ref: Reference, out: Out) -> dict[int, Reading]:
    """Separate an inline printed instruction from a final blank or colon-delimited answer.

    The complete caption and instruction must occur together on the unfilled
    form. A word elsewhere on the page cannot make an entered value disappear.
    """
    if not ref.page_text and not any(it.printed_value_prefix for it in ref.items):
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
    # A two-cell header can place the question number on its own
    # before the prompt and instruction above a single answer cell.
    for grid in out.grids:
        if len(grid) != 2 or len(grid[0]) != 2 or len(grid[1]) != 1:
            continue
        a, b = grid[0]
        answer = grid[1][0]
        if min(a, b, answer) < 0 or any(_merged_cell(out, j) for j in (a, b, answer)):
            continue
        number = _cell_keys(out, a)
        if len(number) != 1 or not number[0].isdigit():
            continue
        for x, label in titles.get(number[0], []):
            note = word_keys(ref.items[x].printed_value_prefix)
            if len(note) >= 3 and _cell_keys(out, b) == label[1:] + note:
                seen[x] += 1
                result[x] = _line_reading(out, out.cells[answer], 0)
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
        # A supplied instruction may be interleaved with another column
        # in the form text. Treat it as printed only when complete. The
        # following line may still supply a contradictory answer.
        note = word_keys(ref.items[x].printed_value_prefix)
        if len(note) >= 3 and note[0].isalpha() and words[n:] in ([], note) and words[0].isdigit():
            marker = _BLANK_MARK.search(c.text)
            if marker and c.text[marker.end() :].strip(" *"):
                continue
            pos = ci + 1
            if pos < len(out.cells) and not words[n:] and _cell_keys(out, pos) == note:
                pos += 1
                # Several ruled answer lines can follow a detached note.
                # A line containing only an empty HTML tag becomes spaces.
                while pos < len(out.cells) and out.cells[pos].table < 0 and out.cells[pos].text.isspace():
                    pos += 1
            if pos < len(out.cells) and out.cells[pos].table < 0 and (following := _cell_keys(out, pos)):
                known = any(following[: len(title)] == title for _, title in titles.get(following[0], []))
                if not known and out.cells[pos].text.strip() not in ref.page_text:
                    result[x] = _line_reading(out, out.cells[pos], 0)
                    continue
            if marker and words[n:]:
                result[x] = _line_reading(out, c, marker.start())
                continue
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


def _question_explanations(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an answer after a printed explanatory sentence and before the next numbered question."""
    results: dict[int, Reading | None] = {}
    if "?" not in ref.page_text:
        return results
    paper = " ".join(ref.page_text.split())
    for x, it in enumerate(ref.items[:-1]):
        nxt = ref.items[x + 1]
        if (
            it.kind != "text"
            or it.location
            or it.indexed_cell
            or it.table >= 0
            or it.ctx
            or not it.label.endswith("?")
            or nxt.kind != "anchor"
            or not nxt.label.endswith("?")
        ):
            continue
        label = " ".join(it.label.split())
        if paper.count(label) != 1:
            continue
        # The source can interleave columns partway through the next question.
        # Require its unique printed number and its full caption in the output.
        tail = paper.partition(label)[2]
        note = re.match(r" ([^.!?]+\.)(?= \d+ )", tail)
        following = word_keys(nxt.label)
        if not note or len(following) < 4:
            continue
        numbers = re.findall(r"\b(\d+) " + re.escape(" ".join(nxt.label.split()[:4])) + r"\b", tail)
        if len(numbers) != 1:
            continue
        keys = [t.key for t in out.toks]
        title, example = word_keys(label), word_keys(note[1])
        starts = [i for i in range(len(keys)) if keys[i : i + len(title)] == title]
        stops = [i for i in range(len(keys)) if keys[i : i + len(following)] == following]
        if not starts or not stops or len(example) < 3 or len(title) < 3:
            continue
        a, b = starts[0] + len(title), stops[0] - 1
        if b < a + len(example) or keys[a : a + len(example)] != example or keys[b] != numbers[0]:
            continue
        if len(starts) != 1:
            results[x] = None
            continue
        # A question number can be a typeset label in the margin.
        number = out.cells[out.tcell[b]]
        if number.first == b - 1 and re.fullmatch(r"\s*\$?\s*\\textbf\{", number.text[: out.toks[b].start]):
            b -= 1
        start = a + len(example)
        prompt = out.cells[out.tcell[starts[0]]]
        owner = (prompt.table, prompt.col)
        cells = {out.tcell[j] for j in range(starts[0], start)} | {out.tcell[stops[0]]}
        if any((out.cells[j].table, out.cells[j].col) != owner for j in cells):
            continue
        # Independent questions may run down parallel columns. Suppress
        # another column only when its text starts with a full printed rule.
        toks = list(range(start, b))
        other = {out.tcell[j] for j in toks if out.cells[out.tcell[j]].col != prompt.col}
        if other:
            labels = [word_keys(t.label) for t in ref.items if t.kind == "text" and t.label in paper]
            if any(
                not any(len(t) >= 3 and t[0].isdigit() and _cell_keys(out, j)[: len(t)] == t for t in labels)
                for j in other
            ):
                continue
            toks = [j for j in toks if out.tcell[j] not in other]
        if any(out.cells[out.tcell[j]].table != prompt.table or out.toks[j].box for j in toks):
            continue
        # A visible blank within this bounded answer can contradict text
        # on the following line. Word tokenization omits that marker.
        first, last = out.tcell[start - 1], out.tcell[b]
        if any(
            _BLANK_MARK.search(
                out.cells[j].text,
                out.toks[start - 1].end if j == first else 0,
                out.toks[b].start if j == last else len(out.cells[j].text),
            )
            for j in range(first, last + 1)
            if j not in other
        ):
            results[x] = None
        else:
            results[x] = Reading(toks, _span_text(out, toks))
    return results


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
    trailing: dict[tuple[str, ...], list[int]] = {}
    columns: set[tuple[str, ...]] = set()
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if not it.ctx and re.search(r":\s*[A-Z]+[0-9]+(?: [a-z]+[²³]?)?$", it.label):
            trailing.setdefault(tuple(word_keys(it.label.rpartition(":")[2])), []).append(x)
        if pair := _ROW_COLUMN.fullmatch(_rule_path(it)):
            columns.add((pair[1].casefold(), *word_keys(pair[4])))
        if re.fullmatch(r"[0-9]{1,3} .+", it.label):
            keys = tuple(word_keys(it.label))
            if any(key.isalpha() for key in keys):
                fields.setdefault(keys, []).append(x)
    if not fields and not trailing:
        return {}

    counts = Counter(t.key for t in out.toks) if trailing else {}
    results: dict[int, Reading | None] = {}
    seen: Counter[int] = Counter()
    occurrences: Counter[tuple[str, ...]] = Counter()
    shared: dict[int, tuple[str, ...]] = {}
    headings: dict[int, list[str]] = {}
    previous: list[str] = []
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last < c.first:
            previous = []
            continue
        label, colon, answer = c.text.partition(":")
        words = word_keys(label)
        if heading := re.match(r"^(#{1,6})\s", label):
            level = len(heading[1])
            headings = {n: title for n, title in headings.items() if n < level}
            headings[level] = words
        # Digit boxes can follow a local ID without a colon. Some
        # forms print it twice, before the caption and beside the boxes.
        if not colon and len(words) >= 4 and words[-1].isdigit() and len(words[-1]) >= 5 and words[-2].isdigit():
            number = words[-2]
            caption = words[1:-2] if words[0] == number else words[:-2]
            ids = fields.get((number, *caption), [])
            if len(ids) == 1 and not ref.items[ids[0]].ctx and re.search(r"\s[0-9]{1,3}\s+[0-9]+\s*$", c.text):
                seen.update(ids)
                results[ids[0]] = Reading([c.last], words[-1])
                previous = []
                continue
        if not colon or len(words) < 2:
            previous = words if not colon else []
            continue
        # Digit boxes can precede their printed code and unit after
        # wrapping. Require the complete caption before the colon.
        if trailing and ci + 1 < len(out.cells) and out.cells[ci + 1].table < 0:
            code = tuple(_cell_keys(out, ci + 1))
            ids = trailing.get(code, [])
            if len(ids) == 1 and counts[code[0]] == 1:
                x = ids[0]
                seen[x] += 1
                title = word_keys(ref.items[x].label.rpartition(":")[0])
                if len(title) >= 2 and words[-len(title) :] == title and re.fullmatch(r"\s*[-+−]?\d[\d .,]*", answer):
                    results[x] = _line_reading(out, c, len(label) + 1)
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


def _printed_code_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """The caption and a source-annotated field code or legend precede a colon and value."""
    headers: dict[tuple[str, ...], list[int]] = {}
    leading: dict[int, list[str]] = {}
    for x, it in enumerate(ref.items):
        prefix = it.printed_value_prefix
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        transposed = it.ctx and not prefix and re.search(r"(?:^| )(?:[A-Z]\d{1,2}|\d[A-Z]{2})$", it.label)
        if not transposed and not re.match(r"\d+ ", prefix):
            continue
        label = word_keys(it.label)
        if not label:
            continue
        # A code at the end of a scoped label may precede the entire
        # caption in the output. A code-only leaf inherits its caption.
        if transposed:
            parent = word_keys(it.ctx)
            headers.setdefault((label[-1], *(label[:-1] or parent)), []).append(x)
            leading[x] = parent if len(label) > 1 else []
            continue
        code = word_keys(prefix)
        headers.setdefault(tuple(label + code), []).append(x)
        if label[0].isdigit():
            headers.setdefault(tuple(label[1:] + code), []).append(x)
    if not headers:
        return {}
    result: dict[int, Reading | None] = {}
    counts = Counter(t.key for t in out.toks) if leading else {}
    number = ""
    for c in out.cells:
        head, sep, answer = c.text.partition(":")
        if c.table < 0 and sep and answer.strip() and "[__" not in head:
            matches = headers.get(tuple(word_keys(head)), [])
            if len(matches) == 1:
                x = matches[0]
                label = word_keys(ref.items[x].label)
                if x in leading:
                    scope = word_keys(number)
                    if scope and scope[0].isdigit():
                        scope = scope[1:]
                    if counts[label[-1]] == 1 and (not leading[x] or scope == leading[x]):
                        # A second code on the same line starts another
                        # answer under the shared printed caption.
                        value = answer.replace("*", " ")
                        if not leading[x] and leading.get(x + 1) == [] and ref.items[x + 1].ctx == ref.items[x].ctx:
                            sibling = ref.items[x + 1].label
                            boundary = re.search(rf"(?<!\S){re.escape(sibling)}(?=\s|:)", value)
                            if boundary:
                                if counts[sibling.casefold()] == 1:
                                    following = value[boundary.end() :].lstrip(" :")
                                    offset = len(c.text) - len(following)
                                    result[x + 1] = _explicit_slot(out, c, offset, following)
                                value = value[: boundary.start()]
                        result[x] = _explicit_slot(out, c, len(head) + 1, value)
                    number = ""
                    continue
                if label[0].isdigit() and word_keys(head)[0] != label[0] and number != label[0]:
                    continue
                result[x] = _line_reading(out, c, len(head) + 1) if x not in result else None
        if c.text.strip():
            number = c.text.strip(" *") if c.table < 0 else ""
    # A flattened two-column schedule may list its captions first,
    # then the codes down a column. Require both neighbouring codes
    # at their original column and the exact printed caption above.
    if leading and ref.page_text:
        lines = [c for c in out.cells if c.text.strip()]
        amounts: dict[str, list[tuple[int, int]]] = {}
        for j, c in enumerate(lines):
            if c.table < 0 and (m := re.fullmatch(r"\s*(\d[A-Z]{2})\s+([-+−]?\d+)\s*", c.text)):
                amounts.setdefault(m[1], []).append((j, m.start(2)))
        paper = [word_keys(line) for line in ref.page_text.splitlines()] if amounts else []
        for amount_code, entries in amounts.items():
            code_key = amount_code.casefold()
            owners = [x for x in leading if ref.items[x].label == amount_code]
            if len(owners) != 1:
                continue
            x = owners[0]
            title = word_keys(ref.items[x].ctx)
            rows = [n for n, line in enumerate(paper) if code_key in line[-2:] and line[:-2] == title]
            if len(rows) != 1 or not 0 < rows[0] < len(paper) - 1 or len(title) < 3:
                continue
            n = rows[0]
            col = paper[n][-2:].index(code_key) - 2
            j, offset = entries[0]
            if not all(
                0 <= pos < len(lines)
                and len(paper[n + d]) >= 2
                and re.fullmatch(r"\d[a-z]{2}", paper[n + d][col])
                and lines[pos].table < 0
                and lines[pos].text.strip().casefold() == paper[n + d][col]
                for pos, d in ((j - 1, -1), (entries[-1][0] + 1, 1))
            ):
                continue
            if sum(word_keys(line.text) == title for line in lines[:j]) == 1:
                result[x] = _line_reading(out, lines[j], offset) if counts[code_key] == 1 else None
    return result


def _line_code_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Pair '5 Box 120 Wages' with a printed row 5 and a local '120: [___]' line."""
    fields: dict[str, list[tuple[int, str, str, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d{1,2}) (?:([A-Za-z]{2,4}) )?(\d{3,5}) (.+)", _rule_path(it)):
            fields.setdefault(m[2] or "", []).append((x, m[1], m[3], word_keys(m[4])))
    # Some forms print only the row and code. Require recurring labels
    # of the same form plus a separate numbered slot under its own row.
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
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
    for c in out.cells:
        if c.table >= 0:
            continue
        if ":" in c.text:
            words = word_keys(c.text.partition(":")[0])
            if words:
                copies.update((tuple(words), (*words[1:], words[0])))
        # Plain integer rows need the printed ID immediately beside the
        # complete caption on the source page to distinguish it from a value.
        if numbered := re.fullmatch(r"(.+?) (\d{1,3}) (\d{1,7})", c.text):
            keys = word_keys(numbered[1])
            targets = fields.get((*keys, numbered[2]), [])
            if len(targets) == 1 and " " + " ".join([numbered[2], *keys]) + " " in paper:
                x = targets[0]
                results[x] = None if x in results else _line_reading(out, c, numbered.start(3))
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
        paired: dict[int, Reading | None] = {}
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
                # Alternating period and amount rules can share one grid
                # heading. The ordinal and adjacent cell bind the amount
                # independently of the entered period text.
                if len(cells) == n and cols == set(range(0, 2 * len(cols), 2)):
                    header = _cell_keys(out, grid[0][0])
                    group: dict[int, Reading | None] = {}
                    for (_, x), c in zip(fields, cells, strict=True):
                        if x + 1 >= len(ref.items):
                            break
                        item = ref.items[x + 1]
                        heading, _, period = _rule_path(item).partition(" — ")
                        words = word_keys(heading)
                        if (
                            item.kind != "text"
                            or item.location
                            or item.indexed_cell
                            or item.table >= 0
                            or words[: len(title)] != title
                            or header[: len(words)] != words
                            or not re.fullmatch(r"[^\W\d_]+ \d{4}", period)
                        ):
                            break
                        row = grid[c.row]
                        j = row[c.col + 1] if c.col + 1 < len(row) else -1
                        if j < 0 or _merged_cell(out, j) or len(row) != len(grid[0]):
                            break
                        group[x + 1] = _line_reading(out, out.cells[j], 0)
                    else:
                        paired = group
                candidates.append([_line_reading(out, c, out.toks[c.first + len(caption) - 1].end) for c in cells])
        if candidates:
            valid = len(candidates) == 1 and len(candidates[0]) == n
            results.update(paired if valid else dict.fromkeys(paired))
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
            title = word_keys(a.label)
            owners = [i for i, c in enumerate(out.cells) if _cell_keys(out, i)[: len(title)] == title]
            for i, c in enumerate(out.cells):
                # The continuation can be the only blank after a written
                # first answer. A paragraph break must end this pair.
                if (
                    c.table < 0
                    and len(title) >= 2
                    and owners == [i]
                    and (detail := re.fullmatch(r"\s*\*{1,2}([^*]+)\*{1,2}\s+([^:\[\]]+)\s+\[_{2,}\]\s*", c.text))
                    and word_keys(detail[1]) == title
                    and word_keys(detail[2])
                    and not any(t.box for t in out.toks[c.first : c.last + 1])
                    and (i + 1 == len(out.cells) or not out.cells[i + 1].text.strip())
                ):
                    results[y] = Reading([], "") if y not in results else None
                    continue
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


def _numbered_margin_codes(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A row number and a separate margin code can flank one integer caption."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or not it.ctx:
            continue
        if not (m := re.fullmatch(r"(\d+) ([^—\d]+) (\d{3})", it.label)):
            continue
        label = word_keys(m[2])
        if len(label) < 2 or sum(q.label.endswith(f" {m[3]}") for q in ref.items) != 1:
            continue
        hits = []
        for ci, c in enumerate(out.cells):
            if c.table < 0:
                # A bracketed margin code can replace the line number.
                keys = _cell_keys(out, ci)
                if (
                    keys[:-1] == [m[3], *label]
                    and keys[-1].isdigit()
                    and f"[{m[3]}]" in c.text
                    and c.last - c.first == len(keys) - 1
                    and re.fullmatch(r"[\s:*]*[0-9]+[\s*]*", c.text[out.toks[c.last - 1].end :])
                ):
                    hits.append(c.last)
            elif c.col == 0 and _cell_keys(out, ci) == [m[1]]:
                row = out.grids[c.table][c.row]
                if any(j < 0 or _merged_cell(out, j) for j in row):
                    continue
                occupied = [j for j in row if out.cells[j].text.strip()]
                if (
                    len(occupied) != 4
                    or _cell_keys(out, occupied[1]) != label
                    or _cell_keys(out, occupied[3]) != [m[3]]
                ):
                    continue
                answer = out.cells[occupied[2]]
                if answer.first == answer.last and answer.text.strip().isdigit():
                    hits.append(answer.first)
        if hits:
            results[x] = Reading(hits, out.toks[hits[0]].key) if len(hits) == 1 else None
    return results


def _numbered_suffix_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an explicit ID component or a total after its complete printed formula."""
    grouped: dict[str, list[tuple[int, list[str], int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        if not re.fullmatch(r"\d+ [^—]+ \([^()]*\)", it.label):
            continue
        if part := re.search(r" \(part ([1-9])\)$", it.label):
            title = word_keys(it.label.partition(" (")[0])
            index = int(part[1])
        elif re.search(r"\([^()]*\d[^()]*\)$", it.label):
            title = word_keys(it.label)
            index = 0
        else:
            continue
        grouped.setdefault(title[0], []).append((x, title, index))
    result: dict[int, Reading | None] = {}
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last <= c.first or out.toks[c.first].key not in grouped:
            continue
        keys = _cell_keys(out, ci)
        if len(keys) != c.last - c.first + 1:
            continue
        for x, title, index in grouped[keys[0]]:
            if len(keys) <= len(title) or keys[: len(title)] != title:
                continue
            start = c.first + len(title)
            suffix = c.text[out.toks[start - 1].end :]
            if index:
                if not re.fullmatch(r"\s*:?\s*\d+(?:-\d+){2,}\s*", suffix) or start + index - 1 > c.last:
                    continue
                pos = start + index - 1
                reading = Reading([pos], out.toks[pos].key)
            elif re.fullmatch(r"\)\**\s*:?\s*[-+−]?\d[\d,.]*[.,]\d{2}\s*", suffix):
                reading = Reading(list(range(start, c.last + 1)), suffix.lstrip(")*: "))
            else:
                continue
            result[x] = reading if x not in result else None
    return result


def _annotated_trailing_notes(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an isolated input before a source-annotated printed instruction."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not loc.until or loc.anchor or loc.header or it.indexed_cell:
            continue
        label = re.escape(it.label).replace(r"\ ", r"\s*")
        unit = re.escape(loc.unit)
        # A detached hyphen and an empty optional suffix may follow an
        # identifier. Any populated suffix must remain part of the reading.
        pattern = re.compile(
            rf"(?<!\S)\**{label}\**\s*{unit}\s*[:：]\s*(\d+|\[_{{2,}}\])"
            rf"(?:\s+-\s+\[_{{2,}}\])?\s*{re.escape(loc.until)}\s*$"
        )
        for c in out.cells:
            if c.table < 0 and (m := pattern.search(c.text)):
                ts = [t for t in range(c.first, c.last + 1) if m.start(1) <= out.toks[t].start < m.end(1)]
                result[x] = Reading(ts, m[1]) if x not in result else None
    return result


def _numbered_caption_conflicts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Printed codes identify unique prompts even when a heading and caption are on separate lines."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        loc = it.location
        if it.kind != "text" or not loc or not loc.number or loc.header or loc.row or loc.anchor or loc.width:
            continue
        label = word_keys(it.label)
        if len(label) < 3 or word_keys(loc.number) != [label[-1 if loc.after else 0]]:
            continue
        # A leading number may be detached. A trailing code is part of
        # the answer row and requires a distinct value or explicit slot.
        title = label if loc.after else label[1:]
        seen = False
        for c in out.cells:
            if c.table >= 0 or c.last < c.first:
                continue
            keys = [t.key for t in out.toks[c.first : c.last + 1]]
            if loc.after:
                if label[-1] not in keys:
                    continue
                pos = keys.index(label[-1]) + 1
                if keys[:pos] != title[-pos:]:
                    continue
                if c.text.rstrip().endswith(loc.number):
                    # An HTML empty tag is stripped before tokenization.
                    explicit = keys == label and c.blank_parts == 1 and not _following_fragment(out, out.tcell[c.last])
                    results[x] = Reading([], "") if explicit else None
            elif re.fullmatch(r"\d+[a-z]", keys[0]) and re.fullmatch(r"[a-z]", label[1]):
                # Side-by-side code boxes may be joined as 11a. Require
                # the entire prompt before any optional parenthesized note.
                short = word_keys(it.label.partition("(")[0])[2:]
                if len(short) < 2 or keys[1 : 1 + len(short)] != short:
                    continue
                amount = re.search(r"\s+([-+−]?\d[\d.,]*|\[_{2,}\])\s*$", c.text)
                if not amount or word_keys(c.text[: amount.start()])[1:] not in (label[2:], short):
                    continue
                if keys[0] != label[0] + label[1] or c.text[: amount.start()].rstrip().endswith(("-", "−", "+")):
                    results[x] = None
                else:
                    results[x] = _line_reading(out, c, amount.start(1))
            elif keys[: len(title)] != title and keys[: len(label)] != label:
                continue
            if seen:
                results[x] = None
            seen = True
    return results


def _reversed_caption_notes(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A wrapped parenthetical note may precede its caption within one label cell."""
    results: dict[int, Reading | None] = {}
    if not out.grids:
        return results
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.location or it.indexed_cell or it.table >= 0:
            continue
        parts = re.fullmatch(r"([^()（）]+)[(（]([^()（）]+)[)）]", it.label)
        if not parts or sum(t.label == it.label for t in ref.items) != 1:
            continue
        title, note = map(word_keys, parts.groups())
        if len(title) < 2 or len(note) < 4:
            continue
        hits: list[Cell] = []
        reversed_note = False
        for grid in out.grids:
            for row in grid:
                if len(row) < 2 or -1 in row or not all(out.cells[ci].colspanned for ci in row[2:]):
                    continue
                caption, value = out.cells[row[0]], out.cells[row[1]]
                if caption.rowspanned or value.rowspanned or value.colspanned:
                    continue
                label = _cell_keys(out, row[0])
                if label == note + title and caption.text.lstrip().startswith(("(", "（")):
                    reversed_note = True
                elif label != title + note:
                    continue
                hits.append(value)
        if reversed_note:
            results[x] = _line_reading(out, hits[0], 0) if len(hits) == 1 else None
    return results


def _transfer_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve the separate total and carry-over slots of a printed arrow row."""
    if not any("►" in c.text or "▶" in c.text for c in out.cells if c.table < 0):
        return {}
    titles: dict[tuple[str, ...], list[int]] = {}
    lines: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.location or it.indexed_cell or it.table >= 0:
            continue
        keys = word_keys(it.label)
        if not keys:
            continue
        if re.fullmatch(r"\d{4,5}", keys[0]):
            keys = keys[1:] + keys[:1]
        elif re.fullmatch(r"\d{1,3}", keys[0]):
            lines.setdefault(keys[0], []).append((x, keys[1:]))
            continue
        titles.setdefault(tuple(keys), []).append(x)

    amount = r"(\[_{2,}\]|[-+−]?\d[\d,]*\.\d{2})"
    left = re.compile(r"(.+?)\s*[:=]\s*" + amount + r"\s*[►▶]\s*")
    right = re.compile(r"\s*(?:[+–−]\s+)?" + amount + r"(?:\s+\**(\d{1,3})\**)?\s*")
    result: dict[int, Reading | None] = {}
    for i, c in enumerate(out.cells):
        if c.table >= 0 or not (m := left.match(c.text)):
            continue
        caption = tuple(word_keys(m[1]))
        owners = titles.get(caption, [])
        dest, start = c, m.end()
        if start == len(c.text):
            ci = _next_cell(out, i)
            if ci < 0 or ci > i + 2:
                continue
            dest, start = out.cells[ci], 0
        if not (n := right.fullmatch(dest.text, start)):
            continue
        # The second slot can have its own line number. Check its link to
        # the source caption or to the printed code at the end of that caption.
        targets = lines.get(n[2], [])
        right_ids = [
            y
            for y, title in targets
            if tuple(title) == caption
            or (len(caption[-1]) >= 4 and caption[-1].isdigit() and title[-1:] == [caption[-1]])
        ]
        # Adjacent rules can split the printed instruction and bold total
        # title between the two cells of the same transfer.
        if not owners and not right_ids and len(targets) == 1:
            y, prefix = targets[0]
            suffix = caption[len(prefix) :]
            if prefix and tuple(prefix) == caption[: len(prefix)] and titles.get(suffix) == [y - 1]:
                owners, right_ids = [y - 1], [y]
        if len(owners) != 1 or (targets and len(right_ids) != 1):
            continue
        readings = [(owners[0], c, m, 2)]
        if right_ids:
            readings.append((right_ids[0], dest, n, 1))
        for index, cell, match, group in readings:
            a, b = match.span(group)
            toks = [j for j in range(cell.first, cell.last + 1) if a <= out.toks[j].start < b]
            result[index] = Reading(toks, match[group]) if index not in result else None
    return result


def _inline_writeins(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind the write-in and amount on 'Expense: detail 6B: amount' independently."""
    pairs: dict[tuple[str, str, str], dict[int, int]] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.anchor or not p.number or p.width != 2 or p.column not in (1, 2):
            continue
        pair = pairs.setdefault((p.anchor, p.number, p.row), {})
        pair[p.column] = x if p.column not in pair else -1
    result: dict[int, Reading | None] = {}
    for (anchor, number, row), pair in pairs.items():
        if pair.keys() != {1, 2} or -1 in pair.values():
            continue
        x, y = pair[1], pair[2]
        prefix = word_keys(anchor)
        code = re.escape(number)
        if row:
            stub = re.escape(row)
            code = rf"(?:{stub}\s+{code}|{code}\s+{stub})"
        split = re.compile(r"(?<!\S)" + code + r"(?:\s*:\s*|\s+[+=]\s+)(.+)")
        for i, c in enumerate(out.cells):
            left, sep, tail = c.text.partition(":")
            if c.table >= 0 or not sep or word_keys(left) != prefix:
                continue
            start = len(left) + 1
            right = c
            m = split.search(tail)
            if m:
                detail = tail[: m.start()].strip()
                offset = start + m.start(1)
            else:
                ci = _next_cell(out, i)
                if ci < 0 or ci > i + 2 or not (m := split.fullmatch(out.cells[ci].text)):
                    continue
                right = out.cells[ci]
                detail, offset = tail.strip(), m.start(1)
            if not detail or number in detail.split() or not re.fullmatch(r"\[_{2,}\]|[-+−]?\d[\d,]*\.\d{2}", m[1]):
                result[x] = result[y] = None
                continue
            end = c.text.index(detail, start) + len(detail)
            toks = [j for j in range(c.first, c.last + 1) if start <= out.toks[j].start < end]
            result[x] = Reading(toks, detail) if x not in result else None
            result[y] = _line_reading(out, right, offset) if y not in result else None
    return result


def _shared_details(ref: Reference, out: Out, anchor: int, stop: list[str], choices: str, span: int) -> Reading | None:
    """Verify one explicit blank in an area shared by several sets of choices."""
    ends = [i for i in range(anchor + 1, len(out.cells)) if word_keys(out.cells[i].text) == stop]
    if len(ends) != 1:
        return None
    rows = [c for c in out.cells[anchor : ends[0]] if c.text.strip() or c.table >= 0]
    if not 2 <= len(rows) <= span or any(c.table >= 0 for c in rows):
        return None
    first = rows[0]
    if not out.toks[first.last].box or sum(len(_BLANK_MARK.findall(c.text)) for c in rows) != 1:
        return None
    # A check after the shared blank belongs to that input, separate
    # from the earlier mark immediately following the last option.
    last = first.last
    if last > first.first and out.toks[last - 1].box and out.toks[last].box == 1:
        last -= 1
    tail = first.text[out.toks[last].end : out.toks[first.last].start if last != first.last else None].strip(" ▶►→")
    if not tail and last == first.last:
        tail = rows[1].text.strip()
    if not re.fullmatch(r"\[_{2,}\]", tail):
        return None
    # The paper interleaves right-column options with a wrapped question.
    # Both ordered sequences must survive, with no added words anywhere.
    labels = set(word_keys(choices))
    words = [t.key for t in out.toks[first.first : out.cells[ends[0]].first] if not t.box]
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
    start = " " + " ".join(words[:2]) + " "
    end = " " + " ".join(stop) + " "
    if paper.count(start) != 1 or paper.count(end) != 1 or paper.index(start) >= paper.index(end):
        return None
    printed = paper[paper.index(start) : paper.index(end)].split()
    if not labels <= set(printed):
        return None
    for use_labels in (True, False):
        if [w for w in words if (w in labels) == use_labels] != [w for w in printed if (w in labels) == use_labels]:
            return None
    marked_rows: set[int] = set()
    for i in range(first.first, out.cells[ends[0]].first):
        cell = out.cells[out.tcell[i]]
        if i == first.last and last != first.last:
            continue
        if out.toks[i].box:
            if i == cell.first or out.toks[i - 1].key not in labels:
                return None
            marked_rows.add(out.tcell[i])
        elif out.toks[i].key in labels:
            if i == cell.last or not (out.toks[i + 1].box or out.toks[i + 1].key in labels):
                return None
    if len(marked_rows) < 2:
        return None
    if last != first.last:
        return Reading([first.last], out.toks[first.last].key, stacked_code=True)
    return Reading([], "")


def _last_row_code(
    out: Out, first: int, span: int, code: str, until: list[str]
) -> tuple[Reading, Reading | None] | None:
    """Split an independently scored code from the last row of a bounded multiline entry."""
    ends = [
        i
        for i in range(first, len(out.toks))
        if out.toks[i].key == until[0]
        and [t.key for t in out.toks[i : i + len(until)]] == until
        and out.tcell[i] == out.tcell[i + len(until) - 1]
    ]
    if len(ends) != 1 or ends[0] <= first + 1:
        return None
    end = ends[0]
    rows = out.cells[out.tcell[first] : out.tcell[end] + 1]
    if any(c.table >= 0 or c.text.lstrip().startswith("#") for c in rows) or any(t.box for t in out.toks[first:end]):
        return None
    if any(_BLANK_MARK.search(c.text) for c in rows[1:-1]):
        return None
    labels = [i for i in range(first, end) if out.toks[i].key == code]
    cells = set(out.tcell[first:end])
    if len(labels) > 1:
        # A conflicting copy between the same two anchors must not
        # fall back to the first number. The preceding entry is intact.
        cut = labels[0]
        if labels == list(range(cut, end, 2)) and end == labels[-1] + 2 and len(set(out.tcell[first:cut])) <= span:
            claims = {out.toks[j + 1].key for j in labels}
            if len(claims) > 1 and all(k.isdecimal() for k in claims):
                entry = list(range(first, cut))
                return Reading(entry, _span_text(out, entry)), None
        return None
    if len(cells) > span:
        return None
    if not labels:
        # Without a caption require the complete printed row count and an
        # isolated final line consisting of words followed by one number.
        last = out.cells[out.tcell[end - 1]]
        if len(cells) != span or not re.fullmatch(r"\s*[^\W\d_]+(?:\s+[^\W\d_]+)*\s+\d+\s*", last.text):
            return None
        cut = index = end - 1
    else:
        cut = labels[0]
        index = cut + 1
        if index >= end or out.tcell[index] != out.tcell[cut] or not out.toks[index].key.isdecimal():
            return None
        c = out.cells[out.tcell[index]]
        if c.text[out.toks[cut].end : out.toks[index].start].strip(" :*"):
            return None
        # A flattened row can place its labelled code before the final
        # words of the entry. Require explicit delimiters on both sides.
        if index + 1 < end:
            if len(cells) != 1 or not c.text[: out.toks[cut].start].rstrip().endswith(","):
                return None
            if not re.fullmatch(r",\s*[^\W\d_]+(?:\s+[^\W\d_]+)*", c.text[out.toks[index].end : out.toks[end - 1].end]):
                return None
    left = list(range(first, cut))
    right = list(range(index + 1, end))
    text = " ".join(_span_text(out, ts) for ts in (left, right) if ts)
    return Reading(left + right, text), Reading([index], _span_text(out, [index]))


def _numbered_grid_entry(out: Out, start: list[str], stop: list[str], span: int) -> Reading | None:
    """A numbered caption can split across two cells above full-width or indented answer rows."""
    heads = [
        row[1]
        for grid in out.grids
        for row in grid
        if len(row) == 2
        and -1 not in row
        and _cell_keys(out, row[0]) == start[:1]
        and _cell_keys(out, row[1]) == start[1:]
    ]
    if len(heads) != 1:
        return None
    h = out.cells[heads[0]]
    tokens: list[int] = []
    for row in out.grids[h.table][h.row + 1 : h.row + span + 2]:
        if len(row) != 2 or -1 in row:
            break
        left, right = (out.cells[i] for i in row)
        if left.rowspanned or right.rowspanned or (left.text.strip() and not right.colspanned):
            break
        ci = row[0] if right.colspanned else row[1]
        answer = out.cells[ci]
        if _cell_keys(out, ci)[: len(stop)] == stop:
            return Reading(tokens, _span_text(out, tokens)) if tokens else None
        if not answer.text.strip() or any(t.box for t in out.toks[answer.first : answer.last + 1]):
            break
        tokens.extend(range(answer.first, answer.last + 1))
    return None


def _bounded_blocks(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Collect a ruled multiline answer up to the next printed caption.

    The last line can share a row or paragraph with a separate field. The
    printed span bounds the number of cells regardless of the answer text.
    """
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or p.body_span < 2 or not p.anchor or not p.until or p.header:
            continue
        start, stop = word_keys(p.anchor), word_keys(p.until)
        if len(start) < 2 or not stop:
            continue
        hits = [
            t
            for t, tok in enumerate(out.toks)
            if tok.key == start[0]
            and [v.key for v in out.toks[t : t + len(start)]] == start
            and out.tcell[t] == out.tcell[t + len(start) - 1]
        ]
        if len(hits) != 1:
            if hits:
                result[x] = None
            elif start[0].isdecimal() and (entry := _numbered_grid_entry(out, start, stop, p.body_span)):
                result[x] = entry
            continue
        first = hits[0] + len(start)
        anchor = out.tcell[first - 1]
        if p.choices:
            if hits[0] == out.cells[anchor].first and (
                rd := _shared_details(ref, out, anchor, stop, p.choices, p.body_span)
            ):
                result[x] = rd
            continue
        if len(stop) == 1 and x + 1 < len(ref.items):
            peer = ref.items[x + 1]
            loc = peer.location
            if (
                peer.kind == "text"
                and peer.ctx == it.ctx
                and loc
                and word_keys(peer.label) == stop
                and word_keys(loc.anchor) == stop
                and len(end := word_keys(loc.until)) >= 2
                and (pair := _last_row_code(out, first, p.body_span, stop[0], end))
            ):
                result[x], result[x + 1] = pair
                continue
        # A complete address between consecutive printed fields cannot
        # fall back to a shorter prefix if a mark or extra line interrupts it.
        if (
            x + 1 < len(ref.items)
            and ref.items[x + 1].kind == "text"
            and ref.items[x + 1].ctx == it.ctx
            and word_keys(ref.items[x + 1].label) == stop
            and out.cells[anchor].table < 0
            and any(
                c.table < 0 and _cell_keys(out, ci)[: len(stop)] == stop
                for ci, c in enumerate(out.cells[anchor + 1 :], anchor + 1)
            )
        ):
            result[x] = None
        # Some outputs format every line of a numbered panel as a heading,
        # including its answer and the next field's caption.
        heading_run = start[0].isdecimal() and out.cells[anchor].text.lstrip().startswith("#")
        first_as_heading = False
        tables: set[int] = set()
        lines: set[int] = set()
        for j in range(first, len(out.toks)):
            ci = out.tcell[j]
            c = out.cells[ci]
            if c.table >= 0:
                tables.add(c.table)
            boundary = [t.key for t in out.toks[j : j + len(stop)]] == stop and out.tcell[j + len(stop) - 1] == ci
            if len(tables) > 1 or out.toks[j].box:
                break
            if (
                ci != anchor
                and j != first
                and not heading_run
                and c.text.lstrip().startswith("#")
                and out.tcell[j - 1] != ci
                and not boundary
            ):
                break
            if boundary:
                # A heading on just the first answer line needs the full
                # physical row count and a separate closing caption.
                if first_as_heading and (len(lines) != p.body_span or j != c.first):
                    break
                tokens = list(range(first, j))
                # If two prompts trade places, stop at the next numbered
                # question. Require its exact, unique caption immediately
                # above the normal boundary so a partial title stays visible.
                if (
                    c.table < 0
                    and j == c.first
                    and j > first
                    and start[0].isdecimal()
                    and x + 2 < len(ref.items)
                    and word_keys(ref.items[x + 1].label) == stop
                    and (nxt := ref.items[x + 2].location)
                    and nxt.after
                    and len(title := word_keys(nxt.anchor)) >= 3
                    and title[0].isdecimal()
                    and title == word_keys(ref.items[x + 2].label)
                ):
                    previous = out.tcell[j - 1]
                    prev = out.cells[previous]
                    if (
                        prev.table < 0
                        and first < prev.first
                        and not any(g.text.strip() for g in out.cells[previous + 1 : ci])
                        and prev.last - prev.first >= len(title)
                        and _cell_keys(out, previous)[: len(title)] == title
                        and sum(_cell_keys(out, k)[: len(title)] == title for k in range(len(out.cells))) == 1
                    ):
                        tokens = list(range(first, prev.first))
                # When the next panel starts in the same column, its
                # margin notes belong to the next row, outside this answer.
                start_cell = out.cells[anchor]
                if (
                    c.table >= 0
                    and c.table == start_cell.table
                    and c.col == start_cell.col == len(out.grids[c.table][start_cell.row]) - 1
                    and c.row == start_cell.row + 1
                    and j == c.first
                    and first <= start_cell.last
                    and _cell_keys(out, ci) == stop
                ):
                    tokens = list(range(first, start_cell.last + 1))
                if tokens:
                    result[x] = Reading(tokens, _span_text(out, tokens))
                else:
                    # Marker-only cells have no tokens between the captions.
                    middle = [z.text for z in out.cells[anchor + 1 : ci] if z.text.strip()]
                    result[x] = (
                        Reading([], "") if len(middle) == 1 and _BLANK_MARK.fullmatch(middle[0].strip()) else None
                    )
                break
            if j == first and ci != anchor and c.text.lstrip().startswith("#"):
                first_as_heading = not heading_run
                # A known next question leaves the current caption located,
                # even if its answer and the immediate boundary both vanished.
                if heading_run and any(
                    word_keys(peer.label) == _cell_keys(out, ci) for peer in ref.items[x + 1 :] if peer.label
                ):
                    break
                result[x] = None
            heading_run = heading_run and c.text.lstrip().startswith("#")
            lines.add(ci)
            if len(lines) > p.body_span:
                break
    return result


def _detached_entry(ref: Reference, out: Out, prefix: list[str], end_keys: list[str]) -> Reading | None:
    """Read text between a printed prompt and a separate closing line.

    A checkbox can introduce the prompt. Explicit blank markers cannot hide
    text on either side. An empty interval keeps the usual blank handling.
    """
    starts = []
    ends = []
    for ci, cell in enumerate(out.cells):
        if cell.table >= 0:
            continue
        keys = _cell_keys(out, ci)
        if keys[: len(end_keys)] == end_keys:
            ends.append(cell.first)
        pos = cell.first
        if pos <= cell.last and out.toks[pos].box:
            pos += 1
        elif pos < cell.last and out.toks[pos + 1].box:
            pos += 2
        first_answer = pos + len(prefix)
        if first_answer <= cell.last + 1 and [t.key for t in out.toks[pos:first_answer]] == prefix:
            starts.append(first_answer)
    if len(starts) == len(ends) == 1 and starts[0] < ends[0]:
        entered = list(range(starts[0], ends[0]))
        if any(out.toks[j].box or out.cells[out.tcell[j]].table >= 0 for j in entered):
            return None
        first = out.tcell[entered[0]]
        text = out.cells[first].text.strip()
        # A figure description can stand in for the whole empty area.
        # An answer on a separate line must still be inspected.
        if first == out.tcell[entered[-1]] and re.fullmatch(r"\[(?:figure:|blank |empty )[^\]\d]+\]", text, re.I):
            return None
        # A flattened form can insert another section between the prompts.
        # A complete printed label or note starts a different reading.
        leading = [out.toks[j].key for j in entered[:4]]
        if len(leading) == 4 and " " + " ".join(leading) + " " in " " + " ".join(word_keys(ref.page_text)) + " ":
            return None
        # Retain markup such as [Redacted] on a standalone response line.
        if out.cells[first].first == entered[0] and first == out.tcell[entered[-1]]:
            return Reading(entered, text)
        return Reading(entered, _span_text(out, entered))
    return None


def _bounded_inputs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read an entry enclosed by two annotated pieces of the printed sentence."""
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if (
            it.kind != "text"
            or not p
            or not p.anchor
            or not p.until
            or p.number
            or p.width
            or p.header
            or p.body_rows
            or p.body_span > 1
        ):
            continue
        prefix = word_keys(p.anchor)
        if p.after and prefix and not p.option and (end_keys := word_keys(p.until)):
            if entry := _detached_entry(ref, out, prefix, end_keys):
                result[x] = entry
                continue
        if len(prefix) < 2:
            continue
        for ci, c in enumerate(out.cells):
            if c.table >= 0 or _cell_keys(out, ci)[: len(prefix)] != prefix:
                continue
            if p.anchor.endswith(",") and p.until.startswith(","):
                # The input may be rendered after the statement when its
                # empty position survives as a pair of adjacent commas.
                line = c.text.replace("**", "").strip()
                if c.last >= c.first and out.toks[c.first].box:
                    line = line[1:].strip()
                if line.startswith(p.anchor) and p.until in line:
                    inside, _, tail = line[len(p.anchor) :].partition(p.until)
                    body, extra = inside.strip(), tail.strip()
                    if x in result or (body and extra):
                        result[x] = None
                    elif _BLANK_MARK.fullmatch(body or extra):
                        result[x] = Reading([], "")
                    else:
                        start = c.first + len(prefix) + int(bool(out.toks[c.first].box))
                        tokens = list(range(start, start + len(word_keys(body))))
                        if (
                            not tokens
                            or tokens[-1] > c.last
                            or _BLANK_MARK.search(body)
                            or [out.toks[j].key for j in tokens] != word_keys(body)
                        ):
                            result[x] = None
                        else:
                            result[x] = Reading(tokens, body)
                continue
            first = c.first + len(prefix) - 1
            if [t.key for t in out.toks[c.first : first + 1]] != prefix:
                continue
            stop = next((out.toks[j].start for j in range(first + 1, c.last + 1) if out.toks[j].box), len(c.text))
            end = c.text[:stop].rstrip()
            if not end.endswith(p.until):
                continue
            start = out.toks[first].end
            boundary = len(end) - len(p.until)
            tail = c.text[start:boundary].lstrip("*:) ")
            if p.unit and not tail.startswith(p.unit):
                continue
            raw = tail[len(p.unit) :].strip()
            if not raw:
                continue
            a = c.text.index(raw, start)
            tokens = [j for j in range(first + 1, c.last + 1) if a <= out.toks[j].start < boundary]
            # A unit attached to a word can obscure the unary sign in a
            # token-based span. The annotated boundaries already isolate it.
            text = raw if p.unit and re.fullmatch(r"[−-]\s*\d[\d,.]*", raw) else _span_text(out, tokens)
            result[x] = Reading(tokens, text) if x not in result else None
    return result


def _subprompt_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """An owner on its own line can have one or more subcaptions underneath.

    A newline in the header describes successive parts of one physical field.
    Require all its parts, in order, and a unique owner in the output.
    """
    result: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        p = it.location
        if it.kind != "text" or not p or not p.anchor or not p.header or p.width or p.row or p.number:
            continue
        owner = word_keys(p.anchor)
        heads = p.header.splitlines()
        positions = [ci for ci, c in enumerate(out.cells) if c.table < 0 and _cell_keys(out, ci)[: len(owner)] == owner]
        if p.prefix:
            # A repeated entry belongs to the nearest enclosing section, even
            # when those sections also contain ordinary address subcaptions.
            owners = [
                word_keys(q.location.prefix)
                for q in ref.items
                if q.location and q.location.anchor == p.anchor and q.location.prefix
            ]
            active = False
            scoped = []
            for ci, c in enumerate(out.cells):
                keys = _cell_keys(out, ci)
                section = keys[1:] if keys and _isdigits(keys[0]) else keys
                if section in owners or c.text.lstrip().startswith("#"):
                    active = section == word_keys(p.prefix)
                if active and ci in positions:
                    scoped.append(ci)
            positions = scoped
        for ci in positions:
            if len(heads) > 1 and _cell_keys(out, ci) != owner:
                continue
            if p.until and len(heads) == 1:
                stop = word_keys(p.until)
                # Repeated headings can occur under adjacent numbered prompts.
                # Require the full annotated section and a single occurrence.
                end = next(
                    (
                        j
                        for j in range(ci + 1, len(out.cells))
                        if out.cells[j].table < 0 and _cell_keys(out, j)[: len(stop)] == stop
                    ),
                    -1,
                )
                matches = [
                    j
                    for j in range(ci + 1, end)
                    if out.cells[j].table < 0 and out.cells[j].text.lstrip(" *").startswith(heads[0])
                ]
                if len(matches) != 1:
                    continue
                ci = matches[0] - 1
            parts = []
            for head in heads:
                ci = _next_cell(out, ci)
                if ci < 0:
                    break
                c = out.cells[ci]
                m = re.fullmatch(r"\s*\**" + re.escape(head) + r"\**\s*:?\**\s+(\S.*?)\s*", c.text)
                if not m:
                    break
                rd = _line_reading(out, c, m.start(1))
                # A digit box can be transcribed as a TeX floor with
                # parallel strokes between successive digits.
                if "YYYYMMDD" in head and r"\parallel" in m[1]:
                    body = re.sub(r"\\left\\lfloor|\\right\\rfloor|_\{\\parallel\s*\}", "", m[1])
                    if re.fullmatch(r"\$\s*(?:(?:\{\d\}|\d)\s*){8}\$", body):
                        rd = Reading(
                            [j for j in rd.toks if out.toks[j].key.isdigit()], "".join(re.findall(r"\d", body))
                        )
                parts.append(rd)
            if len(parts) == len(heads):
                if p.prefix and not parts[0].toks and any(part.toks for part in parts[1:]):
                    result[x] = None
                    continue
                if p.prefix and len(parts) == 2 and re.fullmatch(r"\[_{2,}\]", parts[1].text):
                    parts = parts[:1]
                following = _next_cell(out, ci)
                if following >= 0 and any(
                    re.match(r"\s*" + re.escape(head) + r":?\s+", out.cells[following].text) for head in heads
                ):
                    result[x] = None
                    continue
                result[x] = (
                    Reading([j for part in parts for j in part.toks], " ".join(part.text for part in parts))
                    if len(positions) == 1
                    else None
                )
    return result


def _bounded_email_address(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A lone email can be bounded by its exact caption and the next printed heading."""
    if not ref.page_text:
        return {}
    addresses = [i for i, c in enumerate(out.cells) if "@" in c.text]
    # Require the address itself as a complete line, a single candidate
    # and both boundaries intact in the source and transcript.
    if len(addresses) != 1:
        return {}
    j = addresses[0]
    c = out.cells[j]
    if not re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", c.text.strip()):
        return {}
    if c.table >= 0 and out.grids[c.table] != [[j]]:
        return {}
    before = next((a for a in reversed(out.cells[:j]) if a.table >= 0 or a.text.strip()), None)
    after = next((a for a in out.cells[j + 1 :] if a.table >= 0 or a.text.strip()), None)
    if not before or not after or before.table >= 0 or after.table >= 0:
        return {}
    label, heading = before.text.strip(" *"), after.text.strip(" #*")
    if not re.search(r"\be-?mail\b", label, re.I) or len(word_keys(heading)) < 3:
        return {}
    paper = ref.page_text.splitlines()
    if paper.count(label) != 1 or (label, heading) not in zip(paper, paper[1:], strict=False):
        return {}
    owners = [
        x
        for x, it in enumerate(ref.items)
        if it.kind == "text"
        and not it.ctx
        and not it.location
        and not it.indexed_cell
        and it.table < 0
        and it.label == label
    ]
    if len(owners) != 1 or sum(label.casefold() in a.text.casefold() for a in out.cells) != 1:
        return {}
    return {owners[0]: _line_reading(out, c, 0)}


# A reader may find no fields, resolve a field, or identify its position
# while rejecting an ambiguous answer. Two conflicting readings always
# leave a field unresolved, regardless of which reader saw it first.
_Read = Callable[[Reference, Out], Mapping[int, Reading | None]]
_READERS: tuple[_Read, ...] = (
    *FIELDS_READERS,
    *AMOUNTS_READERS,
    *DATES_READERS,
    *RECORDS_READERS,
    *OPTIONS_READERS,
    _reversed_caption_notes,
    _transfer_readings,
    _inline_writeins,
    _bounded_blocks,
    _bounded_inputs,
    _subprompt_readings,
    _numbered_margin_codes,
    _numbered_suffix_readings,
    _gutter_readings,
    _adjacent_subcaptions,
    _indexed_caption_readings,
    _leader_readings,
    _adjacent_subfields,
    _translated_readings,
    _caption_number_readings,
    _scoped_numbered_lines,
    _printed_code_lines,
    _line_code_readings,
    _echoed_caption_readings,
    _printed_tail_readings,
    _question_explanations,
    _emphasized_number_readings,
    _numbered_details,
    _bounded_email_address,
    _annotated_trailing_notes,
    _numbered_caption_conflicts,
    _ordinal_table_readings,
)


def structured_readings(
    ref: Reference, out: Out, groups: dict[tuple[str, str, str], dict[str, list[int]]]
) -> dict[int, Reading | None]:
    """Resolve sparse fields without choosing between inconsistent answers."""
    results: dict[int, Reading | None] = dict(_owner_block_readings(out, groups))
    for reader in _READERS:
        for x, reading in reader(ref, out).items():
            results[x] = reading if x not in results or results[x] == reading else None
    return results
