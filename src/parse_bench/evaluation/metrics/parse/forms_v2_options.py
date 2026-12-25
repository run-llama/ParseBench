"""Printed choice groups, checkbox columns and their associated text fields.

Field keys are indices into Reference.items. A missing key leaves the field
to other readers. An explicit None records an unresolved answer.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .forms_v2_inputs import (
    _BLANK,
    CHECKED_CHARS,
    UNCHECKED_CHARS,
    Cell,
    Out,
    Reading,
    Reference,
    Tok,
    _isdigits,
    record_slot,
    word_keys,
)
from .forms_v2_records import _numbered_sections


def _rating_header(tokens: list[Tok], text: str, expected: list[str]) -> bool:
    """A shortened word needs a printed period. A lone initial needs a second word."""
    return len(tokens) == len(expected) and all(
        t.key == word
        or ((len(t.key) >= 3 or len(expected) > 1) and word.startswith(t.key) and text[t.end : t.end + 1] == ".")
        for t, word in zip(tokens, expected, strict=True)
    )


def _numbered_option_marks(
    out: Out, prompt: list[str], choices: dict[int, tuple[str, ...]], *, heading: bool = False
) -> dict[int, int]:
    """Bind a complete numbered list by the captions between consecutive marks."""
    by_label = {label: x for x, label in choices.items()}
    if not all(by_label) or len(by_label) != len(choices):
        return {}
    matches = []
    heading_seen = False
    for ci, c in enumerate(out.cells):
        pos = c.first + len(prompt)
        if c.table >= 0 or pos > c.last + 1 or [t.key for t in out.toks[c.first : pos]] != prompt:
            continue
        if heading:
            if not c.text.startswith("#") or c.marks:
                continue
            if heading_seen:
                return {}
            heading_seen = True
            pos = c.last + 1
        if pos > c.last:
            # A bare number is too weak to own choices on another line.
            following = out.next_line(ci)
            if len(prompt) == 1 or following < 0:
                continue
            c = out.cells[following]
            pos = c.first
        marks = [j for j in range(pos, c.last + 1) if out.toks[j].box]
        if len(marks) != len(choices):
            continue
        # Both ends marked or neither end marked means direction is ambiguous.
        leading = marks[0] == pos
        if leading == (marks[-1] == c.last):
            continue
        bounds = [*marks, c.last + 1] if leading else [pos - 1, *marks]
        found = {}
        for j, mark in enumerate(marks):
            label = tuple(t.key for t in out.toks[bounds[j] + 1 : bounds[j + 1]])
            if label in by_label:
                found[by_label[label]] = mark
        if len(found) == len(choices):
            matches.append(found)
    return matches[0] if len(matches) == 1 else {}


def _option_details(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A parenthetical follow-up belongs to the option immediately above it."""
    branches: dict[tuple[str, ...], list[int]] = {}
    for x, it in ref.unpositioned:
        if it.kind != "text" or not it.ctx or not it.label.startswith("("):
            continue
        if x >= 2 and ref.items[x - 2].kind == "box" and ref.items[x - 2].label == it.ctx:
            branches.setdefault(tuple(word_keys(it.ctx)), []).append(x)
    if len(branches) < 2:
        return {}
    titles = {tuple(ref.items[x].label_words) for xs in branches.values() for x in xs}
    seen = False
    result: dict[int, Reading | None] = {}
    for i, c in out.lines:
        if c.last < c.first or not out.toks[c.first].box:
            continue
        matches = branches.get(tuple(c.words), [])
        if len(matches) != 1:
            continue
        [x] = matches
        if x in result:
            result[x] = None
            continue
        result[x] = None
        if (j := out.next_line(i)) >= 0:
            row = out.cells[j]
            title, sep, body = row.text.partition(":")
            if not sep or tuple(word_keys(title)) not in titles:
                continue
            seen = True
            if body.strip() and word_keys(title) == ref.items[x].label_words:
                result[x] = out.read(row, len(title) + 1)
    if not seen:
        result.clear()
    # A letter immediately after a printed note can introduce the next
    # question. Require the exact contiguous option, note and following
    # heading in the source and once in the output.
    if ref.page_text:
        paper = " ".join(ref.page_text.split())
        text = " ".join(" ".join(c.text for c in out.cells).replace(r"\n", " ").replace(_BLANK, " ").split())
        for xs in branches.values():
            if len(xs) != 1 or xs[0] + 1 >= len(ref.items):
                continue
            x = xs[0]
            it, following = ref.items[x : x + 2]
            if following.kind != "anchor" or len(following.label_words) < 3:
                continue
            if x in result or text.count(it.label) != 1 or text.count(it.ctx) != 1:
                continue
            prefix = it.ctx + " " + it.label
            match = re.search(re.escape(prefix) + r" [a-z]\) " + re.escape(following.label), paper)
            if match and " " + match[0] + " " in " " + text + " ":
                result[x] = Reading([], "")
    return result


def section_pair_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind the final two box-owner pairs. Instructions may contain an example mark."""
    rows: dict[tuple[str, str], dict[str, list[int]]] = {}
    for x, it in ref.option_fields:
        if it.group >= 0 or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(\d+) - ([^—]+) — ([^—]+)", it.path):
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
            marks = c.marks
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
            if header < 0 or out.cells[header].merged:
                continue
            keys = out.cells[header].words
            if len(keys) < 2 or keys[-1] != "x":
                continue
            found: list[tuple[str, int]] = []
            for row in grid[1:]:
                if col >= len(row) or row[col] < 0 or out.cells[row[col]].merged:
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


def option_identifiers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Read leading marks and identifier slots under a printed set of choices."""
    groups: dict[str, list[int]] = {}
    if ref.source != "rules" or not ref.page_text:
        return {}, {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and it.ctx and not it.location and it.table < 0:
            groups.setdefault(it.ctx, []).append(x)
    readings: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    for title, xs in groups.items():
        if len(xs) < 3 or len(word_keys(title)) < 2:
            continue
        choices = [ref.items[x].label for x in xs]
        labels = [ref.items[x + 1] for x in xs[:-1]]
        suffix = labels[0].label.removeprefix(choices[0] + " ")
        if len(word_keys(suffix)) < 2 or any(
            t.kind != "text" or t.ctx or t.location or t.indexed_cell or t.table >= 0 or t.label != name + " " + suffix
            for t, name in zip(labels, choices[:-1], strict=True)
        ):
            continue
        # The printed list must have the same repeated write-in caption and
        # terminal option. A duplicate owner could contradict either mark.
        captions = [t.label for t in labels] + [choices[-1]]
        paper = " ".join(ref.page_text.split())
        rendered = " ".join(" ".join(c.text for c in out.cells).split()).casefold()
        if paper.count(" ".join([title, *captions])) != 1 or any(
            rendered.count(s.casefold()) != 1 for s in [title, *choices[:-1]]
        ):
            continue
        # On separate lines each leading mark owns the option. A second
        # mark after its complete identifier caption belongs to that input.
        starts = [i for i, c in enumerate(out.cells) if c.table < 0 and word_keys(c.text) == word_keys(title)]
        if len(starts) == 1:
            lines = out.cells[starts[0] + 1 : starts[0] + 1 + len(xs)]
            headings = [word_keys(s) for s in captions]
            if len(lines) == len(xs) and all(
                c.table < 0
                and c.last - c.first >= len(h)
                and out.toks[c.first].box
                and [t.key for t in out.toks[c.first + 1 : c.first + 1 + len(h)]] == h
                for c, h in zip(lines, headings, strict=True)
            ):
                for x, c, h in zip(xs[:-1], lines[:-1], headings[:-1], strict=True):
                    entry_tokens = list(range(c.first + 1 + len(h), c.last + 1))
                    glyphs = [t for t in entry_tokens if out.toks[t].box]
                    if not glyphs and not (
                        len(entry_tokens) == 1 and any(ch.isdigit() for ch in out.toks[entry_tokens[0]].key)
                    ):
                        continue
                    marks[x] = c.first
                    text = c.text[out.toks[entry_tokens[0]].start :].strip()
                    readings[x + 1] = Reading(
                        entry_tokens,
                        text,
                        stacked_code=out.toks[entry_tokens[0]].box != 2,
                        # Multiple empty outlines can represent an empty character grid.
                        contradicted=bool(
                            glyphs and len(entry_tokens) > 1 and any(out.toks[t].box != 2 for t in entry_tokens)
                        ),
                    )
        # An empty square between the caption and the next leading mark
        # can fill an identifier slot. A checked mark cannot.
        mark = rf"([{CHECKED_CHARS}{UNCHECKED_CHARS}])\s*"
        entry = rf"\s+([{UNCHECKED_CHARS}]|\[__+\]|[A-Za-z0-9]+(?:\s+[A-Za-z0-9]+)*)\s+"
        pattern = entry.join(mark + re.escape(s) for s in captions)
        for grid in out.grids:
            for row in grid:
                if len(row) != 2 or not out.independent(row):
                    continue
                left, right = (out.cells[i] for i in row)
                if left.text.strip() != title or not (m := re.fullmatch(rf"\s*{pattern}\s*", right.text, re.I)):
                    continue
                if not any(ch.isdigit() for value in m.groups()[1::2] for ch in value):
                    continue
                tokens = right.tokens
                positions = {out.toks[k].start: k for k in tokens if out.toks[k].box}
                if any(m.start(2 * j + 1) not in positions for j in range(len(xs))):
                    continue
                for j, x in enumerate(xs):
                    marks[x] = positions[m.start(2 * j + 1)]
                    if j < len(labels):
                        a, b = m.span(2 * j + 2)
                        raw = right.text[a:b]
                        words = [k for k in tokens if a <= out.toks[k].start < b and not out.toks[k].box]
                        readings[x + 1] = Reading(words, raw if words else "", stacked_code=bool(words))
    return readings, marks


@dataclass
class _Question:
    part: str
    number: str
    section: list[str]
    previous: list[str]
    title: list[str]
    lines: list[Cell]


def _questions(out: Out) -> list[_Question]:
    """Segment once on printed question IDs. A heading or table boundary ends the previous question."""
    questions: list[_Question] = []
    part = ""
    section: list[str] = []
    previous: list[str] = []
    active: _Question | None = None
    for c in out.cells:
        if not c.text.strip():
            continue
        if h := re.match(r"^[#*\s-]*Part (\d+)\.", c.text, re.I):
            part, section, active = h[1], [], None
        elif re.match(r"^[* ]*Section [A-Za-z]\.", c.text):
            section, active = c.words, None
        elif q := re.match(r"^[#*\s-]*(\d+\.(?:[A-Za-z]\.)?)\**(?=\s|:|$)", c.text):
            active = _Question(part, q[1].casefold(), section, previous, word_keys(c.text[q.end() :]), [c])
            questions.append(active)
        elif active:
            if c.text.startswith("#") or c.table != active.lines[0].table:
                active = None
            else:
                active.lines.append(c)
        previous = c.words
    return questions


def _part_readings(
    ref: Reference, out: Out, questions: list[_Question], prompts: dict[tuple[str, str], dict[int, str]]
) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Use the printed part and question number to distinguish repeated prompts."""
    values: dict[int, Reading | None] = {}
    marks: dict[int, int] = {}
    for key, group in prompts.items():
        matches = [q for q in questions if (q.part, q.number) == key]
        if len(matches) != 1:
            continue
        question = matches[0]
        lines = question.lines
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
                        values[x] = None if x in values else out.read(c, out.toks[end].end + m.start(1))
        if not options:
            continue
        first = lines[0]
        ids = [t for c in lines for t in c.marks]
        if len(options) == 1 and ids and ids[0] == first.first + len(word_keys(key[1])) and ids[0] <= first.last:
            x = next(iter(options.values()))
            caption = group[x]
            if qualifier := re.match(r"^\((\w+)\) ", caption):
                if qualifier[1].casefold() not in question.section:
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
            captions = {tuple(word_keys(s.split(" — ")[0])) for s in group.values() if " — " in s}
            if len(captions) != 1:
                continue
            prompt = next(iter(captions))
            head = tuple(t.key for t in out.toks[first.first : min(first.last + 1, ids[0])])
            if not prompt or not any(head[i : i + len(prompt)] == prompt for i in range(len(head))):
                continue
            # A complete box-first list may wrap onto subsequent lines.
            found = {}
            for t in ids:
                c = out.token_cell(t)
                end = next((j for j in ids if t < j <= c.last), c.last + 1)
                found[tuple(tok.key for tok in out.toks[t + 1 : end])] = t
            if found.keys() == options.keys():
                marks.update({x: found[name] for name, x in options.items()})

    return values, marks


def _option_run(out: Out, marks: list[int], names: list[str]) -> int:
    """Return the last token of a fully labelled checklist, ignoring the state of each mark."""
    first, last = marks[0], marks[-1]
    cell = out.token_cell(first)
    run = ["" if t.box else t.key for t in out.toks[first : last + 1]]
    if last < out.token_cell(last).last and run + [out.toks[last + 1].key] == [v for k in names for v in ("", k)]:
        return last + 1
    if first > cell.first and [out.toks[first - 1].key] + run == [v for k in names for v in (k, "")]:
        return last
    if run == [""] * len(names) and cell.words[: len(names)] == names and first - cell.first == len(names):
        return last
    return -1


def numbered_answers(ref: Reference, out: Out) -> tuple[dict[int, Reading | None], dict[int, int]]:
    """Match choices and follow-up entries under a common numbered question."""
    if ref.source != "rules":
        return {}, {}
    prompts: dict[tuple[str, str], dict[int, str]] = {}
    groups: dict[tuple[str, str, str], dict[int, str]] = {}
    tails: dict[tuple[str, str, str], tuple[int, str, str]] = {}
    for x, it in ref.unpositioned:
        if it.table >= 0 or not (m := re.fullmatch(r"(?:Part (\d+)\. )?(\d+\.(?:[A-Za-z]\.)?) (.+)", it.path)):
            continue
        part, number, path = m.groups("")
        number = number.casefold()
        if part and it.group < 0 and it.kind in ("text", "box", "sig") and not out.grids:
            prompts.setdefault((part, number), {})[x] = path
        if it.ctx:
            continue
        if it.kind == "box":
            title, _, label = path.rpartition(" ")
            if label.rstrip(".").isalpha():
                groups.setdefault((part, number, title), {})[x] = label
        elif it.kind == "text" and (tail := re.fullmatch(r"((?:[a-zA-Z]{2,}\./){2,}[a-zA-Z]{2,}\.) (\w+)", path)):
            tails[part, number, ""] = x, tail[1], tail[2]
            groups.setdefault((part, number, ""), {})
    if not prompts and not groups:
        return {}, {}
    questions = _questions(out)
    values, marks = _part_readings(ref, out, questions, prompts)
    for owner, fields in groups.items():
        part, number, title = owner
        field, names, caption = tails.get(owner, (-1, "/".join(fields.values()), ""))
        labels = names.split("/")
        keys = word_keys(" ".join(labels))
        if len(keys) < 3 or len(set(keys)) != len(labels) or (fields and list(fields.values()) != labels):
            continue
        # The question owns the entire checklist. Mark placement may change
        # between outputs, but each label and its box must occur exactly once.
        title_words = word_keys(title)
        rows = [
            c
            for q in questions
            if q.number == number
            and (not part or part == q.part)
            and (not title or title_words in (q.title, q.previous))
            for c in q.lines
            if c.marks and any(label in c.words for label in keys)
        ]
        tokens = [j for c in rows for j in c.marks]
        if len(tokens) < len(keys):
            continue
        duplicate = len(tokens) > len(keys)
        tokens = tokens[: len(keys)]
        last = _option_run(out, tokens, keys)
        if last < 0:
            continue
        if fields:
            marks.update(zip(fields, [-1] * len(keys) if duplicate else tokens, strict=True))
        if field >= 0:
            values[field] = None
            if duplicate:
                continue
            c = out.token_cell(last)
            end = out.toks[last].end
            # A trailing field can be on the next line under its own caption.
            if (
                not c.text[end:].strip(" .*:")
                and (j := out.next_line(out.tcell[last])) >= 0
                and out.cells[j].words[:1] == word_keys(caption)
            ):
                c, end = out.cells[j], 0
            value = re.compile(rf"[\s.*:]*(?:{re.escape(caption)}[:\s]+)?(\[__+\]|[\w-]+)\s*", re.I).fullmatch(
                c.text, end
            )
            values[field] = out.read(c, value.start(1)) if value and value[1].casefold() != caption.casefold() else None
    return values, marks


def _section_questions(ref: Reference, out: Out) -> dict[int, int]:
    """Bind standalone option lines to the complete printed question under its numbered heading."""
    result: dict[int, int] = {}
    for x, it in ref.option_fields:
        if it.indexed_cell or it.group >= 0 or not ref.page_text:
            continue
        m = re.fullmatch(r"(\d+) ([^—]+) — ([^—]+\?) — (\w+)", it.path)
        if not m or len(word_keys(m[3])) < 5:
            continue
        heading = m[1] + " " + m[2]
        starts = [
            i
            for i, c in enumerate(out.cells)
            if c.table < 0 and c.text.startswith("#") and c.text.lstrip("# ").strip() == heading
        ]
        if len(starts) != 1:
            continue
        lines = []
        for c in out.cells[starts[0] + 1 :]:
            if c.section_break:
                break
            if c.text.strip():
                lines.append(c)
        # PDF text can wrap a numbered heading between two question lines.
        printed = " ".join(word_keys(ref.page_text.replace("\n" + m[2] + "  ", " ")))
        questions = [
            j
            for j, c in enumerate(lines)
            if c.text.rstrip().endswith("?") and set(word_keys(m[3])) <= set(word_keys(c.text))
        ]
        if len(questions) != 1 or questions[0] + 2 >= len(lines) or x + 1 >= len(ref.items):
            continue
        j = questions[0]
        if " " + " ".join([m[1], *word_keys(lines[j].text)]) + " " not in " " + printed + " ":
            continue
        line, other = lines[j + 1 : j + 3]
        sibling = it.path.rsplit(" — ", 1)[0] + " — " + other.text.strip()
        if ref.items[x + 1].kind != "box" or ref.items[x + 1].path != sibling:
            continue
        if j + 3 < len(lines) and any(t.box for t in out.toks[lines[j + 3].first : lines[j + 3].last + 1]):
            continue
        if line.last == line.first + 1 and out.toks[line.last].box and out.toks[line.first].key == m[4].casefold():
            result[x] = line.last
            result[x + 1] = -1
    return result


def section_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind 'caption [x] ID' runs to their printed section, independently of order."""
    groups: dict[str, dict[int, list[str]]] = {}
    codes: dict[str, dict[int, tuple[str, ...]]] = {}
    followups: dict[int, int] = {}
    pairs: dict[tuple[str, str], dict[str, int]] = {}
    ids: dict[str, int] = {}
    for x, it in ref.option_fields:
        if it.indexed_cell or it.group >= 0:
            continue
        path = it.path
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
    result.update(_section_questions(ref, out))
    result.update(_repeated_routing_marks(ref, out))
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
        elif active in groups and c.marks:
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
            marks = c.marks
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


def _paired_input_marks(ref: Reference, out: Out) -> dict[int, int]:
    """A mark can introduce a pair of labelled inputs followed by an alternative mark."""
    result: dict[int, int] = {}
    for x, it in ref.option_fields:
        if x + 4 >= len(ref.items):
            continue
        a, b, heading, other = ref.items[x + 1 : x + 5]
        if (a.kind, b.kind, heading.kind, other.kind) != ("text", "text", "anchor", "box"):
            continue
        owner, _, name = it.path.rpartition(" — ")
        if not owner or owner != other.ctx or owner != heading.label or not name.endswith(f"({a.label}/{b.label})"):
            continue
        title = word_keys(owner)
        labels = word_keys(a.label + " " + b.label)
        keys = out.keys()
        starts = [i for i in range(len(keys)) if keys[i : i + len(title)] == title]
        if len(starts) != 1:
            continue
        start = starts[0] + len(title)
        boxes = [j for j in range(start, min(start + 80, len(keys))) if out.toks[j].box]
        if len(boxes) < 2:
            continue
        left, right = boxes[:2]
        alternative = other.label_words
        # Both sublabels can sit on the line above the two controls.
        # Require the paired caption, printed instructions and one unique
        # alternative on an otherwise complete two-mark line.
        if right == left + 1 and labels and alternative and (ci := out.tcell[left]):
            line, prior = out.cells[ci], out.cells[ci - 1]
            note = keys[start : prior.first]
            if (
                line.table == prior.table == -1
                and line.first == left
                and keys[right + 1 : line.last + 1] == alternative
                and start <= prior.first
                and keys[prior.first : prior.last + 1] == labels
                and (not note or " " + " ".join(note) + " " in ref.printed_words)
                and sum(keys[j : j + len(alternative)] == alternative for j in range(len(keys))) == 1
            ):
                result[x], result[x + 4] = left, right
        if [k for k in keys[left + 1 : right] if not _isdigits(k)] == labels and keys[
            right + 1 : right + 1 + len(alternative)
        ] == alternative:
            result[x] = left
    return result


def _embedded_alternatives(ref: Reference, out: Out) -> dict[int, int]:
    """Recover a marked alternative interleaved with a multi-line instruction."""
    result: dict[int, int] = {}
    for x, it in ref.option_fields:
        if not x or ref.items[x - 1].kind != "text":
            continue
        p = ref.items[x - 1].location
        if not p or not p.anchor or not p.until or p.width or p.header:
            continue
        title, separator, caption = map(word_keys, (p.anchor, p.until, it.label))
        if not separator or len(caption) < 2:
            continue
        for _, c in out.lines:
            if c.last - c.first < len(title):
                continue
            keys = [t.key for t in out.toks[c.first : c.last + 1]]
            marks = [
                i
                for i in range(len(keys))
                if out.toks[c.first + i].box and keys[i + 1 : i + 1 + len(caption)] == caption
            ]
            for i in marks:
                if i < len(separator) or keys[i - len(separator) : i] != separator:
                    continue
                # Removing the alternative must restore the complete caption.
                split = i - len(separator)
                end = i + 1 + len(caption)
                while end in marks:
                    end += 1 + len(caption)
                words = keys[:split] + keys[end:]
                if any(words[j : j + len(title)] == title for j in range(max(0, split - len(title) + 1), split)):
                    result[x] = c.first + i if len(marks) == 1 and x not in result else -1
    return result


def _repeated_routing_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind a repeated routing instruction to a full question on the preceding line."""
    groups: dict[tuple[str, ...], dict[tuple[str, ...], int]] = {}
    for x, it in ref.option_fields:
        if it.group >= 0 or not it.ctx.endswith("?"):
            continue
        label = tuple(it.label_words)
        prompt = tuple(word_keys(it.ctx))
        if len(label) >= 3 and len(prompt) >= 3:
            owners = groups.setdefault(label, {})
            owners[prompt] = x if prompt not in owners else -1
    result: dict[int, int] = {}
    for label, owners in groups.items():
        if len(owners) < 2:
            continue
        candidates: dict[int, int] = {}
        for i, cell in enumerate(out.cells[:-1]):
            if cell.table >= 0 or "?" not in cell.text:
                continue
            keys = tuple(out.cells[i].words)
            matches = [x for q, x in owners.items() if keys[-len(q) :] == q]
            if len(matches) != 1 or (x := matches[0]) < 0:
                continue
            # Follow the consecutive answer lines only. A second copy or
            # missing mark cannot borrow the same option on another question.
            hits = []
            j = i + 1
            while j < len(out.cells):
                answer = out.cells[j]
                start, end = answer.first, answer.last
                if answer.table >= 0 or start >= end or "?" in answer.text:
                    break
                words = tuple(out.cells[j].words)
                if words == label:
                    mark = start if out.toks[start].box else end
                    valid = end == start + len(label) and out.toks[mark].box
                    hits.append(mark if valid else -1)
                elif not out.toks[start].box and not out.toks[end].box:
                    break
                j += 1
            if hits or j == i + 2:
                candidates[x] = hits[0] if len(hits) == 1 and x not in candidates else -1
        if any(mark >= 0 for mark in candidates.values()):
            result.update(candidates)
    return result


def circled_option_marks(ref: Reference, out: Out) -> tuple[dict[int, int], set[int]]:
    """Return each bound mark and the caption indices of complete rows missing all states."""
    groups: dict[str, dict[tuple[str, ...], list[int]]] = {}
    for x, it in ref.option_fields:
        if it.ctx or it.table >= 0:
            continue
        if m := re.fullmatch(r"(.+) ([一-鿿ぁ-ヿ]+)（○）", it.label):
            groups.setdefault(m[1], {}).setdefault(tuple(word_keys(m[2])), []).append(x)
    if not groups or not ref.page_text:
        return {}, set()
    # Wider spaces separate printed columns. Include intervening choices
    # even if the sparse reference labels only the outer alternatives.
    rows = [[tuple(word_keys(p)) for p in re.split(r"\s{2,}", line.strip())] for line in ref.page_text.splitlines()]
    keys = tuple(t.key for t in out.toks)
    assigned = Counter(label for group in groups.values() for label in group)
    result: dict[int, int] = {}
    unmarked: set[int] = set()
    for owner, owners in groups.items():
        if len(owners) < 2 or any(assigned[label] > 1 or len(xs) != 1 for label, xs in owners.items()):
            continue
        hits = [row for row in rows if row[-1] in owners and all(row.count(option) == 1 for option in owners)]
        if len(hits) != 1:
            continue
        row = hits[0]
        first = min(row.index(option) for option in owners)
        labels = row[first:]
        if len(set(labels)) != len(labels) or not all(labels):
            continue
        # A Latin middle dot transcribing a Japanese separator disappears
        # during tokenization. Retain the printed labels for rule lookup.
        shown = list(labels)
        names = tuple(w for part in labels for w in part)
        full = []
        separate = False
        marked = False
        heading = tuple(w for part in row[:first] for w in part)
        title = tuple(word_keys(owner))
        for c in out.cells:
            words = tuple(word_keys(c.text.replace("·", "・")))
            prefix = words[: -len(names)]
            complete = words[-len(names) :] == names and (not prefix or prefix == heading[-len(prefix) :])
            # A row can repeat the common heading before each option.
            # Keep each copy with its label to test the direction of all marks.
            if not complete and title and title[0] in words and len(owners) == len(labels):
                tail = words
                expanded = []
                for label in labels:
                    qualified = title + label if tail[: len(title)] == title else label
                    if tail[: len(qualified)] != qualified:
                        break
                    expanded.append(qualified)
                    tail = tail[len(qualified) :]
                if not tail and len(expanded) == len(labels):
                    shown, prefix, complete = expanded, (), True
            parts = re.split(rf"[{CHECKED_CHARS}{UNCHECKED_CHARS}]", c.text)
            if complete:
                full.append((c, len(prefix)))
                marked |= len(parts) > 1
            for part in parts:
                label = tuple(word_keys(part.replace("·", "・")))
                if label in labels:
                    separate |= not complete
                    marked |= len(parts) > 1
                    shown[labels.index(label)] = tuple(word_keys(part))
        # A parser can list every caption and omit all of the circles.
        # Count only a complete run on its own lines for coverage. Each
        # missing state still incurs its loss, including unselected choices.
        if len(owners) == len(labels) and not marked:
            runs = [
                c.first
                for c in out.cells
                if c.table < 0 and c.first <= c.last and keys[c.first : c.first + len(names)] == names
            ]
            if len(runs) == 1:
                end = runs[0] + len(names) - 1
                last = out.token_cell(end)
                if (
                    last.table < 0
                    and last.last == end
                    and all(out.cells[j].table < 0 for j in out.tcell[runs[0] : end + 1])
                ):
                    unmarked.update(owners[label][0] for label in labels)
                    result.update({owners[label][0]: -1 for label in labels})
                    continue
        # A complete set of printed alternatives owns even the missing
        # marks: the generic nearest-glyph rule could borrow a sibling.
        if len(owners) == len(labels) and marked:
            result.update({owners[label][0]: -1 for label in labels})
            if full:
                if len(full) > 1 or separate:
                    continue
                cell, skip = full[0]
                marks = cell.marks
                if len(marks) == 1:
                    if marks[0] == cell.first + skip:
                        result[owners[labels[0]][0]] = marks[0]
                    elif marks[0] == cell.last:
                        result[owners[labels[-1]][0]] = marks[0]
                    continue
        # Ignore occurrences inside prose. A second marked copy or
        # standalone label makes its position ambiguous.
        starts = []
        for label in shown:
            positions = [
                j
                for j in range(len(keys) - len(label) + 1)
                if keys[j : j + len(label)] == label
                and (
                    (j and out.toks[j - 1].box)
                    or (j + len(label) < len(keys) and out.toks[j + len(label)].box)
                    or tuple(out.token_cell(j).words) == label
                )
            ]
            if len(positions) != 1:
                break
            starts.append(positions[0])
        if len(starts) != len(labels):
            continue
        # A single choice per line identifies the mark even if
        # different lines put it on different sides of the label.
        cells = [out.token_cell(j) for j in starts]
        if (
            len(owners) == len(labels)
            and all(a.last + 1 == b.first for a, b in zip(cells, cells[1:], strict=False))
            and all(c.table < 0 and c.last - c.first == len(label) for c, label in zip(cells, shown, strict=True))
        ):
            for label, c, j in zip(labels, cells, starts, strict=True):
                mark = c.last if j == c.first else c.first
                if out.toks[mark].box:
                    result[owners[label][0]] = mark
            continue
        if any(b != a + len(label) + 1 for a, b, label in zip(starts, starts[1:], shown, strict=False)):
            continue
        left, right = starts[0], starts[-1] + len(shown[-1])
        leading = left > 0 and bool(out.toks[left - 1].box)
        if leading == (right < len(keys) and bool(out.toks[right].box)):
            continue
        left -= int(leading)
        right += int(not leading)
        cells = out.cells[out.tcell[left] : out.tcell[right - 1] + 1]
        if right != cells[-1].last + 1 or (len(cells) > 1 and any(c.table >= 0 for c in cells)):
            continue
        # A heading sharing a line with the first choice must match
        # the end of the printed heading and have no competing marks.
        prefix = keys[cells[0].first : left]
        if prefix and prefix != heading[-len(prefix) :]:
            continue
        if (left and out.toks[left - 1].box) or (right < len(keys) and out.toks[right].box):
            continue
        marks = [j - 1 if leading else j + len(label) for j, label in zip(starts, shown, strict=True)]
        if any(
            not out.toks[m].box or out.tcell[m] != out.tcell[j] or out.tcell[m] != out.tcell[j + len(label) - 1]
            for m, j, label in zip(marks, starts, shown, strict=True)
        ):
            continue
        if any(out.toks[m].box == 1 and label not in owners for label, m in zip(labels, marks, strict=True)):
            continue
        for label, mark in zip(labels, marks, strict=True):
            if label in owners:
                result[owners[label][0]] = mark
    return result, unmarked


def _trailing_square_marks(ref: Reference, out: Out, labels: dict[tuple[str, ...], list[int]]) -> dict[int, int]:
    """Bind the tick in '□ A (note) ✓ □ B' to A when both squares are printed."""
    result: dict[int, int] = {}
    for c in out.cells:
        if c.text.count("□") != 2 or not ("✓" in c.text or "✔" in c.text):
            continue
        lead, first, last = c.text.split("□")
        if lead.strip() or not first.strip() or not last.strip():
            continue
        # The complete line including the printed notes must survive.
        # Compare words alone so the reference's marks cannot supply a state.
        words = word_keys(c.text)
        if sum(line.count("□") == 2 and word_keys(line) == words for line in ref.page_text.splitlines()) != 1:
            continue
        pair: dict[int, int] = {}
        marks = list(c.marks)
        if len(marks) != 2 + sum(part.rstrip().endswith(("✓", "✔")) for part in (first, last)):
            continue
        for part in (first.strip(), last.strip()):
            tick = part.endswith(("✓", "✔"))
            label = part[:-1].strip() if tick else part
            bare = re.sub(r"[(（][^()（）]*[)）]$", "", label)
            ids = labels.get(tuple(word_keys(bare)), [])
            if len(ids) != 1 or any(ch in CHECKED_CHARS + UNCHECKED_CHARS for ch in label):
                break
            mark = marks.pop(0)
            pair[ids[0]] = marks.pop(0) if tick else mark
        if len(pair) != 2 or len({ref.items[x].ctx for x in pair}) != 1:
            continue
        # A second marked copy could contradict either alternative.
        titles = [ref.items[x].label_words for x in pair]
        duplicate = any(
            other is not c and other.marks and any(out.cells[j].words[: len(title)] == title for title in titles)
            for j, other in enumerate(out.cells)
        )
        for x, mark in pair.items():
            result[x] = -1 if duplicate or x in result else mark
    return result


def printed_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Read 'option (note) 3 [ ]' when the printed order is 'option 3 (note)'."""
    if not ref.page_text:
        return {}
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and it.ctx and it.group < 0 and not it.location:
            labels.setdefault(tuple(it.label_words), []).append(x)
    result = _letter_marks(ref, out)
    result.update(_paired_input_marks(ref, out))
    result.update(_embedded_alternatives(ref, out))
    # A list of alternatives can share one trailing mark before the next
    # heading. Require every word of the multi-line caption in order.
    lists = [
        (x, it.label_words)
        for x, it in enumerate(ref.items)
        if it.kind == "box" and not it.ctx and not it.location and ":" in it.label and it.group < 0
    ]
    if lists:
        for i, c in out.lines:
            if c.first != c.last or not out.toks[c.first].box:
                continue
            after = out.next_line(i)
            if after < 0 or not out.cells[after].text.startswith("#"):
                continue
            for x, caption in lists:
                first = c.first - len(caption)
                if first < 0 or not caption or out.tcell[first] == out.tcell[c.first - 1]:
                    continue
                start_cell = out.token_cell(first)
                if (
                    start_cell.table < 0
                    and start_cell.text.strip("* ").endswith(":")
                    and start_cell.first == first
                    and [t.key for t in out.toks[first : c.first]] == caption
                ):
                    result[x] = c.first if x not in result else -1
    if not labels:
        return result
    result.update(_trailing_square_marks(ref, out, labels))
    paper = ""
    for c in out.cells:
        # An action may follow both labelled boxes, as in "2. Allow [ ]
        # Deny [ ] collect documents". Both labels and the complete printed
        # action must agree, even when adjacent actions use the same pair.
        if c.table < 0 and c.first < c.last and out.toks[c.first].key.isdigit():
            ids = [t for t in range(c.first + 1, c.last + 1) if out.toks[t].box]
            if len(ids) == 2 and ids[1] < c.last:
                action = tuple(t.key for t in out.toks[ids[1] + 1 : c.last + 1])
                pair = {}
                for start, end in zip([c.first + 1, ids[0] + 1], ids, strict=True):
                    choice = tuple(t.key for t in out.toks[start:end])
                    items = [x for x in labels.get(choice, []) if tuple(word_keys(ref.items[x].ctx)) == action]
                    if len(items) == 1:
                        pair[items[0]] = end
                if len(pair) == 2:
                    for x, mark in pair.items():
                        result[x] = mark if x not in result else -1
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
            paper = ref.printed_words
        prefix = " " + " ".join(label) + " "
        if paper.count(prefix) != 1 or prefix + code.key + " " + " ".join(word_keys(note[1])) + " " not in paper:
            continue
        x = labels[label][0]
        result[x] = c.last if x not in result else -1
    return result


def _followup_mark(out: Out, question: str, letter: str, prompt: str) -> int | None:
    """A lettered option may introduce a second box with an example in its caption."""
    section = ""
    hits = []
    before, _, after = prompt.partition("☒")
    keys = [*word_keys(before), "☒", *word_keys(after)]
    for ci, c in enumerate(out.cells):
        if c.section_break:
            section = ""
        elif heading := re.match(r"(\d+)\.\s+", c.text):
            section = heading[1]
        elif section == question and (option := re.match(r"\(([a-z])\)\s+", c.text)):
            nxt = out.next_line(ci)
            if nxt < 0:
                continue
            line = out.cells[nxt]
            tokens = [t.key for t in out.toks[line.first : line.last + 1]]
            if tokens[: len(keys)] == keys:
                valid = option[1] == letter and len(tokens) == len(keys) + 1 and out.toks[line.last].box
                hits.append(line.last if valid else -1)
    return hits[0] if len(hits) == 1 else -1 if hits else None


def _letter_marks(ref: Reference, out: Out) -> dict[int, int]:
    """A long question can end with a dotted leader, a printed option code and one box."""
    labels: dict[str, list[tuple[int, str]]] = {}
    for x, it in ref.option_fields:
        if it.group >= 0:
            continue
        if m := re.fullmatch(r"(.+) \(([A-Z])\)", it.label):
            caption = word_keys(m[1].split(" — ")[-1])
            if len(caption) >= 2:
                labels.setdefault(m[2], []).append((x, " " + " ".join(caption) + " "))
    marks: dict[int, int] = {}
    if len(labels) < 2:
        return marks
    for ci, c in out.lines:
        if c.last < c.first + 1 or not out.toks[c.last].box:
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


def _inline_box_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind whole-pound rows and captions with a trailing dotted box number.

    Some amount columns are flattened into a heading followed by bare
    numbered fields. Their rule paths repeat the heading before a dash
    and name the corresponding row of the first column in parentheses.
    """
    fields: dict[str, tuple[int, list[str]]] = {}
    headings: dict[str, list[str]] = {}
    codes = Counter(it.label.partition(" ")[0] for it in ref.items)
    for x, it in ref.root_fields:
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
        if c.section_break:
            heading = [] if c.table >= 0 else c.words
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
                toks = [j for j in out.cells[ci].word_tokens if start <= out.toks[j].start < start + len(match[1])]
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
            if pos > c.last or out.toks[pos].start != match.start(1) or c.words[: len(caption_keys)] != caption_keys:
                continue
            seen[code] += 1
            tail = c.text[match.end() :]
            if re.fullmatch(r"(?:\[_{2,}\]\s*)+", tail):
                found[code] = Reading([], "")
            elif slot := money.fullmatch(tail):
                found[code] = out.read(c, match.end() + slot.start(1))
            elif "£" not in tail and ";" not in tail and word_keys(tail):
                found[code] = out.read(c, match.end())
            break
    return {fields[code][0]: reading if seen[code] == 1 else None for code, reading in found.items()}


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
    for _, c in out.lines:
        if c.last - c.first < 2:
            continue
        marks = c.marks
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


def _option_text_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve a field attached to a marked option or its instruction directly below."""
    result: dict[int, Reading | None] = {}
    for x, it in ref.caption_fields:
        if not x:
            continue
        option = ref.items[x - 1]
        if option.kind != "box" or not option.ctx:
            continue
        title, label, name = word_keys(option.ctx), option.label_words, it.label_words
        combined = not it.ctx and len(label) >= 2 and name[: len(label)] == label
        follow = it.ctx == option.ctx and len(name) >= 2 and name != label
        paired = (
            it.ctx == option.ctx
            and label == name
            and x >= 2
            and ref.items[x - 2].kind == "box"
            and ref.items[x - 2].ctx == it.ctx
        )
        if not (combined or follow or paired):
            continue
        owner = False
        for ci, c in enumerate(out.cells):
            if c.table >= 0 or not c.text.strip():
                owner = False
                continue
            keys = c.words
            if combined and keys == title:
                owner = True
                continue
            marks = c.marks
            if not marks:
                owner = False
                continue
            if combined and owner and marks == [c.first, c.last] and keys == name:
                result[x] = None
                continue
            if combined and owner and len(marks) == 1 and marks[0] == c.first and keys[: len(name)] == name:
                end = out.toks[c.first + len(name)].end
                if c.text[end:].strip(" :.*()"):
                    record_slot(result, x, out.read(c, end))
            if paired and len(marks) == 2:
                heading = [t.key for t in out.toks[c.first : marks[0]]]
                if heading and heading[0].isdigit():
                    heading = heading[1:]
                if (
                    heading == title + ref.items[x - 2].label_words
                    and [t.key for t in out.toks[marks[0] + 1 : marks[1]]] == label
                ):
                    end = out.toks[marks[1]].end
                    # A printed arrow can lead into the next question when a
                    # parser flattens the whole row. Keep its missing-field charge.
                    tail = c.text[end:].lstrip()
                    if tail.startswith(("▶", "►", "→")) and len(words := word_keys(tail)) >= 5:
                        if " ".join(words[:5]) in " ".join(word_keys(ref.page_text)):
                            continue
                    if c.text[end:].strip():
                        record_slot(result, x, out.read(c, end))
            if (
                follow
                and keys[: len(title)] == title
                and [t.key for t in out.toks[marks[-1] + 1 : c.last + 1]] == label + name
            ):
                sep = marks[-1] + len(label)
                if c.text[out.toks[sep].end : out.toks[sep + 1].start].strip() not in ("-", "–", "—"):
                    continue
                # A blank separator before this answer is ordinary Markdown.
                # Stop at the next question or section instead of reading it.
                following = next((row for row in out.cells[ci + 1 : ci + 3] if row.text.strip()), None)
                if (
                    following
                    and not following.marks
                    and following.table < 0
                    and not following.text.startswith("#")
                    and "?" not in following.text
                ):
                    record_slot(result, x, out.read(following))
                else:
                    result[x] = None
    return result


def _input_below_choices(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read the single input below the complete list of printed choices."""
    results: dict[int, Reading | None] = {}
    for x, loc in ref.positioned_fields:
        it = ref.items[x]
        if not loc.anchor or it.table >= 0:
            continue
        anchor = word_keys(loc.anchor)
        if loc.after and "/" in loc.anchor:
            labels = [word_keys(label) for label in loc.anchor.split("/")]
            for ci, c in out.lines:
                if out.cells[ci].words != anchor:
                    continue
                rows = out.cells[ci + 1 : ci + 2 + len(labels)]
                if len(rows) != len(labels) + 1 or any(r.table >= 0 for r in rows):
                    continue
                if any(
                    c.first > c.last
                    or not out.toks[c.first].box
                    or [t.key for t in out.toks[c.first + 1 : c.last + 1]] != label
                    for c, label in zip(rows[:-1], labels, strict=True)
                ):
                    continue
                answer = rows[-1]
                slot = r"\s*(?:-\s+:\s*)?(\[_{2,}\]|\d+)\s*"
                end = ci + len(labels) + 2
                if end < len(out.cells) and re.fullmatch(slot, out.cells[end].text):
                    results[x] = None
                elif m := re.fullmatch(slot, answer.text):
                    record_slot(results, x, out.read(answer, m.start(1)))
    return results


def _shared_option_inputs(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A selected or empty mark can share its printed caption with a text field."""
    fields: dict[str, list[int]] = {}
    for x, it in ref.caption_fields:
        if not x or not it.ctx:
            continue
        peer = ref.items[x - 1]
        if peer.kind == "box" and it.ctx == peer.ctx and it.label == peer.label and len(it.label_words) >= 2:
            fields.setdefault(it.label, []).append(x)
    result: dict[int, Reading | None] = {}
    for label, xs in fields.items():
        if len(xs) != 1:
            continue
        x = xs[0]
        for _, c in out.lines:
            if c.last < c.first or not out.toks[c.first].box:
                continue
            start = out.toks[c.first].end
            stop = next((out.toks[j].start for j in range(c.first + 1, c.last + 1) if out.toks[j].box), len(c.text))
            span = c.text[start:stop].strip()
            if not span.startswith(label + " "):
                continue
            raw = span[len(label) :].strip()
            a = c.text.index(raw, start + len(label))
            tokens = [j for j in range(c.first + 1, c.last + 1) if a <= out.toks[j].start < stop]
            record_slot(result, x, Reading(tokens, raw))
    return result


OPTIONS_READERS = (
    _shared_option_inputs,
    _option_text_readings,
    _inline_box_readings,
    _option_details,
    _input_below_choices,
)
