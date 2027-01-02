"""Inputs shared by every Forms reader.

Normalize Markdown and HTML once into cells and tokens. Read annotations into
fields with optional coordinates. Neither step chooses a score for a value.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import accumulate, groupby
from typing import Any

WEAK_WEIGHT = 0.25  # one- and two-letter words (de, of, s, no)

CHECKED = "\u2612"
UNCHECKED = "\u2610"
CHECKED_CHARS = "☑☒✓✔✅■●◉⦿⊠⊗ⓧⓍ✗✘▣◼⬛"
UNCHECKED_CHARS = "☐□○◯⬜▢◻❏❐❑❒"

# month names (English, Spanish, French, German; folded) for dates written with words
_MONTH_NAMES = (
    "january february march april may june july august september october november december",
    "jan feb mar apr may jun jul aug sep oct nov dec",
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
    "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre",
    "januar februar marz april mai juni juli august september oktober november dezember",
)
MONTHS: dict[str, int] = {m: i + 1 for names in _MONTH_NAMES for i, m in enumerate(names.split())}
MONTHS.update({"sept": 9, "setiembre": 9, "maerz": 3})

# captions of one part of a date written in day / month / year boxes (folded): word -> "d", "m" or "y"
_DATE_UNIT_WORDS = {
    "d": "d dd jj day days jour tag dia dag 日",
    "m": "m mm month mois monat mes maand 月",
    "y": "y yy yyyy year annee jahr ano anio jaar jjjj aa aaaa 年",
}
DATE_UNITS: dict[str, str] = {w: u for u, words in _DATE_UNIT_WORDS.items() for w in words.split()}
DATE_ORDERS = ("dmy", "mdy", "ymd")  # the common orders a date's parts are written in

_CJK = re.compile("[\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f]")
_ENTITIES = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
    "nbsp": " ",
    "emsp": "\u2003",
    "ensp": " ",
    "thinsp": " ",
    "ndash": "–",
    "mdash": "—",
    "hellip": "…",
    "rsquo": "’",
    "lsquo": "‘",
    "ldquo": "“",
    "rdquo": "”",
    "bull": "•",
    "middot": "·",
    "times": "×",
    "deg": "°",
    "dollar": "$",
    "check": "✓",
    "cross": "✗",
    "squ": "□",
    "square": "□",
    "ballot": "☐",
}

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2048)
def _is_word(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM"


@lru_cache(maxsize=2048)
def _key_chars(ch: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", ch) if unicodedata.category(c) != "Mn").lower()


@dataclass
class Tok:
    key: str
    start: int  # character span in its cell's text
    end: int
    box: int = 0  # 1 checked, 2 unchecked


def tokenize(text: str) -> list[Tok]:
    out: list[Tok] = []
    key: list[str] = []
    start = 0

    def flush(end: int) -> None:
        if key:
            out.append(Tok("".join(key), start, end))
            key.clear()

    for ci, ch in enumerate(text):
        if ch in "●◉" and out and out[-1].box and not key and not text[out[-1].end : ci].strip():
            continue  # "☐ ● Yes": a printed bullet after the option's box is no second box
        if ch in CHECKED_CHARS or ch in UNCHECKED_CHARS:
            flush(ci)
            out.append(Tok(CHECKED if ch in CHECKED_CHARS else UNCHECKED, ci, ci + 1, 1 if ch in CHECKED_CHARS else 2))
        elif _CJK.match(ch):
            flush(ci)
            k = _key_chars(ch)
            if k:
                out.append(Tok(k, ci, ci + 1))
        elif _is_word(ch):
            kc = _key_chars(ch)
            if kc and not key:
                start = ci
            key.extend(kc)
        else:
            flush(ci)
    flush(len(text))
    return out


def word_keys(text: str) -> list[str]:
    return [t.key for t in tokenize(clean_text(text)) if not t.box]


def unique_match[T](matches: Sequence[T]) -> T | None:
    """An ambiguous claim leaves the field unresolved, even if the candidates agree."""
    return matches[0] if len(matches) == 1 else None


def phrase_starts(tokens: Sequence[str], phrase: Sequence[str], start: int = 0, stop: int | None = None) -> list[int]:
    """First token of every exact, nonempty occurrence wholly within [start, stop)."""
    if not phrase:
        return []
    end = len(tokens) if stop is None else min(stop, len(tokens))
    return [
        i
        for i in range(start, end - len(phrase) + 1)
        if tokens[i] == phrase[0] and tokens[i : i + len(phrase)] == phrase
    ]


def _isdigits(s: str) -> bool:
    return bool(s) and all(ch in "0123456789" for ch in s)


def _weight(key: str) -> float:
    if len(key) <= 2 and not _isdigits(key) and not _CJK.match(key):
        return WEAK_WEIGHT
    return 1.0


# ---------------------------------------------------------------------------
# Markup cleaning (one cell of output, or one caption of the reference)
# ---------------------------------------------------------------------------


def _rx(p: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(p, flags)


# whitespace exactly as JavaScript's \s (Python's str.strip / str.split also take \x1c-\x1f and \x85)
_WS = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_WS_EDGES = _rx("^[" + _WS + "]+|[" + _WS + "]+$")
_WS_RUN = _rx("[" + _WS + "]+")


def _strip(text: str) -> str:
    return _WS_EDGES.sub("", text)


_ENTITY = _rx(r"&(#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,7});")
_OUTLINE_TICK = _rx(r"[☐□◯○][ \t]+[✓✔]")
_BR = _rx(r"<br[ \t]*/?>", re.IGNORECASE)
_INPUT = _rx(r"<input(?:[ \t\n][^<>]*)?>", re.IGNORECASE)
_ATTRIBUTE = _rx(r"""\s+([^\s=<>/"']+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>/]+)))?""")
_BLANK = "[___]"
_CONTROL = _rx(_INPUT.pattern + r"|<empty[ \t]*/?>(?:</empty>)?|\[[ \t]*_{2,}[ \t]*\]", re.IGNORECASE)
_TEXT_CONTROL = _rx(r'<input type="text" value="([^"<>]*)">')
_SLOT = _rx(_TEXT_CONTROL.pattern + r"|\[___\]")
_HIDDEN_STYLE = _rx(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|opacity\s*:\s*(?:0+(?:\.0*)?|\.0+)%?)"
    r"\s*(?:!\s*important\s*)?(?:;|$)",
    re.I,
)
_TEXT_WRAPPER = _rx(r"</?(?:p|span|div|li|i|em|b|u|strong|sup)>", re.IGNORECASE)
_ESCAPE = _rx(r"\\([!-/:-@\[-`{-~])")
_IMAGE = _rx(r"!\[([^\]\n]*)\]\([^)\n]*\)")
_LINK = _rx(r"\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_BOX_CHECKED = _rx(r"\[[xX✓✔●■✗✘☒☑*][ \t]?\]|\([xX●•✓✔][ \t]?\)|:selected:")
# "( )" is an empty radio button, unless three digits follow (a printed area-code bracket: "( ) 503 555-0175")
_BOX_UNCHECKED = _rx(r"\[[ \t\u00a0]?\]|\([ \t\u00a0]\)(?![ \t*_:]*(?:<[^<>]*>[ \t*_:]*)*[0-9]{3})|:unselected:")
# a state word in brackets is a box: "[checked] Label", "Label [unchecked]"
_BOX_WORD_CHECKED = _rx(r"\[[ \t]*(?:checked|selected|ticked|marked)[ \t]*\]", re.IGNORECASE)
_BOX_WORD_UNCHECKED = _rx(r"\[[ \t]*(?:un|not[ \t]?)(?:checked|selected|ticked|marked)[ \t]*\]", re.IGNORECASE)
_AUTOLINK = _rx(r"<((?:[a-z][a-z0-9+.-]*:|www\.)[^<> \t\n]+|[^<> \t\n@]+@[^<> \t\n@]+\.[^<> \t\n@]+)>", re.IGNORECASE)
_TAG = _rx(r"</?[A-Za-z][^<>]*>")
_HTML_COMMENT = _rx(r"<!--[\s\S]*?-->")
_FILL = _rx(r"_{3,}|\.{4,}|-{3,}|…{2,}")
_PAREN = _rx(r"\((?:[^()]|\([^()]*\))*\)|\[[^\[\]]*\]")
_PAREN_ALL = _rx(r"^(?:\((?:[^()]|\([^()]*\))*\)|\[[^\[\]]*\])(?![\s\S])")
_LEAD_HINT = _rx(r"[ \t:*_]*(\((?:[^()]|\([^()]*\))*\))")
# a superscript number written as a tag keeps its superscript form, so a footnote mark stays recognisable
_SUP_NUM = _rx(r"<sup(?:[ \t\n][^<>]*)?>[ \t]*([0-9]{1,3})[ \t]*</sup[ \t]*>", re.IGNORECASE)
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _entity(m: re.Match[str]) -> str:
    body = m.group(1)
    if body.startswith("#"):
        try:
            code = int(body[2:], 16) if body[1:2] in ("x", "X") else int(body[1:])
            return chr(code) if 0 < code < 0x110000 else ""
        except ValueError:
            return m.group(0)
    return _ENTITIES.get(body.lower(), m.group(0))


def _input_value(control: re.Match[str]) -> str:
    return control[1] or ""


def _canonical_control(m: re.Match[str]) -> str:
    """Parse attributes by name, keeping the visible value separate from the surrounding markup."""
    tag = m[0]
    if not tag.lower().startswith("<input"):
        return _BLANK
    pairs = _ATTRIBUTE.findall(tag)
    attrs = {k.lower(): a or b or v for k, a, b, v in pairs}
    if len(attrs) != len(pairs) or "hidden" in attrs or _HIDDEN_STYLE.search(attrs.get("style", "")):
        return " "
    kind = attrs.get("type", "").lower()
    if kind in ("checkbox", "radio"):
        return "[x]" if "checked" in attrs else "[ ]"
    if kind not in ("text", "number", "tel", "email", "date") or _ATTRIBUTE.sub("", tag[6:]).strip(" \t\n/>"):
        return " "
    # Serialize one unambiguous token until cell boundaries are known.
    # Entities inside an answer are decoded once, when reading the slot.
    value = attrs.get("value", "").replace('"', "&quot;")
    return f'<input type="text" value="{value}">' if value.strip() else _BLANK


def _boxed_currency(text: str) -> str:
    """An explicit currency and two cents boxes delimit one amount, including its sign."""
    m = re.search(r"[$€£¥]([ \t\d.+,•·−\[\]_-]+)$", text.rstrip())
    if not m:
        return text
    # Some transcripts put the printed outline before every bare digit.
    # An unpaired empty box is padding only before the number starts.
    body = m[1]
    marked, count = re.subn(r"\[___\]\s*((?:[+−-]\s*)?\d)", r" \1 ", body)
    if count and count == sum(ch.isdigit() for ch in body):
        body = re.sub(r"\[___\]\s*([.,·•])", r" \1 ", marked)
    body = re.sub(r"^([+−-]?)(?:\s*\[(?:___|[ \t]*)\])+", r"\1", body.lstrip())
    body = re.sub(r"\[[ \t]*(\d)[ \t]*\]", r" \1 ", body).strip()
    if not re.fullmatch(r"[+−-]?\s*\d(?:\s+\d)*\s*[.,·•]\s*\d\s+\d", body):
        return text
    whole, cents = re.split(r"[.,·•]", "".join(body.split()))
    return text[: m.start(1)] + " " + whole + ("" if cents == "00" else "." + cents)


def clean_text(text: str) -> str:
    """Markup-free text of one cell: entities, escapes, links, images, box notations, tags."""
    if "<input" in text.lower():
        text = _CONTROL.sub(_canonical_control, text)
    if "<" in text and _TEXT_CONTROL.search(text):
        controls = list(_SLOT.finditer(text))
        values = [_ENTITY.sub(_entity, _input_value(m)).strip() for m in controls]
        left, right = text[: controls[0].start()], text[controls[-1].end() :]
        gaps = [text[a.end() : b.start()] for a, b in zip(controls, controls[1:], strict=False)]
        # Keep controls separated by printed words in their original
        # order. A value inside a quoted attribute is data, not markup.
        if (len(gaps) == 1 and gaps[0].strip() == "@") or all(
            any(c.isalpha() for c in _TAG.sub("", part)) for part in gaps
        ):
            parts = [clean_text(left), values[0] or _BLANK]
            for gap, value in zip(gaps, values[1:], strict=True):
                parts.extend([clean_text(gap), value or _BLANK])
            return " ".join([*parts, clean_text(right)])
        if len(controls) >= 3 and all(re.fullmatch(r"[0-9]?", v) for v in values):
            # Preserve decimals and date separators. Never close a gap
            # inside a run of individual digit boxes.
            digits = "".join(v or " " for v in values).strip()
            if " " not in digits and all(re.fullmatch(r"\s*[/·.,]?\s*", gap) for gap in gaps):
                run = _SLOT.sub(_input_value, text[controls[0].start() : controls[-1].end()])
                return clean_text(left) + " " + run + " " + clean_text(right)
    # Some layouts preserve each printed outline and attach the
    # overlaid tick as a superscript to its caption. Keep explicit
    # unchecked controls and ordinary consecutive marks distinct.
    if "☐" in text and "<sup>" in text:
        text = re.sub(r"☐[ \t]+([^\W\d_]+(?:[- ][^\W\d_]+){0,4})<sup>[✓✔]</sup>", r"☒ \1", text)
    s = _ENTITY.sub(_entity, text)
    if "<" in s or "[" in s:
        s = _CONTROL.sub(_canonical_control, s)
    # Some parsers emit an outline and its overlaid tick as adjacent
    # characters. Keep separated glyphs distinct for conflict detection.
    if "✓" in s:
        s = re.sub(r"[◯○□☐]✓", CHECKED, s)
    s = _BR.sub(" ", s)
    if "\\underline{" in s:
        s = re.sub(r"\\underline\{(?:[ \t]*\|){2,}[ \t]*\}", " [empty] ", s)
    s = _ESCAPE.sub(lambda m: m.group(1), s)
    # Keep any answer after an explicit blank marker in the value run.
    s = re.sub(r"\[blank[ \t]+(?:response[ \t]+area|field|box)\]", "[empty]", s, flags=re.IGNORECASE)
    s = _IMAGE.sub(lambda m: " " + m.group(1) + " ", s)
    s = _LINK.sub(lambda m: m.group(1), s)
    # Tokenization already separates box glyphs from words. Synthetic
    # spaces would move answers and break otherwise identical captions.
    s = _BOX_CHECKED.sub(CHECKED, s)
    s = _BOX_WORD_CHECKED.sub(CHECKED, s)
    s = _BOX_WORD_UNCHECKED.sub(UNCHECKED, s)
    s = _BOX_UNCHECKED.sub(UNCHECKED, s)
    s = s.replace("☑", CHECKED)
    s = _AUTOLINK.sub(lambda m: " " + m.group(1) + " ", s)
    s = _SUP_NUM.sub(lambda m: " " + m.group(1).translate(_SUPERSCRIPT) + " ", s)
    s = _TAG.sub(" ", s)
    # An isolated math glyph after a prompt acts like its Unicode symbol.
    if r"\diamond" in s:
        s = re.sub(r"(?<!\S)\$\\diamond\$(?!\S)", "◇", s)
    # The multiplication cross can represent a selection in an inline
    # list. Require a marked list boundary, word labels and an empty sibling.
    if "✕" in s:
        option = rf"[✕{UNCHECKED_CHARS}](?:[ \t]+[^\W\d_]{{2,}}){{1,5}}"
        choices = re.search(rf"(?:^|[?:])[ \t]*({option}(?:[ \t]+{option})+)[ \t]*$", s)
        if choices and any(ch in UNCHECKED_CHARS for ch in choices[1]):
            s = s[: choices.start(1)] + s[choices.start(1) :].replace("✕", CHECKED)
    # OCR sometimes emits a square-root glyph for a tick. Restrict that
    # interpretation to an explicit Yes/No option, leaving math unchanged.
    s = re.sub(r"(?i)(\b(?:yes|no)\b[ \t*_]*)√(?=[ \t*_]*(?:$|▶|(?:yes|no)\b[ \t*_]*[□☐]))", r"\1" + CHECKED, s)
    s = re.sub(
        r"(?i)(\b(?:yes|no|male|female)\b[ \t*_]*)\$\\(boxtimes|square)\$",
        lambda m: m[1] + (CHECKED if m[2].casefold() == "boxtimes" else UNCHECKED),
        s,
    )
    return s


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    text: str
    line: int
    table: int = -1
    row: int = 0
    col: int = 0
    fill: bool = False  # a fill-in line or cell with no words (____)
    rowspanned: bool = False  # covered by the rowspan of an HTML cell above (no text of its own)
    colspanned: bool = False  # a slot a colspan cell to its left covers
    first: int = 0  # first token index
    last: int = -1  # last token index (inclusive); last < first = no tokens
    image_stub: bool = False  # standalone Markdown crop with a generic alternative text
    span_gap: tuple[int, int] | None = None  # character bounds between two separately styled entries
    words: list[str] = field(default_factory=list)  # ordered keys, excluding box states
    breaks: tuple[int, ...] = ()  # HTML line break offsets in cleaned text
    word_tokens: list[int] = field(default_factory=list)  # positions in Out.toks, aligned with words
    marks: list[int] = field(default_factory=list)  # checkbox token positions in reading order
    merged: bool = False  # includes the origin and all covered positions
    # Number of physical slots from this position to the right/bottom
    # edge of the span, including this slot. A plain cell is 1 by 1.
    width: int = 1
    height: int = 1

    def starts_with(self, caption: list[str]) -> bool:
        return self.words[: len(caption)] == caption

    @property
    def section_break(self) -> bool:
        """A table or Markdown heading closes any active label group."""
        return self.table >= 0 or self.text.startswith("#")

    @property
    def line_break(self) -> int:
        return self.breaks[0] if len(self.breaks) == 1 else -1

    @property
    def tokens(self) -> range:
        """Indices of all tokens in this cell, including checkboxes."""
        return range(self.first, self.last + 1)


@dataclass(frozen=True)
class FieldLine:
    """One line in a paragraph, list or table cell. All offsets are in the original cell."""

    cell: Cell
    start: int
    text: str
    indent: int

    def child_of(self, heading: FieldLine) -> bool:
        if self.cell.table >= 0 or heading.cell.table >= 0:
            return self.cell is heading.cell
        return self.indent > heading.indent or self.indent == heading.indent == -1

    def read(self, out: Out, match: re.Match[str], group: int) -> Reading:
        return out.read(self.cell, self.start + match.start(group), self.start + match.end(group))


@dataclass
class Out:
    toks: list[Tok]
    tcell: list[int]  # cell of each token
    cells: list[Cell]
    grids: list[list[list[int]]]  # per output table: rows of cell indices
    split_binary: bool = False  # Repeated Yes/No pairs with detached marks on separate lines.
    # Captions are revisited during shielding, location and duplicate detection.
    # Cache only coordinates and scores. Each item modifies its own occurrences.
    candidates: dict[tuple[tuple[str, ...], bool], list[tuple[int, int, float]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def token_cell(self, index: int) -> Cell:
        return self.cells[self.tcell[index]]

    @cached_property
    def token_keys(self) -> list[str]:
        """Normalized words and marks in output order. Treat this index as read-only."""
        return [t.key for t in self.toks]

    @cached_property
    def word_index(self) -> dict[str, list[int]]:
        """Positions of non-checkbox tokens for caption and copy searches, in output order."""
        index: dict[str, list[int]] = {}
        for j, t in enumerate(self.toks):
            if not t.box:
                index.setdefault(t.key, []).append(j)
        return index

    def keys(self, indices: Sequence[int]) -> list[str]:
        return [self.token_keys[i] for i in indices]

    def ends_line(self, index: int) -> bool:
        cell = self.token_cell(index)
        return index == cell.last or any(
            self.toks[index].end <= offset <= self.toks[index + 1].start for offset in cell.breaks
        )

    def next_line(self, index: int) -> int:
        """Next non-table line with tokens or a fill marker. Stop at a table."""
        for i in range(index + 1, len(self.cells)):
            cell = self.cells[i]
            if cell.table >= 0:
                break
            if cell.first <= cell.last or cell.fill:
                return i
        return -1

    def cell_at(self, table: int, row: int, col: int) -> int:
        grid = self.grids[table]
        if 0 <= row < len(grid) and 0 <= col < len(grid[row]):
            return grid[row][col]
        return -1

    def row_origin(self, cell: Cell) -> Cell | None:
        """Follow a vertical merge in the same column, stopping at a gap."""
        while cell.rowspanned:
            above = self.cell_at(cell.table, cell.row - 1, cell.col)
            if above < 0:
                return None
            cell = self.cells[above]
        return cell

    def span(self, tokens: Sequence[int]) -> str:
        """Keep signs and punctuation in each cell and delimit cross-cell readings."""
        parts = []
        for i, group in groupby(tokens, key=self.tcell.__getitem__):
            cell = self.cells[i]
            run = list(group)
            start, end = self.toks[run[0]].start, self.toks[run[-1]].end
            parts.append(_strip(_signed_span(cell.text, start, end, markdown_line=cell.table < 0)))
        return " / ".join(parts)

    def read_tokens(self, tokens: list[int]) -> Reading:
        return Reading(tokens, self.span(tokens))

    def read(self, cell: Cell, start: int = 0, end: int | None = None) -> Reading:
        """Read one character span without losing the source tokens that establish ownership."""
        if end is None:
            end = len(cell.text)
        tokens = [j for j in cell.tokens if start <= self.toks[j].start < end]
        return Reading(tokens, _strip(cell.text[start:end]))

    def row_of(self, cell: Cell) -> list[int]:
        """Physical positions of a table row, including placeholders for merged cells."""
        return self.grids[cell.table][cell.row]

    def independent(self, row: Sequence[int]) -> bool:
        """All positions exist and each owns its own answer."""
        return all(ci >= 0 and not self.cells[ci].merged for ci in row)

    def rectangular(self, grid: list[list[int]], width: int | None = None, *, separate: bool = False) -> bool:
        """All rows have the requested width and no gaps. Separate cells also exclude merged spans."""
        if width is None:
            width = len(grid[0]) if grid else 0
        return all(len(row) == width and (self.independent(row) if separate else -1 not in row) for row in grid)

    def explicit_slot(self, cell: Cell, start: int, value: str) -> Reading | None:
        """A text slot needs a word or explicit blank. Punctuation and box marks are not blank answers."""
        reading = self.read(cell, start, start + len(value))
        if not reading.toks:
            return Reading([], "") if _BLANK_MARK.fullmatch(value.strip()) else None
        if any(self.toks[j].box for j in reading.toks):
            return None
        reading.text = value.strip()
        return reading

    def slots(self, cell: Cell, start: int, slots: Sequence[re.Match[str]], width: int) -> list[Reading | None]:
        """One marker covers one slot. Partial text without delimiters has no stable position."""
        blanks = [bool(_BLANK_MARK.fullmatch(slot[0])) for slot in slots]
        if not any(blanks) or len(slots) > width or (len(slots) < width and not all(blanks)):
            return []
        answers = [self.explicit_slot(cell, start + slot.start(), slot[0]) for slot in slots]
        return answers + [None] * (width - len(slots))

    @cached_property
    def field_lines(self) -> list[FieldLine]:
        """Retain list depth and hard breaks, preserving original answer spans through emphasis."""
        lines = []
        for c in self.cells:
            start = 0
            for end in (*c.breaks, len(c.text)):
                raw = c.text[start:end]
                bullet = re.match(r"([ \t]*)[-*+]\s+(?=\S)", raw)
                indent = len(bullet[1].expandtabs()) if bullet else -1
                offset = start + (bullet.end() if bullet else 0)
                text = c.text[offset:end].replace("**", "  ")
                if text.strip():
                    lines.append(FieldLine(c, offset, text, indent))
                start = end + 1
        return lines

    @cached_property
    def visible_cells(self) -> list[Cell]:
        return [cell for cell in self.cells if cell.text.strip()]

    @cached_property
    def lines(self) -> tuple[tuple[int, Cell], ...]:
        """Non-table lines with their original indices, including blank lines."""
        return tuple((i, c) for i, c in enumerate(self.cells) if c.table < 0)

    @cached_property
    def line_positions(self) -> dict[tuple[str, ...], list[int]]:
        """Index non-table lines only when numbered subfields need a complete caption."""
        positions: dict[tuple[str, ...], list[int]] = {}
        for i, c in self.lines:
            positions.setdefault(tuple(c.words), []).append(i)
        return positions


_HTML_TABLE = _rx(r"<table(?:[ \t\n][^>]*)?>([\s\S]*?)</table[ \t]*>", re.IGNORECASE)
_FIELD_ROW = _rx(r"<tr>\s*<th>([^<>\n]+)</th>\s*<td>([^<>\n]*)</td>\s*</tr>", re.IGNORECASE)
_TR = _rx(r"<tr(?:[ \t\n][^>]*)?>", re.IGNORECASE)
_TD = _rx(
    r"<(td|th)((?:[ \t\n][^>]*)?)>([\s\S]*?)(?=<td(?:[ \t\n][^>]*)?>|<th(?:[ \t\n][^>]*)?>|</tr|(?![\s\S]))",
    re.IGNORECASE,
)
_TD_CLOSE = _rx(r"</t[dh][ \t]*>", re.IGNORECASE)
_COLSPAN = _rx(r"colspan[ \t]*=[ \t]*[\"']?([0-9]+)", re.IGNORECASE)
_ROWSPAN = _rx(r"rowspan[ \t]*=[ \t]*[\"']?([0-9]+)", re.IGNORECASE)
_PIPE_ROW = _rx(r"^[ \t]*\|.*\|[ \t]*$")
_PIPE_SEP = _rx(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$")
_PIPE_SPLIT = _rx(r"(?<!\\)\|")
_BARE_ROW = _rx(r"^(?![ \t]*\|)[^|\n]*(?: \| [^|\n]*)+$")  # "a | b | c" without outer pipes
_TABLE_MARK = _rx("^\u0000T([0-9]+)\u0000$")
_ROWSPANNED = "\u0000R"  # placeholder text of a slot covered by a rowspan from above
_COLSPANNED = "\u0000S"  # text of a slot covered by a colspan cell to its left


def _span_size(match: re.Match[str] | None, limit: int) -> int:
    # Three significant digits already exceed either grid expansion cap.
    return min(limit, int(match[1].lstrip("0")[:3] or "0")) if match else 1


def _html_rows(inner: str) -> list[list[str]]:
    """Rows of cell texts; a spanned cell keeps its text in its first slot and leaves the others empty, so the
    cells of later rows stay under their own columns. Slots a colspan covers hold ``_COLSPANNED``, slots
    a rowspan from above covers hold ``_ROWSPANNED``."""
    rows: list[list[str]] = []
    pending: dict[int, int] = {}  # column -> rows a rowspan above still covers
    for part in _TR.split(inner)[1:]:
        row: list[str] = []
        spent: set[int] = set()

        def fill_spanned(row: list[str], spent: set[int]) -> None:
            while pending.get(len(row), 0) > 0:
                pending[len(row)] -= 1
                spent.add(len(row))
                row.append(_ROWSPANNED)

        for m in _TD.finditer(part):
            fill_spanned(row, spent)
            text = _TD_CLOSE.sub(" ", m.group(3))
            width = _span_size(_COLSPAN.search(m.group(2) or ""), 20)
            height = _span_size(_ROWSPAN.search(m.group(2) or ""), 50)
            for k in range(width):
                if height > 1:
                    pending[len(row)] = height - 1
                    spent.add(len(row))
                row.append(text if k == 0 else _COLSPANNED)
        fill_spanned(row, spent)
        for col in pending:
            if col not in spent and pending[col] > 0:
                pending[col] -= 1  # a short or overlapping row still spends the span above it
        if row:
            rows.append(row)
    return rows


def _inline_fields(line: str, labels: dict[str, set[str]] | None) -> list[str]:
    """Keep edits to one captioned response inside its own column."""
    if not labels or not (controls := list(_SLOT.finditer(line))):
        return [line]

    def printed(names: list[str]) -> bool:
        return all(left and left in labels.get(right, ()) for left, right in zip(names, names[1:], strict=False))

    # Wide gaps delimit columns only with the same sequence of labels on
    # paper. A response can be a control or text after the printed title.
    columns = re.split(r"[ \t]{2,}", line.strip())
    if len(columns) >= max(2, len(controls)) and "|" not in line:
        names = [" ".join(word_keys(_SLOT.sub("", col))) for col in columns]
        if printed(names) or printed(
            [name if _SLOT.search(col) else name.rpartition(" ")[0] for name, col in zip(names, columns, strict=True)]
        ):
            return columns
    # Otherwise each boundary needs a distinct control and caption.
    if len(controls) < 2:
        return [line]
    starts = [0] + [m.end() for m in controls]
    parts = [_TEXT_WRAPPER.sub("", line[pos : m.start()]) for pos, m in zip(starts[:-1], controls, strict=True)]
    if _TEXT_WRAPPER.sub("", line[starts[-1] :]).strip() or any("<" in part for part in parts):
        return [line]
    before, *gaps = parts
    captions = [" ".join(word_keys(part)) for part in parts]
    values = [_input_value(m).strip() for m in controls]
    if len(controls) > 2 and any(not g.rstrip().endswith(":") for g in gaps):
        # A series of empty slots can have its units printed after them.
        separate = any(values) and printed(captions)
    else:
        separate = all(
            any(not prev or (" " + left).endswith(" " + prev) for prev in labels.get(right, ()))
            for left, right in zip(captions, captions[1:], strict=False)
        )
    if not any(values):
        # Codes and date units often separate parts of one answer.
        separate &= len(set(captions)) == len(captions) and all(
            any(w.isalpha() and w not in DATE_UNITS for w in cap.split()) for cap in captions[1:]
        )
    elif len(controls) == 2:
        # Two controls interrupting one exact caption belong to a
        # single field. Keep both values so neither can hide the other.
        if not separate and captions[1] and "" in labels.get(" ".join(captions), ()):
            answer = " ".join(v for v in values if v)
            return [" ".join([*parts, f'<input type="text" value="{answer}">'])]
        if not before.strip() and not gaps[0].strip():
            right = " ".join(word_keys(values[1]))
            separate |= any("" in owners and right.startswith(label + " ") for label, owners in labels.items())
            separate |= bool(gaps[0]) and all(values)
    if not separate:
        return [line]
    starts[-1] = len(line)
    return [line[a:b] for a, b in zip(starts, starts[1:], strict=False)]


def read_output(
    md: str,
    shared_heads: frozenset[tuple[str, ...]] = frozenset(),
    table_heads: frozenset[tuple[str, ...]] = frozenset(),
    multiline: frozenset[tuple[tuple[str, ...], int]] = frozenset(),
    inline_labels: dict[str, set[str]] | None = None,
    binary_questions: Sequence[str] = (),
) -> Out:
    """The output Markdown as cells (table cells, other lines) and folded tokens. ``shared_heads``: header row keys
    the reference prints over more than one table; output tables under such a header stay separate grids.
    ``table_heads``: the header row keys of every reference table (a table printed as side-by-side blocks)."""
    md = _HTML_COMMENT.sub(" ", (md or "").replace("\r\n", "\n").replace("\r", "\n"))
    # Recognize the same slots before deciding whether a block is a grid,
    # a list of fields or one line with several labelled answers.
    md = _CONTROL.sub(_canonical_control, md)
    html_tables: list[list[list[str]]] = []

    def stash(m: re.Match[str]) -> str:
        # A list of row headers and answers has the same boundaries as
        # labelled lines. Keep actual column headers and spans in the grid.
        body = m[1]
        if not table_heads and not multiline and "<th>" in body.lower():
            pairs = _FIELD_ROW.findall(body)
            if (
                len(pairs) > 1
                and not _FIELD_ROW.sub("", body).strip()
                and inline_labels
                and all(" ".join(word_keys(k)) in inline_labels for k, _ in pairs)
            ):
                return "\n" + "\n".join(f"- {label}: {answer}" for label, answer in pairs) + "\n"
        html_tables.append(_html_rows(body))
        return "\n\u0000T" + str(len(html_tables) - 1) + "\u0000\n"

    # Reserve NUL-delimited table and span markers for the parser.
    md = _HTML_TABLE.sub(stash, md.replace("\x00", " "))
    md = _BR.sub("\n", md)
    # An option and its isolated typeset mark may occupy separate lines.
    if "$\\" in md:
        md = re.sub(
            r"(?im)^([ \t]*(?:yes|no|male|female)[ \t]*\n(?:[ \t]*\n)*[ \t]*)\$\\(boxtimes|square)\$[ \t]*$",
            lambda m: m[1] + (CHECKED if m[2].casefold() == "boxtimes" else UNCHECKED),
            md,
        )
    cells: list[Cell] = []
    grids: list[list[list[int]]] = []
    line_no = 0
    open_head: list[str] = []  # header row keys of the last grid while only blank lines follow it

    def add_grid(rows: list[list[str]]) -> None:
        nonlocal line_no, open_head
        # a header row printing one reference table's captions k times side by side (Day | Hours | Day | Hours)
        # holds k blocks of that table: stack them under one header, unless the reference prints it whole
        full = tuple("".join(word_keys(t)) for t in rows[0]) if len(rows) >= 2 else ()
        n = len(full)
        # A blank intermediate column can offset the subtotal caption.
        # Require it to be padding throughout the exact list body.
        if (
            multiline
            and n == 3
            and not full[1]
            and ((full[0], full[2]), len(rows) - 2) in multiline
            and all(len(r) == n for r in rows)
            and not rows[-1][0].strip()
            and all(not r[1].strip() or r[1] == _COLSPANNED for r in rows[:-1])
        ):
            rows = [[r[0], r[2]] for r in rows[:-1]] + [rows[-1][1:]]
            full, n = (full[0], full[2]), 2
        # A multiline list may come back as one cell per column.
        # Only matching explicit breaks in every column establish rows.
        if multiline and n > 1 and len(rows) >= 2 and len(rows[1]) == n and any(h == full for h, _ in multiline):
            parts = [re.split(r"(?:\s*(?:<br\s*/?>|\\n)\s*)+", cell.strip(), flags=re.I) for cell in rows[1]]
            if (full, len(parts[0])) in multiline and all(len(col) == len(parts[0]) and all(col) for col in parts):
                rows = [rows[0], *(list(r) for r in zip(*parts, strict=True)), *rows[2:]]
            # Some renderers emit several summary labels inside a
            # spanning stub. Split only if each label has its own row.
            if len(rows) >= 3 and len(rows[-2]) == len(rows[-1]) == n and rows[-1][0] == _ROWSPANNED:
                stub = re.split(r"<br\s*/?>|\\n", rows[-2][0].strip(), flags=re.I)
                if len(stub) == 2 and all(word_keys(text) for text in stub):
                    rows[-2][0], rows[-1][0] = stub
        if full not in table_heads and all(len(r) == n and _COLSPANNED not in r and _ROWSPANNED not in r for r in rows):
            for w in range(2, n // 2 + 1):
                if n % w or full[:w] not in table_heads or full[:w] in shared_heads:
                    continue
                if all(full[i] == full[i % w] for i in range(n)):
                    rows = [rows[0][:w]] + [r[b : b + w] for b in range(0, n, w) for r in rows[1:]]
                    break
        head = ["".join(word_keys(t)) for t in rows[0]] if rows else []
        # a grid split into consecutive tables that repeat its header row (side-by-side blocks) is one grid
        if head and head == open_head and sum(1 for t in head if t) >= 2 and tuple(head) not in shared_heads:
            tid = len(grids) - 1
            grid = grids.pop()
        else:
            tid = len(grids)
            grid = []
        open_head = head
        for r, row in enumerate(rows, start=len(grid)):
            idxs = []
            for c, text in enumerate(row):
                idxs.append(len(cells))
                rowspanned, colspanned = text == _ROWSPANNED, text == _COLSPANNED
                cells.append(
                    Cell(
                        text="" if rowspanned or colspanned else text,
                        line=line_no,
                        table=tid,
                        row=r,
                        col=c,
                        rowspanned=rowspanned,
                        colspanned=colspanned,
                    )
                )
            grid.append(idxs)
            line_no += 1
        grids.append(grid)

    lines = md.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        tm = _TABLE_MARK.match(line)
        if tm:
            add_grid(html_tables[int(tm.group(1))])
            i += 1
            continue
        if _PIPE_ROW.match(line):
            rows: list[list[str]] = []
            while i < len(lines) and (_PIPE_ROW.match(lines[i]) or _PIPE_SEP.match(lines[i])):
                if not _PIPE_SEP.match(lines[i]):
                    parts = _PIPE_SPLIT.split(_strip(lines[i]))
                    if parts and _strip(parts[0]) == "":
                        parts = parts[1:]
                    if parts and _strip(parts[-1]) == "":
                        parts = parts[:-1]
                    rows.append(parts)
                i += 1
            # A converter can collapse the line breaks of a pipe table.
            # Keep each row boundary only if every outer pipe pair and
            # the full delimiter row survive at the annotated width.
            if multiline and len(rows) == 1:
                parts = rows[0]
                for header, _ in multiline:
                    width = len(header)
                    step = width + 1
                    if width < 2 or len(parts) < 3 * step - 1 or (len(parts) + 1) % step:
                        continue
                    if tuple("".join(word_keys(s)) for s in parts[:width]) != header:
                        continue
                    if any(s.strip() for s in parts[width::step]):
                        continue
                    if all(re.fullmatch(r":?-{3,}:?", s.strip()) for s in parts[step : step + width]):
                        rows = [parts[:width], *(parts[j : j + width] for j in range(2 * step, len(parts), step))]
                        break
            add_grid(rows)
            continue
        # CommonMark tables need not have outer pipes. An explicit delimiter row
        # identifies even a two-row grid; the delimiter is not a value row.
        if (
            _BARE_ROW.match(line)
            and i + 1 < len(lines)
            and _PIPE_SEP.match(lines[i + 1])
            and len(_PIPE_SPLIT.split(line)) == len(_PIPE_SPLIT.split(lines[i + 1].strip().strip("|")))
        ):
            rows = [_PIPE_SPLIT.split(line)]
            width = len(rows[0])
            j = i + 2
            while j < len(lines) and "|" in lines[j]:
                parts = _PIPE_SPLIT.split(lines[j])
                if len(parts) > width and not parts[0].strip():
                    parts = parts[1:]
                if len(parts) > width and not parts[-1].strip():
                    parts = parts[:-1]
                if len(parts) != width:
                    break
                rows.append(parts)
                j += 1
            # Restrict new recognition to explicit footer captions. Ordinary
            # grids may contain fixed printed values (e.g. TIN branch zeros)
            # outside the annotated slot, and must keep their existing fallback.
            if len(rows) == 2 and all(
                _PAREN_ALL.fullmatch(clean_text(text).strip())
                and 0 < len(word_keys(text)) <= 8
                and not any(_digits(word) for word in word_keys(text))
                for text in rows[1]
            ):
                add_grid(rows)
                i = j
                continue
        if _BARE_ROW.match(line):
            # "Tätigkeit | ab/von | bis" then "- [ ] Minijob | 29,517.20 | [___]": three or more lines (blank lines
            # between) with the same number of " | " and no outer pipes are a grid without a delimiter row
            n, j, at = line.count(" | "), i, [i]
            while j + 1 < len(lines) and (not _strip(lines[j + 1]) or _BARE_ROW.match(lines[j + 1])):
                j += 1
                if _strip(lines[j]) and not _PIPE_SEP.match(lines[j]):
                    if lines[j].count(" | ") != n:
                        break
                    at.append(j)
            if len(at) >= 3:
                add_grid([_PIPE_SPLIT.split(lines[k]) for k in at])
                i = at[-1] + 1
                continue
        if _strip(line):
            open_head = []
        for entry in _inline_fields(line, inline_labels):
            cells.append(Cell(text=entry, line=line_no))
            line_no += 1
        i += 1
    toks: list[Tok] = []
    tcell: list[int] = []
    for cell in cells:
        raw = cell.text
        cell.text = _boxed_currency(clean_text(raw))
        if (
            cell.table < 0
            and "<span" in raw
            and (
                pair := re.fullmatch(r"[^<>:]+:\s*<span(\s+[^<>]+)>[^<>]*</span>([^<>]+)<span\1>[^<>]*</span>\s*", raw)
            )
        ):
            left = clean_text(raw[: pair.start(2)])
            middle = clean_text(pair[2])
            if cell.text.startswith(left + middle):
                cell.span_gap = len(left), len(left) + len(middle)
        if cell.table >= 0 and "<" in raw and _BR.search(raw):
            parts = [clean_text(x) for x in _BR.split(raw)]
            if " ".join(parts) == cell.text:
                cell.breaks = tuple(pos - 1 for pos in accumulate(len(part) + 1 for part in parts[:-1]))
        if "![" in raw and (image := _IMAGE.fullmatch(raw.strip())):
            cell.image_stub = image[1].strip().casefold() in {"picture", "image", "figure"}
        # A bracketed count describes the empty digit positions in this
        # cell. A literal count, prose, or any accompanying value survives.
        if (
            cell.table >= 0
            and "[" in cell.text
            and re.fullmatch(
                r"\s*[-−]?\s*\[(?:[1-9]\d?|two|three|four|five|six|seven|eight|nine|ten) "
                r"(?:empty|blank) (?:entry )?(?:check)?boxes\]\s*",
                cell.text,
                re.I,
            )
        ):
            cell.text = "[___]"
    # Repeated option/mark lines establish a vertical questionnaire.
    # Join only complete pairs. A lone mark between Yes and No stays
    # ambiguous and a standalone radical needs a real companion box.
    split_binary = False
    if binary_questions and not grids:
        visible = [c for c in cells if c.text.strip()]
        words = [c.text.strip().lower() for c in visible]
        symbols = set(CHECKED_CHARS + UNCHECKED_CHARS + "√")
        starts = [
            i
            for i in range(len(words) - 2)
            if {words[i], words[i + 2]} == {"yes", "no"}
            and words[i + 1] in symbols
            and (not i or words[i - 1] not in symbols)
        ]
        if len(starts) >= 2:
            prose = " " + " ".join(word_keys(" ".join(words))) + " "
            split_binary = all(prose.count(" " + " ".join(word_keys(name)) + " ") == 1 for name in binary_questions)
        if split_binary:
            for i in starts:
                if i + 3 >= len(words) or words[i + 3] not in symbols or words[i + 1] == words[i + 3] == "√":
                    continue
                if i + 4 < len(words) and words[i + 4] in symbols:
                    continue
                for j in (i, i + 2):
                    visible[j].text += " " + visible[j + 1].text.strip().replace("√", CHECKED)
                    visible[j + 1].text = ""
    for ci, cell in enumerate(cells):
        ts = tokenize(cell.text)
        cell.first = len(toks)
        cell.last = len(toks) + len(ts) - 1
        cell.word_tokens = [cell.first + i for i, t in enumerate(ts) if not t.box]
        cell.words = [t.key for t in ts if not t.box]
        cell.marks = [cell.first + i for i, t in enumerate(ts) if t.box]
        if not cell.word_tokens and _FILL.search(cell.text):
            cell.fill = True
        for t in ts:
            toks.append(t)
            tcell.append(ci)
    out = Out(toks=toks, tcell=tcell, cells=cells, grids=grids, split_binary=split_binary)
    # Use the final grid after header folding and row expansion. Reading
    # backwards counts exactly the contiguous placeholders on each axis,
    # even when an oversized rowspan ends early on a ragged row.
    for cell in reversed(cells):
        if cell.table < 0:
            continue
        right = out.cell_at(cell.table, cell.row, cell.col + 1)
        below = out.cell_at(cell.table, cell.row + 1, cell.col)
        if right >= 0 and cells[right].colspanned:
            cell.width += cells[right].width
        if below >= 0 and cells[below].rowspanned:
            cell.height += cells[below].height
        cell.merged = cell.colspanned or cell.rowspanned or cell.width > 1 or cell.height > 1
    return out


# ---------------------------------------------------------------------------
# Reference model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldLocation:
    """Optional printed coordinates for a sparse rule. All columns are one-based."""

    anchor: str = ""
    until: str = ""
    option: str = ""
    choices: str = ""
    after: bool = False
    number: str = ""
    row: str = ""
    header: str = ""
    column: int = 0
    width: int = 0
    unit: str = ""
    inline: bool = False  # an answer on the same line as the printed instruction
    body_row: int = 0
    body_rows: int = 0
    line_of: str = ""  # shared printed caption for consecutive unlabelled lines of one entry
    part_of: str = ""  # complete printed caption shared by the digit groups of one input
    code_entry: bool = False  # a short text code printed in a checkbox-sized cell
    shared_signature: bool = False  # a separately signed area shares this date caption
    exclusive_pair: str = ""  # two widget appearances of the same single-valued control
    blank_tail: int = 0  # count of completely empty final rows on the printed form
    first_row_in_header: bool = False  # captions printed inside the first response boxes
    prefix: str = ""
    body_span: int = 1  # consecutive ruled lines in this column, including body_row
    other_header: str = ""  # adjacent column of marks with the same row captions
    date_order: str = ""  # order of the component boxes for this field alone

    @classmethod
    def parse(cls, raw: Any) -> FieldLocation | None:
        if not isinstance(raw, dict) or not raw:
            return None
        defaults = cls()
        if any(k not in vars(defaults) or type(v) is not type(vars(defaults)[k]) for k, v in raw.items()):
            return None
        # An erroneous dimension must not turn a sparse annotation into
        # a huge range allocation. Zero denotes an unspecified coordinate.
        if any(type(v) is int and not 0 <= v <= 10_000 for v in raw.values()):
            return None
        loc = cls(**raw)
        if loc.date_order not in ("", "dmy", "mdy"):
            return None
        if loc.body_span < 1 or (loc.width and loc.column > loc.width):
            return None
        if loc.body_rows and max(loc.body_row + loc.body_span - 1, loc.blank_tail) > loc.body_rows:
            return None
        return loc


@dataclass
class Item:
    kind: str  # text | box | sig | anchor
    label: str = ""
    value: str | None = None  # expected text (None = blank)
    state: bool | None = None  # expected box state / signed
    pid: str = ""  # printed id
    group: int = -1  # select group (options and the group's caption anchor)
    single: bool = False  # option of a single-select group
    table: int = -1
    row: int = -1
    col: int = -1
    page: int = 1
    ctx: str = ""  # section path, for explanations
    role: str = ""  # anchor role: section | group | caption | rowhead | static | context
    location: FieldLocation | None = None
    indexed_cell: tuple[str, int, int] | None = None  # printed row, one-based column, logical width
    phrase: bool = True  # whether the label is located as a phrase (table cells inherit captions: no)
    # a section's caption-less text fields, compact values in order ("" = blank): the digit boxes of a date
    # (``Date of birth`` over eight unlabelled boxes). Not scored; see ``_split_dates``.
    parts: tuple[str, ...] = ()
    printed_value_prefix: str = ""
    integer_boxes: int = 0

    @property
    def label_words(self) -> list[str]:
        return word_keys(self.label)

    @property
    def path(self) -> str:
        """Full printed label, including the parent captions of a sparse rule."""
        return " — ".join([*self.ctx.split(" > "), self.label]) if self.ctx else self.label


@dataclass
class RefTable:
    ncols: int
    nrows: int
    captions: list[int]  # item index of each column caption anchor (-1 = no caption)
    rowheads: list[int]  # item index of each row header anchor (-1 = none)


@dataclass
class Reference:
    items: list[Item]
    tables: list[RefTable]
    source: str  # tree | rules
    unscorable: int = 0
    # Trees may annotate only selected fields; representation does not imply coverage.
    exhaustive: bool = True
    # The page's printed text (its PDF text layer), when the test case records it: a reading made only of
    # printed form text is not a claimed value (see ``_form_text_reading``).
    page_text: str = ""
    # Audited lines without a visible selection control. Repeated
    # captions represent distinct printed occurrences on the page.
    unmarked_options: tuple[str, ...] = ()

    @cached_property
    def unpositioned(self) -> tuple[tuple[int, Item], ...]:
        """Items without a coordinate or field-location rule."""
        return tuple((x, it) for x, it in enumerate(self.items) if not it.location and not it.indexed_cell)

    @cached_property
    def positioned_fields(self) -> tuple[tuple[int, FieldLocation], ...]:
        return tuple((x, it.location) for x, it in enumerate(self.items) if it.kind == "text" and it.location)

    @cached_property
    def option_fields(self) -> tuple[tuple[int, Item], ...]:
        return tuple((x, it) for x, it in enumerate(self.items) if it.kind == "box" and not it.location)

    @cached_property
    def caption_fields(self) -> tuple[tuple[int, Item], ...]:
        """Text whose owner must be identified from captions, without annotated coordinates."""
        return tuple((x, it) for x, it in self.unpositioned if it.kind == "text" and it.table < 0)

    @cached_property
    def root_fields(self) -> tuple[tuple[int, Item], ...]:
        return tuple((x, it) for x, it in self.caption_fields if not it.ctx)

    @cached_property
    def printed_words(self) -> str:
        """Fold the source once and pad both edges for whole-word searches."""
        return " " + " ".join(word_keys(self.page_text)) + " "


def _section_caption(item: Item) -> bool:
    """A literal standalone caption under a numbered heading has its response after the prompt."""
    loc = item.location
    return bool(
        loc
        and loc.option
        and not item.ctx
        and item.kind == "text"
        and re.match(r"^\d+\s+\S", loc.anchor)
        and loc == FieldLocation(anchor=loc.anchor, option=item.label)
    )


def _is_empty_value(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return not word_keys(v) and not v.strip(" \t\n_.-–—/")
    return False


def _value_text(v: Any) -> str | None:
    if _is_empty_value(v):
        return None
    if isinstance(v, bool):
        return "Yes" if v else "No"
    return str(v)


def reference_from_tree(pages: Sequence[Any], excluded_pages: Sequence[Any] = ()) -> Reference:
    """Scored items and anchors of a FormNode tree, in document order."""
    items: list[Item] = []
    tables: list[RefTable] = []
    excluded = {int(p) for p in excluded_pages if isinstance(p, int) or (isinstance(p, str) and p.isdigit())}
    uns = [0]
    group_no = [0]

    def anchor(label: Any, page: int, ctx: str, role: str, **kw: Any) -> int:
        text = _strip(str(label)) if label is not None else ""
        if not word_keys(text):
            return -1
        items.append(Item(kind="anchor", label=text, page=page, ctx=ctx, role=role, **kw))
        return len(items) - 1

    def node_value(node: dict[str, Any]) -> Any:
        return None if node.get("isEmpty") is True else node.get("value")

    def add_field(node: dict[str, Any], page: int, ctx: str, inherited: str = "", **kw: Any) -> None:
        kind = node.get("field") or "text"
        own = _strip(str(node.get("label"))) if node.get("label") is not None else ""
        label = own or inherited
        pid = "" if node.get("id") is None else str(node.get("id"))
        if kind in ("single_select", "multi_select"):
            group_no[0] += 1
            gid = group_no[0]
            anchor(own, page, ctx, "group", group=gid, pid=pid, **kw)
            for vi in node.get("valueItems") or []:
                if not isinstance(vi, dict):
                    continue
                members = vi.get("items") if vi.get("type") in ("section", "option_group") else [vi]
                for m in members or []:
                    if not isinstance(m, dict):
                        continue
                    mlabel = m.get("label") if m.get("label") is not None else vi.get("label")
                    mm = dict(m, label=mlabel)
                    if (m.get("field") or "checkbox") == "checkbox" or m.get("type") == "option":
                        add_box(mm, page, ctx, gid, kind == "single_select", **kw)
                    else:
                        add_field(mm, page, ctx, **kw)
            return
        if kind == "checkbox":
            add_box(node, page, ctx, -1, False, inherited=inherited, **kw)
            return
        has_phrase = bool(own) and bool(word_keys(own))
        if not has_phrase and kw.get("table", -1) < 0:
            uns[0] += 1
            return
        v = node_value(node)
        if kind == "signature":
            signed = bool(v) and not _is_empty_value(v) if not isinstance(v, bool) else v
            items.append(
                Item(kind="sig", label=label, state=signed, pid=pid, page=page, ctx=ctx, phrase=has_phrase, **kw)
            )
            return
        items.append(
            Item(kind="text", label=label, value=_value_text(v), pid=pid, page=page, ctx=ctx, phrase=has_phrase, **kw)
        )

    def add_box(
        node: dict[str, Any], page: int, ctx: str, gid: int, single: bool, inherited: str = "", **kw: Any
    ) -> None:
        own = _strip(str(node.get("label"))) if node.get("label") is not None else ""
        v = node.get("value")
        if not isinstance(v, bool) or (not word_keys(own) and kw.get("table", -1) < 0):
            uns[0] += 1
            return
        items.append(
            Item(
                kind="box",
                label=own or inherited,
                state=v,
                pid="" if node.get("id") is None else str(node.get("id")),
                group=gid,
                single=single,
                page=page,
                ctx=ctx,
                phrase=bool(own) and bool(word_keys(own)),
                **kw,
            )
        )

    def walk(nodes: Any, page: int, ctx: str) -> None:
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            t = node.get("type")
            if t == "section":
                label = " ".join(str(x) for x in (node.get("id"), node.get("label")) if x is not None)
                ax = anchor(label, page, ctx, "section")
                boxes = [
                    "".join(word_keys(_value_text(node_value(m)) or ""))
                    for m in node.get("items") or []
                    if isinstance(m, dict)
                    and m.get("type") == "field"
                    and (m.get("field") or "text") == "text"
                    and not word_keys(str(m.get("label") or ""))
                ]
                if ax >= 0 and len(boxes) >= 2:
                    items[ax].parts = tuple(boxes)
                sub = (ctx + " > " if ctx else "") + _strip(str(node.get("label") or node.get("id") or ""))
                walk(node.get("items"), page, sub if sub.strip(" >") else ctx)
            elif t == "static_text":
                anchor(node.get("text") or node.get("label") or node.get("value"), page, ctx, "static")
            elif t == "table":
                walk_table(node, page, ctx)
            elif t == "field":
                add_field(node, page, ctx)

    def walk_table(node: dict[str, Any], page: int, ctx: str) -> None:
        tid = len(tables)
        caption = " ".join(str(x) for x in (node.get("id"), node.get("label")) if x is not None)
        anchor(caption, page, ctx, "section")
        cols = [str(c) if isinstance(c, str) else "" for c in (node.get("columns") or [])]
        rows = [r for r in (node.get("rows") or []) if isinstance(r, list)]
        ncols = max([len(cols)] + [len(r) for r in rows]) if (cols or rows) else 0
        rt = RefTable(ncols=ncols, nrows=len(rows), captions=[], rowheads=[])
        tables.append(rt)
        for c in range(ncols):
            rt.captions.append(anchor(cols[c] if c < len(cols) else "", page, ctx, "caption", table=tid, col=c))

        def fill(cell: Any) -> bool:
            return isinstance(cell, dict) and any(
                isinstance(m, dict) and m.get("type") == "field" for m in cell.get("items") or []
            )

        def bare(cell: Any) -> bool:
            return isinstance(cell, (str, int, float)) and bool(_strip(str(cell)))

        # column 0 holds row headers when it is all text and its caption is empty, or every row's
        # first cell is printed text while other cells are fill-ins
        head = bool(rows) and all(isinstance(r[0], str) for r in rows if r)
        head = head and (not cols or not _strip(cols[0]) or any(fill(c) for r in rows for c in r[1:]))
        # a bare string in a row or column of fill-in fields is printed text ('Totals', a row name)
        col_fill = [sum(fill(r[c]) - bare(r[c]) for r in rows if c < len(r)) for c in range(ncols)]
        printed = [
            [
                bare(cell) and not (head and c == 0) and (sum(map(fill, row)) > sum(map(bare, row)) or col_fill[c] > 0)
                for c, cell in enumerate(row)
            ]
            for row in rows
        ]
        # a table whose fill-ins are all field cells marks blanks as empty fields: a null cell is no field
        bare_values = any(
            bare(cell) and not printed[r][c] and not (head and c == 0)
            for r, row in enumerate(rows)
            for c, cell in enumerate(row)
        )
        null_is_field = bare_values or not any(fill(c) for r in rows for c in r)
        for r, row in enumerate(rows):
            rh = anchor(row[0], page, ctx, "rowhead", table=tid, row=r, col=0) if head and row else -1
            rt.rowheads.append(rh)
            for c, cell in enumerate(row):
                if head and c == 0:
                    continue
                inherited = _strip(cols[c]) if c < len(cols) else ""
                if head and row and isinstance(row[0], str):
                    inherited = (_strip(str(row[0])) + " / " + inherited).strip(" /")
                pos: dict[str, Any] = {"table": tid, "row": r, "col": c}
                if isinstance(cell, dict):
                    for m in cell.get("items") or []:
                        if isinstance(m, dict) and m.get("type") == "field":
                            add_field(m, page, ctx, inherited=inherited, **pos)
                        elif isinstance(m, dict) and m.get("type") == "static_text":
                            anchor(m.get("text") or m.get("label"), page, ctx, "static", **pos)
                elif printed[r][c]:
                    anchor(cell, page, ctx, "static", **pos)
                elif cell is None or isinstance(cell, (str, int, float)):
                    if cell is None and not null_is_field:
                        continue
                    if not inherited:
                        uns[0] += 1
                        continue
                    items.append(
                        Item(
                            kind="text",
                            label=inherited,
                            value=_value_text(cell),
                            page=page,
                            ctx=ctx,
                            phrase=False,
                            **pos,
                        )
                    )

    for pg in pages or []:
        if not isinstance(pg, dict):
            continue
        page = int(pg.get("page_number") or 1)
        if page in excluded:
            continue
        walk(pg.get("items"), page, "")
    # a caption-less item is read from its table cell: only when it is the cell's only scored item
    per_cell: dict[tuple[int, int, int], int] = {}
    for it in items:
        if it.kind != "anchor" and it.table >= 0:
            key = (it.table, it.row, it.col)
            per_cell[key] = per_cell.get(key, 0) + 1
    kept: list[Item] = []
    remap: dict[int, int] = {}
    for x, it in enumerate(items):
        if it.kind != "anchor" and it.table >= 0 and not it.phrase and per_cell[(it.table, it.row, it.col)] > 1:
            uns[0] += 1
            continue
        remap[x] = len(kept)
        kept.append(it)
    for rt in tables:
        rt.captions = [remap.get(x, -1) if x >= 0 else -1 for x in rt.captions]
        rt.rowheads = [remap.get(x, -1) if x >= 0 else -1 for x in rt.rowheads]
    items = kept
    return Reference(items=items, tables=tables, source="tree", unscorable=uns[0])


def reference_from_rules(rules: Sequence[Any] | None, *, locations: dict[str, Any] | None = None) -> Reference | None:
    """A sparse reference from ``form_field`` rules (label or [context..., label], value, value_type)."""
    items: list[Item] = []
    last_ctx: list[str] = []
    options: dict[tuple[int, str], set[str]] = {}
    # Some annotations put the question only on one Yes/No option. Recover
    # that shared prompt only when the same explicit section has one prompt.
    checkbox_paths: dict[tuple[int, str], list[str]] = {}
    prompts: dict[tuple[int, str], set[str]] = {}
    for rule in rules or []:
        get = (lambda k, r=rule: r.get(k)) if isinstance(rule, dict) else (lambda k, r=rule: getattr(r, k, None))
        label = get("label")
        if get("type") != "form_field" or get("value_type") != "checkbox" or not isinstance(label, str):
            continue
        if " — " not in label:
            continue
        section, tail = label.rsplit(" — ", 1)
        match = re.fullmatch(r"(.+[?])[ \t]+(Yes|No)", tail, re.IGNORECASE)
        if match:
            page = int(get("page") or 1)
            question = section + " — " + match[1]
            checkbox_paths[page, label] = [question, match[2]]
            prompts.setdefault((page, section), set()).add(question)
    for rule in rules or []:
        get = (lambda k, r=rule: r.get(k)) if isinstance(rule, dict) else (lambda k, r=rule: getattr(r, k, None))
        label = get("label")
        if get("type") != "form_field" or get("value_type") != "checkbox":
            continue
        pair = label if isinstance(label, list) else str(label or "").rsplit(" — ", 1)
        page = int(get("page") or 1)
        if isinstance(label, str):
            if (page, label) in checkbox_paths:
                pair = checkbox_paths[page, label]
            elif len(pair) == 2 and pair[1].casefold() in {"yes", "no"}:
                shared = prompts.get((page, pair[0]), set())
                if len(shared) == 1:
                    pair = [next(iter(shared)), pair[1]]
                    checkbox_paths[page, label] = pair
        if len(pair) == 2 and all(isinstance(p, str) for p in pair):
            question, option = (_strip(p) for p in pair)
            if len("".join(word_keys(option))) > 1:
                options.setdefault((int(get("page") or 1), question), set()).add(option)
    for rule in rules or []:
        get = (lambda k, r=rule: r.get(k)) if isinstance(rule, dict) else (lambda k, r=rule: getattr(r, k, None))
        if get("type") != "form_field":
            continue
        label = get("label")
        parts = [_strip(str(p)) for p in (label if isinstance(label, list) else [label]) if p is not None]
        parts = [p for p in parts if p]
        if get("value_type") == "checkbox" and isinstance(label, str):
            parts = checkbox_paths.get((int(get("page") or 1), label), parts)
        # Convert only explicit sibling options. A sparse rule for one option
        # cannot establish group ownership; one-letter options are ambiguous
        # with prose tokens and retain the legacy caption representation.
        if get("value_type") == "checkbox" and len(parts) == 1 and " — " in parts[0]:
            question, option = parts[0].rsplit(" — ", 1)
            if len(options.get((int(get("page") or 1), question), set())) >= 2 and (
                "?" in question
                or {p.casefold() for p in options[(int(get("page") or 1), question)]}
                in ({"yes", "no"}, {"ya", "tidak"})
            ):
                parts = [question, option]
        if not parts:
            continue
        page = int(get("page") or 1)
        # A three-part [row, Column N of M, field] path can locate a
        # headerless matrix cell. Keep the descriptive field label as the
        # fallback so ordinal numbers cannot match unrelated numeric answers.
        indexed_cell = None
        if len(parts) == 3 and get("value_type") == "text":
            position = re.fullmatch(r"Column ([1-9][0-9]{0,2}) of ([1-9][0-9]{0,2})", parts[1])
            if position and int(position[1]) <= int(position[2]):
                indexed_cell = (parts[0], int(position[1]), int(position[2]))
                parts = parts[-1:]
        ctx = parts[:-1]
        if ctx != last_ctx:
            for c in ctx:
                if c not in last_ctx and word_keys(c):
                    items.append(Item(kind="anchor", label=c, page=page, role="context"))
            last_ctx = ctx
        location = FieldLocation.parse(locations.get(str(get("id")))) if locations else None
        vt = get("value_type") or "text"
        v = get("value")
        if vt == "checkbox":
            if isinstance(v, bool):
                items.append(
                    Item(kind="box", label=parts[-1], state=v, page=page, ctx=" > ".join(ctx), location=location)
                )
        elif vt == "signature":
            items.append(
                Item(kind="sig", label=parts[-1], state=bool(v), page=page, ctx=" > ".join(ctx), location=location)
            )
        else:
            width = get("integer_boxes")
            items.append(
                Item(
                    kind="text",
                    label=parts[-1],
                    value=_value_text(v),
                    page=page,
                    ctx=" > ".join(ctx),
                    indexed_cell=indexed_cell,
                    location=location,
                    printed_value_prefix=get("printed_value_prefix") or "",
                    integer_boxes=width if type(width) is int and width > 0 else 0,
                )
            )
    if not any(it.kind != "anchor" for it in items):
        return None
    return Reference(items=items, tables=[], source="rules")


def forms_reference(metadata: Any, rules: Sequence[Any] | None = None) -> Reference | None:
    """The forms_v2 reference of a test case: its FormNode tree, else its form_field rules."""
    meta = metadata if isinstance(metadata, dict) else {}
    forms: dict[str, Any] = meta["forms"] if isinstance(meta.get("forms"), dict) else {}
    # the page's printed text sits beside ``forms``, not in it: a ``forms`` dict marks a tree reference elsewhere
    page_text = meta["printed_text"] if isinstance(meta.get("printed_text"), str) else ""
    gt = forms.get("gt")
    if isinstance(gt, dict) and isinstance(gt.get("pages"), list) and gt["pages"]:
        fb: dict[str, Any] = meta["form_bench"] if isinstance(meta.get("form_bench"), dict) else {}
        excluded = list(forms.get("review_excluded_pages") or []) + list(fb.get("review_excluded_pages") or [])
        ref = reference_from_tree(gt["pages"], excluded)
        ref.exhaustive = forms.get("reference_scope") != "mapped_fields_only"
        ref.page_text = page_text
        if any(it.kind != "anchor" for it in ref.items):
            return ref
        return None
    locations = meta.get("field_locations")
    ref_rules = reference_from_rules(rules, locations=locations if isinstance(locations, dict) else None)
    if ref_rules is not None:
        ref_rules.page_text = page_text
        labels = meta.get("unmarked_options")
        if isinstance(labels, list):
            ref_rules.unmarked_options = tuple(s for s in labels if isinstance(s, str) and len(word_keys(s)) >= 3)
    return ref_rules


@dataclass
class Occ:
    item: int
    start: int
    end: int
    q: float

    @property
    def tokens(self) -> range:
        return range(self.start, self.end + 1)

    def overlaps(self, other: Occ) -> bool:
        return self.start <= other.end and other.start <= self.end


# A reader may leave an item out when it cannot identify its layout.
# A present key with None means the layout applies but the answer is
# unresolved. An explicit empty field is a Reading with no value tokens.
type Readings = dict[int, Reading | None]


def record_slot(results: Readings, x: int, reading: Reading | None) -> None:
    """A repeated claim on one slot is ambiguous, even if both entries have the same text."""
    results[x] = reading if x not in results else None


@dataclass
class Reading:
    toks: list[int]
    text: str
    weak: bool = False  # an adjacent-line reading: a blank reading is also allowed
    before: bool = False  # written before the caption: taken only when it matches the value (ok or minor)
    lines: int = 0  # a paragraph reading past the next line / two continuation lines: the lines it spans
    after_blank: bool = False  # follows a blank marker ([___]) in its cell, no digit outside a (hint)
    exact: bool = False  # past printed instructions: taken only when it reads the value exactly (ok)
    date_order: str = ""  # explicit unit labels interleaved with a whole date
    stacked_code: bool = False  # individual characters bounded by printed record captions
    token_fragment: bool = False  # the answer shares a token with a printed caption or a sibling digit
    padding_only: bool = False  # prose fills a merged cell with no separate answer cell
    contradicted: bool = False  # competing statements for the same side of an explicit pair


_BLANK_MARK = _rx(r"\[[ \t]*_{2,}[ \t]*\]|_{3,}|\.{4,}")

_CURRENCY = _rx(r"[$€£¥]|\b(?:USD|EUR|GBP|CAD|AUD|CHF|JPY)\b", re.IGNORECASE)

_ROW_COLUMN = re.compile(r"([A-Za-z]+[0-9]+)(?: col\. ([0-9]+))? — ([^—]+) — ([^—]+)")


def _digits(s: str) -> str:
    return "".join(ch for ch in s if ch in "0123456789")


def _date_unit(caption: str) -> str:
    """The date part every word of ``caption`` names ("d", "m" or "y": ``DD``, ``d d``, ``(Tag)``, ``Année``,
    ``年``), else ""."""
    units = {DATE_UNITS.get(k, "") for k in word_keys(caption)}
    return units.pop() if len(units) == 1 else ""


def _signed_span(text: str, start: int, end: int, *, markdown_line: bool = False) -> str:
    """Keep a numeric value's unary sign or accounting parentheses outside its word tokens."""
    if start < end and (text[start].isdigit() or _CURRENCY.match(text, start)):
        prefix = re.search(r"(?:[(+−-][ \t]*[$€£¥]?[ \t]*|[$€£¥][ \t]*[+−-][ \t]*)$", text[:start])
        if prefix is None and re.fullmatch(r"\d+[.,]\d{2}", text[start:end]):
            # A currency sign distinguishes a decimal amount from a punctuated ID.
            prefix = re.search(r"[$€£¥][ \t]*$", text[:start])
        if prefix is not None:
            lead = prefix.group()
            # A spaced dash after caption prose is a separator. After a colon or
            # at the start of a cell/line it can be a unary sign.
            before = text[: prefix.start()].rstrip(" \t")
            separated_dash = lead[0] == "-" and len(lead) > 1 and lead[1].isspace()
            list_marker = markdown_line and separated_dash and not before
            if (
                not list_marker
                and (lead[0] in "$€£¥" or prefix.start() == 0 or not text[prefix.start() - 1].isalnum())
                and (not separated_dash or not before or before[-1] in ":\n|")
            ):
                if lead.startswith("("):
                    close = re.match(r"[ \t]*\)", text[end:])
                    if close is not None:
                        start, end = prefix.start(), end + close.end()
                    elif re.match(r"[0-9][0-9,.' \t]*\)", text[start:end]):
                        start = prefix.start()
                else:
                    start = prefix.start()
                    outer = re.search(r"[−-][ \t]*$", text[:start])
                    if outer and not (markdown_line and outer.start() == 0 and outer.group().startswith("- ")):
                        start = outer.start()
    return text[start:end]
