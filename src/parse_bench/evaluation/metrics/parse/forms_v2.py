"""Form field metric (``forms_v2``): form fields read format-neutrally, scored with severity floors.

Reference: the form's FormNode tree (``metadata.forms.gt``), flattened in document order into scored items
(text fields, checkboxes / select options, signatures) and anchors (section captions, select captions,
table column captions and row headers, static text). A case without a tree is scored from its
``form_field`` rules (a sparse, spot reference: label, value or box state).

Output: the page Markdown, whatever its syntax. Tables (pipe or HTML) become a grid of cells, every other
line one cell; markup, links and tags are dropped; ``[x]``, ``[ ]``, ``(X)``, ``( )``, ``☒``, ``☐``, ``●``,
``:selected:``, ``[checked]`` / ``[unchecked]``, ``<input type=checkbox checked>`` and their variants become a checked
or unchecked box token. Words
become case- and accent-folded tokens.

Matching is answer-independent. Every reference caption (field label, option label, anchor) is located as
a phrase of output tokens (exact, or at least 60% of its token weight in order; one- and two-letter words
weigh a quarter), then one occurrence per caption is chosen by a max-weight chain in reading order
(repeated labels, "Yes" / "No", go to their occurrences in order), and captions the chain leaves out take
their closest unused exact occurrence (reordered blocks; for a field captioned once, a field line first: the
caption opens its line, a colon or the line end follows, and a value can follow, so a title line printing the
caption above another field loses). A value is then READ where the output put it: the rest of the caption's cell
(a printed hint or label tail before a colon is skipped), else the next cell of a table row (past empty spacer
cells), else the cell below, else the next line and the rest of its paragraph (a paragraph reading longer than
two continuation lines or the next line counts only when it matches and spans at most the value's lines + 1);
reading stops at the next located caption or box. A caption opening a table cell whose rest is a printed
instruction also reads the next non-empty cell of its row.
A value written before its caption (the line above, or inside a bracket the caption closes) is taken only when
it matches.
A box is the glyph before its option label (after it, when the cell writes ``Label [ ]``), a state word
after the label, or the option listed after its select caption. Table cells are read through the grid the
output table forms: columns by their located captions, rows by located row headers or an order-preserving
alignment of row contents (order-free when that matches far better: rows reordered, a minor event). The value is
compared only after it was read from its own slot, so a value swapped into another field is wrong, not found. Values
compare type-aware: amounts as numbers when the reference writes separators, dates as (year, month, day), also with
month names.

Every scored item is one atom; each failure is one event with a severity class:

* critical (0.10 floor, atom loss 1.0): a wrong value (any digit changed, an amount that lost its decimal
  point or was cut short, or text not recognisably the same), a value that belongs to another field, a value
  invented in a blank field, a box state flipped (one per single-select group, every option ticked included),
  a signature claimed on an unsigned line.
* major (0.05, 0.5): a filled field missing or its value dropped (or left without its label, or replaced by its
  caption or an ``[illegible]`` marker), a value truncated, an amount rounded, a checked box whose state is lost
  or that is missing, a single choice shown with no box ticked, a signature lost.
* minor (0.01 each, capped at 0.15; 0.2): a typo in a text value, extra text in a value, printed text read in a
  blank field (also after a ``[___]`` marker), a blank field omitted, an unchecked option omitted or its box
  dropped, a garbled caption, a form table not kept as a grid or its rows reordered.
* harmless: syntax (key: value, table, HTML, list, JSON-ish), bold/underline, caption punctuation and case,
  printed ids, blanks written as ``___`` / ``N/A`` / ``[blank]``, box glyph variants and state words, amount
  formatting (currency, grouping, decimal style, trailing zeros, a printed line id or cents box around it), date
  formats, month names and a trailing format hint, a date written as one field or as day / month / year part
  fields (``_split_dates``), field order, unchecked options omitted from a single-select whose choice is shown.

Headline: ``min(proportional, floor)``. Proportional = 1 - sum(atom losses) / (atoms + PRIOR_ATOMS). Floor =
1 - 0.10 * fix(critical) - 0.05 * fix(major) - min(0.15, 0.01 * minor), the first event in full and later
ones scaled by min(1, FLOOR_K / atoms). When all instances of a noncritical error group are affected
(at least three), the floor counts one fewer than the number of instances. Six missing ticks therefore cost
as much on the floor as five. The proportional score still accounts for every affected field.

Coverage takes the larger of the fraction of all fields located and the fraction of populated fields located.
Empty, unlocated table cells leave the first denominator when a table caption is found. Below half coverage
the score is capped at twice the coverage. The lanes are filled text and signed lines, blank text and unsigned
lines, and checkboxes.

Regexes use explicit character classes so Python ``re`` and JavaScript (``u`` flag) behave the same.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from parse_bench.schemas.evaluation import MetricValue

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FLOOR = {"critical": 0.10, "major": 0.05, "minor": 0.01, "minor_cap": 0.15}
LOSS = {"critical": 1.0, "major": 0.5, "minor": 0.2, "ok": 0.0}
PRIOR_ATOMS = 3
FLOOR_K = 10
SYSTEMATIC_MIN = 3
COVERAGE_FREE = 0.5
LOCATE_Q = 0.6  # share of a caption's token weight that must be found, in order, to locate it
CLEAN_Q = 0.85  # below this (but located) the caption is garbled: a minor event
WEAK_WEIGHT = 0.25  # one- and two-letter words (de, of, s, no)
WINDOW_SLACK = 2  # a caption occurrence may have this many extra tokens inside it
PROSE_WORDS = 4  # a blank field read as this many words without digits: printed text (minor)
TYPO_EDITS = 0.15  # text values within this share of edits (at least one) are a typo
TRUNC_RATIO = 0.5  # a value read as its first whole words, at least this share of its characters, is truncated
GLYPH_GAP = 4  # tokens allowed between a box and its option label
CONT_LINES = 2  # continuation lines read for a multi-line value
PARA_SLACK = 1  # a longer paragraph reading counts when it matches and spans at most the value's lines + this
PARA_KINDS = ("", "extra text in value", "value typo")  # ... "matches": these verdicts ("" = ok)
MAX_LABEL_TAIL = 12  # tokens of printed label tail skipped before a colon
PROSE_CELL_WORDS = 12  # a caption cell's rest this long, mostly words, is a printed instruction ...
PROSE_CELL_DIGITS = 0.25  # ... when at most this share of its tokens hold digits
PASS2_MIN_CHARS = 4  # a caption re-located out of order must have this many characters
PASS2_Q = 0.98  # and be found (nearly) exactly
CAPTION_BONUS = 0.05  # chain preference for caption-like occurrences (cell start, colon after)
SHORT_CAPTION = 2.0  # captions lighter than this (one or two words) ...
PROSE_TOKENS = 12  # ... found inside a line longer than this, not caption-like ...
PROSE_FACTOR = 0.3  # ... weigh this much in the chain
MIN_FUZZY_LENGTH = 5
FUZZY_TOKEN = 0.5  # credit of a caption word found with one misread letter
REORDER_GAIN = 2.0  # a form table's rows are taken as reordered when matching them out of order gains this much
REORDER_RATIO = 1.5  # ... and this share over the order-preserving match
CORE_Q = 0.99  # weight of an occurrence that matches the caption without its parenthesised hint
BILINGUAL_HALF_CHARS = 6  # a bilingual caption's Latin half this long may locate a caption left out of the chain

CHECKED = "\u2612"
UNCHECKED = "\u2610"
CHECKED_CHARS = "☑☒✓✔✅■●◉⦿⊠⊗ⓧⓍ✗✘▣◼⬛"
UNCHECKED_CHARS = "☐□○◯⬜▢◻❏❐❑❒"
SEV_ORDER = {"ok": 0, "minor": 1, "major": 2, "critical": 3}
BLANK_WORDS = {
    "na",
    "n",
    "blank",
    "empty",
    "none",
    "null",
    "nil",
    "notstated",
    "notprovided",
    "notapplicable",
    "notfilled",
    "unfilled",
    "nan",
}
HINT_WORDS = {
    "mm",
    "dd",
    "yy",
    "yyyy",
    "mmddyyyy",
    "ddmmyyyy",
    "mmddyy",
    "month",
    "day",
    "year",
    "jj",
    "aaaa",
    "ft",
    "in",
    "lbs",
    "lb",
    "kg",
    "cm",
    "am",
    "pm",
}
CHECK_WORDS = {"x", "checked", "selected", "true", "ticked", "marked"}
UNCHECK_WORDS = {
    "unchecked",
    "unselected",
    "false",
    "notchecked",
    "notselected",
    "unticked",
    "notticked",
    "unmarked",
    "notmarked",
}
YES_WORDS = {"yes", "y", "si", "oui", "ja"}
NO_WORDS = {"no", "non", "nein"}
# a value replaced by an "unreadable" marker: the parser abstains (a lost value), it does not misread
ILLEGIBLE_WORDS = {"illegible", "unreadable", "unclear", "indecipherable", "handwritten", "handwriting"}
ILLEGIBLE_FILLER = {"text", "value", "entry", "field", "word", "words"}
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
DATE_FILLER = {"de", "of", "the", "le", "du", "del"}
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
    "check": "✓",
    "cross": "✗",
    "squ": "□",
    "square": "□",
    "ballot": "☐",
}

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


def _is_word(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM"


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
_TEXT_TYPE = r"""type[ \t]*=[ \t]*(?:"text"|'text'|text)"""
_TEXT_VALUE = r"""value[ \t]*=[ \t]*(?:"([^"<>]*)"|'([^'<>]*)')"""
_TEXT_CONTROL = _rx(
    rf"<input[ \t]+(?:{_TEXT_TYPE}(?:[ \t]+{_TEXT_VALUE})?|{_TEXT_VALUE}[ \t]+{_TEXT_TYPE})[ \t]*/?>", re.IGNORECASE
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


def _input_box(m: re.Match[str]) -> str:
    tag = m.group(0).lower()
    if "checkbox" not in tag and "radio" not in tag:
        return " "
    return " " + (CHECKED if re.search(r"[ \t\n]checked", tag) else UNCHECKED) + " "


def _input_value(control: re.Match[str]) -> str:
    return next((v for v in control.groups() if v), "")


def clean_text(text: str) -> str:
    """Markup-free text of one cell: entities, escapes, links, images, box notations, tags."""
    # Accept a single plain text control with just type and value. Adjacent
    # controls have no reliable separator, and extra attributes can hide it.
    if "<" in text and (control := _TEXT_CONTROL.search(text)):
        left, right = text[: control.start()], text[control.end() :]
        if "<" not in _TEXT_WRAPPER.sub("", left) and not _TEXT_WRAPPER.sub("", right).strip():
            # Decode once, after processing surrounding markup. Literal
            # brackets and escaped tags in a value are data, not controls.
            answer = _ENTITY.sub(_entity, _input_value(control)).strip()
            return clean_text(left) + " " + (answer or "[___]") + " "
        # An inline currency control can interrupt a sentence. Preserve
        # both sides so extra amounts still participate in comparison.
        if (
            "<" not in _TEXT_WRAPPER.sub("", left + right)
            and re.match(r"\s+[A-Za-z]", right)
            and re.fullmatch(r"[$£€]\s*\d[\d,.]*", _input_value(control))
        ):
            return clean_text(left) + " " + _input_value(control) + " " + clean_text(right)
        if "<" not in _TEXT_WRAPPER.sub("", left):
            # One digit per box, with optional date separators. A spare
            # final box is permitted, but a gap inside the entry is not.
            controls = list(_TEXT_CONTROL.finditer(text))
            if len(controls) >= 3 and not _TEXT_WRAPPER.sub("", text[controls[-1].end() :]).strip():
                pieces = [_input_value(m) for m in controls]
                gaps = [text[a.end() : b.start()] for a, b in zip(controls, controls[1:], strict=False)]
                if (
                    all(re.fullmatch(r"[ \t]*/?[ \t]*", sep) for sep in gaps)
                    and all(re.fullmatch(r"[0-9]", digit) for digit in pieces[:-1])
                    and re.fullmatch(r"[0-9]?", pieces[-1])
                ):
                    run = text[control.start() : controls[-1].end()]
                    return clean_text(left) + " " + _TEXT_CONTROL.sub(_input_value, run)
    # Some layouts preserve each printed outline and attach the
    # overlaid tick as a superscript to its caption. Keep explicit
    # unchecked controls and ordinary consecutive marks distinct.
    if "☐" in text and "<sup>" in text:
        text = re.sub(r"☐[ \t]+([^\W\d_]+(?:[- ][^\W\d_]+){0,4})<sup>[✓✔]</sup>", r"☒ \1", text)
    s = _ENTITY.sub(_entity, text)
    # Some parsers emit an outline and its overlaid tick as adjacent
    # characters. Keep separated glyphs distinct for conflict detection.
    if "✓" in s:
        s = re.sub(r"[◯○□☐]✓", CHECKED, s)
    s = _BR.sub(" ", s)
    s = _INPUT.sub(_input_box, s)
    if "\\underline{" in s:
        s = re.sub(r"\\underline\{(?:[ \t]*\|){2,}[ \t]*\}", " [empty] ", s)
    s = _ESCAPE.sub(lambda m: m.group(1), s)
    # Keep any answer after an explicit blank marker in the value run.
    s = re.sub(r"\[blank[ \t]+(?:response[ \t]+area|field|box)\]", "[empty]", s, flags=re.IGNORECASE)
    s = _IMAGE.sub(lambda m: " " + m.group(1) + " ", s)
    s = _LINK.sub(lambda m: m.group(1), s)
    s = _BOX_CHECKED.sub(" " + CHECKED + " ", s)
    s = _BOX_WORD_CHECKED.sub(" " + CHECKED + " ", s)
    s = _BOX_WORD_UNCHECKED.sub(" " + UNCHECKED + " ", s)
    s = _BOX_UNCHECKED.sub(" " + UNCHECKED + " ", s)
    s = _AUTOLINK.sub(lambda m: " " + m.group(1) + " ", s)
    s = _SUP_NUM.sub(lambda m: " " + m.group(1).translate(_SUPERSCRIPT) + " ", s)
    # Preserve boundaries only in an inline sequence of numbered blank slots.
    # Ordinary empty table cells already carry their position in the grid.
    s = re.sub(
        r"\b[0-9]{1,2}[ \t]*<empty\s*/?>[ \t]*[0-9]{1,2}[ \t]*<empty\s*/?>",
        lambda m: re.sub(r"<empty\s*/?>", "[___]", m[0], flags=re.IGNORECASE),
        s,
        flags=re.IGNORECASE,
    )
    # Keep an explicit marker on a labelled day, month or year line.
    if "<" in s and (match := re.search(r"\b(\w+):\s*(<empty\s*/?>)\s*$", s, re.I)):
        if match[1].casefold() in DATE_UNITS:
            s = s[: match.start(2)] + "[___]"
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
    blank_parts: int = 0  # explicit trailing empty tags after a caption or subrow ID
    tagged_parts: tuple[str, ...] = ()  # hyphen-separated slots before empty tags are stripped
    blank_tag: bool = False  # standalone empty tag before markup cleanup
    blank_input: bool = False  # explicit HTML text control after its caption
    image_stub: bool = False  # standalone Markdown crop with a generic alternative text
    span_gap: tuple[int, int] | None = None  # character bounds between two separately styled entries
    line_break: int = -1  # offset of a single HTML line break in the cleaned table cell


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

    @cached_property
    def line_positions(self) -> dict[tuple[str, ...], list[int]]:
        """Index non-table lines only when numbered subfields need a complete caption."""
        positions: dict[tuple[str, ...], list[int]] = {}
        for i, c in enumerate(self.cells):
            if c.table < 0:
                positions.setdefault(tuple(word_keys(c.text)), []).append(i)
        return positions


_HTML_TABLE = _rx(r"<table(?:[ \t\n][^>]*)?>([\s\S]*?)</table[ \t]*>", re.IGNORECASE)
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
    html_tables: list[list[list[str]]] = []

    def stash(m: re.Match[str]) -> str:
        html_tables.append(_html_rows(m.group(1)))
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
        # A conjunction or correction between controls can describe two
        # competing answers. Split only at another field caption.
        if "<" in line and len(controls := list(_TEXT_CONTROL.finditer(line))) >= 2:
            before = _TEXT_WRAPPER.sub("", line[: controls[0].start()])
            gaps = [
                _TEXT_WRAPPER.sub("", line[a.end() : b.start()]) for a, b in zip(controls, controls[1:], strict=False)
            ]
            after = _TEXT_WRAPPER.sub("", line[controls[-1].end() :])
            labels = inline_labels or {}
            captions = [" ".join(word_keys(part)) for part in [before, *gaps]]
            separate = all(
                any(not prev or (" " + left).endswith(" " + prev) for prev in labels.get(right, ()))
                for left, right in zip(captions, captions[1:], strict=False)
            )
            if len(controls) == 2:
                # A line break in a single prompt can also appear as a
                # spare empty control after the end of the caption.
                separate |= (
                    bool(captions[1])
                    and not _input_value(controls[1]).strip()
                    and "" in labels.get(" ".join(captions), ())
                )
                # A blank first control must not erase a separately captioned
                # answer inside the second control on the same line.
                if not before.strip() and not gaps[0].strip() and not _input_value(controls[0]).strip():
                    right = " ".join(word_keys(_input_value(controls[1])))
                    separate |= any("" in owners and right.startswith(label + " ") for label, owners in labels.items())
                separate |= (
                    not before.strip()
                    and gaps[0].strip() in {"", "@"}
                    and all(_input_value(m).strip() for m in controls)
                )
            else:
                separate &= all(g.count(":") == 1 and g.rstrip().endswith(":") for g in gaps)
            if separate and "<" not in before and all("<" not in g for g in gaps) and not after.strip():
                pos = 0
                for m in controls[:-1]:
                    cells.append(Cell(text=line[pos : m.end()], line=line_no))
                    line_no += 1
                    pos = m.end()
                line = line[pos:]
        cells.append(Cell(text=line, line=line_no, blank_tag=line.strip().casefold() == "<empty/>"))
        line_no += 1
        i += 1
    toks: list[Tok] = []
    tcell: list[int] = []
    for cell in cells:
        raw = cell.text
        if (
            cell.table < 0
            and "<" in raw
            and "<empty" in raw.lower()
            and re.fullmatch(
                r"[^<>:]+:\s*<empty\s*/?>(?:\s*[-–/]\s*<empty\s*/?>)*\s*",
                re.sub(r"</?(?:b|strong|i|em)>", "", raw, flags=re.I),
                re.I,
            )
        ):
            cell.blank_parts = raw.lower().count("<empty")
        elif cell.table < 0 and "<" in raw and re.fullmatch(r"[^<>]+\s[a-z]\d+\s+<empty\s*/?>\s*", raw, re.I):
            cell.blank_parts = 1
        elif cell.table < 0 and "-" in raw and ":" in raw and "<empty" in raw.lower():
            # A numeric entry or a missing tag may interrupt a sequence
            # of empty tags. Preserve the separators for annotated parts.
            line = re.sub(r"</?(?:b|strong|i|em)>", "", raw, flags=re.I)
            title, _, tail = line.partition(":")
            pieces = tuple(part.strip() for part in tail.split("-"))
            if "<" not in title and all(re.fullmatch(r"<empty\s*/?>|\d*", part, re.I) for part in pieces):
                cell.tagged_parts = pieces
        cell.text = clean_text(raw)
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
        if cell.table >= 0 and "<" in raw and re.fullmatch(r"\s*\d+[A-Z]\s*", cell.text):
            if re.search(r"\s<empty>(?:</empty>)?\s*$", raw, re.I) and raw.lower().count("<empty>") == 1:
                cell.blank_parts = 1
        if cell.table >= 0 and "<" in raw and (br := _BR.search(raw)) and not _BR.search(raw, br.end()):
            left = clean_text(raw[: br.start()])
            if cell.text.startswith(left + " "):
                cell.line_break = len(left)
        if "![" in raw and (image := _IMAGE.fullmatch(raw.strip())):
            cell.image_stub = image[1].strip().casefold() in {"picture", "image", "figure"}
        cell.blank_input = cell.text.rstrip().endswith("[___]") and "<" in raw and bool(_TEXT_CONTROL.search(raw))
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
        visible = [c for c in cells if c.text.strip() or c.blank_tag]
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
        if not any(not t.box for t in ts) and _FILL.search(cell.text):
            cell.fill = True
        for t in ts:
            toks.append(t)
            tcell.append(ci)
    return Out(toks=toks, tcell=tcell, cells=cells, grids=grids, split_binary=split_binary)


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


# ---------------------------------------------------------------------------
# Locating captions
# ---------------------------------------------------------------------------


@dataclass
class Occ:
    item: int
    start: int
    end: int
    q: float


_SEGMENT = _rx(r"[ \t]+[-–—][ \t]+|:[ \t]+")


def _drop_date_hint(keys: list[str]) -> list[str]:
    """Caption keys without a trailing printed date-format hint of two or more unit words (``Date: M D Y``)."""
    n = len(keys)
    while n and keys[n - 1] in DATE_UNITS:
        n -= 1
    return keys[:n] if n and len(keys) - n >= 2 else keys


def _phrase(label: str) -> tuple[list[str], list[list[str]]]:
    """Caption tokens, and shorter forms a parser may print: without parenthesised hints, the last segment
    of a ``Context - Caption`` label."""
    full = word_keys(label)
    alts: list[list[str]] = []
    for keys in (word_keys(_PAREN.sub(" ", clean_text(label))), word_keys(_SEGMENT.split(label)[-1])):
        if keys and keys != full and keys not in alts and sum(_weight(k) for k in keys) >= 1.0:
            alts.append(keys)
    # Printed IDs often occupy separate number/letter boxes. Keep both parts:
    # 14a and 14 a are equivalent; 14b must not become an alternative for 14a.
    if full and (identifier := re.fullmatch(r"([0-9]+)([a-z])", full[0])):
        alts.append([identifier[1], identifier[2], *full[1:]])
    return full, alts


def _short_forms(label: str) -> list[list[str]]:
    """Forms of a caption a parser may print alone, tried only for a caption the chain left out: the CJK words
    and the other words of a bilingual caption (``性別 Sex``), each long enough to stand alone, and the caption
    without a trailing date-format hint (``Date: M D Y``)."""
    keys = word_keys(label)
    cjk = [k for k in keys if _CJK.match(k)]
    latin = [k for k in keys if not _CJK.match(k)]
    forms = [] if not cjk or not latin else [cjk, latin]
    forms = [h for h in forms if sum(len(k) for k in h) >= (3 if h is cjk else BILINGUAL_HALF_CHARS)]
    if (bare := _drop_date_hint(keys)) != keys:
        forms.append(bare)
    return forms


def _one_edit(a: str, b: str) -> bool:
    """Whether two different strings are one insertion, deletion or substitution apart."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :]
    return a[i:] == b[i + 1 :]


def _tok_sim(a: str, b: str) -> float:
    """1 for equal words, FUZZY_TOKEN for long words one edit apart (a misread letter), else 0."""
    if a == b:
        return 1.0
    if len(a) >= MIN_FUZZY_LENGTH and len(b) >= MIN_FUZZY_LENGTH and _one_edit(a, b):
        return FUZZY_TOKEN
    return 0.0


def _window_match(p: Sequence[str], w: Sequence[float], h: Sequence[str]) -> tuple[float, int, int]:
    """Weighted in-order match of phrase ``p`` against window ``h``: (weight, first, last) matched index."""
    got, hits = _window_hits(p, w, h)
    return got, (hits[0] if hits else -1), (hits[-1] if hits else -1)


def _window_hits(p: Sequence[str], w: Sequence[float], h: Sequence[str]) -> tuple[float, list[int]]:
    """``_window_match`` with every matched index of ``h``."""
    n, m = len(p), len(h)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            a = best[i + 1][j]
            b = best[i][j + 1]
            c = best[i + 1][j + 1] + w[i] * _tok_sim(p[i], h[j]) if _tok_sim(p[i], h[j]) > 0 else -1.0
            best[i][j] = max(a, b, c)
    i = j = 0
    hits: list[int] = []
    while i < n and j < m:
        if _tok_sim(p[i], h[j]) > 0 and best[i][j] == best[i + 1][j + 1] + w[i] * _tok_sim(p[i], h[j]):
            hits.append(j)
            i += 1
            j += 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return best[0][0], hits


def _window_bound(out: Out, cell: int, limit: int) -> int:
    """End (exclusive) of the tokens a caption starting in ``cell`` may span: its cell, or for a text line
    the lines that follow it (captions wrap)."""
    c = out.cells[cell]
    if c.table >= 0:
        return min(c.last + 1, limit)
    end = c.last + 1
    nxt = cell + 1
    while end < limit and nxt < len(out.cells) and out.cells[nxt].table < 0:
        end = out.cells[nxt].last + 1
        nxt += 1
    return min(end, limit)


def _starts_cell(out: Out, j: int) -> bool:
    c = out.cells[out.tcell[j]]
    return all(out.toks[t].box for t in range(c.first, j))


def _candidates(
    item_idx: int, phrase: Sequence[str], out: Out, index: dict[str, list[int]], at_start: bool = False
) -> list[Occ]:
    """Occurrences of a caption; ``at_start``: only where a cell or line starts (table row headers)."""
    if not phrase:
        return []
    caption = tuple(phrase), at_start
    if caption in out.candidates:
        return [Occ(item_idx, start, end, q) for start, end, q in out.candidates[caption]]
    w = [_weight(k) for k in phrase]
    total = sum(w)
    strong = [a for a in range(len(phrase)) if w[a] == 1.0] or list(range(len(phrase)))
    starts: list[int] = []
    seen: set[int] = set()
    for a in strong:
        for j in index.get(phrase[a], []):
            s = j - a
            cell = out.tcell[j]
            s = max(s, out.cells[cell].first)
            if s not in seen:
                seen.add(s)
                starts.append(s)
    starts.sort()
    cands: list[Occ] = []
    # Hallucinated repeated prose can produce thousands of identical windows.
    # Reusing their exact match result changes neither candidates nor scores.
    matches: dict[tuple[str, ...], tuple[float, int, int]] = {}
    for s in starts:
        e = _window_bound(out, out.tcell[s], s + len(phrase) + WINDOW_SLACK)
        window = [out.toks[x].key if not out.toks[x].box else "\u0001" for x in range(s, e)]
        key = tuple(window)
        if key not in matches:
            # Even without enforcing order, short missing tokens contribute
            # nothing and longer ones can receive at most a fuzzy match.
            present = set(window)
            possible = sum(
                weight if k in present else weight * FUZZY_TOKEN if len(k) >= MIN_FUZZY_LENGTH else 0.0
                for k, weight in zip(phrase, w, strict=True)
            )
            if possible < total * (LOCATE_Q - 1e-9):
                matches[key] = (0.0, -1, -1)
                continue
            matches[key] = _window_match(phrase, w, window)
        got, first, last = matches[key]
        q = got / total if total else 0.0
        if at_start and first >= 0 and not _starts_cell(out, s + first):
            continue
        if q >= LOCATE_Q - 1e-9 and first >= 0:
            cands.append(Occ(item_idx, s + first, s + last, q))
    # keep the best of overlapping windows
    cands.sort(key=lambda o: (-o.q, o.end - o.start, o.start))
    kept: list[Occ] = []
    for o in cands:
        if all(o.end < k.start or o.start > k.end for k in kept):
            kept.append(o)
    kept.sort(key=lambda o: (o.start, o.end))
    out.candidates[caption] = [(o.start, o.end, o.q) for o in kept]
    return kept


_AFTER_CAPTION = _rx(r"^[ \t\n*_]*(?::|(?![\s\S]))")


def _caption_bonus(out: Out, o: Occ) -> float:
    """Chain preference for an occurrence that looks like a caption: it starts its cell or line, and it is
    followed by a colon or ends the cell (``Fecha: …`` rather than ``lugar, fecha y firma``)."""
    c = out.cells[out.tcell[o.end]]
    bonus = CAPTION_BONUS if _starts_cell(out, o.start) else 0.0
    tail = c.text[out.toks[o.end].end :]
    if _AFTER_CAPTION.match(tail) or (o.end + 1 <= c.last and out.toks[o.end + 1].box):
        bonus += CAPTION_BONUS
    return bonus


_FIELD_TAIL = _rx(r"^[ \t\n*_.?!)\]]*(?::|(?![\s\S]))")  # the caption's own end punctuation, then a colon or line end
_MARKUP_ONLY = _rx(r"^[ \t\n*_]*(?![\s\S])")
_NO_VALUE_TAIL = _rx(
    r"^[ \t*_:.]*(?:\([^()]*\)|\[[ \t]*_{2,}[ \t]*\]|_{3,}|(?:see|as)[ \t]+(?:above|below|overleaf|attached))?"
    r"[ \t*_.]*$",
    re.IGNORECASE,
)


def _field_line(out: Out, o: Occ, used: list[bool], size: int = 0) -> bool:
    """Whether the caption at ``o`` opens a field line: it starts its line or cell (boxes and up to two printed
    ids such as ``1`` or ``8a.`` may precede it), a colon or the end of the line follows it, and a value can
    follow: more on the line (a lone ``$`` too), a table cell, or a next line that does not open with a caption
    already placed (``used``). A title line printing the caption above another field (``**Wages**`` /
    ``**1 Wages:** 120``) is no field line; neither is the caption found inside a longer caption or a sentence,
    nor a blank field's caption whose line is followed by the next caption (``Suff.`` / ``Last name``).
    A caption over plain lines counts when its ``size`` tokens are all it spans (``Union dues`` / ``Cotisations``)."""
    cell = out.tcell[o.start]
    c = out.cells[cell]
    if out.tcell[o.end] != cell and (
        c.table >= 0 or out.cells[out.tcell[o.end]].table >= 0 or o.end - o.start + 1 != size
    ):
        return False
    lead = [t for t in range(c.first, o.start) if not out.toks[t].box]
    if len(lead) > 2 or not all(_LINE_NO.match(out.toks[t].key) for t in lead):
        return False
    cell = out.tcell[o.end]  # a caption over several lines (English line, French line): its last line ends it
    c = out.cells[cell]
    tail = c.text[out.toks[o.end].end :]
    m = _FIELD_TAIL.match(tail)
    if not m:
        return False
    if o.end < c.last or c.table >= 0 or not _MARKUP_ONLY.match(tail[m.end() :]):
        return True
    nxt = _next_cell(out, cell)
    return nxt < 0 or out.cells[nxt].last < out.cells[nxt].first or not used[out.cells[nxt].first]


def _chain_weight(out: Out, o: Occ, caption_weight: float) -> float:
    """A short caption found inside running text (a long line, not at its start, no colon after) is likely
    a word of the prose, not the caption: it counts for less in the chain."""
    bonus = _caption_bonus(out, o)
    c = out.cells[out.tcell[o.start]]
    if bonus == 0.0 and caption_weight < SHORT_CAPTION and c.last - c.first + 1 > PROSE_TOKENS:
        return o.q * PROSE_FACTOR
    return o.q + bonus


class _Fenwick:
    """Prefix maximum of (value, -point id) over positions."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.val = [-1.0] * (n + 1)
        self.pid = [-1] * (n + 1)

    @staticmethod
    def _better(v1: float, p1: int, v2: float, p2: int) -> bool:
        if p2 < 0:
            return p1 >= 0
        if p1 < 0:
            return False
        if abs(v1 - v2) > 1e-9:
            return v1 > v2
        return p1 < p2

    def update(self, pos: int, v: float, p: int) -> None:
        i = pos + 1
        while i <= self.n:
            if self._better(v, p, self.val[i], self.pid[i]):
                self.val[i] = v
                self.pid[i] = p
            i += i & -i

    def query(self, pos: int) -> tuple[float, int]:
        """Best over positions 0..pos (pos < 0 = none)."""
        bv, bp = 0.0, -1
        i = pos + 1
        while i > 0:
            if self._better(self.val[i], self.pid[i], bv, bp):
                bv, bp = self.val[i], self.pid[i]
            i -= i & -i
        return bv, bp


def _shields(ref: Reference, out: Out, index: dict[str, list[int]]) -> list[tuple[int, int, int]]:
    """(item, start, end) of the one exact occurrence of each caption the reference prints once. A shorter caption
    found partially inside it (1099 RECIPIENT ``City or town, …`` inside the PAYER caption) is not located there.
    A caption printed more than once (repeated blocks) or found exactly more than once shields nothing."""
    labels = Counter("".join(word_keys(it.label)) for it in ref.items if it.label)
    shields: list[tuple[int, int, int]] = []
    for x, it in enumerate(ref.items):
        if it.phrase and it.label and labels["".join(word_keys(it.label))] == 1:
            exact = [o for o in _candidates(x, _phrase(it.label)[0], out, index) if o.q >= 1 - 1e-9]
            if len(exact) == 1:
                shields.append((x, exact[0].start, exact[0].end))
    return shields


_RULE_CAPTION_PREFIX = re.compile(
    r"^(?:(part|section)[ \t]+([0-9]{1,3}[a-z]?)[.)]?[ \t]+)?"
    r"([0-9]{1,3}[a-z]?)[.)]?[ \t]+(.+)$",
    re.IGNORECASE,
)


def _caption_identity(label: str) -> tuple[str, str, str]:
    """Recognized section path, printed field ID, and remaining caption.

    Short numeric IDs and explicit lettered section paths are syntax here.
    Dates, statutory numbers inside captions, and descriptive prefixes retain
    their full text.
    """
    text = clean_text(label).strip()
    match = _RULE_CAPTION_PREFIX.match(text)
    if match is None:
        letter_path = re.match(r"^([A-Z])[.]?[ \t]+([a-z])[.)]?[ \t]+(.+)$", text)
        if letter_path is not None:
            return letter_path[1].casefold(), letter_path[2], letter_path[3]
        return "", "", text
    section = "".join(match.group(1, 2)).casefold() if match[1] else ""
    return section, match[3].casefold(), match[4]


def _section_field_captions(ref: Reference, out: Out) -> dict[int, Occ | None]:
    """Bind 'Part 2. 4.a. Name' to '4.a. Name' under its printed section heading."""
    labels: dict[tuple[str, ...], list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind not in ("text", "sig") or it.location or it.indexed_cell:
            continue
        if it.ctx:
            # Hierarchical labels store the section in the parent and
            # the numbered subfield in the leaf. Keep both identifiers.
            section_id = re.match(r"(?:Part|Section)\s+\d+\.(?:\s|$)", it.ctx, re.I)
            if section_id and " > " not in it.ctx and re.match(r"\d+\.[A-Za-z]\. ", it.label):
                labels.setdefault(tuple(word_keys(section_id[0]) + word_keys(it.label)), []).append(x)
        elif re.match(r"(?:Part|Section)\s+\d+[.]?\s+\d+[.]", it.label, re.I):
            labels.setdefault(tuple(word_keys(it.label)), []).append(x)
    if not labels or ref.source != "rules":
        return {}
    # Several columns can be flattened into one line, even with their
    # numbers omitted. A second caption belongs to the generic matcher.
    titles = set()
    for label in labels:
        title = label[4:] if len(label) >= 4 and len(label[3]) == 1 and label[3].isalpha() else label[3:]
        if len(title) >= 2:
            titles.add(title[:4])
    section: tuple[str, ...] = ()
    block = ""
    fields: dict[int, list[Occ]] = {}
    for c in out.cells:
        if c.table >= 0 or c.last < c.first:
            continue
        tokens = tuple(out.toks[j].key for j in range(c.first, c.last + 1))
        if tokens[0] in ("part", "section") and len(tokens) > 1 and _isdigits(tokens[1]):
            section = tokens[:2]
            block = ""
            continue
        if not section:
            continue
        # A detached number may introduce several subfields. A new
        # numbered line or a new heading ends that run.
        if _isdigits(tokens[0]) or c.text.startswith("#"):
            block = ""
        if re.fullmatch(r"[* ]*\d+[.][* ]*", c.text):
            block = tokens[0]
            continue
        for label, xs in labels.items():
            local = label[2:]
            if block and local[:1] == (block,):
                local = local[1:]
            if len(xs) != 1 or not local or label[:2] != section:
                continue
            x = xs[0]
            if tokens[: len(local)] != local:
                if (
                    len(local) > 2
                    and len(local[1]) == 1
                    and local[1].isalpha()
                    and tokens[:1] == local[:1]
                    and tokens[2 : len(local)] == local[2:]
                    and len(tokens[1]) == 1
                    and tokens[1].isalpha()
                ):
                    fields.setdefault(x, [])
                continue
            end = c.first + len(local) - 1
            tail = c.text[out.toks[end].end :]
            answer = tokens[len(local) :]
            blanks = _BLANK_MARK.findall(tail)
            # A date mask alone is still a caption. In flattened forms
            # the next line may hold the adjacent signature.
            if (not blanks and all(key in _DATE_HINTS for key in answer)) or len(blanks) > 1:
                continue
            if re.search(r"(?:^|\s)[*]*\d+[.](?:[A-Za-z][.])?[*]*\s+\S", tail) or any(
                answer[j : j + len(title)] == title for title in titles for j in range(len(answer) - len(title) + 1)
            ):
                continue
            fields.setdefault(x, []).append(Occ(x, c.first, end, 1.0))
    return {x: hits[0] if len(hits) == 1 else None for x, hits in fields.items()}


def _local_rule_caption(label: str, out: Out, candidate: Occ, *, require_colon: bool = True) -> Occ | None:
    """A recovered text caption needs one local key:value boundary.

    A matching printed code may move after the colon when brackets explicitly
    separate it from the answer. An unmarked code/value remains ambiguous.
    """
    cell = out.cells[out.tcell[candidate.end]]
    if out.tcell[candidate.start] != out.tcell[candidate.end] or cell.table >= 0:
        return None
    if not re.match(r"^[ \t*_]*:", cell.text[out.toks[candidate.end].end :]):
        return None if require_colon else candidate
    lead = word_keys(label)[0]
    nxt = candidate.end + 1
    if nxt <= cell.last and any(ch.isdigit() for ch in lead) and out.toks[nxt].key == lead:
        if not re.match(r"^[ \t*_]*\[", cell.text[out.toks[nxt].end :]):
            # An ID separated from a cents placeholder is printed furniture;
            # an actual amount such as "1,00" keeps its contiguous digits.
            tail = cell.text[out.toks[nxt].end :]
            if not re.fullmatch(r"[ \t]+,00[ \t]*", tail):
                return candidate
        actual = [out.toks[t].key for t in range(candidate.start, nxt + 1)]
        expected = word_keys(label)
        quality = 1.0 if actual == expected[1:] + expected[:1] else candidate.q
        return Occ(candidate.item, candidate.start, nxt, quality)
    return candidate


_DOTTED_FIELD = re.compile(r"[0-9]+\.[A-Za-z]\.(?=[\s*]|$)")


def _bracketed_id(out: Out, j: int) -> bool:
    tok = out.toks[j]
    text = out.cells[out.tcell[j]].text
    return (
        tok.start > 0
        and text[tok.start - 1] == "["
        and text[tok.end : tok.end + 1] == "]"
        and re.fullmatch(r"[0-9]+[a-z]", tok.key) is not None
    )


def _indexed_sections(ref: Reference) -> set[str]:
    """Sections where dotted IDs distinguish repeated or captionless subfields."""
    sections = set()
    seen = set()
    if ref.source == "rules":
        for it in ref.items:
            if it.kind != "text" or not it.ctx or not _DOTTED_FIELD.match(it.label):
                continue
            caption = _DOTTED_FIELD.sub("", it.label).strip()
            if not caption or (it.ctx, caption) in seen:
                sections.add(it.ctx)
            seen.add((it.ctx, caption))
    return sections


def _leading_codes(ref: Reference, x: int, out: Out, index: dict[str, list[int]]) -> list[Occ]:
    """A dotted field number printed after a caption can lead that line instead."""
    it = ref.items[x]
    if (
        ref.source != "rules"
        or it.kind not in ("text", "box")
        or not (m := re.fullmatch(r"([^\W\d_].+?) (\d+\.\d+)", it.label))
    ):
        return []
    # Require the exact code, including its decimal point, and
    # the complete caption in the same cell.
    front = word_keys(m[2] + " " + m[1])
    matches = []
    for hit in _candidates(x, front, out, index, at_start=True):
        line = out.cells[out.tcell[hit.start]]
        if (
            hit.end <= line.last
            and _span_keys(out, hit) == front
            and line.text.startswith(m[2], out.toks[hit.start].start)
        ):
            matches.append(hit)
    return matches


# A blank digit run must end before a new word or the end of the line.
_DATE_ENTRY = re.compile(r":(?:\s*[☐☒0-9]){2}\s*/(?:\s*[☐☒0-9]){2}\s*/(?:\s*[☐☒0-9]){4}(?=\s|$)\s*")
_EMPTY_DIGIT_RUN = re.compile(r":\s*☐\s*☐[\s☐/]*(?:$|[^\W\d_])")


def _date_range_slots(out: Out) -> tuple[dict[str, list[int]], dict[int, int]]:
    """One or more labelled ranges beneath two detached date masks."""
    slots: dict[str, list[int]] = {}
    conflicts: dict[int, int] = {}
    for i, c in enumerate(out.cells[:-2]):
        if c.table >= 0 or c.last - c.first != 2 or out.toks[c.first].key not in DATE_UNITS:
            continue
        mask = _cell_keys(out, i)
        if (
            out.cells[i + 1].table >= 0
            or {DATE_UNITS.get(k) for k in mask} != {"d", "m", "y"}
            or _cell_keys(out, i + 1) != mask
        ):
            continue
        names: set[str] = set()
        last = ""
        for j in range(i + 2, len(out.cells)):
            entry = out.cells[j]
            if not entry.text.strip() and entry.table < 0:
                continue
            if entry.table >= 0 or entry.first > entry.last or not (name := out.toks[entry.first].key).isalpha():
                break
            if entry.first == entry.last and not _BLANK_MARK.search(entry.text):
                break
            if name in DATE_UNITS or (len(names) == 2 and name not in names):
                break
            names.add(name)
            if name == last and out.cells[out.tcell[slots[name][-1]]].text.strip() != entry.text.strip():
                conflicts[entry.first] = slots[name][-1]
                continue
            slots.setdefault(name, []).append(entry.first)
            last = name
    return slots, conflicts


def _section_hits(item: Item, out: Out, hits: list[Occ]) -> list[Occ] | None:
    """Scope a standalone caption to all exact copies of its numbered heading."""
    loc = item.location
    if not loc or not _section_caption(item):
        return None
    title = word_keys(loc.anchor)
    if len(title) < 2:
        return None
    ranges: list[tuple[int, int]] = []
    first, depth = -1, 0
    competing = False
    last_hit = max((hit.start for hit in hits), default=-1)
    for j, cell in enumerate(out.cells):
        keys = _cell_keys(out, j)
        same = False
        if len(keys) >= 2 and keys[0].isdigit():
            own_number = keys[0].lstrip("0") == title[0].lstrip("0")
            same = own_number and keys[1:] == title[1:]
            if not same and cell.first < last_hit and (cell.text.startswith("#") or keys[1:] == title[1:]):
                # A changed owner is stronger evidence than a missing
                # heading or an interior OCR error in the original title.
                competing = not (
                    own_number and len(keys) == len(title) and keys[1] == title[1] and keys[-1] == title[-1]
                )
        elif keys == title[1:]:
            # The number can be in a separate cell or absent altogether.
            previous = _cell_keys(out, out.tcell[cell.first - 1]) if cell.first else []
            split = len(previous) == 1 and previous[0].isdigit() and len(previous[0]) == len(title[0])
            same = not split or previous[0] == title[0]
            competing |= not same
        if first >= 0 and (
            same
            or (depth and cell.text.startswith("#") and not cell.text.startswith("#" * (depth + 1)))
            or (len(keys) >= 3 and keys[0].isdigit() and len(keys[0]) == len(title[0]) and keys[1].isalpha())
        ):
            ranges.append((first, cell.first))
            first = -1
        if same:
            first = cell.last + 1
            depth = len(cell.text) - len(cell.text.lstrip("#"))
    if first >= 0:
        ranges.append((first, len(out.toks)))
    if not ranges:
        return [] if competing else None
    scoped = [hit for hit in hits if hit.q == 1 and any(lo <= hit.start <= hit.end < hi for lo, hi in ranges)]
    if len(scoped) > 1:
        # A first response can otherwise absorb the next heading and
        # response as continuation text. Compare explicit local entries
        # before scoring any version, independently of the expected value.
        entries: set[str] = set()
        for hit in scoped:
            ci = out.tcell[hit.end]
            c = out.cells[ci]
            raw = c.text[out.toks[hit.end].end :].strip(" *:")
            if not raw:
                nxt = _grid_cell(out, c.table, c.row, c.col + 1) if c.table >= 0 else _next_cell(out, ci)
                if nxt < 0 or out.cells[nxt].text.startswith("#"):
                    continue
                raw = out.cells[nxt].text
            if raw.strip():
                entries.add(" ".join(raw.casefold().split()))
        if len(entries) > 1:
            return []
    return scoped


def locate(ref: Reference, out: Out) -> tuple[list[Occ | None], list[bool]]:
    """One output occurrence per reference caption (or None), and the tokens they cover."""
    index: dict[str, list[int]] = {}
    for j, t in enumerate(out.toks):
        if not t.box:
            index.setdefault(t.key, []).append(j)
    header_tokens: set[int] = set()
    # A printed option header may be repeated as a list with actual
    # marks. Ignore the header only for three complete, adjacent pairs in
    # the same order. Tables preserve the header's column information.
    if ref.source == "rules":
        triplets = {
            tuple(it.label.strip(".").casefold() for it in ref.items[x : x + 3])
            for x in range(len(ref.items) - 2)
            if ref.items[x].ctx and all(it.kind == "box" and it.ctx == ref.items[x].ctx for it in ref.items[x : x + 3])
        }
        for header_cell in out.cells:
            j = header_cell.first
            if header_cell.table >= 0 or header_cell.last < j + 2 or j + 8 >= len(out.toks):
                continue
            if any(t.box for t in out.toks[j : j + 3]):
                continue
            labels = [t.key for t in out.toks[j : j + 3]]
            if len(set(labels)) != 3 or tuple(labels) not in triplets:
                continue
            start = j + 3
            if out.toks[start].key == "number" and start <= header_cell.last:
                start += 1
            if start + 5 < len(out.toks) and all(
                out.toks[p - 1].box
                and out.toks[p].key == label
                and out.tcell[p - 1] == out.tcell[p]
                and out.cells[out.tcell[p]].table < 0
                for p, label in zip(range(start + 1, start + 6, 2), labels, strict=True)
            ):
                header_tokens.update(range(j, j + 3))
    shields = _shields(ref, out, index)

    def found(x: int, phrase: Sequence[str], at_start: bool) -> list[Occ]:
        # a partial occurrence wholly inside a shield is a fragment of the longer caption, no occurrence of its own
        return [
            o
            for o in _candidates(x, phrase, out, index, at_start)
            if o.q >= 1 - 1e-9
            or not any(y != x and s <= o.start and o.end <= e and e - s > o.end - o.start for y, s, e in shields)
        ]

    date_slots, conflicts = _date_range_slots(out) if ref.source == "rules" else ({}, {})
    endpoints: set[int] = set()
    indexed = _indexed_sections(ref)
    per_item: list[list[Occ]] = []
    for x, it in enumerate(ref.items):
        if not it.phrase or not it.label:
            per_item.append([])
            continue
        full, alts = _phrase(it.label)
        at_start = it.role == "rowhead" or (it.kind == "anchor" and all(_isdigits(k) for k in full))
        cands = found(x, full, at_start)
        # Treat raised number signs as alternate printed captions. Normalizing
        # every ordinal to a degree sign would discard the reading "No".
        if it.kind == "text" and ("N°" in it.label or "Nº" in it.label):
            printed, alternate = ("Nº", "N°") if "Nº" in it.label else ("N°", "Nº")
            words = word_keys(it.label.replace(printed, alternate))
            for hit in found(x, words, at_start):
                printed_cell = out.cells[out.tcell[hit.start]]
                if (
                    hit.end <= printed_cell.last
                    and alternate in printed_cell.text[out.toks[hit.start].start : out.toks[hit.end].end + 1]
                ):
                    cands.append(hit)
            cands.sort(key=lambda hit: hit.start)
        if front := _leading_codes(ref, x, out, index):
            cands.extend(front)
            cands.sort(key=lambda hit: hit.start)
        # HTML cleanup separates superscript ordinal suffixes. Match
        # a whole caption at the start of its own line. A signature
        # can precede its ordinal, and grid headings can span records.
        if it.kind in ("text", "sig"):
            for i, key in enumerate(full):
                suffix = re.fullmatch(r"([0-9]+)(er|re|eme|e|st|nd|rd|th)", key)
                # A superscript exponent can be split from a unit, e.g.
                # 1.5m<sup>2</sup>. Plain digits still belong to the answer.
                exponent = re.fullmatch(r"(\d*[a-z]+)([23])", key) if not suffix and i == len(full) - 1 else None
                if not (part := suffix or exponent):
                    continue
                split = [*full[:i], part[1], part[2], *full[i + 1 :]]
                for hit in found(x, split, at_start):
                    line = out.cells[out.tcell[hit.start]]
                    if (
                        line.table < 0
                        and hit.start == line.first
                        and hit.end <= line.last
                        and _span_keys(out, hit) == split
                        and (not exponent or line.text[out.toks[hit.end].start] in _SUPERSCRIPT_DIGITS)
                    ):
                        cands.append(hit)
                cands.sort(key=lambda hit: hit.start)
        for alt in alts:
            split_identifier = len(alt) >= 2 and alt[0].isdigit() and len(alt[1]) == 1 and alt[0] + alt[1] == full[0]
            for o in found(x, alt, at_start):
                if split_identifier and (
                    o.start + 1 >= len(out.toks)
                    or [out.toks[o.start].key, out.toks[o.start + 1].key] != alt[:2]
                    or out.tcell[o.start] != out.tcell[o.start + 1]
                ):
                    continue
                o.q *= CORE_Q  # a shorter form of the caption: a full-caption occurrence wins
                same = [k for k in cands if k.start == o.start and k.end == o.end]
                if not same:
                    cands.append(o)
                elif o.q > same[0].q:
                    same[0].q = o.q
        if alts:
            cands.sort(key=lambda o: (o.start, o.end))
        # A detached mask is common to both endpoints. Keep even a
        # short caption that would be too weak to stand by itself.
        if date_slots and it.kind == "text" and ((it.ctx and _drop_date_hint(full) != full) or " — " in it.label):
            bare = _drop_date_hint(word_keys(it.label.rsplit(" — ", 1)[-1]))
            if len(bare) == 1 and bare[0] in date_slots:
                endpoints.add(x)
                cands = [
                    o
                    for o in cands
                    if o.start not in conflicts and any(t.key not in DATE_UNITS for t in out.toks[o.start : o.end + 1])
                ]
                existing = {o.start for o in cands if o.start == o.end}
                cands.extend(Occ(x, j, j, CORE_Q) for j in date_slots[bare[0]] if j not in existing)
                cands.sort(key=lambda hit: (hit.start, hit.end))
        if header_tokens and it.kind == "box":
            cands = [o for o in cands if o.start not in header_tokens or o.start != o.end]
        if ref.source == "rules" and it.kind == "text" and _DOTTED_FIELD.match(it.label):
            # A reordered group can otherwise match "4.a." to "4.d." and
            # borrow the caption of "5.a." on the next line.
            exact = [o for o in cands if _span_keys(out, o) == full]
            # A bracketed ID such as [3a] carries both parts of "3.a." in one token.
            compact = [full[0] + full[1], *full[2:]]
            exact.extend(
                o for o in found(x, compact, at_start) if _bracketed_id(out, o.start) and _span_keys(out, o) == compact
            )
            if it.ctx in indexed:
                cands = sorted(exact, key=lambda o: o.start) or [o for o in cands if _span_keys(out, o)[:2] == full[:2]]
            elif len(exact) == 1 and _bracketed_id(out, exact[0].start):
                # Full bracketed captions also identify reordered siblings
                # that each have their own distinct label.
                cands = exact
            else:
                # A fuzzy word match can overlook one changed letter of
                # a printed subfield number. Keep both parts of the ID.
                cands = [
                    o
                    for o in cands
                    if not _DOTTED_FIELD.match(out.cells[out.tcell[o.start]].text, out.toks[o.start].start)
                    or _span_keys(out, o)[:2] == full[:2]
                ]
        per_item.append(cands)

    # A standalone "Date:" cannot own "Date of birth: ☐ ☐" when the complete
    # multi-word prompt is itself a field. Reserve the caption for its own slot.
    if ref.source == "rules":
        masked_starts: dict[str, set[int]] = {}
        for it, hits in zip(ref.items, per_item, strict=True):
            if it.kind != "text" or " " not in it.label or not it.label.endswith(":") or not it.ctx:
                continue
            for hit in hits:
                mask_cell = out.cells[out.tcell[hit.start]]
                if (
                    hit.q == 1
                    and mask_cell.table < 0
                    and hit.end < mask_cell.last
                    and hit.end > hit.start
                    and (
                        _EMPTY_DIGIT_RUN.match(mask_cell.text[out.toks[hit.end].end :])
                        or _DATE_ENTRY.match(mask_cell.text[out.toks[hit.end].end :])
                    )
                ):
                    masked_starts.setdefault(it.label.split()[0] + ":", set()).add(hit.start)
        for x, it in enumerate(ref.items):
            if it.kind == "text" and not it.ctx and it.label in masked_starts:
                per_item[x] = [o for o in per_item[x] if o.start not in masked_starts[it.label]]

    if ref.source == "rules":
        # Restrict day, month and year to the date they describe. Unit
        # labels under an earlier date cannot replace a compact answer.
        for x, it in enumerate(ref.items):
            if it.role != "context" or len(per_item[x]) != 1 or len(word_keys(it.label)) < 2:
                continue
            title = per_item[x][0]
            dates = ref.items[x + 1 : x + 4]
            if title.q != 1 or any(t.kind != "text" or t.ctx != it.label for t in dates):
                continue
            if {_date_unit(t.label) for t in dates} == {"d", "m", "y"}:
                for j in range(x + 1, x + 4):
                    per_item[j] = [o for o in per_item[j] if o.start > title.end]

    def competing_caption(x: int, candidate: Occ) -> bool:
        for y, other in enumerate(per_item):
            if y == x or not other:
                continue
            best = max(o.q for o in other)
            if any(o.q >= best and o.start <= candidate.end and candidate.start <= o.end for o in other):
                return True
        return False

    if ref.source == "rules":
        identities = [_caption_identity(it.label) for it in ref.items]
        captions = Counter(tuple(word_keys(identity[2])) for identity in identities)
        empty_used = [False] * len(out.toks)
        for x, (section, identifier, caption) in enumerate(identities):
            it = ref.items[x]
            bare = word_keys(caption)
            if (
                (it.kind not in ("text", "sig") and it.role != "context")
                or (it.ctx and it.role != "context")
                or not identifier
                or sum(map(len, bare)) < 4
                or captions[tuple(bare)] != 1
            ):
                continue
            if any(o.q >= PASS2_Q for o in per_item[x]):
                continue  # Preserve established full-caption spans, including their printed IDs.
            candidates = []
            for o in found(x, bare, False):
                # If the margin number was detached, an explicit empty input
                # directly after the unique caption supplies the boundary.
                c = out.cells[out.tcell[o.end]]
                blank = c.blank_input and o.start == c.first and c.text[out.toks[o.end].end :].strip() == "[___]"
                if o.q >= 1 - 1e-9 and (blank or _field_line(out, o, empty_used)):
                    candidates.append(o)
            if len(candidates) != 1:
                continue
            candidate = candidates[0]
            tail = out.cells[out.tcell[candidate.end]].text[out.toks[candidate.end].end :]
            # A short section-qualified label followed by multiple isolated
            # numeric slots does not identify which slot is its answer.
            if len(bare) < 2 and re.fullmatch(r":[ \t]*[0-9]{1,2}(?:[ \t]*\|[ \t]*|[ \t]{2,})[0-9]{1,2}[ \t]*", tail):
                continue
            if it.role != "context":
                local = _local_rule_caption(it.label, out, candidate, require_colon=False)
                if local is None:
                    continue
                candidate = local
            actual_section, actual_id, _ = _caption_identity(out.cells[out.tcell[candidate.start]].text)
            if (actual_id and actual_id != identifier) or (actual_section and actual_section != section):
                continue
            if competing_caption(x, candidate):
                continue
            # The caption is unique in both references and output. Keep its
            # local slot; no expected answer participates in this decision.
            candidate.q = 1.0 if it.role == "context" else CORE_Q
            per_item[x] = [o for o in per_item[x] if o.end < candidate.start or o.start > candidate.end]
            per_item[x].append(candidate)
            per_item[x].sort(key=lambda o: (o.start, o.end))

    def within_section(x: int, candidate: Occ, lo: int, hi: int) -> bool:
        if lo < out.tcell[candidate.start] < hi:
            return True
        item = ref.items[x]
        section, identifier, _ = _caption_identity(item.label)
        if not identifier:
            section, identifier, _ = _caption_identity(item.ctx)
        actual_text = out.cells[out.tcell[candidate.start]].text
        if re.search(r"[0-9]+[.][a-z]\b", item.label + " " + item.ctx + " " + actual_text, re.IGNORECASE):
            return False  # Dotted subfield IDs need their letter; a shared numeric prefix is insufficient.
        actual_section, actual_id, _ = _caption_identity(actual_text)
        # A repeated answer block may be emitted after the next section. Its
        # explicit field ID still owns the answer; an unnumbered option does not.
        sections = {_caption_identity(it.label)[0] for it in ref.items if _caption_identity(it.label)[1] == identifier}
        return bool(
            identifier
            and actual_id == identifier
            and (actual_section == section or (not actual_section and len(sections) <= 1))
        )

    section_bounds: dict[int, tuple[int, int]] = {}
    if ref.source == "rules":
        # Explicit indexed section headings bound repeated questions. Missing
        # options in one section cannot borrow a tick from its neighbour.
        cell_keys = [word_keys(c.text) for c in out.cells]
        # In a list of signatories a name line can be both an input and the
        # heading for the signature and date below. Bind exact, distinct
        # headings first so column-major output cannot exchange the blocks.
        signers = {it.ctx for it in ref.items if it.kind == "sig" and it.ctx}
        if signers and any(it.kind == "text" and it.label in signers for it in ref.items):
            heads = {it.label: x for x, it in enumerate(ref.items) if it.role == "context"}
            positions = {
                name: [
                    o.start
                    for o in per_item[x]
                    if o.q == 1 and _starts_cell(out, o.start) and out.cells[out.tcell[o.start]].table < 0
                ]
                for name, x in heads.items()
            }
            if (
                len(heads) >= 2
                and all(len(starts) == 1 for starts in positions.values())
                and len({j for [j] in positions.values()}) == len(heads)
                and list(positions.values()) != sorted(positions.values())
                and all(len(word_keys(name)) >= 3 for name in heads)
                and len({word_keys(name)[0] for name in heads}) == 1
            ):
                for x, it in enumerate(ref.items):
                    if it.ctx in heads:
                        [lo_token] = positions[it.ctx]
                        hi_token = min((j for [j] in positions.values() if j > lo_token), default=len(out.toks))
                        per_item[x] = [o for o in per_item[x] if lo_token < o.start < hi_token]
                    elif it.label in heads:
                        per_item[x] = [o for o in per_item[x] if o.start == positions[it.label][0]]
        for x, it in enumerate(ref.items):
            # A repeated short caption may also occur before its owner in a
            # sparse reference. Explicit section boundaries exclude that copy.
            loc = it.location
            if it.kind == "text" and loc and loc.anchor and loc.until and it.ctx and loc.anchor in it.ctx:
                headings = [keys[1:] if keys and keys[0].isdigit() else keys for keys in cell_keys]
                start_keys, stop_keys = word_keys(loc.anchor), word_keys(loc.until)
                begins = [j for j, keys in enumerate(headings) if keys[: len(start_keys)] == start_keys]
                ends = [j for j, keys in enumerate(headings) if keys[: len(stop_keys)] == stop_keys]
                if len(begins) == len(ends) == 1 and begins[0] < ends[0]:
                    lo, hi = begins[0] - 1, ends[0]
                    section_bounds[x] = (lo, hi)
                    per_item[x] = [o for o in per_item[x] if within_section(x, o, lo, hi)]
                    continue
            path = it.label if it.role == "context" else (it.ctx or it.label)
            section_keys = word_keys(path.split(" — ", 1)[0])
            # A numbered entity may be embedded in an explicit field path,
            # while the page gives it a possessive section heading.
            possessive = [
                (i, keys[:2])
                for i, keys in enumerate(cell_keys)
                if len(keys) == 4
                and keys[2:] == ["s", "information"]
                and _isdigits(keys[1])
                and out.cells[i].table < 0
                and any(section_keys[j : j + 2] == keys[:2] for j in range(len(section_keys) - 1))
            ]
            if len(possessive) == 1:
                section_keys = possessive[0][1]
            elif not it.ctx and it.role != "context":
                continue
            if len(section_keys) == 3 and _isdigits(section_keys[0]):
                section_keys = section_keys[1:]
            if len(section_keys) != 2 or _digits(section_keys[0]) or not _isdigits(section_keys[1]):
                continue
            starts = [
                i
                for i, keys in enumerate(cell_keys)
                if (keys == section_keys or keys == section_keys + ["s", "information"]) and out.cells[i].table < 0
            ]
            if len(starts) != 1:
                continue
            lo = starts[0]
            # A full subsection heading can precede the general
            # possessive heading for the very same owner.
            full_title = word_keys(path)
            if len(full_title) > 2 and full_title[-2:] == section_keys and cell_keys.count(full_title) == 1:
                sub = cell_keys.index(full_title)
                if (
                    sub < lo
                    and out.cells[sub].table < 0
                    and not any(
                        a and a[0] == section_keys[0] and len(a) in (2, 4) and _isdigits(a[1])
                        for a in cell_keys[sub + 1 : lo]
                    )
                ):
                    lo = sub - 1
            hi = next(
                (
                    i
                    for i in range(lo + 1, len(cell_keys))
                    if (len(cell_keys[i]) == 2 or (len(cell_keys[i]) == 4 and cell_keys[i][2:] == ["s", "information"]))
                    and out.cells[i].table < 0
                    and cell_keys[i][0] == section_keys[0]
                    and _isdigits(cell_keys[i][1])
                ),
                len(out.cells),
            )
            section_bounds[x] = (lo, hi)
            per_item[x] = [o for o in per_item[x] if within_section(x, o, lo, hi)]

    for x, it in enumerate(ref.items):
        if (scoped := _section_hits(it, out, per_item[x])) is not None:
            per_item[x] = scoped

    weights = [sum(_weight(k) for k in word_keys(it.label)) if it.phrase else 0.0 for it in ref.items]
    # max-weight chain in reading order
    points: list[Occ] = []
    m = len(out.toks)
    fw = _Fenwick(max(1, m))
    dp: list[float] = []
    prev: list[int] = []
    for cands in per_item:
        batch = []
        for o in cands:
            bv, bp = fw.query(o.start - 1)
            pid = len(points)
            points.append(o)
            dp.append(bv + _chain_weight(out, o, weights[o.item]))
            prev.append(bp)
            batch.append(pid)
        for pid in batch:
            fw.update(points[pid].end, dp[pid], pid)
    best_v, best_p = fw.query(m - 1)
    occ: list[Occ | None] = [None] * len(ref.items)
    used = [False] * m
    p = best_p
    while p >= 0:
        o = points[p]
        occ[o.item] = o
        for x in range(o.start, o.end + 1):
            used[x] = True
        p = prev[p]
    # captions left out of the chain: their closest unused exact occurrence
    caps = ["".join(word_keys(it.label)) for it in ref.items]
    seen = Counter(caps)
    single = {x for x, it in enumerate(ref.items) if it.kind in ("text", "sig") and seen[caps[x]] == 1}
    last_end = -1
    for x, cands in enumerate(per_item):
        if (xo := occ[x]) is not None:
            last_end = xo.end
            continue
        short = sum(len(k) for k in word_keys(ref.items[x].label)) < PASS2_MIN_CHARS
        best: Occ | None = None
        best_key: tuple[bool, float, int] = (False, 0.0, 0)
        for o in cands:
            if o.q < PASS2_Q or any(used[y] for y in range(o.start, o.end + 1)):
                continue
            bonus = _caption_bonus(out, o)
            if short and bonus < 2 * CAPTION_BONUS - 1e-9:
                # A scoped subfield may have only a printed ID. Require that
                # literal ID at the start of one unambiguous field line.
                item = ref.items[x]
                field_cell = out.cells[out.tcell[o.start]]
                # A short caption between digit masks has its own colon and
                # shares the same line and owner as its longer predecessor.
                before = occ[x - 1] if x else None
                masked = (
                    ref.source == "rules"
                    and item.kind == "text"
                    and item.ctx
                    and item.label.endswith(":")
                    and before
                    and ref.items[x - 1].ctx == item.ctx
                    and before.end < o.start - 1
                    and o.q == 1
                    and field_cell.table < 0
                    and out.tcell[before.start] == out.tcell[o.start]
                    and (
                        all(t.box == 2 for t in out.toks[before.end + 1 : o.start])
                        or _DATE_ENTRY.fullmatch(field_cell.text[out.toks[before.end].end : out.toks[o.start].start])
                    )
                    and _EMPTY_DIGIT_RUN.match(field_cell.text[out.toks[o.end].end :])
                )
                if not masked and not (
                    item.ctx in indexed
                    and _DOTTED_FIELD.fullmatch(item.label)
                    and len(cands) == 1
                    and o.start == field_cell.first
                    and (field_cell.text.startswith(item.label, out.toks[o.start].start) or _bracketed_id(out, o.start))
                ):
                    continue
            # a field whose caption the reference prints once: a field line first, so a title line loses
            rank_key = (x in single and not _field_line(out, o, used), -bonus, abs(o.start - last_end))
            if best is None or rank_key < best_key:
                best, best_key = o, rank_key
        if best is None:
            nxt = next((o.start for o in occ[x + 1 :] if o is not None), len(out.toks))
            best = _half_caption(ref, out, x, occ, used, (last_end, nxt), found)
            if best is not None:
                last_end = best.end
        if best is not None:
            occ[x] = best
            for y in range(best.start, best.end + 1):
                used[y] = True
    if ref.source == "rules":
        # A unique fuzzy caption on its own field line does not need GT reading
        # order to establish ownership. Competing captions and repeated labels
        # retain the existing contextual matching; answer values are not used.
        repairs: dict[int, Occ] = {}
        for x in single:
            if occ[x] is not None or ref.items[x].ctx:
                continue
            candidates = [
                o
                for o in per_item[x]
                if o.q >= CLEAN_Q and not any(used[o.start : o.end + 1]) and _field_line(out, o, used)
            ]
            if len(candidates) != 1:
                continue
            candidate = candidates[0]
            local = _local_rule_caption(ref.items[x].label, out, candidate)
            if local is None:
                continue
            candidate = local
            if competing_caption(x, candidate):
                continue
            repairs[x] = candidate
        for x, candidate in repairs.items():
            occ[x] = candidate
            for j in range(candidate.start, candidate.end + 1):
                used[j] = True
    _repair_sections(ref, out, per_item, occ, used)
    occupied = used.copy()
    _repair_question_options(ref, out, per_item, occ, used)
    if ref.source == "rules" and occupied != used:
        # Moving a checkbox off a word in a numbered instruction (“no
        # further details”) can free the complete caption of another field.
        caption_starts = {o.start for o in occ if o}
        for x, start, end in shields:
            item = ref.items[x]
            if occ[x] is not None or item.ctx or item.kind != "text" or not re.match(r"[0-9]+\s", item.label):
                continue
            # Restore the prompt only when the very next token begins
            # a known field, possibly with its own leading box number.
            nxt = end + 1
            if nxt >= len(used) or not _starts_cell(out, nxt):
                continue
            if nxt not in caption_starts and not (
                out.toks[nxt].key.isdigit() and nxt + 1 in caption_starts and out.tcell[nxt] == out.tcell[nxt + 1]
            ):
                continue
            span = slice(start, nxt)
            if _starts_cell(out, start) and any(occupied[span]) and not any(used[span]):
                if [t.key for t in out.toks[span]] == word_keys(item.label):
                    occ[x] = Occ(x, start, end, 1.0)
                    used[span] = [True] * (nxt - start)
    _repair_blocks(ref, out, per_item, occ, used)
    _repair_runs(ref, out, per_item, occ, used)
    _first_segments(ref, out, occ, used, found)
    if ref.source == "rules":
        for x, located_caption in enumerate(occ):
            if located_caption is None or ref.items[x].kind not in ("text", "sig"):
                continue
            local = _local_rule_caption(ref.items[x].label, out, located_caption)
            if (
                local is not None
                and local.end > located_caption.end
                and not any(used[located_caption.end + 1 : local.end + 1])
            ):
                occ[x] = local
                for j in range(located_caption.end + 1, local.end + 1):
                    used[j] = True
    # The colon bonus may prefer a shortened caption before a printed parenthesised
    # suffix ("Total liabilities: (D1)"). Retain the suffix when it is explicitly
    # present and completes the exact GT caption, rather than reading it as a value.
    for x, occurrence in enumerate(occ):
        if occurrence is None:
            continue
        cell = out.tcell[occurrence.end]
        if out.tcell[occurrence.start] != cell:
            continue
        tail = out.cells[cell].text[out.toks[occurrence.end].end :]
        hint = _LEAD_HINT.match(tail)
        if hint is None and not tail.strip() and out.cells[cell].table < 0:
            following = _next_cell(out, cell)
            if following >= 0 and out.cells[following].table < 0:
                text = out.cells[following].text
                hint = _LEAD_HINT.match(text)
                extension = (
                    _cell_tokens(out, following)
                    if hint and not _DIGIT.search(text) and not text[hint.end() :].strip()
                    else []
                )
            else:
                extension = []
        elif hint is not None and occurrence.q < 1:
            limit = out.toks[occurrence.end].end + hint.end()
            extension = [t for t in _cell_tokens(out, cell) if t > occurrence.end and out.toks[t].end <= limit]
        else:
            extension = []
        if not extension or any(used[t] or out.toks[t].box for t in extension):
            continue
        candidate = Occ(x, occurrence.start, extension[-1], 1.0)
        if _span_keys(out, candidate) == word_keys(ref.items[x].label):
            occ[x] = candidate
            for index_t in extension:
                used[index_t] = True
    for x, (lo, hi) in section_bounds.items():
        bounded_occ = occ[x]
        if bounded_occ is not None and not within_section(x, bounded_occ, lo, hi):
            occ[x] = None
    if section_bounds:
        used[:] = [False] * len(out.toks)
        for bounded_occ in occ:
            if bounded_occ is not None:
                used[bounded_occ.start : bounded_occ.end + 1] = [True] * (bounded_occ.end - bounded_occ.start + 1)
    # A selected option can introduce its own write-in line. Share a
    # single exact caption only across the adjacent box and text rules.
    if ref.source == "rules":
        for x, it in enumerate(ref.items[1:], 1):
            box = ref.items[x - 1]
            if it.kind != "text" or box.kind != "box" or not box.label.endswith(":") or not box.ctx:
                continue
            if it.ctx or word_keys(it.label) != word_keys(box.label) or len(word_keys(it.label)) < 2:
                continue
            placed = occ[x - 1] or occ[x]
            if placed is None or _span_keys(out, placed) != word_keys(it.label):
                continue
            if sum(o.q >= 1 - 1e-9 for o in per_item[x]) != 1:
                continue
            if (occ[x - 1] is None) != (occ[x] is None):
                missing = x if occ[x] is None else x - 1
                occ[missing] = Occ(missing, placed.start, placed.end, placed.q)
    # Consecutive copies of one endpoint do not define a second
    # range. Leave their owner unresolved rather than selecting a copy.
    if conflicts:
        repeated = set(conflicts.values())
        for x in endpoints:
            placed = occ[x]
            if placed and placed.start in repeated and placed.start == placed.end:
                occ[x] = None
                used[placed.start] = False
    return occ, used


def _repair_runs(ref: Reference, out: Out, per_item: list[list[Occ]], occ: list[Occ | None], used: list[bool]) -> None:
    """A run of captions the reference repeats back to back (``LOC # .. ANY AREA LEASED`` once per premises),
    printed in another order inside each block. The chain then shifts a block's captions into the next block.
    Each block spans from its first caption's occurrence to the next block's; a caption of the block placed
    outside that span is released, then takes an unused exact occurrence inside it (else its old place if free).
    Blocks whose first captions are out of order or share a table row are left alone (``_repair_blocks``)."""
    items = ref.items
    labels = [it.label for it in items]
    n, m = len(items), len(out.toks)
    x = 0
    while x < n:
        # the longest repeat (an inner pair repeated inside a block stays in it), cut to its smallest period
        # (four blocks also repeat as two double blocks)
        size = max((p for p in range(2, (n - x) // 2 + 1) if labels[x : x + p] == labels[x + p : x + 2 * p]), default=0)
        size = next(
            (q for q in range(2, size) if size % q == 0 and labels[x : x + size] == labels[x : x + q] * (size // q)),
            size,
        )
        if not size:
            x += 1
            continue
        heads = [x]
        while labels[heads[-1] + size : heads[-1] + 2 * size] == labels[x : x + size]:
            heads.append(heads[-1] + size)
        x = heads[-1] + size
        starts = [o.start if (o := occ[h]) is not None else -1 for h in heads]
        if min(starts) < 0 or starts != sorted(set(starts)):
            continue
        rows = [(c.table, c.row) for s in starts if (c := out.cells[out.tcell[s]]).table >= 0]
        if len(rows) != len(set(rows)):
            continue
        after = min((o.start for o in occ[x:] if o is not None and o.start > starts[-1]), default=m)
        spans = list(zip(starts, [*starts[1:], after], strict=True))
        moves: list[tuple[int, tuple[int, int], Occ | None]] = []
        for h, (lo, hi) in zip(heads, spans, strict=True):
            for y in range(h + 1, h + size):
                o = occ[y]
                if o is not None and lo <= o.start < hi:
                    continue
                if not any(q.q >= PASS2_Q and lo <= q.start < hi for q in per_item[y]):
                    continue
                moves.append((y, (lo, hi), o))
                if o is not None:
                    for t in range(o.start, o.end + 1):
                        used[t] = False
                    occ[y] = None
        for y, (lo, hi), old in moves:
            free = [
                q
                for q in per_item[y]
                if q.q >= PASS2_Q and lo <= q.start < hi and not any(used[t] for t in range(q.start, q.end + 1))
            ]
            if free:
                occ[y] = free[0]
            elif old is not None and not any(used[t] for t in range(old.start, old.end + 1)):
                occ[y] = old
            if (o := occ[y]) is not None:
                for t in range(o.start, o.end + 1):
                    used[t] = True


def _repair_blocks(
    ref: Reference, out: Out, per_item: list[list[Occ]], occ: list[Occ | None], used: list[bool]
) -> None:
    """Repeated blocks printed side by side in one output table (``(STATEMENT D) | (STATEMENT E)`` in a header
    row, each block's captions in the columns under its heading). Reading order interleaves the blocks row by
    row, so the chain may give a block's caption the copy under another heading. A block is the reference items
    from its heading to the next; a caption of the block placed in that table outside the heading's columns is
    released, then takes an unused exact occurrence under the heading (else it keeps its old place if free)."""
    items = ref.items
    heads = [x for x, it in enumerate(items) if it.kind == "anchor" and it.role == "section" and occ[x] is not None]
    cell_of = {x: out.tcell[o.start] for x in heads if (o := occ[x]) is not None}
    blocks: list[tuple[int, int, int, int, int]] = []  # (head item, table, row, first col, last col)
    for x in heads:
        c = out.cells[cell_of[x]]
        if c.table < 0 or not any(
            y != x
            and cell_of[y] != cell_of[x]
            and out.cells[cell_of[y]].table == c.table
            and out.cells[cell_of[y]].row == c.row
            for y in heads
        ):
            continue
        last = c.col
        while (k := _grid_cell(out, c.table, c.row, last + 1)) >= 0 and out.cells[k].colspanned:
            last += 1
        blocks.append((x, c.table, c.row, c.col, last))
    top = min((t, r) for _, t, r, _, _ in blocks) if blocks else None
    blocks = [b for b in blocks if (b[1], b[2]) == top]  # the outer blocks: the first heading row
    if len(blocks) < 2:
        return
    size = blocks[1][0] - blocks[0][0]

    def _in_block(out: Out, j: int, region: tuple[int, int, int, int]) -> bool:
        # (table, heading row, first col, last col): the rows below the heading, inside its columns
        c = out.cells[out.tcell[j]]
        return c.table == region[0] and c.row > region[1] and region[2] <= c.col <= region[3]

    moves: list[tuple[int, tuple[int, int, int, int], Occ | None]] = []
    for i, (a, *block) in enumerate(blocks):
        end = blocks[i + 1][0] if i + 1 < len(blocks) else a + size
        region = (block[0], block[1], block[2], block[3])
        for x in range(a + 1, min(end, len(items))):
            o = occ[x]
            if o is not None and (_in_block(out, o.start, region) or out.cells[out.tcell[o.start]].table != region[0]):
                continue
            if not any(q.q >= PASS2_Q and _in_block(out, q.start, region) for q in per_item[x]):
                continue
            moves.append((x, region, o))
            if o is not None:
                for y in range(o.start, o.end + 1):
                    used[y] = False
                occ[x] = None
    for x, region, old in moves:
        for q in per_item[x]:
            if (
                q.q >= PASS2_Q
                and _in_block(out, q.start, region)
                and not any(used[y] for y in range(q.start, q.end + 1))
            ):
                occ[x] = q
                break
        if occ[x] is None and old is not None and not any(used[y] for y in range(old.start, old.end + 1)):
            occ[x] = old
        if (o := occ[x]) is not None:
            for y in range(o.start, o.end + 1):
                used[y] = True


def _first_segments(
    ref: Reference,
    out: Out,
    occ: list[Occ | None],
    used: list[bool],
    found: Callable[[int, Sequence[str], bool], list[Occ]],
) -> None:
    """A two-language caption (``Identité des parties : Particulars of the parties``) printed as two field lines,
    the value after the first and before the second: the chain places it on the second line, and the caption is
    moved to the first line. Both lines stay covered, so the reading after the first stops at the second."""
    for x, o in enumerate(occ):
        parts = _SEGMENT.split(ref.items[x].label)
        if o is None or o.q >= 1 - 1e-9 or len(parts) != 2:
            continue
        # the second line holds the caption and no value: a blank, a note such as ``(see above)`` or printed prose
        tail = out.cells[out.tcell[o.end]].text[out.toks[o.end].end :]
        if word_keys(parts[1]) != _span_keys(out, o):
            continue
        rest = word_keys(tail)
        if not _NO_VALUE_TAIL.match(tail) and (len(rest) < PROSE_WORDS or _digits("".join(rest))):
            continue
        for f in found(x, word_keys(parts[0]), False):
            between = range(f.end + 1, o.start)
            if (
                f.q >= 1 - 1e-9
                and f.end < o.start
                and not any(used[y] for y in range(f.start, o.start))
                and any(not out.toks[y].box for y in between)
                and _field_line(out, f, used)
                and _starts_cell(out, o.start)
            ):
                occ[x] = Occ(x, f.start, f.end, o.q)
                for y in range(f.start, f.end + 1):
                    used[y] = True
                break


def _span_keys(out: Out, o: Occ) -> list[str]:
    return [out.toks[y].key for y in range(o.start, o.end + 1) if not out.toks[y].box]


def _standalone(out: Out, o: Occ, box: bool) -> bool:
    """Whether an occurrence stands alone as a caption: it starts its cell or line and a colon, the line end
    or a box follows it (closing punctuation may come first), or, for an option, a box glyph in its cell
    directly precedes it (``[ ] Male [x] Female``)."""
    c = out.cells[out.tcell[o.end]]
    if _starts_cell(out, o.start) and (
        _FIELD_TAIL.match(c.text[out.toks[o.end].end :]) or (o.end < c.last and out.toks[o.end + 1].box)
    ):
        return True
    return box and o.start > 0 and bool(out.toks[o.start - 1].box) and out.tcell[o.start - 1] == out.tcell[o.start]


def _half_caption(
    ref: Reference,
    out: Out,
    x: int,
    occ: list[Occ | None],
    used: list[bool],
    gap: tuple[int, int],
    found: Callable[[int, Sequence[str], bool], list[Occ]],
) -> Occ | None:
    """A short form (``_short_forms``) of a caption the chain left out (``Expiry Date`` for ``屆滿日期 Expiry
    Date``). It must be printed exactly, stand alone as a caption, and lie between the located captions around it, so
    it cannot take another caption's place in the reading order."""
    it = ref.items[x]
    best: Occ | None = None

    def colon(o: Occ) -> bool:
        m = _FIELD_TAIL.match(out.cells[out.tcell[o.end]].text[out.toks[o.end].end :])
        return m is not None and m.group().endswith(":")

    for half in _short_forms(it.label):
        for o in found(x, half, False):
            if (
                o.q < 1 - 1e-9
                or not gap[0] < o.start <= o.end < gap[1]
                or any(used[y] for y in range(o.start, o.end + 1))
            ):
                continue
            # a caption with its colon (``Policy Number: AB123``) before a heading that only names it
            if _standalone(out, o, it.kind == "box") and (
                best is None or (not colon(o), o.start) < (not colon(best), best.start)
            ):
                best = Occ(x, o.start, o.end, CORE_Q)
    label = it.label.strip()
    if best is None and 2 <= len(label) <= 4 and label.isalpha() and label.isupper():
        # a short capital caption printed one letter per comb box, opening its line (``N L 123456789``), wherever
        # it sits (a comb prefix often prints above its own caption line). Runs no other caption covers pair with
        # that label's captions in order. A run whose line opens with another field's value (``NL 1234``) is no run.
        same = [y for y, o in enumerate(ref.items) if o.label.strip() == label and o.phrase]
        values = {"".join(word_keys(o.value)) for y, o in enumerate(ref.items) if o.value is not None and y not in same}
        spelled = [
            o
            for o in found(x, list(label.lower()), False)
            if o.q >= 1 - 1e-9
            and _starts_cell(out, o.start)
            and not any(
                (p := occ[y]) is not None and p.start <= o.end and o.start <= p.end
                for y in range(len(occ))
                if y not in same
            )
            and not any(
                len(v) >= len(label)
                and "".join(_span_keys(out, Occ(x, o.start, out.cells[out.tcell[o.start]].last, 1.0))).startswith(v)
                for v in values
            )
        ]
        if len(spelled) == len(same):
            o = sorted(spelled, key=lambda o: o.start)[same.index(x)]
            if not any(used[y] for y in range(o.start, o.end + 1)):
                return Occ(x, o.start, o.end, CORE_Q)
    return best


def _conflicting_local_copy(ref: Reference, out: Out, it: Item, o: Occ, used: list[bool]) -> str:
    """An extra adjacent copy cannot assert both a value and an explicit blank."""
    ci = out.tcell[o.start]
    c = out.cells[ci]
    # A repeated table can contain two versions of the same numbered
    # subfield. Match the entire cell prefix through its caption at the
    # same grid position. Compare only a final, unshared answer.
    if c.table >= 0 and len(out.grids) > 1 and it.ctx and not it.location and o.q == 1 and o.end < c.last:
        if sum(item.ctx == it.ctx and item.label == it.label for item in ref.items) != 1:
            return ""
        heading = word_keys(it.ctx)
        prefix = [t.key for t in out.toks[c.first : o.end + 1]]
        if not heading or not heading[0].isdigit() or not "".join(prefix).startswith("".join(heading)):
            return ""
        if any(used[o.end + 1 : c.last + 1]) or any(t.box for t in out.toks[o.end + 1 : c.last + 1]):
            return ""
        answer_keys = [t.key for t in out.toks[o.end + 1 : c.last + 1]]
        for table in range(len(out.grids)):
            if table == c.table or (cell := _grid_cell(out, table, c.row, c.col)) < 0:
                continue
            other = out.cells[cell]
            end = other.first + len(prefix)
            if end > other.last or any(used[end - (o.end - o.start + 1) : other.last + 1]):
                continue
            if [t.key for t in out.toks[other.first : end]] != prefix:
                continue
            tail = out.toks[end : other.last + 1]
            if not any(t.box for t in tail) and [t.key for t in tail] != answer_keys:
                return other.text[tail[0].start :].strip()
        return ""
    if it.location or c.table >= 0 or c.first != o.start or o.q != 1:
        return ""
    if it.kind == "sig":
        answer = r"\[signature: [^\[\]]+\]"
    elif "(" in it.label and {DATE_UNITS.get(k) for k in word_keys(it.label)[-3:]} == {"d", "m", "y"}:
        answer = r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}"
    else:
        return ""
    pattern = re.compile(r"[ *]*" + re.escape(it.label) + r"[*: ]+(\[_{2,}\]|" + answer + r")\s*", re.I)
    if not (first := pattern.fullmatch(c.text)):
        return ""
    for step in (1, -1):
        for j in (ci + step, ci + step * 2):
            if not 0 <= j < len(out.cells) or (other := out.cells[j]).table >= 0:
                break
            if (copy := pattern.fullmatch(other.text)) and not any(used[other.first : other.last + 1]):
                if bool(_BLANK_MARK.fullmatch(first[1])) != bool(_BLANK_MARK.fullmatch(copy[1])):
                    return copy[1]
            # In a date range the opposite endpoint may separate the copies.
            if it.kind == "sig" or not re.fullmatch(
                r".+" + re.escape(it.label[it.label.rfind("(") :]) + r":\s*(?:\[_{2,}\]|" + answer + r")\s*", other.text
            ):
                break
    return ""


def _copy_boundaries(ref: Reference, out: Out) -> dict[int, int]:
    """A later section repeats a qualified field omitted from its sparse rules."""
    bounds: dict[int, int] = {}
    counts = Counter(item.label for item in ref.items)
    for x, it in enumerate(ref.items):
        if it.kind != "text" or not it.ctx.endswith(":") or not it.label.endswith(":") or counts[it.label] != 1:
            continue
        prompt = it.ctx + " " + it.label
        if ref.page_text.count(prompt) != 1:
            continue
        # The same next heading must introduce the bare field on paper
        # and in the output. Keep duplicates if either boundary is unclear.
        paper = ref.page_text.partition(prompt)[2]
        boundary = next(
            (
                t.label
                for t in ref.items[x + 1 :]
                if t.role == "context"
                and len(word_keys(t.label)) >= 2
                and paper.count(t.label) == 1
                and paper.partition(t.label)[2].lstrip().startswith(it.label)
            ),
            "",
        )
        if not boundary:
            continue
        lines = [c.text.replace("**", "").strip(" *#") if c.table < 0 else "" for c in out.cells]
        if lines.count(boundary) != 1:
            continue
        end = lines.index(boundary)
        following = _next_cell(out, end)
        if following < 0 or not lines[following].startswith(it.label):
            continue
        # An extra copy of the complete prompt or another bare field
        # beyond the printed count cannot be assigned uniquely.
        qualified = sum(line.count(prompt) + (line == it.ctx) for line in lines)
        later = sum(line.count(it.label) for line in lines[end + 1 :])
        bounds[x] = end if qualified <= 1 and later <= paper.partition(boundary)[2].count(it.label) else 0
    return bounds


def _copies(ref: Reference, out: Out, x: int, placed: Occ, used: list[bool], occ: list[Occ | None]) -> list[Occ]:
    """Other field lines that print item ``x``'s whole caption on tokens no located caption covers: second
    versions of a field whose caption the reference prints once."""
    full, _ = _phrase(ref.items[x].label)
    index: dict[str, list[int]] = {}
    for k in set(full):
        index[k] = [j for j, t in enumerate(out.toks) if t.key == k and not t.box]
    hits = _candidates(x, full, out, index) + _leading_codes(ref, x, out, index)
    if (scoped := _section_hits(ref.items[x], out, hits)) is not None:
        return [o for o in scoped if not any(used[o.start : o.end + 1])]
    loc = ref.items[x].location
    if loc and loc.shared_signature and len(full) >= 5 and _isdigits(full[0]):
        # A detached row number may disappear on the repeated line.
        if sum(word_keys(it.label)[-len(full) + 1 :] == full[1:] for it in ref.items) == 1:
            hits.extend(_candidates(x, full[1:], out, index, at_start=True))

    # A numeric key needs no colon when both copies explicitly
    # repeat a monetary mask, e.g. "413 [___] ,–" and "413 7 ,–".
    def amount_line(o: Occ) -> bool:
        c = out.cells[out.tcell[o.start]]
        return c.first == o.start and bool(
            re.fullmatch(r"\s*(?:\[_{2,}\]|[-+−]?\d+)\s*,\s*[–—-]\s*", c.text[out.toks[o.end].end :])
        )

    masked = len(full) == 1 and _isdigits(full[0]) and amount_line(placed)
    copies = [
        o
        for o in hits
        if o.q >= 1 - 1e-9
        and (o.start, o.end) != (placed.start, placed.end)
        and not any(used[y] for y in range(o.start, o.end + 1))
        and (
            _field_line(out, o, used, len(full))
            or (masked and amount_line(o))
            or (loc and loc.code_entry and _code_entry_tokens(out, o, ref, used))
        )
    ]

    # Some forms print one caption over separate date and signature
    # regions. A repeated signature-only answer does not restate the date.
    if copies and loc and loc.shared_signature:
        for copy in copies[:]:
            cell = out.cells[out.tcell[copy.end]]
            suffix = cell.text[out.toks[copy.end].end :]
            if cell.first == copy.start and re.fullmatch(r"[\s:*]*\[signature: *[^\W\d_][^\d\[\]]*\]\s*", suffix, re.I):
                copies.remove(copy)
    if copies and ref.page_text:
        # Printed contact details sometimes repeat an input caption in
        # the footer. Require the complete static entry and next heading.
        def printed_entry(hit: Occ) -> bool:
            cell = out.cells[out.tcell[hit.start]]
            if cell.table >= 0 or cell.first != hit.start:
                return False
            line = re.match(r"\s*\*\*[^*]+:\*\*\s+([^*]+?)\s+\*\*[^*]+:\*\*", cell.text)
            if not line or len(word_keys(line[1])) < 4:
                return False
            return line[0].replace("**", "").strip() in ref.page_text

        copies = [c for c in copies if not printed_entry(c)]
    # A sparse reference can omit the same field in an earlier section.
    # Require both exact section headings, or a separate preceding grid.
    # Keep contradictory copies within the same section.
    owner = ref.items[x].ctx
    if not copies or ref.source != "rules" or not owner or out.cells[out.tcell[placed.start]].table >= 0:
        return copies
    heads = [
        p
        for it, p in zip(ref.items, occ, strict=True)
        if p is not None and it.role == "context" and p.q == 1 and p.end < placed.start
    ]
    # Sparse paths may generate several context items for the same
    # physical heading. Count each printed span once.
    match = sorted({h.start for h in heads if ref.items[h.item].label == owner})
    heading = word_keys(owner)
    if len(match) != 1 or len(heading) < 2:
        return copies
    # A second printing of the same block can genuinely contradict it.
    tokens = [t.key for t in out.toks]
    if sum(tokens[j : j + len(heading)] == heading for j, k in enumerate(tokens) if k == heading[0]) != 1:
        return copies
    return [
        c
        for c in copies
        if c.start >= match[0]
        or not (
            out.cells[out.tcell[c.start]].table >= 0
            or any(h.end < c.start and ref.items[h.item].label != owner for h in heads)
        )
    ]


def _repair_question_options(
    ref: Reference, out: Out, per_item: list[list[Occ]], occ: list[Occ | None], used: list[bool]
) -> None:
    """Associate explicit GT question groups without consulting expected states.

    Unique full question captions win over a shared instruction suffix. Options
    must form one complete, unambiguous local group. Prose uses question bounds;
    tables additionally preserve same-cell, column or row ownership. Changes are
    atomic: a competing occurrence is never discarded to manufacture uniqueness.
    """
    items = ref.items
    heads = [x for x, it in enumerate(items) if it.role in ("context", "group")]
    groups = {
        a: [
            x
            for x, it in enumerate(items)
            if it.kind == "box"
            and (
                (items[a].role == "context" and it.ctx.split(" > ")[-1] == items[a].label)
                or (items[a].role == "group" and it.group == items[a].group)
            )
        ]
        for a in heads
    }
    groups = {a: xs for a, xs in groups.items() if len(xs) >= 2}
    # The global reading-order chain can swap two questions sharing boilerplate.
    # Only unique full-caption evidence is strong enough to override that chain.
    exact = {}
    for a in groups:
        candidates = [q for q in per_item[a] if q.q >= 1 - 1e-9]
        if len(candidates) == 1:
            exact[a] = candidates[0]
    for a, q in exact.items():
        if any(
            p is not None and y != a and y not in exact and p.start <= q.end and q.start <= p.end
            for y, p in enumerate(occ)
        ):
            continue
        occ[a] = q
    # Repeated detached answers can put the same short caption under
    # several questions. Use each complete question to bound the options,
    # even when an option or its mark is missing.
    separated = (
        out.split_binary
        and len(items) == 3 * len(heads)
        and all(len(groups.get(a, [])) == 2 and (p := occ[a]) and p.q >= 1 for a in heads)
    )
    if separated:
        ordered = sorted((p.start, a, p.end) for a in heads if (p := occ[a]))
        for n, (_, a, end) in enumerate(ordered):
            hi = ordered[n + 1][0] if n + 1 < len(ordered) else len(out.toks)
            for x in groups[a]:
                choices = [q for q in per_item[x] if end < q.start < hi and q.q >= 1 and _standalone(out, q, True)]
                current = occ[x]
                if choices or (current and not end < current.start < hi):
                    occ[x] = choices[0] if len(choices) == 1 else None
    used[:] = [False] * len(out.toks)
    for assigned in occ:
        if assigned is not None:
            used[assigned.start : assigned.end + 1] = [True] * (assigned.end - assigned.start + 1)

    if separated:
        return

    def marked(q: Occ) -> bool:
        c = out.cells[out.tcell[q.start]]
        if c.table >= 0:
            # Separate label/glyph cells are resolved by find_glyph in row order.
            return True
        return _standalone(out, q, True) or (q.end < c.last and bool(out.toks[q.end + 1].box))

    proposals: dict[int, dict[int, Occ]] = {}
    incomplete_table: dict[int, dict[int, Occ | None]] = {}
    for a, members in groups.items():
        candidate_heading = occ[a]
        if candidate_heading is None or any(len(word_keys(items[x].label)) > 4 for x in members):
            continue
        heading = candidate_heading
        hc = out.cells[out.tcell[heading.end]]
        others = [other for h in heads if h != a and (other := occ[h]) is not None]

        def local(q: Occ, mode: str, heading: Occ = heading, hc: Cell = hc, others: list[Occ] = others) -> bool:
            c = out.cells[out.tcell[q.start]]
            if q.start <= heading.end:
                return False
            if mode == "prose":
                return not any(heading.end < h.start <= q.end for h in others)
            if c.table != hc.table:
                return False
            if mode == "cell":
                return out.tcell[q.start] == out.tcell[heading.end] and not any(
                    heading.end < h.start <= q.end and out.tcell[h.start] == out.tcell[heading.end] for h in others
                )
            if mode == "column":
                return (
                    c.col == hc.col
                    and c.row >= hc.row
                    and not any(
                        heading.end < h.start <= q.end
                        and out.cells[out.tcell[h.start]].table == hc.table
                        and out.cells[out.tcell[h.start]].col == hc.col
                        for h in others
                    )
                )
            return (
                c.row == hc.row
                and c.col >= hc.col
                and not any(
                    heading.end < h.start <= q.end
                    and out.cells[out.tcell[h.start]].table == hc.table
                    and out.cells[out.tcell[h.start]].row == hc.row
                    for h in others
                )
            )

        for mode in ["prose"] if hc.table < 0 else ["cell", "column", "row"]:
            # A local option may contain intervening words or its own amount field.
            # Do not replace it with a cleaner-looking option elsewhere nearby.
            if any(
                current is not None
                and local(current, mode)
                and _starts_cell(out, current.start)
                and not marked(current)
                for current in (occ[x] for x in members)
            ):
                continue
            chosen = {}
            for x in members:
                candidates = [q for q in per_item[x] if q.q >= PASS2_Q and local(q, mode) and marked(q)]
                distinct: list[Occ] = []
                for q in sorted(candidates, key=lambda q: (-q.q, -(q.end - q.start))):
                    if not any(q.start <= p.end and p.start <= q.end for p in distinct):
                        distinct.append(q)
                if len(distinct) != 1:
                    break
                chosen[x] = distinct[0]
            if len(chosen) != len(members):
                continue
            # Three glyphs around two options do not establish leading versus
            # trailing ownership. Do not promote that local ambiguity to a repair.
            option_cells = {out.tcell[q.start] for q in chosen.values()}
            if len(option_cells) == 1:
                ci = next(iter(option_cells))
                lo = min(q.start for q in chosen.values())
                hi = max(q.end for q in chosen.values())
                # A doubled leading glyph can make one answer uncertain
                # while leaving its physical ownership clear.
                if (
                    mode == "cell"
                    and exact.get(a) == heading
                    and {items[x].label.lower() for x in members} == {"yes", "no"}
                    and hi == heading.end + 5
                    and lo in (hi - 2, hi - 3)
                    and all(out.toks[j].box for j in range(heading.end + 1, hi) if j != lo)
                    and not (hi < hc.last and out.toks[hi + 1].box)
                ):
                    proposals[a] = chosen
                    break
                if lo > out.cells[ci].first and out.toks[lo - 1].box:
                    lo -= 1
                if hi < out.cells[ci].last and out.toks[hi + 1].box:
                    hi += 1
                if sum(bool(out.toks[t].box) for t in range(lo, hi + 1)) != len(members):
                    continue
            # Require a distinct observed glyph for each option, with no answer-key
            # assistance. This also rejects a lone tick between No and Yes.
            trial = [
                None
                if y not in chosen
                and p is not None
                and any(p.start <= q.end and q.start <= p.end for q in chosen.values())
                else p
                for y, p in enumerate(occ)
            ]
            for x, q in chosen.items():
                trial[x] = q
            trial_used = [False] * len(out.toks)
            for assigned in trial:
                if assigned is not None:
                    trial_used[assigned.start : assigned.end + 1] = [True] * (assigned.end - assigned.start + 1)
            elements = _box_elements(out, trial, ref)
            glyphs = [
                find_glyph(out, q, elements, [False] * len(out.toks), trial_used, len(word_keys(items[x].label)))
                for x, q in chosen.items()
            ]
            observed = [g for g in glyphs if g >= 0]
            if len(set(observed)) != len(observed):
                continue
            if len(observed) != len(members):
                # Exact option-only lines immediately after a unique question
                # own their captions even when a mark is missing or conflicting.
                # Preserve the unknown state without displacing other answers.
                if mode not in ("prose", "column") or exact.get(a) != heading or hc.last != heading.end:
                    continue
                end = hc.last
                for row, (x, q) in enumerate(sorted(chosen.items(), key=lambda entry: entry[1].start), hc.row + 1):
                    ci = out.tcell[q.start]
                    c = out.cells[ci]
                    if c.first != end + 1 or c.table != hc.table or out.tcell[q.end] != ci:
                        break
                    if _cell_keys(out, ci) != word_keys(items[x].label) or (c.table >= 0 and c.row != row):
                        break
                    end = c.last
                else:
                    if end + 1 == len(out.toks) or not _only_glyphs(out, out.tcell[end + 1]):
                        proposals[a] = chosen
                        break
                continue
            proposals[a] = chosen
            break
        # In a table, deleting one binary response can shift all the
        # labels across columns. A surviving option must directly follow
        # the question or use an answer-only cell immediately beneath it.
        if hc.table < 0 or a in proposals or exact.get(a) != heading or len(members) != 2:
            continue
        if {items[x].label.lower() for x in members} != {"yes", "no"}:
            continue
        partial: dict[int, Occ | None] = {}
        for x in members:
            options = [q for q in per_item[x] if local(q, "row") or local(q, "column")]
            if not options:
                partial[x] = None
            elif len(options) == 1 and options[0].q >= 1:
                q = options[0]
                ci = out.tcell[q.start]
                c = out.cells[ci]
                if ci == out.tcell[heading.end] and q.start <= heading.end + 2:
                    if sum(bool(t.box) for t in out.toks[heading.end + 1 : c.last + 1]) <= 1:
                        partial[x] = q
                elif c.col == hc.col and c.row in (hc.row + 1, hc.row + 2):
                    if 1 <= c.last - c.first <= 2 and _cell_keys(out, ci) == word_keys(items[x].label):
                        partial[x] = q
        if len(partial) == len(members) and (
            None in partial.values() or not any(t.box for t in out.toks[heading.end + 1 : hc.last + 1])
        ):
            incomplete_table[a] = partial

    # Release a displaced pair only if every other question in the
    # table has its own complete, nonoverlapping local proposal.
    if len(incomplete_table) == 1 and len(proposals) + 1 == len(groups) == len(exact):
        partial = next(iter(incomplete_table.values()))
        occupied = {q.start for group in proposals.values() for q in group.values()}
        if (
            all(occ[a] == h for a, h in exact.items())
            and all(len(xs) == 2 and {items[x].label.lower() for x in xs} == {"yes", "no"} for xs in groups.values())
            and len({out.cells[out.tcell[h.end]].table for h in exact.values()}) == 1
            and len(occupied) == sum(map(len, proposals.values()))
            and any((p := occ[x]) and p.start in occupied for x in partial)
            and not any(q and q.start in occupied for q in partial.values())
        ):
            for x, option in partial.items():
                occ[x] = option

    # A missing option may have been attached to the next question.
    # Only a complete group below a unique prompt may displace a claim
    # from an earlier question with no local copy of that label.
    incomplete = {
        x: h
        for a, h in exact.items()
        if a not in proposals and h == occ[a] and out.cells[out.tcell[h.end]].table < 0
        for x in groups[a]
    }
    # Remove proposals whose target is owned by a field that will not move away.
    # Iterate because removing one group may block another. Never partially apply.
    while proposals:
        moved = {x: q for group in proposals.values() for x, q in group.items()}
        blocked = set()
        displaced = set()
        for a, group in proposals.items():
            for x, q in group.items():
                for y, original in enumerate(occ):
                    p = moved.get(y, original)
                    if y != x and p is not None and p.start <= q.end and q.start <= p.end:
                        earlier = incomplete.get(y)
                        later = exact.get(a)
                        if (
                            earlier
                            and later
                            and later == occ[a]
                            and earlier.end < later.start
                            and q.q >= 1
                            and (p.start, p.end) == (q.start, q.end)
                            and out.cells[out.tcell[q.start]].table < 0
                            and not any(earlier.end < opt.start < later.start for opt in per_item[y])
                        ):
                            displaced.add(y)
                        else:
                            blocked.add(a)
        if not blocked:
            for y in displaced:
                occ[y] = None
            for x, q in moved.items():
                occ[x] = q
            break
        for a in blocked:
            del proposals[a]
    used[:] = [False] * len(out.toks)
    for assigned in occ:
        if assigned is not None:
            used[assigned.start : assigned.end + 1] = [True] * (assigned.end - assigned.start + 1)


def _repair_sections(
    ref: Reference, out: Out, per_item: list[list[Occ]], occ: list[Occ | None], used: list[bool]
) -> None:
    """Captions repeated under different sections (Code under 12a, 12b …; Name under Applicant and
    Co-applicant) follow their section when the output moved it: a caption placed outside its section's
    output region is released, then takes an unused exact occurrence inside that region (else it keeps its
    old place when that is still free)."""
    items = ref.items
    heads = [x for x, it in enumerate(items) if it.kind == "anchor" and it.role == "section" and occ[x] is not None]
    starts = sorted(xo.start for x in heads if (xo := occ[x]) is not None)
    moves: list[tuple[int, int, int, Occ | None]] = []

    for a in heads:
        oa = occ[a]
        assert oa is not None
        lo = oa.end + 1
        hi = next((st for st in starts if st > oa.end), len(out.toks))
        for x in range(a + 1, len(items)):
            if items[x].kind == "anchor" and items[x].role == "section":
                break
            o = occ[x]
            if o is not None and lo <= o.start < hi:
                continue
            if not any(c.q >= PASS2_Q and lo <= c.start < hi for c in per_item[x]):
                continue
            moves.append((x, lo, hi, o))
            if o is not None:
                for y in range(o.start, o.end + 1):
                    used[y] = False
                occ[x] = None
    for x, lo, hi, old in moves:
        for c in per_item[x]:
            if c.q >= PASS2_Q and lo <= c.start < hi and not any(used[y] for y in range(c.start, c.end + 1)):
                occ[x] = c
                break
        if occ[x] is None and old is not None and not any(used[y] for y in range(old.start, old.end + 1)):
            occ[x] = old
        o = occ[x]
        if o is not None:
            for y in range(o.start, o.end + 1):
                used[y] = True


# ---------------------------------------------------------------------------
# Reading values
# ---------------------------------------------------------------------------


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


def _signed_span(text: str, start: int, end: int, *, markdown_line: bool = False) -> str:
    """Keep a numeric value's unary sign or accounting parentheses outside its word tokens."""
    if start < end and (text[start].isdigit() or _CURRENCY.match(text, start)):
        prefix = re.search(r"(?:[(+−-][ \t]*[$€£¥]?[ \t]*|[$€£¥][ \t]*[+−-][ \t]*)$", text[:start])
        if prefix is not None:
            lead = prefix.group()
            # A spaced dash after caption prose is a separator. After a colon or
            # at the start of a cell/line it can be a unary sign.
            before = text[: prefix.start()].rstrip(" \t")
            separated_dash = lead[0] == "-" and len(lead) > 1 and lead[1].isspace()
            list_marker = markdown_line and separated_dash and not before
            if (
                not list_marker
                and (prefix.start() == 0 or not text[prefix.start() - 1].isalnum())
                and (not separated_dash or not before or before[-1] in ":\n|")
            ):
                if lead.startswith("("):
                    close = re.match(r"[ \t]*\)", text[end:])
                    if close is not None:
                        start, end = prefix.start(), end + close.end()
                else:
                    start = prefix.start()
                    outer = re.search(r"[−-][ \t]*$", text[:start])
                    if outer and not (markdown_line and outer.start() == 0 and outer.group().startswith("- ")):
                        start = outer.start()
    return text[start:end]


def _span_text(out: Out, toks: Sequence[int]) -> str:
    if not toks:
        return ""
    parts: list[str] = []
    cur_cell = -1
    seg_start = 0
    seg_end = 0
    for t in toks:
        c = out.tcell[t]
        if c != cur_cell:
            if cur_cell >= 0:
                parts.append(
                    _signed_span(
                        out.cells[cur_cell].text, seg_start, seg_end, markdown_line=out.cells[cur_cell].table < 0
                    )
                )
            cur_cell, seg_start = c, out.toks[t].start
        seg_end = out.toks[t].end
    parts.append(
        _signed_span(out.cells[cur_cell].text, seg_start, seg_end, markdown_line=out.cells[cur_cell].table < 0)
    )
    return " / ".join(_strip(p) for p in parts)


def _run(out: Out, start: int, stop: list[bool], cell: int) -> list[int]:
    """Tokens from ``start`` in ``cell`` up to the first stop token."""
    run: list[int] = []
    k = start
    while k < len(out.toks) and out.tcell[k] == cell and not stop[k]:
        run.append(k)
        k += 1
    return run


def _skip_label_tail(out: Out, cell: int, after: int, run: list[int]) -> list[int]:
    """Drop a printed label tail before a colon (no digits, or bracketed) and a leading bracketed hint."""
    if not run:
        return run
    text = out.cells[cell].text
    nxt = run[-1] + 1
    seg = text[after : out.toks[nxt].start if nxt < len(out.toks) and out.tcell[nxt] == cell else len(text)]
    colon = seg.find(":")
    if colon > 0:
        cut = after + colon
        head = [t for t in run if out.toks[t].end <= cut]
        head_text = _strip(text[after:cut])
        # the tail may quote a number inside a worded hint ("(page 12)"); a blank marker may be all after the colon
        if (
            head
            # A caption enclosed as a whole ends at its closing bracket.
            # A later colon can belong to a multiline value ("Branch: …").
            and not (
                head_text.startswith(")")
                and text.lstrip("* ").startswith("(")
                and ")" not in text[:after]
                and not all(_date_unit(key) for key in word_keys(text[:after]))
            )
            and len(head) <= MAX_LABEL_TAIL
            and (len(head) < len(run) or _MARK_AFTER_COLON.match(text, cut + 1))
            and (
                not _digits(_HINT_PAREN.sub(" ", head_text))
                or _PAREN_ALL.match(head_text)
                or (len(head) < len(run) and _LINE_CODE.fullmatch(head_text))  # "32700: 797,141"
            )
        ):
            return [t for t in run if out.toks[t].start > cut]
    lead = text[after:]
    m = _LEAD_HINT.match(lead)
    if (
        m
        and (not _digits(m.group(1)) or (len(word_keys(m.group(1))) >= 3 and any(c.isalpha() for c in m.group(1))))
        and "signed" not in m.group(1).lower()
    ):
        cut = after + m.end()
        return [t for t in run if out.toks[t].start >= cut]
    return run


_SUPERSCRIPT_DIGITS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹")


def _footnote_defined(out: Out, cell: int, key: str) -> bool:
    """A later non-table line opens with ``key`` as a footnote number (``7 Where ...``, ``[^7]: ...``, or ``7`` alone
    above its text); a numbered item (``7.``, ``7)``) does not count."""
    for c in range(cell + 1, len(out.cells)):
        nc = out.cells[c]
        if nc.table >= 0 or nc.last < nc.first or out.toks[nc.first].key != key:
            continue
        t = out.toks[nc.first]
        if any(_is_word(ch) for ch in nc.text[: t.start]) or nc.text[t.end : t.end + 1] in (".", ")"):
            continue
        if nc.last > nc.first or _next_cell(out, c) >= 0:
            return True
    return False


def _drop_footnote_mark(out: Out, cell: int, run: list[int]) -> list[int]:
    """Drop a footnote number right after a caption (``estimate:<sup>7</sup>``, ``estimate:⁷``, ``sentence?8``):
    superscript or glued to the caption, and defined as a footnote further down the output."""
    if not run or run[0] == 0 or out.tcell[run[0] - 1] != cell:
        return run
    t = out.toks[run[0]]
    if not _isdigits(t.key) or len(t.key) > 3:
        return run
    text = out.cells[cell].text
    sup = all(ch in _SUPERSCRIPT_DIGITS for ch in text[t.start : t.end])
    glued = not _WS_RUN.search(text[out.toks[run[0] - 1].end : t.start])
    if (sup or glued) and _footnote_defined(out, cell, t.key):
        return run[1:]
    # spaced and ending the line: a footnote when a later line opens with the number and the caption's words
    if run != [out.cells[cell].last] or not _footnote_defined(out, cell, t.key):
        return run
    keys = [out.toks[x].key for x in range(out.cells[cell].first, run[0]) if not out.toks[x].box][-3:]
    for nc in out.cells[cell + 1 :]:
        if keys and nc.table < 0 and nc.last >= nc.first + len(keys) and out.toks[nc.first].key == t.key:
            body = [out.toks[x].key for x in range(nc.first + 1, nc.last + 1)]
            if any(body[i : i + len(keys)] == keys for i in range(min(8, len(body)))):
                return []
    return run


def _next_cell(out: Out, cell: int) -> int:
    """The next non-table line with tokens or a fill marker (-1 = none)."""
    c = cell + 1
    while c < len(out.cells):
        nc = out.cells[c]
        if nc.table >= 0:
            return -1
        if nc.last >= nc.first or nc.fill:
            return c
        c += 1
    return -1


def _spacer(c: Cell) -> bool:
    """An empty table cell that is no value slot of its own: no tokens, no fill line, not under a rowspan."""
    return c.last < c.first and not c.fill and not c.rowspanned


def _grid_cell(out: Out, table: int, row: int, col: int) -> int:
    grid = out.grids[table]
    if 0 <= row < len(grid) and 0 <= col < len(grid[row]):
        return grid[row][col]
    return -1


def _filled(out: Out, c: Cell) -> int:
    """How many cells after ``c`` in its table row hold any text."""
    return sum(1 for g in out.grids[c.table][c.row][c.col + 1 :] if g >= 0 and out.cells[g].last >= out.cells[g].first)


def _cell_tokens(out: Out, cell: int) -> list[int]:
    """Every word token of a cell the table grid gives to one reference item."""
    c = out.cells[cell]
    return [t for t in range(c.first, c.last + 1) if not out.toks[t].box]


_SUBFIELD_SEP = _rx(r"[/\-]")


def _split_subfields(out: Out, cell: int, toks: Sequence[int], n: int) -> list[list[int]] | None:
    """A cell the output wrote for ``n`` reference sub-fields sharing one table cell (``DD`` ``MM`` ``YY`` under
    one ``Date of birth`` column), split into one token list per sub-field, in order. Parts are separated by
    ``/`` or ``-`` (``A / D / 2``, ``/ 2 /`` keeps the blank DD and YY); without separators, each word is a part.
    None when the part count is not ``n``: the cell is then read whole."""
    text = out.cells[cell].text
    seps = [m.start() for m in _SUBFIELD_SEP.finditer(text)]
    if toks and len(seps) == n and seps[0] < out.toks[toks[0]].start:
        seps = seps[1:]  # a list bullet before the first part (- A - D - 2)
    if len(seps) == n - 1:
        parts: list[list[int]] = [[] for _ in range(n)]
        for t in toks:
            parts[sum(1 for s in seps if s < out.toks[t].start)].append(t)
        return parts
    if not seps and len(toks) == n:
        return [[t] for t in toks]
    return None


def _cell_run(out: Out, cell: int, stop: list[bool], ids_at: dict[int, str] | None = None) -> tuple[list[int], bool]:
    """A whole cell read as a value: (tokens up to the first stop, whether it starts with a stop). A printed id
    right before a caption belongs to it, so a cell holding only that id starts with a stop: in the caption's
    own cell (``2b Unrecap. Sec. 1250 gain``), or alone in the cell before it when it is that caption's printed
    id (``ids_at``: ``| 15 | Credits |``)."""
    c = out.cells[cell]
    if c.last < c.first:
        return [], False
    if stop[c.first]:
        return [], True
    run = _run(out, c.first, stop, cell)
    nxt = run[-1] + 1
    if nxt < len(out.toks) and stop[nxt] and _is_id_run(out, cell, run):
        if out.tcell[nxt] == cell:
            # A merged cell can hold a short amount, its printed cents
            # mask and the next numeric caption (| 413 | 7 ,– 414 |).
            gap = c.text[out.toks[run[-1]].end : out.toks[nxt].start]
            if (
                len(run) == 1
                and _isdigits(out.toks[run[0]].key)
                and _isdigits(out.toks[nxt].key)
                and re.fullmatch(r"\s*(?:,\s*[–—-]|[–—-]\s*,)\s*", gap)
            ):
                return run, False
            return [], True
        nc = out.cells[out.tcell[nxt]]
        alone = _strip(c.text) == c.text[out.toks[run[0]].start : out.toks[run[-1]].end]
        code = "".join(out.toks[t].key for t in run)
        own_id = ids_at is not None and ids_at.get(nxt) == code
        if alone and own_id and out.tcell[nxt] == cell + 1 and nc.table == c.table >= 0 and nc.row == c.row:
            return [], True
    return run, False


def _right_of_prose(
    out: Out,
    occ: Occ,
    run: list[int],
    stop: list[bool],
    owned: set[int],
    neighbours: tuple[bool, bool],
    ids_at: dict[int, str] | None,
) -> list[Reading]:
    """The next cell of the row as a further reading when the caption opens a table cell whose rest (``run``) is a
    printed instruction: ``| 4. Pension income - If you expect ... enter the lesser amount | 1,200 |``. The rest is
    prose when it has at least PROSE_CELL_WORDS tokens and at most PROSE_CELL_DIGITS of them hold digits (the
    instruction may quote amounts). An empty next cell reads as a blank field. Nothing is added when the next cell
    belongs to another reference item or the reference has a field right of this caption."""
    cell = out.tcell[occ.end]
    c = out.cells[cell]
    if c.table < 0 or neighbours[0] or len(run) < PROSE_CELL_WORDS:
        return []
    lead = [t for t in range(c.first, occ.start) if not out.toks[t].box]
    if len(lead) > 2 or not all(_LINE_NO.match(out.toks[t].key) for t in lead):
        return []
    if sum(1 for t in run if _digits(out.toks[t].key)) > PROSE_CELL_DIGITS * len(run):
        return []
    # empty slots right of the caption cell may be its colspan: the value is the next cell with words
    col = c.col + 1
    right = _grid_cell(out, c.table, c.row, col)
    # Unannotated prose can fill a whole merged cell. Distinguish
    # that fallback from a separate empty cell after the instruction.
    empty = False
    while right >= 0 and out.cells[right].last < out.cells[right].first and right not in owned:
        empty |= not out.cells[right].colspanned
        col += 1
        nxt = _grid_cell(out, c.table, c.row, col)
        if nxt < 0:
            return [Reading([], "", padding_only=not empty)]
        right = nxt
    if right < 0 or right in owned:
        return []
    toks, starts_stop = _cell_run(out, right, stop, ids_at)
    if starts_stop:
        return []
    return [Reading(toks, _span_text(out, toks))]


_SENTENCE_GAP = _rx(r"[.!?:][)\]\"'»*_]*(?:[ \t\n]|(?![\s\S]))")
PROSE_TAIL_TOKENS = 4  # a value after a printed instruction is at most this many tokens
_INSTRUCTION_DASH = _rx(r"[-–—]")


def _after_prose(out: Out, occ: Occ, run: list[int], stop: list[bool]) -> list[Reading]:
    """The value written after a printed instruction that follows a caption on its line, as on forms whose
    lines read ``4. Pension income – If you expect ... pension.`` with the amount at the right edge: the tail
    after the paragraph's last sentence when it is short (``... pension. 1,200``; none = a blank field), and the
    next line alone when the paragraph ends with the instruction and that line is short (``1,200``). The
    paragraph is the caption's line and the lines right under it (no blank line between, no other caption); the
    instruction starts on the caption's line after a dash, so a short value right after the caption is never
    skipped, and a sentence that only begins with the caption ("... expenses of more than $ 0.00 a year ...") is
    read as before.
    The instruction is prose as in ``_right_of_prose``: at least PROSE_CELL_WORDS tokens, at most
    PROSE_CELL_DIGITS of them with digits."""
    cell = out.tcell[occ.end]
    c = out.cells[cell]
    lead = [t for t in range(c.first, occ.start) if not out.toks[t].box]
    if c.table >= 0 or len(lead) > 2 or not all(_LINE_NO.match(out.toks[t].key) for t in lead):
        return []
    if len(run) <= PROSE_TAIL_TOKENS:  # a short value right after the caption is the value, whatever follows it
        return []
    head = run[0] - 1  # the caption's last token: the instruction is set off from it by a dash
    if head < c.first or not _INSTRUCTION_DASH.search(c.text[out.toks[head].end : out.toks[run[0]].start]):
        return []
    toks, last = list(run), cell
    while toks[-1] == out.cells[last].last and last + 1 < len(out.cells):
        nc = out.cells[last + 1]
        span = list(range(nc.first, nc.last + 1))
        if nc.table >= 0 or nc.fill or not span or any(stop[t] for t in span):
            break
        toks, last = toks + span, last + 1

    def gap_after(t: int) -> str:
        cl = out.cells[out.tcell[t]]
        stop_at = out.toks[t + 1].start if t + 1 <= cl.last else len(cl.text)
        return cl.text[out.toks[t].end : stop_at + 1]  # with the next token's first character

    cut = max((i + 1 for i, t in enumerate(toks) if _SENTENCE_GAP.search(gap_after(t))), default=0)
    prose, tail = toks[:cut], toks[cut:]
    if len(prose) < PROSE_CELL_WORDS or len(tail) > PROSE_TAIL_TOKENS:
        return []
    if sum(1 for t in prose if _digits(out.toks[t].key)) > PROSE_CELL_DIGITS * len(prose):
        return []
    nxt = _next_cell(out, last)
    if not tail and toks[-1] == out.cells[last].last and nxt >= 0 and not out.cells[nxt].fill:
        nc = out.cells[nxt]
        span = list(range(nc.first, nc.last + 1))
        if 0 < len(span) <= PROSE_TAIL_TOKENS and not any(stop[t] for t in span):
            return [Reading(span, _span_text(out, span))]  # the value line, never read as a blank field instead
    return [Reading(tail, _span_text(out, tail))]


# a printed box code or line number: 10400, 14, 4a, C, or a dotted id such as 1.3 or 2.10
_BOX_CODE = _rx(r"^(?:[0-9]{1,5}[a-z]?|[a-z]|[0-9]{1,2}(?:\.[0-9]{1,2}){1,2})(?![\s\S])", re.IGNORECASE)


def _is_prose(out: Out, run: Sequence[int]) -> bool:
    """A printed instruction: at least PROSE_CELL_WORDS tokens, at most PROSE_CELL_DIGITS of them with digits."""
    return len(run) >= PROSE_CELL_WORDS and sum(1 for t in run if _digits(out.toks[t].key)) <= PROSE_CELL_DIGITS * len(
        run
    )


def _is_id_run(out: Out, cell: int, run: list[int]) -> bool:
    """Whether ``run`` is one printed id: a line number (``15``, ``4a``) or a dotted id (``1.3``)."""
    if len(run) == 1:
        return bool(_LINE_NO.match(out.toks[run[0]].key))
    text = out.cells[cell].text[out.toks[run[0]].start : out.toks[run[-1]].end]
    return len(run) <= 3 and "." in text and bool(_BOX_CODE.match(text))


def _code_cell(out: Out, cell: int) -> bool:
    """Whether a table cell holds only printed codes: one or two of ``10400``, ``14``, ``18.``, ``C``, ``1.3``."""
    c = out.cells[cell]
    parts = _strip(c.text).split()
    return c.last >= c.first and 1 <= len(parts) <= 2 and all(_BOX_CODE.match(p.removesuffix(".")) for p in parts)


def _code_column(
    out: Out, table: int, cell: int, stop: list[bool], ids: set[str], values: frozenset[str] = frozenset()
) -> str:
    """How a column of printed codes sits in an output table: "" (not one), "boundary" (it opens another
    form column: a caption starts a cell right of it) or "skip" (the codes precede their row's value).
    A code column has at least 3 code cells, and one of its codes is a printed id of the reference, or its
    codes are line numbers of 4-5 digits rising down the column (30000, 30100, 30300) and no field's value
    (``values``)."""
    grid = out.grids[table]
    col = out.cells[cell].col
    codes = sorted({r[col] for r in grid if col < len(r) and r[col] >= 0 and _code_cell(out, r[col])})
    keys = ["".join(out.toks[t].key for t in range(out.cells[k].first, out.cells[k].last + 1)) for k in codes]
    # Adjacent copies of one row may repeat its code. Check the
    # sequence once for other rows, keeping the duplicate ambiguous.
    ordered = keys
    if col and len(keys) >= 4 and len(set(keys)) == len(keys) - 1:
        for i, (left, right) in enumerate(zip(codes, codes[1:], strict=False)):
            if cell in (left, right) or keys[i] != keys[i + 1]:
                continue
            row = out.cells[left].row
            if row + 1 != out.cells[right].row:
                continue
            spans = [r[:col] for r in grid[row : row + 2]]
            if any(-1 in span for span in spans):
                continue
            a, b = ([out.cells[k].text.strip() for k in span] for span in spans)
            if a == b and any(ch.isalpha() for part in a for ch in part):
                ordered = keys[:i] + keys[i + 1 :]
    rising = all(re.fullmatch("[0-9]{4,5}", k) for k in ordered) and all(
        int(a) < int(b) for a, b in zip(ordered, ordered[1:], strict=False)
    )
    # or each code repeats the line number that opens its row ("18. Other credits" | "18." | value)
    repeats = all(
        k == _row_line_id(out, out.cells[x]) and out.cells[x].first != _row_first_tok(out, out.cells[x])
        for k, x in zip(keys, codes, strict=True)
    )
    if len(codes) < 3 or not (set(keys) & ids or ((rising or repeats) and not set(keys) & values)):
        return ""
    for r in range(len(grid)):
        nxt = _grid_cell(out, table, r, col + 1)
        if nxt >= 0 and out.cells[nxt].last >= out.cells[nxt].first:
            first = out.cells[nxt].first
            if stop[first] and not out.toks[first].box:
                return "boundary"
    return "skip"


def _row_first_tok(out: Out, c: Cell) -> int:
    """The first token of the table row of cell ``c`` (-1: an empty row)."""
    for x in out.grids[c.table][c.row]:
        if out.cells[x].last >= out.cells[x].first:
            return out.cells[x].first
    return -1


def _row_line_id(out: Out, c: Cell) -> str:
    """The printed line number that opens the table row of cell ``c`` ("15", "1b"), or ""."""
    t = _row_first_tok(out, c)
    return out.toks[t].key if t >= 0 and _LINE_NO.match(out.toks[t].key) else ""


def _header_row(out: Out, c: Cell, stop: list[bool]) -> bool:
    """Whether the table row of cell ``c`` is a header row: at least two of its cells, and more than half of
    those with words, open with a located caption."""
    filled = [x for x in out.grids[c.table][c.row] if out.cells[x].last >= out.cells[x].first]
    caps = sum(1 for x in filled if stop[out.cells[x].first] and not out.toks[out.cells[x].first].box)
    return caps >= 2 and 2 * caps > len(filled)


# a currency or percent sign or a fill line after a caption in its table cell: that cell is the value slot
_SLOT_MARK = _rx(r"[$€£¥%]|_{3,}|\.{4,}")
_BLANK_MARK = _rx(r"\[[ \t]*_{2,}[ \t]*\]|_{3,}|\.{4,}")
_CENTURY_SLOT = _rx(r"[ \t*_:]*(?:\[[ \t]*_{2,}[ \t]*\]|_{3,})[ \t]*,[ \t]*(?:19|20)(?:\[[ \t]*_{2,}[ \t]*\]|_{2,})")
_CODE_BLANK = _rx(r"[ \t*]*:[ \t*]*(?:\[[ \t]*_{2,}[ \t]*\]|_{3,})")  # "F22: [___]": a code labels the blank
_DIGIT = _rx(r"[0-9\uff10-\uff19]")
_HINT_PAREN = _rx(r"\([^()]*[A-Za-z][^()]*\)?")  # a worded hint, its ")" possibly past the reading: (5 digits
_LINE_CODE = _rx(r"[*_ \t]*[0-9]{4,5}[*_ \t]*")  # a printed 4-5 digit line code
_TEMPLATE_YEAR = _rx(r"[ \t*/]*(?:19|20)[0-9]{2}[ \t*]*")
_MARK_AFTER_COLON = _rx(r"[ \t*]*(?:\[[ \t]*_{2,}[ \t]*\]|_{3,})")
# a printed cross-reference after a blank marker: "See clause 22", "(page 12)", "Go to C7"
_XREF = _rx(
    r"\b(?:see|go[ \t]+to|page|clause|item|note|section|line|part|question)s?\.?[ \t*]*[A-Za-z]?[0-9]+", re.IGNORECASE
)
# a caption printed in brackets right after its blank marker: "[___] (Name of Principal)"
_MARK_BEFORE_PAREN = _rx(r"(?:\[[ \t]*_{2,}[ \t]*\]|_{3,})[ \t*]*\($")


def _unsigned_instruction(ref: Reference, it: Item, out: Out, o: Occ, stop: list[bool]) -> bool:
    """A printed instruction after a parenthesized label can precede a blank signature."""
    if not it.label.startswith("(") or not it.label.endswith(")") or not ref.page_text:
        return False
    ci = out.tcell[o.end]
    c = out.cells[ci]
    if c.table >= 0 or o.start != c.first:
        return False
    tail = c.text[out.toks[o.end].end :]
    note = re.fullmatch(r"\)\s+([^:\[\]]{1,60}):\**\s*(?:\[signature:\s*_{2,}\]|\[_{2,}\]|_{3,})?\s*", tail, re.I)
    if not note or not (words := word_keys(note[1])) or len(words) > MAX_LABEL_TAIL:
        return False
    j = _next_cell(out, ci)
    if j >= 0 and out.cells[j].last >= out.cells[j].first and not stop[out.cells[j].first]:
        return False
    # The PDF text may interleave a single letter from a vertical margin
    # between the caption and its continuation on the next printed line.
    paper, title = word_keys(ref.page_text), word_keys(it.label)
    for start in range(len(paper) - len(title) + 1):
        end = start + len(title)
        if paper[start:end] == title and end < len(paper):
            if paper[end : end + len(words)] == words or (
                len(paper[end]) == 1 and paper[end + 1 : end + 1 + len(words)] == words
            ):
                return True
    return False


def _boxed_row_answer(out: Out, ci: int, o: Occ, stop: list[bool]) -> Reading | None:
    """Recover a run of code boxes read after all the column captions."""
    c = out.cells[ci]
    if ci + 1 >= len(out.cells) or out.cells[ci + 1].table >= 0:
        return None
    *heads, values = c.text.split(":")
    if len(heads) < 3 or not values.strip() or not all(word_keys(h) for h in heads):
        return None
    # Require the same captions on the next printed row. Superscripts
    # may have inserted spaces in a unit such as m².
    *other, trailing = out.cells[ci + 1].text.split(":")
    if trailing.strip() or ["".join(word_keys(x)) for x in heads] != ["".join(word_keys(x)) for x in other]:
        return None
    # Runs of individually boxed letters and digits alternate. A separate
    # whole number can follow the last run. Keep every observed character.
    groups: list[list[str]] = []
    for token in values.split():
        if not token.isascii() or not token.isalnum():
            return None
        if groups and len(token) == len(groups[-1][-1]) == 1 and token.isdigit() == groups[-1][-1].isdigit():
            groups[-1].append(token)
        else:
            groups.append([token])
    if len(groups) != len(heads) or any(len(g) < 2 for g in groups[:-1]):
        return None
    if len(groups[-1]) == 1 and not groups[-1][0].isdigit():
        return None
    # Match the caption and its group by position without changing the
    # cell structure for unscored columns or the next blank row.
    start = c.last + 1 - sum(map(len, groups))
    left = c.first
    for head, group in zip(heads, groups, strict=True):
        right = left + len(word_keys(head))
        if o.start == left and o.end + 1 == right:
            ids = list(range(start, start + len(group)))
            if start < right or any(stop[t] for t in ids):
                return None
            return Reading(ids, "".join(group))
        left = right
        start += len(group)
    return None


def _segmented_answer(it: Item, out: Out, o: Occ, stop: list[bool], owned: set[int]) -> Reading | None:
    """Read text split into character boxes, a split email or a grouped identifier."""
    ci = out.tcell[o.end]
    c = out.cells[ci]
    if it.table >= 0 or it.kind != "text":
        return None
    if c.table < 0 and c.text.count(":") >= 3:
        if rd := _boxed_row_answer(out, ci, o, stop):
            return rd
    if o.start != c.first:
        return None
    # In a record like "Prefix: | A | B | Number: | 0 | 1", the next
    # caption or row end bounds a run of individual character boxes.
    if c.table >= 0 and o.end == c.last and c.text.rstrip().endswith(":") and " — " in it.label:
        record = out.grids[c.table][c.row]
        heads = [
            j
            for j, idx in enumerate(record)
            if idx >= 0
            and out.cells[idx].text.rstrip().endswith(":")
            and out.cells[idx].first <= out.cells[idx].last
            and stop[out.cells[idx].first]
        ]
        if (
            len(heads) >= 2
            and c.col in heads
            and not _merged_cell(out, ci)
            and _cell_keys(out, ci) == word_keys(it.label.rsplit(" — ", 1)[1])
        ):
            end = next((j for j in heads if j > c.col), len(record))
            run = record[c.col + 1 : end]
            if len(run) >= 2 and all(j >= 0 and j not in owned and not _merged_cell(out, j) for j in run):
                pieces = [out.cells[j].text.strip() for j in run]
                tokens = [t for j in run for t in _cell_tokens(out, j)]
                if (
                    tokens
                    and not any(stop[t] for t in tokens)
                    and all(re.fullmatch(r"[a-zA-Z0-9]", piece) or (not piece and not it.value) for piece in pieces)
                ):
                    return Reading(tokens, "".join(pieces))
    if not it.value:
        return None
    if o.end != c.last:
        # A boxed identifier may be a list whose continuation items
        # contain only a colon and one digit. Require the complete run.
        if (
            c.table >= 0
            or o.end + 1 != c.last
            or not re.fullmatch(r"\d{10,32}", it.value)
            or not re.match(r"\s*[-*+]\s+", c.text)
            or not re.fullmatch(r"[\]*\s]*:\s*\d\s*", c.text[out.toks[o.end].end :])
            or _cell_keys(out, ci)[:-1] != word_keys(it.label)
        ):
            return None
        digits = [c.last]
        for j in range(ci + 1, min(len(out.cells), ci + len(it.value) + 1)):
            row = out.cells[j]
            if row.table >= 0 or not re.fullmatch(r"\s*[-*+]\s+:\s*\d\s*", row.text):
                break
            digits.append(row.first)
        if len(digits) != len(it.value) or any(stop[t] or out.tcell[t] in owned for t in digits):
            return None
        return Reading(digits, "".join(out.toks[t].key for t in digits))
    email = "@" in it.value
    if not email and (c.table < 0 or not re.fullmatch(r"(?:[A-Za-z]{1,4})?\d{10,}", it.value)):
        return None
    if _cell_keys(out, ci) != word_keys(it.label) or _BLANK_MARK.search(c.text):
        return None
    if c.table >= 0:
        grid = out.grids[c.table]
        cells = _logical_cells(out, c)
        # A lone header can span the row immediately above the address.
        if email and not c.col and c.row + 1 < len(grid) and not any(out.cells[i].text.strip() for i in cells):
            cells = [i for i in grid[c.row + 1] if i >= 0 and not out.cells[i].colspanned]
    else:
        cells = []
        # Preserve a line containing only the printed @, which has no word tokens.
        for i in range(ci + 1, min(len(out.cells), ci + 9)):
            if out.cells[i].table >= 0:
                break
            if out.cells[i].text.strip():
                cells.append(i)
                if len(cells) == 4:
                    break
    if len(cells) < 2:
        return None
    first, second = (out.cells[i].text.strip() for i in cells[:2])
    if email:
        n = 3 if second == "@" else 2
        if n > len(cells) or not second.startswith("@") or (c.table >= 0 and len(cells) != n):
            return None
        if len(cells) > n and "@" in out.cells[cells[n]].text:
            return None
        answer = "".join(out.cells[i].text.strip() for i in cells[:n])
        if not re.fullmatch(r"[\w.+-]+@\s*[\w-]+(?:\.[\w-]+)+", answer):
            return None
    elif len(cells) == len(it.value) and all(re.fullmatch(r"[A-Za-z0-9]", out.cells[i].text.strip()) for i in cells):
        n = len(cells)
        answer = "".join(out.cells[i].text.strip() for i in cells)
    else:
        if it.value[0].isalpha():
            return None
        # Keep a complete number intact when the next column is an unrelated amount.
        if not re.fullmatch(r"\d(?:\s+\d){7,31}", first) or not re.fullmatch(r"\d(?:\s*\d){0,2}", second):
            return None
        if len(first.split()) >= len(it.value):
            return None
        tail = next((out.cells[i] for i in cells[2:] if out.cells[i].text.strip()), None)
        if tail is not None and not (tail.first <= tail.last and stop[tail.first]):
            return None
        n = 2
        answer = first + " " + second
    tokens = [t for i in cells[:n] for t in _cell_tokens(out, i)]
    if any(i in owned for i in cells[:n]) or any(stop[t] for t in tokens):
        return None
    return Reading(tokens, answer)


def read_slot(
    out: Out,
    occ: Occ,
    stop: list[bool],
    owned: set[int] | None = None,
    neighbours: tuple[bool, bool] = (False, False),
    ids_at: dict[int, str] | None = None,
    marker_slot: bool = True,
    values: frozenset[str] = frozenset(),
    line_id: bool | None = None,
    weak_cell: bool = False,
) -> list[Reading]:
    """Candidate readings of the value that belongs to the caption at ``occ`` (``owned``: output cells the
    table grid gives to other reference items, never read as this caption's neighbour; ``neighbours``: the
    reference itself has another field right of / below this caption's cell; ``ids_at``: printed id of the
    caption located at a token, which is not part of the value before it: ``Name: Ana  **b Date**: ...``)."""
    args = (out, occ, stop, owned, neighbours, ids_at, marker_slot, values)
    owned = owned or set()
    cell = out.tcell[occ.end]
    c = out.cells[cell]
    after = out.toks[occ.end].end
    inner = c.text[out.toks[occ.start].start : out.toks[occ.end].start] if out.tcell[occ.start] == cell else ""
    before = out.cells[out.tcell[occ.start]].text[: out.toks[occ.start].start]
    if marker_slot and (_MARK_BEFORE_PAREN.search(before) or _BLANK_MARK.search(inner)):
        # "[___] (Name of Principal) Corporate (Seal)", "Hourly $ [___] per hour 40 hours per week": a marker
        # before the bracketed caption or between the caption's words may be its slot
        return [Reading([], ""), *read_slot(out, occ, stop, owned, neighbours, ids_at, False, values)]
    run = _run(out, occ.end + 1, stop, cell)
    run = _skip_label_tail(out, cell, after, run)
    run = _drop_footnote_mark(out, cell, run)
    below = _grid_cell(out, c.table, c.row + 1, c.col) if c.table >= 0 else -1
    below_keys = _cell_keys(out, below) if below >= 0 else []
    right = _grid_cell(out, c.table, c.row, c.col + 1) if c.table >= 0 else -1
    blank_beside = right >= 0 and bool(_BLANK_MARK.search(out.cells[right].text))
    own_format = bool(run) or bool(below_keys and all(k in HINT_WORDS for k in below_keys))
    if (
        c.table >= 0
        and own_format
        and not blank_beside
        and _header_row(out, c, stop)
        and (not run or all(out.toks[t].key in HINT_WORDS for t in run))
    ):
        # Header continuations contain format hints or other located captions.
        # Keep the first data row even when blank; later rows belong to other
        # people. A date band may own three separately emitted numeric cells.
        row = c.row + 1
        has_format = bool(run)
        width = 1
        while (right := _grid_cell(out, c.table, c.row, c.col + width)) >= 0 and out.cells[right].colspanned:
            width += 1
        while row < len(out.grids[c.table]):
            under = _grid_cell(out, c.table, row, c.col)
            under_keys = _cell_keys(out, under) if under >= 0 else []
            if under_keys and not (all(k in HINT_WORDS for k in under_keys) or under_keys == ["m", "f", "x"]):
                break  # Another field caption or an entered answer ends this column's header.
            cells = [ci for ci in out.grids[c.table][row] if ci >= 0]
            populated = [_cell_tokens(out, ci) for ci in cells if out.cells[ci].last >= out.cells[ci].first]
            format_hints = [
                bool(ts)
                and (all(out.toks[t].key in HINT_WORDS for t in ts) or [out.toks[t].key for t in ts] == ["m", "f", "x"])
                for ts in populated
            ]
            continuation = bool(populated) and all(
                hint or all(stop[t] for t in ts) for hint, ts in zip(format_hints, populated, strict=True)
            )
            continuation = continuation and any(format_hints)
            if not continuation and not (not populated and any(out.cells[ci].rowspanned for ci in cells)):
                break
            has_format = has_format or continuation
            row += 1
        if has_format and (row > c.row + 1 or [out.toks[t].key for t in run] == ["day", "month", "year"]):
            targets = [_grid_cell(out, c.table, row, c.col + j) for j in range(width)]
            if all(ci >= 0 and ci not in owned for ci in targets) and not neighbours[1]:
                first_tokens = _cell_run(out, targets[0], stop)[0]
                tokens = (
                    first_tokens
                    if _date_parts([out.toks[t].key for t in first_tokens])
                    else [t for ci in targets for t in _cell_run(out, ci, stop)[0]]
                )
                return [Reading(tokens, _span_text(out, tokens))]
    if re.fullmatch(r"[ :\t]*[0-9]{1,2}[ \t]*\[_{2,}\][ \t]*[0-9]{1,2}[ \t]*\[_{2,}\](?:[ \t]*,00)?", c.text[after:]):
        return [Reading([], "", after_blank=True)]
    if run and ids_at and out.toks[run[-1]].key == ids_at.get(run[-1] + 1):
        run = run[:-1]
    if (
        len(run) == 1
        and run[0] == c.last
        and c.table >= 0
        and line_id is not False
        and out.toks[run[0]].key == _row_line_id(out, c)
    ):
        # "15 Other deductions 15": the row's line number printed again after its label, or a value equal to it
        if line_id is None:
            return [*read_slot(*args, line_id=False), *read_slot(*args, line_id=True)]
        run = []
    if (
        0 < len(run) <= 2
        and run[-1] + 1 < len(stop)
        and stop[run[-1] + 1]
        and out.tcell[run[-1] + 1] == cell
        and all(_LINE_NO.match(out.toks[t].key) for t in run)
        and _BLANK_MARK.search(gap := c.text[after : out.toks[run[0]].start])
        and gap.rstrip().endswith("*")
    ):
        # "Date: [___]  **1 Signature:**": the next caption's printed number, in that caption's emphasis
        return [Reading([], "")]
    if run:
        # "ID No: [___] /OR": the field is blank and the run past the marker is printed text (minor, not invented)
        gap, raw = c.text[after : out.toks[run[0]].start], c.text[out.toks[run[0]].start : out.toks[run[-1]].end]
        if (
            _BLANK_MARK.search(gap)
            and _LINE_NO.fullmatch(out.toks[occ.end].key)
            and _LINE_NO.fullmatch(out.toks[run[0]].key)
            and re.match(r"[ \t]*\[_{2,}\]", c.text[out.toks[run[0]].end :])
        ):
            return [Reading([], "", after_blank=True)]
        # the printed century of a date's year slot ("[___], 20[___]") is form text, like a hint
        century = _CENTURY_SLOT.match(c.text[after:]) is not None
        if century and len(run) == 1:
            # the century alone: the year slot is blank, unless the very next line is its two digits alone
            nxt = _next_cell(out, cell) if c.table < 0 and run[-1] == c.last else -1
            n = out.cells[nxt] if nxt >= 0 else None
            if (
                n is None
                or n.table >= 0
                or n.line != c.line + 1
                or n.first != n.last
                or stop[n.first]
                or len(out.toks[n.first].key) != 2
            ):
                return [Reading([], "")]
            return [Reading([], ""), Reading([*run, n.first], _span_text(out, [*run, n.first]))]
        scrub = _XREF.sub(" ", _HINT_PAREN.sub(" ", gap[-1:] + (raw[2:] if century else raw)))
        # a printed year after the blanks of a date template ("[___] / [___] /2025") also counts as printed text
        year = _TEMPLATE_YEAR.fullmatch(gap[-1:] + raw) is not None and "/" in gap + raw
        after_blank = bool(_BLANK_MARK.search(gap)) and (not _DIGIT.search(scrub) or _is_prose(out, run) or year)
        cands = [Reading(run, _span_text(out, run), after_blank=after_blank)]
        # a printed box code before a blank marker ("F22: [___] m²", "Casilla RP: [___]"): the marker is the slot
        for i, t in enumerate(run[:2]):
            nxt = out.toks[t + 1].start if t + 1 <= c.last else len(c.text)
            if _CODE_BLANK.match(c.text[out.toks[t].end : nxt]):
                cands.append(Reading(run[i + 1 :], _span_text(out, run[i + 1 :]), after_blank=True))
                break
        cands += _right_of_prose(out, occ, run, stop, owned, neighbours, ids_at)
        cands += _after_prose(out, occ, run, stop)
        if c.table < 0 and run[-1] == c.last:
            cands += _following_lines(out, cell, run, stop)
            if _is_prose(out, run) or (len(run) >= PROSE_WORDS and not any(_digits(out.toks[t].key) for t in run)):
                cands += _block_lines(out, cell, stop, tails=True)  # "... remplies :" / - ... / "**Montant:** 229,721"
        return cands
    k = occ.end + 1
    if k <= c.last and stop[k]:
        return [Reading([], "")]
    # the caption opens its cell (boxes and up to two printed ids such as "12a" may precede it)
    # also another located caption ("Prov. Postal Code") or a dotted section number ("7.1.1.")
    lead = [t for t in range(c.first, occ.start) if not out.toks[t].box and not stop[t]]
    merged = any(stop[t] and not out.toks[t].box for t in range(c.first, occ.start))
    caption_cell = (len(lead) <= 2 and all(_LINE_NO.match(out.toks[t].key) for t in lead)) or _is_id_run(
        out, cell, lead
    )
    if c.table >= 0 and not weak_cell and ((caption_cell and merged) or (not caption_cell and occ.end == c.last)):
        # "Qualifying expenses 500 x 50% =" | 15 | 250: a caption ending a cell of other text, or one of several
        # captions sharing a cell ("Prov. Postal Code"), may head the value beside or below; only a match counts
        alt = read_slot(*args, line_id=line_id, weak_cell=True)
        return [Reading([], ""), *(Reading(r.toks, r.text, weak=True) for r in alt if r.toks)]
    if c.table >= 0 and not caption_cell and not weak_cell:
        return [Reading([], "")]  # a caption inside a cell with other content: its value is in that cell
    if c.table >= 0:
        right = _grid_cell(out, c.table, c.row, c.col + 1)
        # a caption spanning several columns: its value is in the cell past the span, a weaker claim
        spanned = right >= 0 and out.cells[right].colspanned
        while right >= 0 and out.cells[right].colspanned:
            right = _grid_cell(out, c.table, c.row, out.cells[right].col + 1)
        if right in owned or neighbours[0]:
            return [Reading([], "")]
        below = _grid_cell(out, c.table, c.row + 1, c.col)
        if below >= 0 and out.cells[below].rowspanned and _header_row(out, c, stop):
            # a caption spanning header rows heads its column: its value is the first cell under the span
            r = c.row + 1
            while below >= 0 and out.cells[below].rowspanned:
                r += 1
                below = _grid_cell(out, c.table, r, c.col)
            btoks = _cell_run(out, below, stop)[0] if below >= 0 and below not in owned and not neighbours[1] else []
            return [Reading(btoks, _span_text(out, btoks))]
        # "1b Qualified dividends $" | "Form 1099-DIV": the slot is in the caption's cell, the neighbour is optional
        slot_here = bool(_SLOT_MARK.search(c.text[after:]))
        if right >= 0:
            toks, starts_stop = _cell_run(out, right, stop, ids_at)
            rcol = out.cells[right].col
            code_col = _code_column(out, c.table, right, stop, set((ids_at or {}).values()), values) if toks else ""
            if code_col == "boundary" and _code_cell(out, right):
                toks, starts_stop = [], True  # the code opens another form column: the value is below
            elif code_col == "skip" and _code_cell(out, right):
                # the code is printed before the value box (| caption | 10400 | 100,379 | 2 |): read past it and
                # past empty spacer cells (| 30400 | + | 62,386.90 |)
                after_code = _grid_cell(out, c.table, c.row, rcol + 1)
                while after_code >= 0 and _spacer(out.cells[after_code]) and after_code not in owned:
                    after_code = _grid_cell(out, c.table, c.row, out.cells[after_code].col + 1)
                toks = _cell_run(out, after_code, stop, ids_at)[0] if after_code >= 0 else []
                return [Reading(toks, _span_text(out, toks), weak=slot_here)]
            if toks:
                cands = [Reading(toks, _span_text(out, toks), weak=slot_here or spanned)]
                below = _grid_cell(out, c.table, c.row + 1, c.col)
                if spanned and below >= 0 and below not in owned and not neighbours[1]:
                    btoks, _ = _cell_run(out, below, stop)
                    if btoks:
                        cands.append(Reading(btoks, _span_text(out, btoks), weak=True))  # value under the span
                return cands
            if not starts_stop and out.cells[right].last < out.cells[right].first:
                below = _grid_cell(out, c.table, c.row + 1, c.col)
                cands = [Reading([], "")]
                # empty spacer cells (no text, no fill line, no rowspan from above): the value may be in the
                # first cell of the row past them that holds anything
                far = right
                while far >= 0 and far not in owned and _spacer(out.cells[far]):
                    far = _grid_cell(out, c.table, c.row, out.cells[far].col + 1)
                if far >= 0 and far != right and far not in owned:
                    ftoks, _ = _cell_run(out, far, stop, ids_at)
                    if ftoks:
                        cands.append(Reading(ftoks, _span_text(out, ftoks), weak=True))
                if below >= 0:
                    btoks, _ = _cell_run(out, below, stop)
                    if btoks:
                        cands.append(Reading(btoks, _span_text(out, btoks), weak=True))
                return cands
        below = _grid_cell(out, c.table, c.row + 1, c.col)
        if below >= 0 and below not in owned and not neighbours[1]:
            btoks, _ = _cell_run(out, below, stop)
            if btoks:
                # a header-row caption owns the cell below; deeper in a layout table it may be printed text, and
                # under a caption spanning to the row end it may be the value written above the next caption
                return [Reading(btoks, _span_text(out, btoks), weak=c.row > 0 or spanned)]
        return [Reading([], "")]
    nxt = _next_cell(out, cell)
    cands = [Reading([], "")]
    span = range(out.cells[nxt].first, out.cells[nxt].last + 1) if nxt >= 0 else range(0)
    if len(span) >= PROSE_WORDS and not any(_digits(out.toks[t].key) or stop[t] for t in span):
        # the next line is a printed instruction ("Insert the day the rent was last increased"): read past it
        cands += _block_lines(out, nxt, stop, tails=False)
    if nxt >= 0 and not out.cells[nxt].fill:
        toks, _ = _cell_run(out, nxt, stop)
        if toks:
            cands.append(Reading(toks, _span_text(out, toks), weak=True))
            if toks[-1] == out.cells[nxt].last:
                more = _following_lines(out, nxt, toks, stop, 0)  # the rest of the value's paragraph
                cands += [Reading(r.toks, r.text, weak=True, lines=r.lines) for r in more]
    return cands


BLOCK_LINES = 6  # lines past a caption searched for its value written after an instruction or list


_LABEL_COLON = _rx(r":(?=[ \t*_]|$)|(?<![\d\s]):(?=\S)")  # a label's colon (Amount:2,721), not a time's (08:30)


def _block_lines(out: Out, cell: int, stop: list[bool], tails: bool) -> list[Reading]:
    """Readings taken only when they match exactly (``exact``) in the lines after line ``cell``, up to the next
    located caption or box: each whole line, or (``tails``) the text after a line's last label colon
    (``... ligne 9 si ... **Montant:** 229,721``). A short line without digits (possibly a caption the scorer did
    not locate) is read, then ends the scan."""
    cands: list[Reading] = []
    for _ in range(BLOCK_LINES):
        previous, cell = cell, _next_cell(out, cell)
        if cell < 0 or out.cells[cell].fill:
            break
        nc = out.cells[cell]
        span = list(range(nc.first, nc.last + 1))
        if any(stop[t] for t in span):
            break
        # A standalone currency sign anchors the first amount after printed
        # instructions. Stop there so a later matching amount cannot rescue it.
        currency_slot = any(re.fullmatch(r"[ \t*_]*[$€£¥][ \t*_]*", cc.text) for cc in out.cells[previous + 1 : cell])
        currency_slot = currency_slot or bool(re.match(r"[ \t*_]*[$€£¥]", nc.text))
        if currency_slot and _amount(nc.text) is not None:
            cands.append(Reading(span, _span_text(out, span), exact=True))
            break
        colon = max((m.start() for m in _LABEL_COLON.finditer(nc.text)), default=-1)
        tail = [t for t in span if out.toks[t].start > colon] if tails else span
        if tail and (not tails or (colon >= 0 and len(tail) < len(span))):
            cands.append(Reading(tail, _span_text(out, tail), exact=True))
        if len(span) < PROSE_WORDS and not any(_digits(out.toks[t].key) for t in span):
            break
    return cands


def _value_lines(value: str | None) -> int:
    """Lines the reference writes a value on (a blank value: one)."""
    return max(1, sum(1 for line in (value or "").split("\n") if _strip(line)))


def _paragraph_amounts(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Recover amounts embedded in printed prose, or moved below paired paragraphs."""
    if ref.source != "tree" or not ref.exhaustive or not ref.page_text:
        return {}
    money = re.compile(r"([$£€¥])\s*\d[\d,]*\.\d{2}(?![\d.])")
    if not money.search(ref.page_text):
        return {}

    def plain(text: str) -> str:
        return " ".join(text.replace("**", "").replace("’", "'").casefold().split())

    paper = plain(ref.page_text)
    layout = " " + money.sub(r"\1#", paper) + " "
    fields = {
        x: plain(it.label)
        for x, it in enumerate(ref.items)
        if it.kind == "text" and not it.ctx and it.table < 0 and not it.location and len(it.label.split()) >= 8
    }
    cells = [c for c in out.cells if c.text.strip()]
    words = [plain(c.text) for c in cells]
    text = " ".join(words)
    result: dict[int, Reading | None] = {}
    for printed in money.finditer(paper):
        before, after = paper[: printed.start()].rstrip(), paper[printed.end() :].lstrip()
        names = [x for x, label in fields.items() if before.endswith(" " + label) or before == label]
        if len(names) != 1:
            continue
        x = names[0]
        label = fields[x]
        symbol = printed[1]
        # Verify the printed continuation while masking only the amounts.
        # Several sentences may share one line, each with its own amount.
        for j, (cell, line) in enumerate(zip(cells, words, strict=True)):
            if cell.table >= 0 or label + " " + symbol not in line:
                continue
            prefix, _, suffix = line.partition(label)
            if prefix and not prefix.endswith((". ", ": ")):
                continue
            for m in money.finditer(cell.text):
                if not plain(cell.text[: m.start()]).endswith(label) or not plain(cell.text[m.end() :]):
                    continue
                result[x] = None
                if (
                    text.count(label) != 1
                    or len(plain(cell.text[m.end() :]).split()) < 4
                    or " " + money.sub(r"\1#", label + suffix) + " " not in layout
                    or (j + 1 < len(words) and money.match(words[j + 1]))
                ):
                    continue
                tokens = [t for t in range(cell.first, cell.last + 1) if m.start() <= out.toks[t].start < m.end()]
                result[x] = Reading(tokens, m[0])

        # Two adjacent long captions can share a separate column of amounts.
        # Require both captions and all intervening prose in source order.
        second = fields.get(x + 1, "")
        if not second or label == second or not (other := money.search(after)) or other[1] != symbol:
            continue
        body = plain(after[: other.start()] + " " + after[other.end() :])
        pos = body.find(second)
        if not (0 <= pos < other.start() <= pos + len(second) + 1):
            continue
        block = label + " " + body[: pos + len(second)]
        choices = [block]
        captions = [second]
        # A printed inline percentage can be extracted just after its line.
        if len(pct := re.findall(r"\b\d+%", second)) == 1 and block.count(pct[0]) == 1:
            captions.append(plain(second.replace(pct[0], "", 1)))
            choices.append(plain(block.replace(pct[0], "", 1)) + " " + pct[0])
        # If both captions repeat the same alternative, neither of the
        # detached amounts has an unambiguous owner.
        conflicts = []
        for n, (left, right) in enumerate(zip(label.split(), second.split(), strict=False)):
            if left != right:
                if n:
                    a, b = (" ".join(name.split()[: n + 1]) + " " for name in (label, second))
                    conflicts = [choice.replace(u, v, 1) for choice in choices for u, v in ((a, b), (b, a))]
                break
        for j, line in enumerate(words):
            if not money.fullmatch(line):
                continue
            prefix = " ".join(words[:j])
            if not prefix.endswith(tuple(choices)):
                if prefix.endswith(tuple(conflicts)):
                    result[x] = result[x + 1] = None
                continue
            result[x] = result[x + 1] = None
            if (
                j + 1 >= len(words)
                or not money.fullmatch(words[j + 1])
                or any(c.table >= 0 for c in cells[j : j + 2])
                or not (line.startswith(symbol) and words[j + 1].startswith(symbol))
                or (j + 2 < len(words) and (money.search(words[j + 2]) or re.match(r"[$£€¥\d]", words[j + 2])))
                or text.count(label) != 1
                or sum(text.count(name) for name in captions) != 1
            ):
                continue
            for i, c in enumerate(cells[j : j + 2]):
                result[x + i] = _line_reading(out, c, 0)
    return result


def _interrupted_paragraphs(ref: Reference, out: Out, occ: list[Occ | None], stop: list[bool]) -> dict[int, Reading]:
    """Two consecutive questions can straddle a section from the opposite column."""
    if ref.source != "rules":
        return {}
    result: dict[int, Reading] = {}
    for x, it in enumerate(ref.items):
        if (
            not x
            or it.kind != "text"
            or it.table >= 0
            or it.location
            or it.indexed_cell
            or not it.value
            or "\n" not in it.value
            or (n := _value_lines(it.value)) < 2
        ):
            continue
        prev = occ[x - 1]
        heading = occ[x]
        if not prev or not heading or prev.q != 1 or heading.q != 1:
            continue
        start = out.tcell[prev.start]
        slot = out.tcell[heading.end]
        if not out.cells[start].text.startswith("## ") or not out.cells[slot].text.startswith("## "):
            continue
        if heading.end != out.cells[slot].last or prev.end != out.cells[start].last or ref.items[x - 1].kind != "text":
            continue
        for y in range(x + 1, len(ref.items) - 1):
            left = occ[y]
            right = occ[y + 1]
            if not left or not right or left.q != 1 or right.q != 1:
                continue
            if not all(
                t.kind == "text" and t.table < 0 and not t.location and not t.indexed_cell and t.label.endswith("?")
                for t in ref.items[y : y + 2]
            ):
                continue
            before, after = out.tcell[left.end], out.tcell[right.start]
            if (
                not before < start < slot < after
                or left.end != out.cells[before].last
                or right.start != out.cells[after].first
            ):
                continue
            # A separate section heading, then two subheadings, interrupt
            # a question. Only one paragraph is left for its answer.
            body = [j for j in range(before + 1, after) if out.cells[j].text.strip()]
            if (
                len(body) != n + 5
                or body[1] != start
                or body[3] != slot
                or not out.cells[body[0]].text.startswith("# ")
            ):
                continue
            if any(out.cells[j].table >= 0 or out.cells[j].fill for j in body):
                continue
            values = [body[2], *body[4:]]
            if any(
                out.cells[j].last < out.cells[j].first
                or out.cells[j].text.startswith("#")
                or _BLANK_MARK.search(out.cells[j].text)
                or any(stop[t] or out.toks[t].box for t in range(out.cells[j].first, out.cells[j].last + 1))
                for j in values
            ):
                continue
            if any(j + 1 >= k for j, k in zip(body[4:], body[5:] + [after], strict=True)):
                continue
            ts = [t for j in body[4:-1] for t in _cell_tokens(out, j)]
            result[x] = Reading(ts, _span_text(out, ts))
            result[y] = _line_reading(out, out.cells[body[-1]], 0)
    return result


def _paragraph_value(out: Out, occ: Occ, value: str, stop: list[bool]) -> Reading | None:
    """Read an entire multiline answer under a label or across final rows of a table."""
    cell = out.tcell[occ.end]
    caption = out.cells[cell]
    lines = [word_keys(line) for line in value.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    toks: list[int] = []
    if caption.table >= 0:
        # A multiline value may end a grid with the caption in a
        # row-spanning stub. Empty stub cells preserve the same layout.
        rows = out.grids[caption.table][caption.row :]
        if len(rows) != len(lines) or occ.start != caption.first or occ.end != caption.last:
            return None
        for row, expected in zip(rows, lines, strict=True):
            if len(row) < 2 or -1 in row or (row[0] != cell and out.cells[row[0]].text.strip()):
                return None
            answer = [ci for ci in row[1:] if ci != cell and out.cells[ci].text.strip()]
            if any(_BLANK_MARK.search(out.cells[ci].text) for ci in answer):
                return None
            span = [t for ci in answer for t in range(out.cells[ci].first, out.cells[ci].last + 1)]
            if not span or any(stop[t] or out.toks[t].box for t in span) or [out.toks[t].key for t in span] != expected:
                return None
            toks.extend(span)
        return Reading(toks, _span_text(out, toks), exact=True)
    if _BLANK_MARK.search(caption.text, out.toks[occ.end].end):
        return None
    # In a list with continuation labels, each line repeats the original
    # caption with the same parenthetical qualifier.
    inline = occ.end != caption.last
    repeat: list[str] = []
    for i, expected in enumerate(lines):
        if not inline or i:
            cell = _next_cell(out, cell)
        if cell < 0 or out.cells[cell].fill or _BLANK_MARK.search(out.cells[cell].text) or not expected:
            return None
        entry = out.cells[cell]
        start = entry.first
        if inline:
            label, colon, _ = entry.text.partition(":")
            heading = word_keys(label)
            if not colon:
                return None
            if i == 0:
                if occ.start != entry.first or occ.end != entry.first + len(heading) - 1:
                    return None
                repeat = heading
            elif i == 1:
                if not re.search(r"\(\w+\)\**\s*$", label) or heading[:-1] != repeat:
                    return None
                repeat = heading
            elif heading != repeat:
                return None
            start += len(heading)
        entry_tokens = range(start, entry.last + 1)
        if any(stop[t] or out.toks[t].box for t in entry_tokens) or [out.toks[t].key for t in entry_tokens] != expected:
            return None
        toks.extend(entry_tokens)
    # An additional paragraph could still belong to this answer. Require
    # a located caption or the end of the block after the final line.
    after = _next_cell(out, cell)
    if (
        after >= 0
        and not out.cells[after].text.startswith("#")
        and (out.cells[after].fill or not stop[out.cells[after].first])
    ):
        return None
    return Reading(toks, _span_text(out, toks), exact=True)


def _following_lines(out: Out, cell: int, run: list[int], stop: list[bool], loose: int = CONT_LINES) -> list[Reading]:
    """``run`` (which ends line ``cell``) extended line by line: over up to ``loose`` lines (blank lines between
    are skipped), and past that over every line of the same paragraph (no blank line between). A line holding a
    caption or a box ends the value. Readings past the ``loose`` lines carry the number of lines they span
    (``Reading.lines``): they are kept only when they match (see ``PARA_SLACK``)."""
    cands: list[Reading] = []
    ext = list(run)
    n = 0
    while True:
        prev, cell = cell, _next_cell(out, cell)
        if cell < 0 or (n >= loose and cell != prev + 1):
            return cands
        nc = out.cells[cell]
        span = list(range(nc.first, nc.last + 1))
        if not span or any(stop[t] for t in span):
            return cands
        ext = ext + span
        lines = len({out.tcell[t] for t in ext}) if n >= loose else 0
        cands.append(Reading(ext, _span_text(out, ext), lines=lines))
        n += 1


_CLOSES_BRACKET = _rx(r"^[ \t*_.…]*\)")


def read_inside(out: Out, occ: Occ, label: str, stop: list[bool]) -> list[Reading]:
    """A value written inside its caption, taken only when it matches: the words a caption occurrence spans
    without matching them (``am authorized by Tobias Novak (name of the Registered Distributor)``), and the
    words of a bracket right after the caption (``High Court (47,282.22 Division)``)."""
    cands: list[Reading] = []
    keys = [out.toks[t].key if not out.toks[t].box else "\u0001" for t in range(occ.start, occ.end + 1)]
    full, alts = _phrase(label)
    first, last = out.tcell[occ.start], out.tcell[occ.end]
    rest = _run(out, occ.end + 1, stop, last)
    below: list[int] = []  # the line after a caption whose last part ends its line
    if not rest and occ.end == out.cells[last].last and (nxt := _next_cell(out, last)) >= 0:
        rest = below = _run(out, out.cells[nxt].first, stop, nxt)
    for phrase in [full, *alts]:
        _, hits = _window_hits(phrase, [_weight(k) for k in phrase], keys)
        gap = [occ.start + j for j in range(len(keys)) if j not in hits]
        if gap and gap[-1] - gap[0] == len(gap) - 1 and not any(out.toks[t].box for t in gap):
            cands.append(Reading(gap, _span_text(out, gap), before=True))
            if below and all(out.tcell[t] not in (first, last) for t in gap):
                # a value split over the lines of its caption: "Area code" / "(842)" / "Phone (other)" / "555-8508"
                cands.append(Reading(gap + below, _span_text(out, gap + below), before=True))
        elif gap and not any(out.toks[t].box for t in gap):
            # parts between the caption's words, then the rest: "Date: Année 1997 / Mois 08 / Jour 22"
            cands.append(Reading(gap + rest, _span_text(out, gap + rest), before=True))
    cell = out.tcell[occ.end]
    c = out.cells[cell]
    m = _LEAD_HINT.match(c.text, out.toks[occ.end].end)
    if m:
        toks = [t for t in range(occ.end + 1, c.last + 1) if out.toks[t].end <= m.end() and not out.toks[t].box]
        if toks:
            cands.append(Reading(toks, _span_text(out, toks), before=True))
    return cands


def read_before(out: Out, occ: Occ, stop: list[bool], claimed: set[int]) -> list[Reading]:
    """A value written before its caption, as printed on forms whose caption sits under or after the blank:
    the line above a caption that opens its line (``Example Holdings Ltd`` / ``Partie demanderesse``), or the
    words inside a bracket the caption closes (``( AB Regional Division)``). The line above must hold no
    caption or box and must not be the next-line slot of another caption (``claimed``)."""
    cell = out.tcell[occ.start]
    c = out.cells[cell]
    if c.table >= 0 and occ.start == c.first:
        # a caption filling its cell, the value in the cell to its left (``3 | Principal passes-C``); a caption
        # inside its cell reads the words before it like a line (below)
        left = _grid_cell(out, c.table, c.row, c.col - 1) if occ.end == c.last and c.col > 0 else -1
        if left < 0 or out.cells[left].colspanned:
            return []
        toks = _cell_tokens(out, left)
        return [Reading(toks, _span_text(out, toks), before=True)] if toks and not any(stop[t] for t in toks) else []
    lead = [t for t in range(c.first, occ.start) if not out.toks[t].box]
    if lead:
        text = c.text
        opened = text.rfind("(", 0, out.toks[occ.start].start)
        closes = _CLOSES_BRACKET.match(text[out.toks[occ.end].end :])
        toks = [t for t in range(c.first, occ.start) if out.toks[t].start > opened]
        if opened < 0 or not closes or ")" in text[opened : out.toks[occ.start].start] or not toks:
            # the last 1-8 words right before the caption on its line, after any other caption or box (57 pages)
            run: list[int] = []
            for t in range(occ.start - 1, max(c.first, occ.start - 8) - 1, -1):
                if stop[t]:
                    break
                run.insert(0, t)
            # In "DD 08 MM 09 YYYY 2017", 08 belongs only to DD. Follow the
            # unit/number pairs back to distinguish "08 DD 09 MM 2017 YYYY".
            if (
                len(run) == 1
                and occ.start == occ.end
                and out.toks[occ.start].key in DATE_UNITS
                and _isdigits(out.toks[run[0]].key)
            ):
                prev = run[0] - 1
                while prev >= c.first and stop[prev] and out.toks[prev].key in DATE_UNITS:
                    if DATE_UNITS[out.toks[prev].key] != "y" and len(out.toks[prev + 1].key) > 2:
                        break
                    if prev == c.first or not _isdigits(out.toks[prev - 1].key):
                        return []
                    prev -= 2
            return [Reading(run[i:], _span_text(out, run[i:]), before=True) for i in range(len(run))]
        if any(stop[t] for t in toks):
            return []
        return [Reading(toks, _span_text(out, toks), before=True)]
    if c.table >= 0:
        return []
    prev = cell - 1
    while prev >= 0 and out.cells[prev].table < 0 and out.cells[prev].last < out.cells[prev].first:
        if out.cells[prev].fill:
            return []
        prev -= 1
    if prev < 0 or prev in claimed or out.cells[prev].table >= 0:
        return []
    pc = out.cells[prev]
    toks = list(range(pc.first, pc.last + 1))
    while toks and out.toks[toks[0]].box:
        toks.pop(0)  # the mark of a choice printed before the blank ("[x] 2009-05-01" over "(date)")
    if not toks or any(stop[t] for t in toks):
        return []
    return [Reading(toks, _span_text(out, toks), before=True)]


# ---------------------------------------------------------------------------
# Comparing values
# ---------------------------------------------------------------------------


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _ratio(a: str, b: str) -> float:
    n = max(len(a), len(b))
    return 1.0 - _lev(a, b) / n if n else 1.0


def _typo(a: str, b: str) -> bool:
    """A misread letter or two: at most max(1, 15%) edits."""
    return _lev(a, b) <= max(1, int(TYPO_EDITS * max(len(a), len(b))))


def _digits(s: str) -> str:
    return "".join(ch for ch in s if ch in "0123456789")


_MDY_HINT = _rx(r"\bM{1,2}[ \t./-]*[DJT]{1,2}[ \t./-]*[YAJ]{2,4}\b", re.IGNORECASE)
_DMY_HINT = _rx(r"\b[DJT]{1,2}[ \t./-]*M{1,2}[ \t./-]*[YAJ]{2,4}\b", re.IGNORECASE)


def _label_order(label: str) -> str:
    """The day-month order a caption prints (``Date (MM/DD/YYYY)`` -> "mdy", ``(JJ/MM/AAAA)`` -> "dmy"), else ""."""
    mdy, dmy = bool(_MDY_HINT.search(label)), bool(_DMY_HINT.search(label))
    return "mdy" if mdy and not dmy else "dmy" if dmy and not mdy else ""


def _date_numbers(keys: Sequence[str]) -> list[int]:
    # Arbitrary IDs and long repeated digits can reach the date matcher.
    try:
        return [int(k) for k in keys if _isdigits(k)]
    except ValueError:  # Python's integer digit limit
        return []


def _value_order(value: str) -> str:
    """The order a numeric date with the year last fixes by itself (25/03/2025 -> "dmy", 03/25/2025 -> "mdy")."""
    nums = _date_numbers(word_keys(value))
    if len(nums) != 3 or nums[2] < 32:
        return ""
    return "dmy" if nums[0] > 12 >= nums[1] else "mdy" if nums[1] > 12 >= nums[0] else ""


def date_orders(items: Sequence[Item]) -> list[str]:
    """Use a printed mask, then the field's component order, then a consistent page order.

    A row of date boxes can specify an order even when the visible caption
    lacks a mask. Its layout applies only to that row. Ambiguous dates with
    no such evidence accept either order.
    """
    page = {_label_order(it.label) for it in items} | {
        _value_order(it.value or "") for it in items if it.kind == "text"
    }
    page.discard("")
    shared = next(iter(page)) if len(page) == 1 else ""
    return [_label_order(it.label) or (it.location.date_order if it.location else "") or shared for it in items]


def _date_parts(keys: Sequence[str], order: str = "") -> list[tuple[int, int, int]] | None:
    """Readings (year, month, day) of a date written with three numbers, or two and a month name. ``order``
    ("dmy" or "mdy") reads a year-last date in that order only, unless that reading is no date (13/04 as "mdy")."""
    keys = [k for k in keys if k not in DATE_FILLER]
    if len(keys) != 3:
        return None
    words = [k for k in keys if not _isdigits(k)]
    nums = _date_numbers(keys)
    if len(nums) == 2 and len(words) == 1 and words[0] in MONTHS:
        p, q = nums
        mo = MONTHS[words[0]]
        named = []
        for y, d in ((p, q), (q, p)):
            if y >= 32 and 1 <= d <= 31:
                named.append((y if y >= 100 else y + 1900, mo, d))
        return named or None
    if len(nums) != 3:
        return None
    a, b, c = nums
    out = []
    orders = [(a, b, c), (c, a, b), (c, b, a)]
    if order and a < 32:
        first = (c, b, a) if order == "dmy" else (c, a, b)
        if 1 <= first[1] <= 12 and 1 <= first[2] <= 31:
            orders = [first]
    for y, mo, d in orders:
        if y < 100:
            y += 2000 if y < 50 else 1900
        if 1 <= mo <= 12 and 1 <= d <= 31:
            out.append((y, mo, d))
    return out


def _is_blank(keys: Sequence[str], text: str = "") -> bool:
    """No value: no words, a blank word (N/A, none, blank), format hints and units, printed cents (00)."""
    if not keys:
        return True
    compact = "".join(keys)
    # Tokenization erases decimal separators. A zero before a decimal
    # separator is an entered amount even when the cents are printed.
    if compact in ("00", "000"):
        return not re.search(r"0[ \t]*[.,][ \t]*0", text)
    return compact in BLANK_WORDS or all(k in HINT_WORDS for k in keys)


_CURRENCY = _rx(r"[$€£¥]|\b(?:USD|EUR|GBP|CAD|AUD|CHF|JPY)\b", re.IGNORECASE)
_AMOUNT = _rx(r"^(\()?([-−+])?[ \t]*([0-9][0-9.,']*)[ \t]*(\))?$")


def _amount(text: str) -> str | None:
    """Normalize grouping, currency and decimal style, retaining numeric sign.

    Accounting parentheses and Unicode minus denote negative amounts. Positive
    and negative zero compare equally; identifiers and dates are not amounts.
    """
    if re.fullmatch(r"0[ \t]*[.,][ \t]*0{1,3}", text.strip()):
        return "0"
    text = re.sub(r"(?<=\d)[ \t]+(?=[.,]\d{2}(?:\)|$))", "", _strip(_CURRENCY.sub("", text)))
    text = re.sub(r"[ \t]*%$", "", text)
    text = re.sub(r"(?<=\d)[ \t]+(?=\d{3}(?:[ \t.,)]|$))", "", text)
    m = _AMOUNT.match(text)
    if not m or (m.group(1) is None) != (m.group(4) is None):
        return None
    body = m.group(3).replace("'", "")  # 1'237.50 (Swiss grouping)
    if body[-1] in ".,":
        return None
    seps = [i for i, ch in enumerate(body) if ch in ".,"]
    frac = ""
    if seps:
        last = seps[-1]
        tail = body[last + 1 :]
        mixed = "," in body and "." in body
        if mixed or (body.count(body[last]) == 1 and len(tail) != 3):
            if mixed and body.count(body[last]) > 1:
                return None
            frac = tail
            body = body[:last]
        body = body.replace(",", "").replace(".", "")
    if not body:
        return None
    frac = frac.rstrip("0")
    negative = bool(m.group(1) or m.group(2) in {"-", "−"}) and any(ch != "0" for ch in body + frac)
    return ("-" if negative else "") + body + ("." + frac if frac else "")


def _decimal_kept(expected: str, got: str) -> bool:
    """Same digits, and a separator where the expected amount has its decimal mark (``47,843,41`` for
    ``47,843.41``): the decimal mark is written in another style, not lost."""
    e = _strip(_CURRENCY.sub("", expected))
    g = _strip(_CURRENCY.sub("", got))
    ae = _amount(expected)
    if ae is None or "." not in ae or _digits(e) != _digits(g):
        return False
    seps = [i for i, ch in enumerate(e) if ch in ".,"]
    tail = len(e) - seps[-1] - 1 if seps else 0
    return tail > 0 and len(g) > tail and g[-tail - 1] in ".,"


def _illegible(keys: Sequence[str]) -> bool:
    return (
        bool(keys)
        and all(k in ILLEGIBLE_WORDS or k in ILLEGIBLE_FILLER for k in keys)
        and any(k in ILLEGIBLE_WORDS for k in keys)
    )


@dataclass
class Verdict:
    cls: str  # ok | minor | major | critical
    kind: str


_LINE_ID = _rx(r"^[0-9]{1,2}[a-z]?$")


_DATE_HINTS = frozenset({"mm", "dd", "yy", "yyyy", "mmddyyyy", "ddmmyyyy", "mmddyy", "jj", "aaaa"})
_DATE_WORDS = frozenset({"month", "day", "year"})  # a spelled-out hint, stripped only after a date


_JOINED_HINTS = frozenset({"mmddyyyy", "ddmmyyyy", "mmddyy"})
_CENTS_BOX = _rx(r"[.,][ \t]*00[^0-9A-Za-z]*$")  # ".00" / " .00" printed after the amount box
_AFTER_LINE_ID = r"(?![.,'][0-9])([^0-9A-Za-z]+)([0-9]{3},[0-9]{3})?"  # separator, comma-grouped amount
_CENTS_BOXES = _rx(r"0[ \t|]+0[^0-9A-Za-z]*$")  # "0 0": one box per cents digit
_MONEY_MARK = _rx(r"[.,]|[$€£¥]")  # a reference amount written with a separator or a currency sign


def _value_frames(expected: str, keys: Sequence[str], got: str = "") -> list[list[str]]:
    """``keys`` without the printed frame around a value (``got``: the reading's text).

    * A trailing date-format hint: a whole one after any value (``MM/DD/YYYY``, ``mmddyyyy``), a lone hint word or
      ``Month Day Year`` only when the rest reads as a date (``12 mm`` and ``Alice year`` keep every key).
    * For an amount or a date the reference writes as digits only: a printed cents box (``.00``, ``0 0``) the text
      shows.
    * A leading line id set apart from the value (``5 964,240``, ``23a 664``, not ``5,964,240`` or ``1 200``), for an
      amount that reads as money: the reference writes a separator or currency, the line id carries a letter
      (``23a``) or punctuation (``**15**``, ``2.``), or the text shows a comma-grouped amount or a cents box. Before a
      date, only a line id set apart by punctuation (``2. 18/09/1978``). ``12 26428`` (ZIP), ``1 5551234`` (phone)
      and ``12 05/05/1996`` keep the leading number as extra text.

    Known limit: an invented 1-2 digit group set apart before a money amount (``7 12,345``) reads as the line id."""
    exp = word_keys(expected)
    dated = bool(_date_parts(exp))
    numeric = bool(exp) and all(_isdigits(k) for k in exp) and (dated or _amount(expected) is not None)  # no TIN

    text = _strip(got)
    money_ref = bool(_MONEY_MARK.search(expected))
    cents = bool(_CENTS_BOX.search(text) or _CENTS_BOXES.search(text))

    def unframe(k: list[str]) -> list[str]:
        # line id then caption punctuation or a space ("23a: 664", "**15** 80", "5 964,240"); no line id when more of
        # a number follows it ("5,964,240", "5.5") or a space then a bare 3-digit group (digit grouping: "1 200")
        digit_boxes = bool(re.fullmatch(r"[+−(\-]?\s*\d(?:[ \t]+\d){2,}(?:[ \t]*[.,•·][ \t]*0[ \t]*0)?\)?", text))
        # Bracketed digit groups require the full original sign and
        # currency suffix, which can fall outside this token span.
        if re.search(r"\d\s*\]\s*\[\s*\d\s*\]", text) and re.search(r"[.,•·]", text):
            return k
        # With a cents suffix, a second 00 is a conflicting amount
        # component, not a detachable two-digit line identifier.
        lead = (
            not digit_boxes and len(k) >= 2 and _LINE_ID.match(k[0]) and k[0] != exp[0] and not (cents and k[0] == "00")
        )
        m = lead and re.match(r"[^0-9A-Za-z]*" + re.escape(k[0]) + _AFTER_LINE_ID, text, re.IGNORECASE)
        # a line id marked by punctuation or a letter ("2.", "23a") counts before any value; one set apart by a space
        # alone ("12 26428") only before money: a ZIP, phone or date keeps the leading number as extra text
        marked = bool(m and (m.group(1).strip() or not _isdigits(k[0])))
        money = bool(m and not dated and (m.group(2) or money_ref or cents))
        if m and (marked or money) and (marked or m.group(2) or len(exp) > 1 or len(k[1]) != 3):
            k = k[1:]
        if len(k) >= 3 and k[-2:] == ["0", "0"] and exp[-2:] != ["0", "0"] and _CENTS_BOXES.search(text):
            k = k[:-2]
        elif len(k) >= 2 and k[-1] == "00" and exp[-1] != "00" and _CENTS_BOX.search(text):
            k = k[:-1]
        return k

    hintless = list(keys)
    while hintless and hintless[-1] in _DATE_HINTS | _DATE_WORDS:
        hintless.pop()
    cut = set(keys[len(hintless) :])
    whole_hint = cut <= _DATE_HINTS and (len(keys) - len(hintless) >= 2 or bool(cut & _JOINED_HINTS))
    if not whole_hint and not _date_parts(hintless):
        hintless = list(keys)  # "Alice year", "12 mm": a word or a unit after a value that is no date: extra text
    frames = [unframe(list(keys))] if numeric else []
    if hintless:
        frames += [hintless] + ([unframe(hintless)] if numeric else [])
    return [k for k in frames if k != list(keys)]


def _parenthesis_frame(expected: str | None, got: str, printed_value_prefix: str = "") -> str:
    """Unsigned GT permits printed parentheses; negative GT also accepts accounting notation.

    Only an entirely numeric parenthesized value is a frame. An explicit minus
    inside it remains a sign, and surrounding instructions are left intact.
    """
    amount = _amount(expected or "")
    numeric = _strip(_CURRENCY.sub("", got))
    if amount is not None and not amount.startswith("-") and re.fullmatch(r"\(\s*\d[\d\s.,']*\)", numeric):
        return numeric[1:-1].strip()
    # The annotation permits one external subtraction operator. A second
    # minus remains part of the entered value and still changes its sign.
    raw = got.lstrip()
    if (
        printed_value_prefix in {"-", "−"}
        and amount is not None
        and not amount.startswith("-")
        and raw.startswith(("-", "−"))
    ):
        remainder = raw[1:].lstrip()
        if _amount(remainder) is not None:
            return remainder
    return got


def _mail_key(value: str, label: str = "", page_text: str = "") -> str:
    """Preserve address separators when normalizing typography and accents."""
    raw = re.sub(r"_{3,}", "", value)
    # Fill lines can flank the printed @. Require the exact caption on the
    # form and separate runs in the output so internal dots stay significant.
    if (
        "...." in raw
        and "@" in raw
        and label
        and any(line.endswith("@") and line[:-1].rstrip(" :") == label.rstrip(" :") for line in page_text.splitlines())
    ):
        raw = re.sub(r"(?<=\s)\.{4,}\s+@(?:\s+\.{4,}(?=\s))?", "@", raw.replace("**", " "))
    return re.sub(r"[^\w.+@-]", "", unicodedata.normalize("NFKD", raw).casefold())


def _multiline_conflict(expected: str, got: str) -> bool:
    # Word keys discard signs and mailbox separators. When a complete
    # multiline answer matches token for token, recheck these spans in
    # the original text, even if the output flattened the line breaks.
    parts = [(line.strip(), word_keys(line)) for line in expected.splitlines()]
    tokens = tokenize(got)
    if [t.key for t in tokens] != [k for _, keys in parts for k in keys]:
        return False
    offset = 0
    for line, keys in parts:
        if not keys:
            continue
        start = tokens[offset].start
        offset += len(keys)
        raw = _signed_span(got, start, tokens[offset - 1].end)
        if re.fullmatch(r"[\w.+-]+@[\w.-]+", line) and _mail_key(line) != _mail_key(raw):
            return True
        if _amount(line) is not None and compare_value(line, keys, {}, raw).cls != "ok":
            return True
    return False


def _prefix_key(text: str) -> str:
    """A printed instruction may use typeset apostrophes around a quoted phrase."""
    return "".join(text.split()).casefold().replace("‘", "'").replace("’", "'")


def compare_value(
    expected: str | None,
    keys: Sequence[str],
    others: dict[str, str],
    got: str = "",
    order: str = "",
    printed_value_prefix: str = "",
) -> Verdict:
    """Severity of reading ``keys`` (raw text ``got``) where ``expected`` is due (``others``: compact values of
    other fields; ``order``: the form's day-month order, see ``date_orders``). A reading that fails as read is
    compared again without its printed frame (``_value_frames``); the better verdict counts."""
    # A blank slot may already contain a printed prefix. Accept that literal
    # alone (including spaced character boxes); extra entered text still fails.
    if not expected and printed_value_prefix and printed_value_prefix not in {"-", "−"}:
        if _prefix_key(got) == _prefix_key(printed_value_prefix):
            got, keys = "", []
    got = _parenthesis_frame(expected, got, printed_value_prefix)
    ae, ag = _amount(expected or ""), _amount(got)
    if ae is not None and re.match(r"^[+−-][ \t]*[+−-][ \t]*[$€£¥]?[ \t]*\d", got.lstrip()):
        return Verdict("critical", "wrong value")
    # Token equality also occurs for digit boxes and numeric answers followed by
    # prose. Preserve polarity there even when the complete string is no amount.
    if ae is not None and _digits(expected or "") == _digits(got):
        numeric = _strip(_CURRENCY.sub("", got))
        if re.match(r"^[+−-]?\s*\d|^\(\s*\d[\d\s.,']*\)", numeric):
            negative = numeric.startswith(("-", "−", "(")) and any(c in "123456789" for c in numeric)
            if ae.startswith("-") != negative:
                return Verdict("critical", "wrong value")
    if ae is not None and ag is not None and ae.startswith("-") != ag.startswith("-"):
        return Verdict("critical", "wrong value")
    v = _compare_value(expected, keys, others, got, order)
    if v.cls == "ok" or expected is None:
        return v
    # A mask can be split over digit boxes ("D D M M Y Y Y Y"). Keep
    # every digit in printed order, including leading zeroes, and require
    # exactly one complete answer with the stated component widths.
    if keys and keys[0] in DATE_UNITS and not re.search(r"(?:^|\s)[+−-]\d", got):
        start = next((i for i, k in enumerate(keys) if _isdigits(k)), len(keys))
        mask = "".join(keys[:start])
        widths = {
            "yyyymm": (4, 2),
            "yyyymmdd": (4, 2, 2),
            "yearmonthday": (4, 2, 2),
            "ddmmyyyy": (2, 2, 4),
            "mmddyyyy": (2, 2, 4),
            "daymonthyear": (2, 2, 4),
            "monthdayyear": (2, 2, 4),
        }.get(mask)
        answer = keys[start:]
        if widths and tuple(map(len, answer)) in (widths, (sum(widths),)) and all(_isdigits(k) for k in answer):
            if "".join(word_keys(expected)) == "".join(answer):
                return Verdict("ok", "")
    # A leading mask fixes the order for an otherwise ambiguous date. Dropping
    # the mask before comparison would give a day/month swap full credit.
    if list(keys[:3]) in (["day", "month", "year"], ["month", "day", "year"]):
        if _date_parts(word_keys(expected)) and _date_parts(keys[3:]):
            mask_order = "dmy" if keys[0] == "day" else "mdy"
            return _compare_value(expected, keys[3:], others, " ".join(keys[3:]), order or mask_order)
    for k in _value_frames(expected, keys, got):
        framed = " ".join(k)
        raw_tokens = [t for t in tokenize(got) if not t.box]
        matches = [i for i in range(len(raw_tokens) - len(k) + 1) if [t.key for t in raw_tokens[i : i + len(k)]] == k]
        if len(matches) == 1 and k:
            start = matches[0]
            framed = _signed_span(got, raw_tokens[start].start, raw_tokens[start + len(k) - 1].end)
        framed = _parenthesis_frame(expected, framed, printed_value_prefix)
        af = _amount(framed)
        if ae is not None and af is not None and ae.startswith("-") != af.startswith("-"):
            return Verdict("critical", "wrong value")
        vk = _compare_value(expected, k, others, framed, order)
        if SEV_ORDER[vk.cls] < SEV_ORDER[v.cls]:
            v = vk
    return v


def _compare_value(
    expected: str | None, keys: Sequence[str], others: dict[str, str], got: str = "", order: str = ""
) -> Verdict:
    """``compare_value`` on the reading as read."""
    exp = word_keys(expected) if expected is not None else []
    # A standalone reference such as DD or the parcel prefix 000
    # requires a value even if the same token can be a printed hint.
    literal = len(exp) == 1 and (exp[0] in HINT_WORDS or exp[0] in ("00", "000"))
    blank_exp = _is_blank(exp, expected or "") and not literal
    blank_got = _is_blank(keys, got) and not (literal and "".join(keys) == exp[0])
    if _illegible(keys) or (blank_exp and got.strip().casefold() == "[redacted]"):
        # the parser marked the value unreadable: nothing false is claimed, the value is lost
        if blank_exp:
            return Verdict("minor", "illegible mark in a blank field")
        return Verdict("major", "value marked illegible")
    if blank_exp:
        if blank_got:
            return Verdict("ok", "")
        compact = "".join(keys)
        if len(compact) >= 2 and compact in others:
            return Verdict("critical", "value of another field")
        if len(keys) >= PROSE_WORDS and not _digits(compact):
            # a run of words without digits in a blank field reads as printed instructions, not a fill
            return Verdict("minor", "printed text in a blank field")
        return Verdict("critical", "invented value")
    if blank_got:
        return Verdict("major", "value lost")
    ae, ag = _amount(expected or ""), _amount(got)
    if ae is not None and ag is not None and not _isdigits(_strip(expected or "")):
        # amounts compare as numbers: grouping, decimal style, currency and trailing zeros are format (a reference
        # written as plain digits, an ID or an amount without its separators, keeps the comparison below)
        if ae == ag or _decimal_kept(expected or "", got):
            return Verdict("ok", "")
        if "." in ae and "." not in ag and ae.split(".")[0] == ag:
            return Verdict("major", "amount rounded")
        return Verdict("critical", "wrong value")
    ce, cr = "".join(exp), "".join(keys)
    if ce == cr:
        return Verdict("ok", "")
    de, dr = _date_parts(exp, order), _date_parts(keys, order)
    if de and dr and set(de) & set(dr):
        return Verdict("ok", "")
    words_kept = list(keys[: len(exp)]) == exp or list(keys[-len(exp) :]) == exp
    if (cr.startswith(ce) or cr.endswith(ce)) and (words_kept or _digits(ce) == _digits(cr)):
        return Verdict("minor", "extra text in value")
    if len(cr) >= 2 and cr in others and others[cr] != ce:
        return Verdict("critical", "value of another field")
    prefix = ce.startswith(cr)
    if _digits(ce) != _digits(cr):
        # a value cut short after whole words keeps most of it; a number missing or gaining a digit inside a
        # word (125000 read 12500) is a different number, like a changed digit
        if prefix and len(cr) >= TRUNC_RATIO * len(ce) and list(keys) == exp[: len(keys)]:
            return Verdict("minor", "value typo") if _typo(ce, cr) else Verdict("major", "value truncated")
        return Verdict("critical", "wrong value")
    if _typo(ce, cr):
        return Verdict("minor", "value typo")
    if prefix or keys == exp[: len(keys)]:
        return Verdict("major", "value truncated")
    return Verdict("critical", "wrong value")


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------


def _code_caption_fragment(items: list[Item], x: int, out: Out, rd: Reading) -> bool:
    """Distinguish a corrupted printed caption from an entered code."""
    if not rd.toks or out.tcell[rd.toks[0]] != out.tcell[rd.toks[-1]]:
        return False
    cell = out.cells[out.tcell[rd.toks[0]]]
    if any(t.box for t in out.toks[cell.first : cell.last + 1]):
        return False
    keys = word_keys(rd.text.replace("\u00ad", ""))
    if not keys or not keys[0].isalpha() or len(keys[0]) < 3:
        return False
    current = word_keys(items[x].label)
    text = word_keys(cell.text.replace("\u00ad", ""))
    # A misread last word may have fallen outside its own caption.
    if len(keys) == 1 and len(current) >= 3 and text == current[:-1] + keys:
        return len(keys[0]) >= 6 and _lev(keys[0], current[-1]) <= 2
    if x + 1 >= len(items):
        return False
    following = word_keys(items[x + 1].label.rsplit(" — ", 1)[-1])
    if len(following) < 3:
        return False
    # A damaged first word in the next caption can be left behind
    # when the remaining words were matched to their own field.
    if len(keys) == 1 and len(keys[0]) >= 6:
        tail = word_keys(cell.text[out.toks[rd.toks[-1]].end :])
        for j, word in enumerate(following[:-2]):
            rest = following[j + 1 :]
            if len(word) >= 6 and tail[: len(rest)] == rest:
                return _ratio(keys[0], word) >= 0.6
    # A legal citation can be attached to a neighbouring copy of
    # this caption. The printed reference numbers must be intact.
    if (
        len(keys) == 3
        and len(keys[0]) == 3
        and "/" in rd.text
        and len(current) >= 2
        and text[: len(current)] == current
        and following[: len(current)] == current
        and len(following) >= len(current) + 3
        and all(k.isdigit() for k in keys[1:])
        and keys[1:] == following[-2:]
    ):
        return len(following[-3]) == 3 and keys[0][0] == following[-3][0]
    return False


def _code_entry_tokens(out: Out, o: Occ, ref: Reference, used: list[bool]) -> list[int]:
    """Locate the code and any competing marks in one printed response area."""
    ci = out.tcell[o.start]
    label = ref.items[o.item].label
    if ci != out.tcell[o.end] or _span_keys(out, o) != word_keys(label):
        return []
    cell = out.cells[ci]

    def entry(tokens: list[int]) -> list[int]:
        # Marks can accompany a typed answer. Keep them together, but
        # stop if another prompt shares the cell.
        if any(used[j] for j in tokens):
            return []
        if all(out.toks[j].box or out.toks[j].key.isdigit() or len(out.toks[j].key) == 1 for j in tokens):
            return tokens
        return []

    if cell.first < o.start or cell.last > o.end:
        # A numeric suffix may wrap past its checkbox into the next cell.
        # Require both trailing marks and the previous option's full wording.
        if o.item > 0 and cell.first + 1 == o.start and cell.last == o.end + 1 and out.toks[cell.last].box:
            prev = ref.items[o.item - 1]
            j = _grid_cell(out, cell.table, cell.row, cell.col - 1)
            code = out.toks[cell.first].key
            if j >= 0 and prev.kind == "box" and prev.ctx and prev.ctx == ref.items[o.item].ctx:
                left = out.cells[j]
                words = word_keys(prev.label)
                if (
                    len(words) >= 3
                    and re.fullmatch(r"[0-9]{3,}", code)
                    and cell.text.lstrip().startswith(code + " ")
                    and left.last - left.first == len(words) - 1
                    and out.toks[left.last].box
                    and _cell_keys(out, j) + [code] == words
                    and not _merged_cell(out, j)
                    and not _merged_cell(out, ci)
                ):
                    return [cell.last]
        leading = list(range(cell.first, o.start))
        if leading:
            first = out.toks[leading[-1]]
            gap = cell.text[first.end : out.toks[o.start].start]
            # A leading list number ("1. Code") does not fill the slot.
            if not first.box:
                if gap.strip():
                    return []
                # A blank before a single code ("[___] 2 Reason") cannot
                # suppress that code. Keep numbered prompts with their
                # own response area ("2 Reason [___]") separate.
                if _BLANK_MARK.search(cell.text) and not (
                    len(leading) == 1
                    and cell.last == o.end
                    and _BLANK_MARK.fullmatch(cell.text[: first.start].strip())
                    and not cell.text[out.toks[o.end].end :].strip(" *:")
                ):
                    return []
        return entry(leading + list(range(o.end + 1, cell.last + 1)))
    if _BLANK_MARK.search(cell.text):
        return []
    if cell.table < 0:
        # A detached mark can belong to the following option. Require
        # a two-line paragraph delimited on both sides.
        if ci + 1 >= len(out.cells) or out.cells[ci + 1].table >= 0:
            return []
        if any(out.cells[j].text.strip() for j in (ci - 1, ci + 2) if 0 <= j < len(out.cells)):
            return []
        target = ci + 1
    else:
        grid = out.grids[cell.table]
        row = grid[cell.row]
        if _merged_cell(out, ci):
            return []
        if len(grid) == 1 and len(row) % 2 == 0 and cell.col % 2 == 0:
            # Alternating caption/answer pairs in one row.
            if not all(j >= 0 and _cell_tokens(out, j) and used[out.cells[j].first] for j in row[::2]):
                return []
            target = row[cell.col + 1]
        elif cell.row == 0 and len(grid) == 2 and len(row) == len(grid[1]) and _header_row(out, cell, used):
            if any(j < 0 or any(used[t] for t in _cell_tokens(out, j)) for j in grid[1]):
                return []
            target = grid[1][cell.col]
        else:
            return []
        if target < 0 or _merged_cell(out, target):
            return []
    answer = out.cells[target]
    return entry(list(range(answer.first, answer.last + 1)))


def _binary_details(ref: Reference, out: Out, occ: list[Occ | None]) -> dict[int, Reading]:
    """A full-width question may include a follow-up prompt above one answer beside its two options."""
    result = {}
    if ref.source != "rules":
        return {}
    for x, it in enumerate(ref.items):
        if x < 2 or it.kind != "text" or it.location or it.ctx or it.table >= 0 or not (o := occ[x]):
            continue
        first, second = ref.items[x - 2 : x]
        if first.kind != "box" or second.kind != "box" or not first.ctx or first.ctx != second.ctx:
            continue
        heading = out.cells[out.tcell[o.start]]
        if heading.table < 0 or heading.col or o.end != heading.last or _logical_cells(out, heading):
            continue
        title = word_keys(first.ctx) + word_keys(it.label)
        keys = [t.key for t in out.toks[heading.first : heading.last + 1]]
        if (" " + " ".join(t.key for t in out.toks) + " ").count(" " + " ".join(title) + " ") != 1:
            continue
        if (
            len(word_keys(it.label)) < 2
            or keys[-len(title) :] != title
            or any(not w.isdigit() for w in keys[: -len(title)])
        ):
            continue
        start = _grid_cell(out, heading.table, heading.row + 1, 0)
        if start < 0:
            continue
        rest = _logical_cells(out, out.cells[start])
        if len(rest) < 2 or any(out.cells[j].first <= out.cells[j].last for j in rest[2:]):
            continue
        # A missing check mark changes the option, not the position
        # of the separate answer cell following both complete labels.
        if _cell_keys(out, start) != word_keys(first.label) or _cell_keys(out, rest[0]) != word_keys(second.label):
            continue
        cell = rest[1]
        if _cell_tokens(out, cell) and not any(
            t.box for t in out.toks[out.cells[cell].first : out.cells[cell].last + 1]
        ):
            result[x] = Reading(_cell_tokens(out, cell), out.cells[cell].text.strip())
    return result


def _stacked_binary_marks(ref: Reference, out: Out, occ: list[Occ | None]) -> dict[int, int]:
    """Resolve marks under an exact pair of binary choices."""
    marks: dict[int, int] = {}
    inward: dict[int, dict[int, int]] = {}
    text = ""
    if ref.source != "rules":
        return marks
    for x, it in enumerate(ref.items[:-1]):
        nxt = ref.items[x + 1]
        if it.kind != "box" or nxt.kind != "box" or not it.ctx or it.ctx != nxt.ctx:
            continue
        a, b = occ[x], occ[x + 1]
        if not a or not b or a.start < 1 or a.start != a.end or b.start != b.end:
            continue
        if {out.toks[a.start].key, out.toks[b.start].key} not in ({"yes", "no"}, {"ja", "nein"}):
            continue
        if _span_keys(out, a) != word_keys(it.label) or _span_keys(out, b) != word_keys(nxt.label):
            continue
        # In "Yes ☐ ☒ No" the two labels each touch a separate mark.
        # Require the full unique question in this cell or immediately left.
        if (
            x
            and (prompt := occ[x - 1])
            and ref.items[x - 1].kind == "anchor"
            and prompt.end + 1 == a.start
            and b.start == a.end + 3
            and out.toks[a.end + 1].box
            and out.toks[a.end + 2].box
            and out.tcell[a.start] == out.tcell[b.end]
        ):
            ci = out.tcell[a.start]
            cell, prompt_cell = out.cells[ci], out.cells[out.tcell[prompt.start]]
            title = word_keys(it.ctx)
            if (
                cell.table >= 0
                and cell.table == prompt_cell.table
                and cell.row == prompt_cell.row
                and cell.col in (prompt_cell.col, prompt_cell.col + 1)
                and out.tcell[prompt.start] == out.tcell[prompt.end]
                and len(title) >= 3
                and _span_keys(out, prompt) == title
            ):
                if not text:
                    text = " " + " ".join(t.key for t in out.toks) + " "
                if text.count(" " + " ".join(title) + " ") == 1:
                    inward.setdefault(ci, {}).update({x: a.end + 1, x + 1: a.end + 2})
                else:
                    marks[x] = marks[x + 1] = -1
            continue
        # In "No / □ / Yes X" the second mark fixes the direction
        # of the first. A lone mark between siblings remains ambiguous.
        cross = b.end + 1
        if (
            x
            and (prompt := occ[x - 1])
            and ref.items[x - 1].kind == "anchor"
            and prompt.end + 1 == a.start
            and b.start == a.end + 2
            and out.toks[a.end + 1].box
            and cross < len(out.toks)
            and out.toks[cross].key == "x"
        ):
            left, mark, right, last = (out.cells[out.tcell[j]] for j in range(a.start, cross + 1))
            if (
                any(c.table >= 0 for c in (left, mark, right, last))
                or left.first != left.last
                or mark.first != mark.last
                or right.first != b.start
                or last.last != cross
                or (cross + 1 < len(out.toks) and out.toks[cross + 1].box == 2)
            ):
                continue
            scope, _, question = it.ctx.rpartition(" — ")
            if _span_keys(out, prompt) != word_keys(question):
                continue
            if scope:
                # A repeated prompt needs its own numbered record heading.
                owner = re.search(r"\(([^()]+ \d+)\)$", scope)
                headings = [
                    word_keys(c.text.partition("(")[0])
                    for c in out.cells[: out.tcell[prompt.start]]
                    if c.text.startswith("#")
                ]
                if (
                    not owner
                    or not headings
                    or headings[-1] != word_keys(owner[1])
                    or headings.count(headings[-1]) != 1
                ):
                    continue
            if last is not right:
                # A detached cross needs one corroborating check just
                # before or after a printed routing instruction.
                pos = cross + 1
                lead = pos < len(out.toks) and out.toks[pos].box == 1
                if lead:
                    pos += 1
                if pos >= len(out.toks):
                    continue
                route = out.cells[out.tcell[pos]]
                text = route.text.strip()
                tail = out.toks[route.last + 1].box if route.last + 1 < len(out.toks) else 0
                if not text.startswith("Go to ") or text not in ref.page_text or tail != (0 if lead else 1):
                    continue
            elif cross + 1 < len(out.toks) and out.toks[cross + 1].box:
                continue
            marks[x], marks[x + 1] = a.end + 1, cross
            continue
        # A parser may close the first cell just after the second mark:
        # "[ ] No [x] | Yes". Require both exact options and no extra marks.
        if b.start == a.end + 2 and out.toks[a.start - 1].box and out.toks[a.end + 1].box:
            left, right = out.cells[out.tcell[a.start]], out.cells[out.tcell[b.start]]
            if (
                left.table >= 0
                and left.table == right.table
                and left.row == right.row
                and left.col + 1 == right.col
                and left.first == a.start - 1
                and left.last == a.end + 1
                and right.first == right.last
                and sum(
                    bool(tok.box)
                    for ci in out.grids[left.table][left.row]
                    if ci >= 0
                    for tok in out.toks[out.cells[ci].first : out.cells[ci].last + 1]
                )
                == 2
            ):
                marks[x], marks[x + 1] = left.first, left.last
        if a.start < 2 or a.end + 1 != b.start:
            continue
        t = a.start - 2
        if not (out.toks[t].box and out.toks[t + 1].box) or (t and out.toks[t - 1].box):
            continue
        if b.end + 1 < len(out.toks) and out.toks[b.end + 1].box:
            continue
        cells = [out.cells[out.tcell[j]] for j in range(t, t + 4)]
        if all(c.table < 0 and c.first == c.last for c in cells):
            marks[x], marks[x + 1] = t, t + 1
    # Several pairs may share a cell. Any extra mark makes it ambiguous.
    for ci, pairs in inward.items():
        cell = out.cells[ci]
        if sum(bool(t.box) for t in out.toks[cell.first : cell.last + 1]) == len(pairs):
            marks.update(pairs)
        else:
            marks.update(dict.fromkeys(pairs, -1))
    return marks


def _box_elements(out: Out, occ: list[Occ | None], ref: Reference) -> dict[int, list[tuple[int, int, int]]]:
    """Per cell: (position, 0 = glyph / 1 = option label, item or -1), in reading order."""
    el: dict[int, list[tuple[int, int, int]]] = {}
    for j, t in enumerate(out.toks):
        if t.box:
            el.setdefault(out.tcell[j], []).append((j, 0, -1))
    for x, o in enumerate(occ):
        if o is not None and ref.items[x].kind == "box":
            el.setdefault(out.tcell[o.start], []).append((o.start, 1, x))
    for v in el.values():
        v.sort()
    return el


def _only_glyphs(out: Out, cell: int) -> list[int]:
    c = out.cells[cell]
    if c.last < c.first:
        return []
    span = list(range(c.first, c.last + 1))
    return span if all(out.toks[t].box for t in span) else []


def find_glyph(
    out: Out, o: Occ, el: dict[int, list[tuple[int, int, int]]], claimed: list[bool], used: list[bool], words: int
) -> int:
    """The box token that belongs to the option label at ``o`` (-1 = none; ``words``: the label's word count)."""
    cell = out.tcell[o.start]
    c = out.cells[cell]
    # Two conflicting marks beside a single option leave its state
    # ambiguous, whichever mark is nearer the caption.
    if o.end <= c.last and (o.start - c.first) + (c.last - o.end) == 2:
        surrounding = [*range(c.first, o.start), *range(o.end + 1, c.last + 1)]
        if {out.toks[j].box for j in surrounding} == {1, 2}:
            return -1
    if c.table >= 0:
        row_cells = list(dict.fromkeys(out.grids[c.table][c.row]))
        row_elements = sorted(e for ci in row_cells if ci >= 0 for e in el.get(ci, []))
        kinds = [e[1] for e in row_elements]
        adjacent_pairs = True
        for i in range(0, len(row_elements) - 1, 2):
            pair = row_elements[i : i + 2]
            if {e[1] for e in pair} != {0, 1}:
                adjacent_pairs = False
                break
            label = next(e for e in pair if e[1] == 1)
            glyph = next(e for e in pair if e[1] == 0)
            adjacent_pairs &= (
                all(used[t] for t in range(label[0], glyph[0])) if label[0] < glyph[0] else glyph[0] + 1 == label[0]
            )
        if (
            len(kinds) >= 4
            and len(kinds) % 2 == 0
            and words <= 4
            and len({out.tcell[e[0]] for e in row_elements}) == len(row_elements)
            and adjacent_pairs
            and kinds in ([1, 0] * (len(kinds) // 2), [0, 1] * (len(kinds) // 2))
        ):
            for i in range(0, len(row_elements), 2):
                pair = row_elements[i : i + 2]
                label = next(e for e in pair if e[1] == 1)
                mark_index = next(e[0] for e in pair if e[1] == 0)
                if label[0] == o.start and not claimed[mark_index]:
                    return mark_index
    elems = el.get(cell, [])
    trailing = bool(elems) and elems[0][1] == 1 and elems[-1][1] == 0
    # An earlier digit mask can precede a separate "caption: A ☐ B ☐"
    # group. The colon anchors the first option even if the second mark is missing.
    if not trailing and c.table < 0 and len(elems) >= 4 and words == 1:
        size = 4 if out.toks[c.last].box else 3
        first = c.last - size + 1
        if (
            first > c.first
            and o.start in (first, first + 2)
            and not out.toks[first - 1].box
            and c.text[out.toks[first - 1].end : out.toks[first].start].strip() == ":"
            and [(j, k) for j, k, _ in elems[-size:]]
            == [(first, 1), (first + 1, 0), (first + 2, 1), (first + 3, 0)][:size]
        ):
            return o.start + 1 if o.start < c.last and not claimed[o.start + 1] else -1
    # Sparse rules may annotate only No in "Yes ☐ No ☒". Both printed
    # captions establish direction even when the first is absent from el.
    if c.table < 0 and c.last == c.first + 3 and o.start == o.end == c.first + 2:
        first_label, first_mark, second_label, second_mark = out.toks[c.first : c.last + 1]
        if (
            first_mark.box
            and second_mark.box
            and {first_label.key, second_label.key} in ({"yes", "no"}, {"ja", "nein"})
        ):
            return o.end + 1 if not claimed[o.end + 1] else -1
    # “Insert ☒ in the box ☐” includes a printed example before the answer.
    # Require the entire instruction and its own terminal mark in this cell.
    if trailing and o.end + 6 == c.last and out.toks[c.last].box and out.toks[o.end + 2].box:
        tail = [out.toks[j].key for j in (o.end + 1, o.end + 3, o.end + 4, o.end + 5)]
        if tail == ["insert", "in", "the", "box"] and not any(used[o.end + 1 : c.last]):
            return c.last if not claimed[c.last] else -1
    # A printed example can introduce a list, e.g. “☒ the appropriate box
    # ... Books ✓ Music ☐ Both ☐”. Require complete label/mark pairs.
    if not trailing and len(elems) >= 5 and len(elems) % 2 and elems[0][1] == 0 and elems[-1][0] == c.last:
        first = elems[0][0]
        prompt = [t.key for t in out.toks[first + 1 : elems[1][0]]]
        if prompt[:3] == ["the", "appropriate", "box"] or prompt == ["in", "the", "appropriate", "box"]:
            trailing = all(
                label[1] == 1 and glyph[1] == 0 and all(used[label[0] : glyph[0]])
                for label, glyph in zip(elems[1::2], elems[2::2], strict=True)
            )

    def scan(step: int) -> int:
        k = o.start - 1 if step < 0 else o.end + 1
        gap = 0
        while out.cells[cell].first <= k <= out.cells[cell].last:
            t = out.toks[k]
            if t.box:
                return k if not claimed[k] else -1
            if used[k]:
                return -1
            gap += 1
            if gap > GLYPH_GAP:
                return -1
            k += step
        return -1

    g = scan(1 if trailing else -1)  # one direction per cell: [x] Yes [ ] No, or Yes [x] No [ ]
    if g >= 0:
        # In a line of leading (or trailing) marks, two conflicting
        # adjacent glyphs cannot both supply the same option.
        other = g + 1 if trailing else g - 1
        if (
            c.first <= other <= c.last
            and (
                out.toks[c.last if trailing else c.first].box
                or (
                    c.table >= 0
                    and not trailing
                    and o.start == o.end
                    and g + 1 == o.start
                    and out.toks[o.start].key in {"yes", "no"}
                    and sum(1 for _, kind, _ in elems if kind == 1) == 2
                )
            )
            and not claimed[other]
            and {out.toks[g].box, out.toks[other].box} == {1, 2}
        ):
            return -1
        return g
    # a box alone in the previous / next line or table cell
    c = out.cells[cell]
    before_free = all(not used[t] and not out.toks[t].box for t in range(c.first, o.start))
    after_free = all(not used[t] and not out.toks[t].box for t in range(o.end + 1, c.last + 1))
    neighbours: list[tuple[int, bool]] = []
    if c.table >= 0:
        neighbours = [
            (_grid_cell(out, c.table, c.row, c.col - 1), True),
            (_grid_cell(out, c.table, c.row, c.col + 1), False),
        ]
    else:
        p = cell - 1
        while p >= 0 and out.cells[p].table < 0 and out.cells[p].last < out.cells[p].first:
            p -= 1
        nxt = cell + 1
        while nxt < len(out.cells) and out.cells[nxt].table < 0 and out.cells[nxt].last < out.cells[nxt].first:
            nxt += 1
        neighbours = [
            (p if p >= 0 and out.cells[p].table < 0 else -1, True),
            (nxt if nxt < len(out.cells) and out.cells[nxt].table < 0 else -1, False),
        ]
    for nb, is_before in neighbours:
        if nb < 0 or (is_before and not before_free) or (not is_before and not after_free):
            continue
        gl = _only_glyphs(out, nb)
        if gl:
            g = gl[-1] if is_before else gl[0]
            # Adjacent detached marks on separate lines are competing answers.
            if out.split_binary and c.table < 0 and len(gl) == 1:
                other = g - 1 if is_before else g + 1
                if 0 <= other < len(out.toks) and out.toks[other].box and _only_glyphs(out, out.tcell[other]):
                    continue
            # A lone tick between two unmarked option lines can lead
            # or trail an answer. Keep both unresolved unless a second
            # glyph establishes the direction of the pair.
            if c.table < 0 and len(gl) == 1 and 0 < g < len(out.toks) - 1:
                left, right = out.tcell[g - 1], out.tcell[g + 1]
                before, after = out.cells[left], out.cells[right]
                if (
                    before.table < 0
                    and after.table < 0
                    and {out.toks[before.first].key, out.toks[after.first].key} in ({"yes", "no"}, {"ja", "nein"})
                    and all(len(el.get(j, [])) == 1 and el[j][0][:2] == (out.cells[j].first, 1) for j in (left, right))
                    and not (before.first and out.toks[before.first - 1].box)
                    and not (after.last + 1 < len(out.toks) and out.toks[after.last + 1].box)
                ):
                    continue
            if not claimed[g]:
                return g
    # one box written inside the label's own words (a wrapped consent label with its box at the line break),
    # with no other word inside the label's span (another option: ``email / [x] Marketing / at the``)
    inner = [t for t in range(o.start + 1, o.end) if out.toks[t].box]
    exact = o.end - o.start + 1 - len(inner) == words
    return inner[0] if len(inner) == 1 and exact and not claimed[inner[0]] else -1


def _marked_declaration(out: Out, o: Occ, it: Item, items: list[Item]) -> bool:
    """Read an isolated leading X on a complete checkbox declaration."""
    cell = out.cells[out.tcell[o.start]]
    if not (
        o.start == cell.first + 1
        and o.end == cell.last
        and o.end - o.start >= 5
        and re.match(r"^X[ \t]+", cell.text.strip()) is not None
        and _span_keys(out, o) == word_keys(it.label)
    ):
        return False
    if cell.table < 0:
        return True
    row = out.grids[cell.table][cell.row]
    if not any(ci >= 0 and out.cells[ci].last >= out.cells[ci].first for ci in row[: cell.col]):
        return True

    # Later cells can start with the answer to an adjacent numbered field.
    # Require every populated cell to match the ordered sibling labels.
    # A truncated row needs two preceding siblings before the final mark.
    if not it.ctx or len(row) < 2:
        return False
    siblings = [tuple(word_keys(t.label)) for t in items if t.kind == "box" and t.ctx == it.ctx and t.page == it.page]
    row = [ci for ci in row if ci >= 0 and out.cells[ci].last >= out.cells[ci].first]
    if len(set(siblings)) != len(siblings):
        return False
    if len(row) < len(siblings) and len(row) >= 3 and row[-1] == out.tcell[o.start]:
        siblings = siblings[: len(row)]
    if len(siblings) != len(row):
        return False
    for ci, caption in zip(row, siblings, strict=True):
        if not caption:
            return False
        c = out.cells[ci]
        first = c.first + int(ci == out.tcell[o.start])
        if tuple(out.toks[j].key for j in range(first, c.last + 1)) != caption:
            return False
    return True


def _state_word(out: Out, o: Occ, stop: list[bool], standalone: bool) -> bool | None:
    cell = out.tcell[o.end]
    run = _run(out, o.end + 1, stop, cell)
    run = _skip_label_tail(out, cell, out.toks[o.end].end, run)
    if not run:
        return None
    keys = [out.toks[t].key for t in run[:2]]
    # Yes / No after an option needs a colon (``Single: Yes``); bare, it may be the next option's label
    text = out.cells[cell].text
    yes_no = standalone or ":" in text[out.toks[o.end].end : out.toks[run[0]].start]
    for compact in ("".join(keys), keys[0]):  # "not checked" before "x" / "true"
        if compact in CHECK_WORDS or (yes_no and compact in YES_WORDS):
            return True
        if compact in UNCHECK_WORDS or (yes_no and compact in NO_WORDS):
            return False
    return None


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _cell_keys(out: Out, cell: int) -> list[str]:
    return [out.toks[t].key for t in _cell_tokens(out, cell)]


def _dropped_blank_columns(
    ref: Reference,
    tid: int,
    out: Out,
    ot: int,
    rowmap: dict[int, int],
    colmap: dict[int, int],
    head_col: int,
    width: int,
) -> set[int]:
    """Reference data columns of a row-header table that the output left out: columns blank in every row (a
    spacer between a row header and its codes), taken only when the output grid is narrower by exactly their
    number and the output cells where they would sit hold words in at least half of the rows (the remaining
    columns shifted left). Their blank fields read as blank."""
    rt = ref.tables[tid]
    missing = rt.ncols - (width - head_col)
    if missing <= 0 or not rowmap:
        return set()
    filled = {it.col for it in ref.items if it.table == tid and not (it.kind == "text" and it.value is None)}
    blank = [c for c in range(1, rt.ncols) if c not in colmap and c not in filled]
    if len(blank) != missing:
        return set()
    for c in blank:
        cells = [_grid_cell(out, ot, orow, head_col + c) for orow in rowmap.values()]
        worded = sum(1 for cell in cells if cell >= 0 and _cell_keys(out, cell))
        if 2 * worded < len(cells):
            return set()
    return set(blank)


def _columns_by_value(
    ref: Reference, tid: int, out: Out, ot: int, rowmap: dict[int, int], colmap: dict[int, int], cols: range
) -> dict[int, int]:
    """Reference columns not in ``colmap`` -> the output column (of ``cols``, each taken once) whose cells in the
    mapped rows hold the most of the column's values exactly; a column with no such value is left out."""
    hits: Counter[tuple[int, int]] = Counter()
    for it in ref.items:
        if it.table == tid and it.kind == "text" and it.value and it.col not in colmap and it.row in rowmap:
            want = "".join(word_keys(it.value))
            for oc in cols:
                cell = _grid_cell(out, ot, rowmap[it.row], oc)
                if want and cell >= 0 and "".join(_cell_keys(out, cell)) == want:
                    hits[(it.col, oc)] += 1
    found: dict[int, int] = {}
    for (c, oc), _ in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0])):
        if c not in found and oc not in found.values() and oc not in colmap.values():
            found[c] = oc
    return found


def _table_totals(ref: Reference, out: Out, occ: list[Occ | None]) -> tuple[dict[int, int], set[int]]:
    """Return verified footer amount cells and fields with repeated captions."""
    if not ref.tables or not ref.page_text:
        return {}, set()
    totals: dict[int, int] = {}
    repeated: set[int] = set()
    for x, it in enumerate(ref.items):
        if not x or ref.items[x - 1].table < 0 or it.table >= 0 or it.kind != "text" or not (hit := occ[x]):
            continue
        c = out.cells[out.tcell[hit.start]]
        label = word_keys(it.label)
        if c.table < 0 or hit.start != c.first or len(label) < 6 or _span_keys(out, hit) != label[1:]:
            continue
        copies = [i for i in range(len(out.cells)) if _cell_keys(out, i)[: len(label) - 1] == label[1:]]
        if len(copies) != 1:
            if not copies or any(out.cells[i].table != c.table or out.cells[i].col != c.col for i in copies):
                continue
            c = out.cells[copies[0]]
            repeated.add(x)
        row = out.grids[c.table][c.row]
        if -1 in row or any(out.cells[j].text.strip() for j in row[: c.col]):
            continue
        rest = [i for i in row[c.col + 1 :] if not out.cells[i].colspanned]
        if len(rest) < 2 or rest[0] == row[c.col + 1] or any(out.cells[j].rowspanned for j in rest):
            continue
        lines = ref.page_text.splitlines()
        caption = word_keys(c.text)
        if (
            _cell_keys(out, rest[1]) == label[:1]
            and not any(out.cells[j].text.strip() for j in rest[2:])
            and sum(word_keys(line) == caption + label[:1] for line in lines) == 1
        ):
            totals[x] = rest[0]
            continue
        # A summary instruction may continue below the arrow and ID.
        # Verify both printed lines and the numbered amount column before
        # treating an intervening empty cell as spacing.
        if len(rest) == 3 and not (out.cells[rest[0]].text.strip() or out.cells[rest[0]].blank_input):
            rest = rest[1:]
        if len(rest) != 2 or _cell_keys(out, rest[1]) != label[:1] or not label[-1].isdigit():
            continue
        head = _grid_cell(out, c.table, 0, out.cells[rest[0]].col)
        if head < 0 or _cell_keys(out, head)[:1] != label[-1:]:
            continue
        matches = 0
        for line, after in zip(lines, lines[1:], strict=False):
            before, arrow, code = line.partition("►")
            if arrow and word_keys(code) == label[:1] and word_keys(before + " " + after) == caption:
                matches += 1
        if matches == 1:
            totals[x] = rest[0]
    # A repeated total is ambiguous, but its caption still ends the
    # table. Its empty cells cannot replace missing body rows.
    return totals, repeated


def _matching_stub_ids(ref: Reference, tid: int, out: Out, grid: list[list[int]], header: int) -> bool:
    """A two-cell first header may cover both a printed counter and an answer cell."""
    rt = ref.tables[tid]
    if rt.nrows < 2 or header < 0 or len(grid) <= header + rt.nrows or not ref.page_text:
        return False
    ids = {it.row: it.pid for it in ref.items if it.table == tid and it.pid and it.col == rt.ncols - 1}
    if ids != {n: str(n + 1) for n in range(rt.nrows)}:
        return False
    if any(
        row and row[0] >= 0 and re.fullmatch(r"[0-9]+\.", out.cells[row[0]].text.strip())
        for row in grid[header + rt.nrows + 1 : header + rt.nrows + 2]
    ):
        return False
    for n, pid in ids.items():
        row = grid[header + n + 1]
        if len(row) != rt.ncols + 1 or any(j < 0 or _merged_cell(out, j) for j in row):
            return False
        # The source repeats the same identifier at both ends of each row.
        # Neither the number alone nor an ordinary sequence proves ownership.
        if (
            out.cells[row[0]].text.strip() != pid + "."
            or not out.cells[row[-1]].text.strip().startswith(pid + ". ")
            or not re.search(rf"^{pid}\. +(?:.*? +)?{pid}\.(?: |$)", ref.page_text, re.M)
        ):
            return False
    return True


def map_table(
    ref: Reference, tid: int, out: Out, occ: list[Occ | None], stop: list[bool], totals: dict[int, int] | None = None
) -> tuple[int, dict[int, int], dict[int, int], bool]:
    """(output table, ref col -> output col, ref row -> output row, rows out of order) for a reference table."""
    rt = ref.tables[tid]
    votes: dict[int, int] = {}
    flat = 0  # captions and row headers located outside any output table
    for x in rt.captions + rt.rowheads:
        if x >= 0 and (xo := occ[x]) is not None:
            vc = out.cells[out.tcell[xo.start]]
            if vc.table >= 0:
                votes[vc.table] = votes.get(vc.table, 0) + 1
            else:
                flat += 1
    if not votes:
        return -1, {}, {}, False
    if max(votes.values()) == 1 and flat >= 2:
        # one caption in a grid while the others sit in plain text and the grid holds none of the table's
        # values: a table written flat sharing a caption
        grid_keys = {"".join(_cell_keys(out, c)) for row in out.grids[max(votes, key=votes.__getitem__)] for c in row}
        if not any((k := "".join(word_keys(it.value or ""))) and k in grid_keys for it in ref.items if it.table == tid):
            return -1, {}, {}, False
    ot = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    colmap: dict[int, int] = {}
    opens: dict[int, bool] = {}  # ref column -> its output cell opens with its caption
    header = -1
    # captions printed once in a header table over caption-less sub-tables (``Currency table B``): the sub-table
    # whose first row opens a cell with this table's own worded label (the section anchor right before it) holds
    # its rows, columns by position, unless the voted grid already holds some of the table's values
    a = min(x for x, it in enumerate(ref.items) if it.table == tid) - 1
    grid_keys = {"".join(_cell_keys(out, c)) for row in out.grids[ot] for c in row}
    rows_found = any(
        (k := "".join(word_keys(it.value or ""))) and k in grid_keys for it in ref.items if it.table == tid
    )
    if not rows_found and a >= 0 and ref.items[a].kind == "anchor" and ref.items[a].role == "section":
        keys = word_keys(ref.items[a].label)
        index = {k: [j for j, t in enumerate(out.toks) if t.key == k and not t.box] for k in set(keys)}
        hits = [
            out.cells[out.tcell[o.start]]
            for o in _candidates(a, keys, out, index, at_start=True)
            if o.q >= 1 - 1e-9 and out.cells[out.tcell[o.start]].table >= 0
        ]
        lt = hits[0].table if len(hits) == 1 and hits[0].row == 0 else -1
        if (
            lt >= 0
            and lt not in votes
            and sum(_weight(k) for k in keys if not _isdigits(k)) >= 2  # a bare number such as ``(1)`` names no table
            and len(out.grids[lt]) > 1
            and max(len(r) for r in out.grids[lt]) == rt.ncols
        ):
            ot, header = lt, 0
    for c, x in enumerate(rt.captions):
        if x >= 0 and (xo := occ[x]) is not None:
            oc = out.cells[out.tcell[xo.start]]
            if oc.table == ot:
                # a colspan caption (INSURER(S) AFFORDING COVERAGE over INSURER A : | Auto-Owners ...) maps to the
                # span slot whose cells below hold most of the column's values, the first on a tie; sub-fields
                # (DD MM YY, one reference row per slot) under one caption keep the first slot
                span = [oc.col]
                while (cell := _grid_cell(out, ot, oc.row, span[-1] + 1)) >= 0 and out.cells[cell].colspanned:
                    span.append(span[-1] + 1)
                col_items = [
                    (it.row, it.value) for it in ref.items if it.table == tid and it.col == c and it.kind == "text"
                ]
                vals = {"".join(word_keys(v)) for _, v in col_items if v} - {""}
                grid = out.grids[ot]
                subfields = len({r for r, _ in col_items}) < len(col_items)
                colmap[c] = (
                    oc.col
                    if len(span) == 1 or subfields
                    else max(
                        span,
                        key=lambda col: (
                            sum(
                                1
                                for r in range(oc.row + 1, len(grid))
                                if (cell := _grid_cell(out, ot, r, col)) >= 0 and "".join(_cell_keys(out, cell)) in vals
                            ),
                            -col,
                        ),
                    )
                )
                keys = _cell_keys(out, out.tcell[xo.start])
                full, alts = _phrase(ref.items[x].label)
                opens[c] = any(keys[: len(f)] == f for f in [full, *alts] if f)
                header = max(header, oc.row)
    # two captions in one output cell: a caption found inside another column's header text gives way to it
    for c in [c for c in colmap if not opens[c]]:
        if any(d != c and colmap[d] == colmap[c] and opens[d] for d in colmap):
            del colmap[c]  # the column falls back to its position below
    rowmap: dict[int, int] = {}
    head_cols: dict[int, int] = {}
    for r, x in enumerate(rt.rowheads):
        if x >= 0 and (xo := occ[x]) is not None:
            oc = out.cells[out.tcell[xo.start]]
            if oc.table == ot:
                rowmap[r] = oc.row
                head_cols[oc.col] = head_cols.get(oc.col, 0) + 1
    # the column most row headers sit in (section titles written as a rowspan column left of them are fewer)
    head_col = max(head_cols, key=lambda col: (head_cols[col], -col)) if head_cols else -1
    grid = out.grids[ot]
    width = max((len(r) for r in grid), default=0)
    if head_col >= 0:
        # row-header tables: data columns follow the header column in order (-1: a blank column left out)
        dropped = _dropped_blank_columns(ref, tid, out, ot, rowmap, colmap, head_col, width)
        # fewer output columns than reference ones: positions do not line up, columns map by their values
        narrow = width - head_col < rt.ncols - len(dropped)
        if narrow:
            colmap.update(_columns_by_value(ref, tid, out, ot, rowmap, colmap, range(head_col + 1, width)))
        pos = head_col
        for c in range(1, rt.ncols if not narrow else 0):
            if c in dropped:
                colmap[c] = -1
                continue
            pos += 1
            if c not in colmap and pos < width:
                colmap[c] = pos
    elif len(colmap) < rt.ncols and rt.ncols == width:
        for c in range(rt.ncols):
            colmap.setdefault(c, c)
    # A missing rowspan can shift two subheadings one place left.
    # Require the exact parent span and ordered sublabels, both neighboring
    # columns in place and the full reference width before correcting it.
    if width == rt.ncols and header > 0 and not rowmap and all(len(row) == width for row in grid[header + 1 :]):
        for c in range(1, width - 2):
            if [colmap.get(k) for k in range(c - 1, c + 3)] != [c - 1, c - 1, c, c + 2]:
                continue
            parent, sub = grid[header - 1], grid[header]
            if len(parent) != width or len(sub) <= c or -1 in parent[c : c + 3] or -1 in sub[c - 1 : c + 1]:
                continue
            if (
                not out.cells[parent[c + 1]].colspanned
                or out.cells[parent[c]].colspanned
                or out.cells[parent[c + 2]].colspanned
            ):
                continue
            title = _cell_keys(out, parent[c])
            names = [_cell_keys(out, i) for i in sub[c - 1 : c + 1]]
            if (
                title
                and all(names)
                and names[0] != names[1]
                and all(
                    (x := rt.captions[j]) >= 0 and word_keys(ref.items[x].label) == title + name
                    for j, name in enumerate(names, c)
                )
            ):
                colmap[c], colmap[c + 1] = c, c + 1
    if not colmap:
        return -1, {}, {}, False
    reordered = False
    if not rowmap:
        # order-preserving alignment of reference rows to output rows below the header
        ref_rows: dict[int, dict[int, list[str]]] = {}
        for it in ref.items:
            if it.table == tid and it.kind == "text" and it.row >= 0:
                ref_rows.setdefault(it.row, {})[it.col] = word_keys(it.value) if it.value else []
        # A parser can concatenate two tables. Several distinct column
        # captions of the next table close the current set of answer rows.
        end = len(grid)
        if tid + 1 < len(ref.tables):
            heads: dict[int, set[int]] = {}
            for x in ref.tables[tid + 1].captions:
                if x >= 0 and (hit := occ[x]):
                    heading = out.cells[out.tcell[hit.start]]
                    if heading.table == ot and heading.row > header:
                        heads.setdefault(heading.row, set()).add(heading.col)
            end = min((row for row, cols in heads.items() if len(cols) >= 2), default=end)
        for x, ci in (totals or {}).items():
            summary = out.cells[ci]
            if ref.items[x - 1].table == tid and summary.table == ot and summary.row > header:
                end = min(end, summary.row)
        orows = list(range(header + 1, end))
        nr = rt.nrows
        sims = [[0.0] * len(orows) for _ in range(nr)]
        for r in range(nr):
            cells = ref_rows.get(r, {})
            for b, orow in enumerate(orows):
                s = 0.0
                for c, keys in cells.items():
                    ocol = colmap.get(c)
                    if ocol is None:
                        continue
                    cell = _grid_cell(out, ot, orow, ocol)
                    got = _cell_keys(out, cell) if cell >= 0 else []
                    ce, cg = "".join(keys), "".join(got)
                    if keys and ce == cg:
                        s += 1.0
                    elif not keys and _is_blank(got):
                        s += 0.25
                    elif keys and got and _ratio(ce, cg) >= 0.5:
                        s += 0.5 * _ratio(ce, cg)  # a misread cell still ties its row
                sims[r][b] = s
        best = [[0.0] * (len(orows) + 1) for _ in range(nr + 1)]
        for r in range(nr - 1, -1, -1):
            for b in range(len(orows) - 1, -1, -1):
                take = best[r + 1][b + 1] + sims[r][b] if sims[r][b] > 0 else -1.0
                best[r][b] = max(best[r + 1][b], best[r][b + 1], take)
        r = b = 0
        while r < nr and b < len(orows):
            if sims[r][b] > 0 and best[r][b] == best[r + 1][b + 1] + sims[r][b]:
                rowmap[r] = orows[b]
                r += 1
                b += 1
            elif best[r + 1][b] >= best[r][b + 1]:
                r += 1
            else:
                b += 1
        # rows written in another order: a best-match assignment far better than the order-preserving one
        w_order = sum(sims[r][orows.index(b)] for r, b in rowmap.items())
        greedy: dict[int, int] = {}
        taken: set[int] = set()
        for _, r, b in sorted((-sims[r][b], r, b) for r in range(nr) for b in range(len(orows)) if sims[r][b] > 0):
            if r not in greedy and b not in taken:
                greedy[r] = b
                taken.add(b)
        w_greedy = sum(sims[r][b] for r, b in greedy.items())
        if w_greedy > max(w_order + REORDER_GAIN, REORDER_RATIO * w_order) + 1e-9:
            rowmap = {r: orows[b] for r, b in greedy.items()}
            seq = [rowmap[r] for r in sorted(rowmap)]
            reordered = any(seq[i] > seq[i + 1] for i in range(len(seq) - 1))
    return ot, colmap, rowmap, reordered


def _spanned_amount_cells(
    out: Out, head: Occ, table: int, row: int, col: int, colmap: dict[int, int], rowmap: dict[int, int], pid: str
) -> list[int]:
    """A single logical column may use different physical cells beneath one merged header."""
    h = out.cells[out.tcell[head.start]]
    if h.table != table or len(rowmap) < 2 or h.row + 1 != min(rowmap.values()) or h.col > colmap[col]:
        return []
    end = h.col + 1
    while (idx := _grid_cell(out, table, h.row, end)) >= 0 and out.cells[idx].colspanned:
        end += 1
    if end == h.col + 1 or end <= colmap[col] or any(h.col <= v < end for k, v in colmap.items() if k != col):
        return []
    slots = out.grids[table][rowmap[row]][h.col : end]
    if len(slots) != end - h.col or any(i < 0 or _merged_cell(out, i) or out.cells[i].fill for i in slots):
        return []
    # When a heading spans an exact printed ID and its entry column,
    # keep the mapped entry even if the ID itself looks like a decimal.
    if pid and len(slots) == 2 and colmap[col] == h.col + 1 and out.cells[slots[0]].text.strip() == pid:
        return []
    populated = [i for i in slots if out.cells[i].text.strip()]
    if any(not re.fullmatch(r"[-+−]?\d[\d,. ]*[.,]\d{2}", out.cells[i].text.strip()) for i in populated):
        return []
    return populated


def stacked_cells(ref: Reference, tid: int, out: Out) -> dict[tuple[int, int], int]:
    """(ref row, ref col) -> output value cell for a reference table the output wrote as repeated blocks, one
    per row, each repeating the column captions with the values under them (``8. Dependent's SSN`` | ... then a
    value row, then ``9. Dependent's SSN`` ...). A column caption printed once per reference row (a printed id
    such as ``8.`` may precede it) gives its r-th occurrence to row r; the value is the cell below it. Columns
    whose caption count differs from the row count, or with an occurrence outside an output table, are left out:
    caption-per-line blocks (``Date: <empty>``) are read by the caption chain."""
    rt = ref.tables[tid]
    found: dict[tuple[int, int], int] = {}
    if rt.nrows < 2:
        return found
    col_forms: dict[int, list[str]] = {}
    for c, x in enumerate(rt.captions):
        if x >= 0:
            full, alts = _phrase(ref.items[x].label)
            col_forms[c] = ["".join(k) for k in [full, *alts] if k]
    every_form = {f for fs in col_forms.values() for f in fs}
    for c, forms in col_forms.items():
        hits: list[int] = []
        for ci in range(len(out.cells)):
            keys = _cell_keys(out, ci)
            for _ in range(2):
                if len(keys) > 1 and _LINE_NO.match(keys[0]):
                    keys = keys[1:]
            if keys and "".join(keys) in forms:
                hits.append(ci)
        if len(hits) != rt.nrows or any(out.cells[ci].table < 0 for ci in hits):
            continue
        vals = [_grid_cell(out, out.cells[ci].table, out.cells[ci].row + 1, out.cells[ci].col) for ci in hits]
        if any(v >= 0 and "".join(_cell_keys(out, v)).startswith(f) for v in vals for f in every_form):
            continue  # a caption (with or without its value) under the caption: not a caption-over-value layout
        first_row = out.grids[out.cells[hits[0]].table][0]
        opens_with_caption = any("".join(_cell_keys(out, ci)).startswith(f) for ci in first_row for f in every_form)
        ends_on_caption = vals[-1] < 0 and out.cells[hits[-1]].table == out.cells[hits[-2]].table
        if ends_on_caption or not opens_with_caption:
            continue  # a grid that opens with values, or closes on its captions, writes values above its captions
        for r, val in enumerate(vals):
            if val >= 0:
                found[(r, c)] = val
    return found


def _caption_spans(forms: dict[int, list[list[str]]], out: Out, cell: int) -> list[tuple[int, int, int]]:
    """(column, first, end) of each column caption (``forms``: column -> caption key forms) written in an output
    cell, as positions in the cell's word tokens, when the cell opens with one (up to two printed ids such as
    ``9.`` may precede it); [] for a cell that does not open with a caption."""
    keys = _cell_keys(out, cell)
    lead = 0
    while lead < 2 and len(keys) > lead + 1 and _LINE_NO.match(keys[lead]):
        lead += 1
    spans: list[tuple[int, int, int]] = []
    for c, fs in forms.items():
        for i in range(len(keys)):
            n = max((len(f) for f in fs if keys[i : i + len(f)] == f), default=0)
            if n:
                spans.append((c, i, i + n))
                break
    spans.sort(key=lambda s: (s[1], -s[2]))
    return spans if spans and spans[0][1] <= lead else []


@dataclass
class RowBlocks:
    """Output rows of each reference row in a grid that repeats the column captions in every row's block."""

    forms: dict[int, list[list[str]]]  # column -> caption key forms
    blocks: dict[int, tuple[int, int]]  # ref row -> (first output row, end row)
    heads: dict[int, tuple[int, int]]  # column -> (row offset in a block, output column) of a stacked header


def row_blocks(
    ref: Reference,
    tid: int,
    out: Out,
    occ: list[Occ | None],
    ot: int,
    colmap: dict[int, int],
    rowmap: dict[int, int],
) -> RowBlocks:
    """Blocks of output rows, one per reference row, in a grid that writes each reference row on several lines.
    Either the captions repeat in every block (``9. Dependent's SSN`` | ``Dependent's date of birth`` over their
    values, then ``Dependent's first name`` | ... over theirs), or the header itself is stacked: two captions
    located in the same output column on different header rows (``Box b - EIN`` over ``Box 15 - Employer's ID``),
    each data row then has one line per header row. A block starts at the caption row printed with the reference
    row's id (``9.``); without such ids, at the r-th output row opening with the top-left caption when there is one
    such row per reference row, else at the row's mapped output row, in both cases only when two of the row's cells
    open with captions or the header is stacked. It ends where the next block starts."""
    rt = ref.tables[tid]
    forms: dict[int, list[list[str]]] = {}
    for c, x in enumerate(rt.captions):
        if x >= 0:
            full, alts = _phrase(ref.items[x].label)
            forms[c] = [f for f in [full, *alts] if f]
    grid = out.grids[ot]
    starts: dict[int, int] = {}
    ids = {r: word_keys(ref.items[x].label) for r, x in enumerate(rt.rowheads) if x >= 0}
    for orow, cells in enumerate(grid):
        for cell in cells:
            keys = _cell_keys(out, cell)
            for r, hk in ids.items():
                if r not in starts and hk and keys != hk and keys[: len(hk)] == hk and _caption_spans(forms, out, cell):
                    starts[r] = orow
    caps: dict[int, tuple[int, int]] = {}  # column -> (output row, output column) of its located caption
    for c, x in enumerate(rt.captions):
        o = occ[x] if x >= 0 else None
        if o is not None and out.cells[out.tcell[o.start]].table == ot:
            caps[c] = (out.cells[out.tcell[o.start]].row, out.cells[out.tcell[o.start]].col)
    stacked = any(a[1] == b[1] and a[0] != b[0] for a in caps.values() for b in caps.values())
    if not starts and caps:
        # every block reprints the top-left caption (a ``Partner name`` row over its values): block r opens at copy r
        lead = min(caps, key=lambda c: caps[c])
        opens = sorted(
            {
                orow
                for orow, cells in enumerate(grid)
                for cell in cells
                if min(_caption_spans(forms, out, cell), key=lambda s: s[1], default=(-1,))[0] == lead
            }
        )
        many = all(sum(1 for cell in grid[orow] if _caption_spans(forms, out, cell)) >= 2 for orow in opens)
        # a block with no text past its captions (a bare header row) opens only a reference row with no values
        filled = {it.row for it in ref.items if it.table == tid and it.row >= 0 and it.value}
        ends = [*opens[1:], len(grid)]
        bare = [
            r
            for r, orow in enumerate(opens)
            if not any(
                len(_cell_keys(out, c)) > max((sp[2] for sp in _caption_spans(forms, out, c)), default=0)
                for row in grid[orow : ends[r]]
                for c in row
            )
        ]
        if len(opens) == rt.nrows >= 2 and opens[0] == caps[lead][0] and (stacked or many):
            if not filled & set(bare):
                starts = dict(enumerate(opens))
            else:
                # skip the bare rows; each other copy opens the reference row with the most values in its row
                vals = [(it.row, word_keys(it.value)) for it in ref.items if it.table == tid and it.value]
                for orow in (o for r, o in enumerate(opens) if r not in bare):
                    keys = [k for c in grid[orow] for k in _cell_keys(out, c)]
                    hits = Counter(
                        r
                        for r, vk in vals
                        if r not in starts and vk and any(keys[i : i + len(vk)] == vk for i in range(len(keys)))
                    )
                    top = hits.most_common(2)
                    if top and (len(top) == 1 or top[0][1] > top[1][1]):
                        starts[top[0][0]] = orow  # a tie leaves the copy unmapped
    if not starts:
        for r, orow in rowmap.items():
            if stacked or sum(1 for cell in grid[orow] if _caption_spans(forms, out, cell)) >= 2:
                starts[r] = orow
    rows = sorted(set(starts.values()))
    blocks = {r: (s, next((n for n in rows if n > s), len(grid))) for r, s in starts.items()}
    first_row = min((rc[0] for rc in caps.values()), default=0)
    heads = {c: (rc[0] - first_row, rc[1]) for c, rc in caps.items()} if stacked else {}
    return RowBlocks(forms, blocks, heads)


def block_reading(rb: RowBlocks, out: Out, ot: int, row: int, col: int, mapped: int | None = None) -> Reading | None:
    """Value of reference cell (row, col) inside its row's block: the rest of the cell holding the column's caption
    (up to the next caption), else the cell below it in the block; when the block does not print the caption, the
    cell at the caption's place in a stacked header, else the cell the table mapping gives (``mapped``, -1 = outside
    the grid; a caption there reads as no value). None when none exists."""
    start, end = rb.blocks[row]
    grid = out.grids[ot]
    twins = [c for c, f in rb.forms.items() if f == rb.forms.get(col)]  # columns printing the same caption
    for orow in range(start, end):
        seen = 0
        for ocol, cell in enumerate(grid[orow]):
            spans = _caption_spans(rb.forms, out, cell)
            own = [s for s in spans if s[0] == col]
            if not own:
                continue
            seen += 1
            if seen <= twins.index(col):
                continue  # the k-th copy of a caption shared by k columns belongs to the k-th of them
            words = _cell_tokens(out, cell)
            stop = min((s[1] for s in spans if s[1] >= own[0][2]), default=len(words))
            toks = words[own[0][2] : stop]
            if not toks and orow + 1 < end:
                below = _grid_cell(out, ot, orow + 1, ocol)
                if below >= 0 and not _caption_spans(rb.forms, out, below):
                    toks = _cell_tokens(out, below)
                    # captions merged in one cell share the value cell below: it may belong to the other one
                    return Reading(toks, _span_text(out, toks), weak=len(spans) > 1)
            return Reading(toks, _span_text(out, toks))
    if col in rb.heads and start + rb.heads[col][0] < end:
        cell = _grid_cell(out, ot, start + rb.heads[col][0], rb.heads[col][1])
        if cell >= 0 and not _caption_spans(rb.forms, out, cell):
            toks = _cell_tokens(out, cell)
            return Reading(toks, _span_text(out, toks))
    if mapped is not None:
        toks = [] if mapped < 0 or _caption_spans(rb.forms, out, mapped) else _cell_tokens(out, mapped)
        return Reading(toks, _span_text(out, toks))
    return None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class Event:
    kind: str
    cls: str
    lane: str
    label: str
    expected: str
    got: str
    group: str
    item: int = -1
    charged: bool = True


@dataclass
class FormsResult:
    score: float
    proportional: float
    floor: float
    coverage: float
    lanes: dict[str, float | None]
    atoms: int
    located: int
    events: list[Event]
    source: str
    unscorable: int = 0
    states: list[dict[str, Any]] = field(default_factory=list)
    extras: int = 0  # invented fields or selections on explicitly audited lines
    ids_found: int = 0  # located fields whose printed id came back with the caption
    ids_total: int = 0  # located fields that have a printed id

    def counts(self) -> dict[str, int]:
        c = {"critical": 0, "major": 0, "minor": 0}
        for e in self.events:
            if e.charged and e.cls in c:
                c[e.cls] += 1
        return c

    def metadata(self, max_examples: int = 25) -> dict[str, Any]:
        from parse_bench.evaluation.metric_policy import atom_inputs

        kinds: dict[str, int] = {}
        for e in self.events:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        ordered = sorted(self.events, key=lambda e: (-SEV_ORDER.get(e.cls, 0), not e.charged))
        return {
            "policy_inputs": atom_inputs(self.events, "forms"),
            "proportional": self.proportional,
            "floor": self.floor,
            "coverage": self.coverage,
            "atoms": self.atoms,
            "located": self.located,
            "lanes": self.lanes,
            "events": self.counts(),
            "event_kinds": kinds,
            "uncharged_repeats": sum(1 for e in self.events if not e.charged),
            "event_examples": [
                {
                    "kind": e.kind,
                    "severity": e.cls,
                    "field": e.label[:120],
                    "expected": e.expected[:120],
                    "output": e.got[:160],
                    "charged": e.charged,
                }
                for e in ordered[:max_examples]
            ],
            "reference": self.source,
            "unscorable_reference_items": self.unscorable,
            "extra_fields": self.extras,
            "printed_ids": {"found": self.ids_found, "with_id": self.ids_total},
        }


def _lane(it: Item) -> str:
    if it.kind == "box":
        return "checkboxes"
    if it.kind == "sig":
        return "signatures"
    return "filled" if it.value is not None else "empty"


def _show(it: Item) -> str:
    if it.kind == "box":
        return "[x]" if it.state else "[ ]"
    if it.kind == "sig":
        return "signed" if it.state else "unsigned"
    return it.value if it.value is not None else "(blank)"


_LOST_KINDS = frozenset({"value lost", "field missing", "value without its caption"})


def _range_total(it: Item, out: Out) -> Reading | None:
    """Read an inline total after its caption, dotted field ID and printed box range."""
    match = re.fullmatch(r"([0-9]{1,3}\.[0-9]{1,3})\s+(.+)", it.label)
    if not match or it.ctx or it.location:
        return None
    caption = word_keys(match[2])
    readings = []
    for c in out.cells:
        if c.table >= 0 or c.last < c.first + len(caption):
            continue
        code = c.first + len(caption)
        if [t.key for t in out.toks[c.first : code]] != caption:
            continue
        tail = c.text[out.toks[code].start :]
        prefix = re.match(
            re.escape(match[1]) + r"\s*[$€£¥]\s*boxes\s+\d{1,3}\.\d{1,3}\s+to\s+\d{1,3}\.\d{1,3}(?=\s|$)", tail, re.I
        )
        if prefix:
            start = out.toks[code].start + prefix.end()
            toks = [j for j in range(code, c.last + 1) if out.toks[j].start >= start]
            readings.append(Reading(toks, _strip(c.text[start:])))
    return readings[0] if len(readings) == 1 else None


def _calculation_rows(
    out: Out, headings: dict[tuple[str, ...], tuple[int, str, str]], paper: str
) -> dict[int, Reading | None]:
    """A heading can precede instructions and a separate 'code – amount • line' row."""
    if not headings:
        return {}
    results: dict[int, Reading | None] = {}
    amounts: Counter[int] = Counter()
    active = None
    code_counts = Counter(t.key for t in out.toks)
    for ci, c in enumerate(out.cells):
        # A printed equation may put its title, code, operator, amount
        # and line number on separate lines. Require every piece.
        if c.table < 0 and c.first == c.last and c.text.strip().isdigit() and code_counts[c.text.strip()] == 1:
            before = [q for q in out.cells[max(0, ci - 4) : ci] if q.text.strip()]
            for n in (1, 2):
                if len(before) < n or any(cell.table >= 0 for cell in before[-n:]):
                    break
                key = tuple(word_keys(" ".join(cell.text for cell in before[-n:])))
                if key in headings and headings[key][1] == c.text.strip():
                    active = headings[key]
                    break
        if c.text.startswith("#") and (not active or active[1] not in c.text):
            active = None
        if ":" in c.text:
            title = tuple(word_keys(c.text.partition(":")[0]))
            if title in headings:
                active = headings[title]
        if active is None or c.last < c.first:
            continue
        x, code, line = active
        # Some forms repeat the field code in the last instruction.
        # The answer can follow that instruction after the two margin
        # identifiers move to its start or immediately before its colon.
        if c.table < 0 and ":" in c.text and c.text.count(code) == 2:
            text, _, suffix = c.text.rpartition(":")
            prefix = word_keys(text)
            target = c
            if not suffix.strip("* ") and ci + 1 < len(out.cells):
                target = out.cells[ci + 1]
                suffix = target.text.partition(":")[2] if target.text.strip().startswith("- :") else ""
            amount = re.fullmatch(r"[ *]*([+−–-]?) *(\d[\d,]*\.\d{2})\s*", suffix)
            if amount and target.table < 0:
                for printed in paper.splitlines():
                    if printed.count(code) != 2:
                        continue
                    words = word_keys(printed)
                    if len(words) < 6 or words[-3:] != [code, code, line]:
                        continue
                    prompt = words[:-2]
                    if prefix in (words, [line, code, *prompt]) or (prefix == [code, *prompt] and f"[{code}]" in text):
                        nxt = _next_cell(out, ci + int(target is not c))
                        if nxt >= 0 and re.fullmatch(r"[ *:−+-]*\d[\d,.]*\s*", out.cells[nxt].text):
                            results[x] = None
                            continue
                        if prefix == words:
                            amounts[x] += 1
                        tokens = [
                            j
                            for j in range(target.first, target.last + 1)
                            if out.toks[j].start >= target.text.rindex(":") + 1
                        ]
                        rd = Reading(tokens, ("-" if amount[1] in ("−", "-") else "") + amount[2])
                        results[x] = rd if x not in results else None
        for start in range(c.first, c.last + 1):
            if out.toks[start].key != code:
                continue
            # A second copy can omit the line ID. Count decimal amounts
            # immediately after the field code even on those partial rows.
            if start + 2 < len(out.toks) and out.tcell[start + 1] == out.tcell[start + 2]:
                whole, cents = out.toks[start + 1 : start + 3]
                cell = out.cells[out.tcell[start + 1]]
                if whole.key.isdigit() and cell.text[whole.end : cents.start] in (".", ","):
                    amounts[x] += 1
            # Keep the amount together. A line ID can be in a separate
            # column or on its own line, never in the next table row.
            for end in range(start + 3, min(start + 7, len(out.toks))):
                if out.toks[end].key != line or out.tcell[end] > ci + 6:
                    continue
                last = out.cells[out.tcell[end]]
                if last.table != c.table or last.row != c.row or end != last.last:
                    continue
                cells = out.cells[ci : out.tcell[end] + 1]
                raw = " ".join(cell.text for cell in cells)[out.toks[start].end :].strip().strip("* ")
                raw = " ".join(raw.replace("**", "").replace("$$", "").split())
                amount = re.fullmatch(
                    r"\.? *([+−–—=-]?) *(\d[\d,]*\.\d{2}) *(?:[—–] *(?:line )?)?[•·⚫.]? *" + line, raw
                )
                if amount:
                    sign = "-" if amount[1] in ("−", "-") else ""
                    rd = Reading(list(range(start + 1, end)), sign + amount[2])
                    results[x] = rd if x not in results else None
    return {x: rd for x, rd in results.items() if amounts[x] == 1}


def _inline_numbered_amounts(ref: Reference, out: Out, ids: Counter[str]) -> dict[int, Reading | None]:
    """Bind a flattened amount row by its exact caption, field code and line number.

    A label like "12345 (6) Tax due" prints its code by the answer and
    its line number at either margin. A line with no code must still end
    in its own number. Only consume one explicit answer or blank.
    """
    if ref.source != "rules":
        return {}
    slots: dict[str, list[tuple[int, list[str], str]]] = {}
    grid_slots: dict[str, list[tuple[int, list[str], str]]] = {}
    direct: dict[str, tuple[int, list[str]]] = {}
    carry_rows: set[int] = set()
    headings: dict[tuple[str, ...], tuple[int, str, str]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell or it.ctx:
            continue
        m = re.fullmatch(r"([0-9]{1,5}) +(?:\(([0-9]{1,3})\) +)?(.+)", it.label)
        if not m or ids[m[1]] != 1 or (m[2] and len(m[1]) < 4):
            continue
        keys = word_keys(m[3])
        if not any(k.isalpha() for k in keys):
            continue
        code, line = (m[1], m[2] or "") if len(m[1]) >= 4 else ("", m[1])
        direct[m[1]] = (x, word_keys(it.label))
        if code:
            keys.append(code)
        slots.setdefault(keys[0], []).append((x, keys, line))
        # A carry-forward caption can end with the ID of its source.
        # Its own margin number, not that source code, identifies the row.
        if not code and len(keys) >= 3 and re.fullmatch(r"\d{4,5}", keys[-1]):
            grid_slots.setdefault(keys[0], []).append((x, keys, line))
            carry_rows.add(x)
        if code and line:
            # A calculation can appear separately from the bold total.
            # Accept the complete local title only with both the field
            # code and the right-margin line number on the answer row.
            if local := re.fullmatch(r".*\d.*[.)] ([A-Z][^.()]+)", m[3]):
                title = word_keys(local[1])
                if len(title) >= 2 and all(k.isalpha() for k in title):
                    short = (x, [*title, code], line)
                    slots.setdefault(title[0], []).append(short)
                    grid_slots.setdefault(title[0], []).append(short)
            grid_slots.setdefault(keys[0], []).append((x, keys, line))
            if len(keys) >= 3:
                headings[tuple(keys[:-1])] = (x, code, line)
            slots.setdefault(line, []).append((x, [line, *keys], ""))
    if not slots:
        return {}

    formula_rows = {x for x in carry_rows if ref.items[x].label.endswith(")")}

    # Printed formulas may close with a source code in parentheses.
    # Consume its closing delimiter and leader before reading the signed amount.
    def formula_tail(x: int, tail: str) -> str:
        if x in formula_rows and tail.startswith(")"):
            return re.sub(r"^\)[.\s…]*", " ", tail)
        return tail

    repeated: dict[int, list[tuple[int | None, str]]] = {}
    results: dict[int, Reading | None] = {}
    seen: Counter[int] = Counter()
    heading: list[str] = []
    list_amounts: dict[int, tuple[str, str]] = {}
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.text.startswith("#"):
            heading = []
        if c.table >= 0 or c.last < c.first:
            continue
        keys = [out.toks[j].key for j in range(c.first, c.last + 1)]
        # A conflicting copy may print the full label in its original order.
        if keys[0] in direct:
            x, label = direct[keys[0]]
            if keys[: len(label)] == label:
                seen[x] += 1
                # A numbered list may be restated as a figure table.
                # Bind a single standalone currency line to its exact caption.
                if keys == label and re.match(r"\s*\d+\.\s+", c.text) and ci + 1 < len(out.cells):
                    amount_cell = out.cells[ci + 1]
                    after = _next_cell(out, ci + 1)
                    if (
                        amount_cell.table < 0
                        and not _BLANK_MARK.search(c.text)
                        and (answer_line := re.fullmatch(r"\s*([$£€¥])\s*([-+−]?\d[\d,]*\.\d{2})\s*", amount_cell.text))
                        and (after < 0 or not re.match(r"\s*(?:[$£€¥]|[-+−]?\d+[,.]\d{2}\s*$)", out.cells[after].text))
                    ):
                        list_amounts[x] = answer_line[1], answer_line[2]
        found: list[tuple[int, Reading]] = []
        # A calculation row can put both printed identifiers before the
        # amount, with the caption in bold above a block of instructions.
        if c.text.endswith(":**") and "**" in c.text:
            heading = keys
        if m := re.search(
            r"(?<!\w)(\d{4,5})\**\s+(?:[+=–]\s+)?•?(\d{1,3}):\**\s+([-+−]?\d[\d,]*\.\d{2}|\[_{2,}\])\s*$", c.text
        ):
            if m[1] in direct:
                x, label = direct[m[1]]
                prefix_keys = word_keys(c.text[: m.start()])
                if (
                    len(label) >= 4
                    and ref.items[x].label.startswith(f"{m[1]} ({m[2]}) ")
                    and (heading == label[2:] or prefix_keys[-len(label[2:]) :] == label[2:])
                ):
                    seen[x] += 1
                    found.append((x, _line_reading(out, c, m.start(3))))
        for x, prefix, line in slots.get(keys[0], []):
            if (
                x in formula_rows
                and keys[: len(prefix) - 1] == prefix[:-1]
                and (keys[-1] == line or keys[: len(prefix)] == prefix)
            ):
                seen[x] += 1
            if keys[: len(prefix)] != prefix or (line and keys[-1] != line):
                continue
            if x not in formula_rows:
                seen[x] += 1
            start = c.first + len(prefix)
            tail = formula_tail(x, c.text[out.toks[start - 1].end :])
            suffix = rf"\s+\**•?{line}\**" if line else r"(?:\s*•)?"
            answer = re.fullmatch(
                r"[.*)]*\s+(?:[+=]\s+|–\s+(?=\[))?(\[_{2,}\]|[-+−]?\d[\d,.]*[.,]\d{2})" + suffix + r"\s*", tail
            )
            if answer:
                found.append((x, Reading(list(range(start, c.last + 1 - bool(line))), answer[1])))
                if x in formula_rows:
                    repeated.setdefault(x, []).append((None, answer[1]))
        if len(found) == 1:
            x, reading = found[0]
            results[x] = reading
    # A numbered caption can be split over two cells. Keep the final
    # amount in its own row, including when its value is a literal zero.
    for grid in out.grids:
        unit = ""
        if grid and len(grid[0]) == 3 and grid[0][2] >= 0:
            currencies = re.findall(r"[$£€¥]", out.cells[grid[0][2]].text)
            if len(currencies) == 1:
                unit = currencies[0]
        for cells in grid:
            if len(cells) < 2 or -1 in cells:
                continue
            code = out.cells[cells[0]].text.strip()
            if code not in direct:
                continue
            x, caption = direct[code]
            if _cell_keys(out, cells[1]) != caption[1:]:
                continue
            seen[x] += 1
            if unit and x in list_amounts and ref.items[x].value:
                # A blank or malformed table copy must not disappear behind
                # an otherwise complete entry in the list.
                results[x] = None
            if len(cells) != 3 or any(_merged_cell(out, j) for j in cells):
                continue
            value = out.cells[cells[2]]
            if re.fullmatch(r"[-+−]?\d[\d,]*\.\d{2}", value.text.strip()):
                if seen[x] == 2 and list_amounts.pop(x, None) == (unit, value.text.strip()):
                    seen[x] = 1
                results[x] = _line_reading(out, value, 0)
    # A calculation, its title and the total can occupy separate cells.
    # Require the full row prefix through the code, then a single explicit
    # value followed by the printed line number in the same physical row.
    conflicting_lines: set[int] = set()
    caption_counts = Counter(tuple(prefix[:-1]) for entries in grid_slots.values() for _, prefix, _ in entries)
    standalone = Counter(c.text.strip() for c in out.cells if c.text.strip() in direct) if grid_slots else Counter()
    calculations = _calculation_rows(out, headings, ref.page_text)
    for grid in out.grids if grid_slots else ():
        for row in grid:
            # A neighbouring panel can span the unused columns beyond the
            # margin number. Keep every interior span as a hard boundary.
            end = len(row)
            while end and row[end - 1] >= 0 and out.cells[row[end - 1]].rowspanned:
                end -= 1
            row = row[:end]
            if -1 in row or any(out.cells[ci].rowspanned for ci in row):
                continue
            tokens = [j for ci in row for j in _cell_tokens(out, ci)]
            if not tokens:
                continue
            keys = [out.toks[j].key for j in tokens]
            for x, prefix, line in grid_slots.get(keys[0], []):
                if x in carry_rows:
                    if keys[: len(prefix) - 1] != prefix[:-1] or (keys[-1] != line and x not in formula_rows):
                        continue
                    if keys[-1] == line:
                        results.setdefault(x, None)
                    if keys[: len(prefix)] != prefix:
                        if keys[-1] == line:
                            seen[x] += 1
                        continue
                if keys[: len(prefix)] != prefix:
                    # A calculation can share a row with instructions ending
                    # in its own code. Count the same amount just once.
                    rd = calculations.get(x)
                    if rd and rd.toks:
                        start = len(tokens) - 1 - len(rd.toks)
                        if tokens[start:-1] == rd.toks and keys[start - 2 : start] == [prefix[-1]] * 2:
                            continue
                    # An unambiguous caption with a conflicting code must
                    # not disappear behind a correct copy in another table.
                    j = len(prefix) - 1
                    if (
                        len(keys) > j
                        and keys[:j] == prefix[:-1]
                        and caption_counts[tuple(prefix[:-1])] == 1
                        and (keys[-1] == line or (len(keys[j]) == len(prefix[-1]) and keys[j].isdigit()))
                    ):
                        seen[x] += 1
                    continue
                seen[x] += 1
                code = tokens[len(prefix) - 1]
                ci = out.tcell[code]
                tail = out.cells[ci].text[out.toks[code].end :]
                tail += " " + " ".join(out.cells[k].text for k in row[row.index(ci) + 1 :])
                tail = re.sub(r"(?<!\S)\*\*([•·]?\s*\d{1,3})\*\*\s*$", r"\1", tail)
                tail = formula_tail(x, tail)
                answer = re.fullmatch(r"\s*(?:[+=]\s*)?(\[_{2,}\]|[-+−]?\d[\d,]*\.\d{2})\s+[•·]?\s*(\d{1,3})\s*", tail)
                if answer and answer[2] != line:
                    if x in carry_rows:
                        results[x] = None
                    conflicting_lines.add(x)
                    continue
                if answer:
                    results[x] = Reading(tokens[len(prefix) : -1], answer[1])
                    # A second table with the same opening row is folded into
                    # this grid. Blank lines between physical tables advance
                    # the output line but leave the grid row counter unchanged.
                    repeated.setdefault(x, []).append((out.cells[ci].line - out.cells[ci].row, answer[1]))
                    continue
                if line and out.cells[ci].text.strip() == prefix[-1] and standalone[prefix[-1]] == 1:
                    # An empty amount cell can sit between the code and
                    # the printed margin number. Colspan padding by itself
                    # does not supply an answer slot.
                    margin_row = [
                        out.cells[k].text.strip() for k in row[row.index(ci) + 1 :] if not out.cells[k].colspanned
                    ]
                    if margin_row and margin_row[0] in ("+", "="):
                        margin_row = margin_row[1:]
                    if len(margin_row) == 2 and not margin_row[0] and re.fullmatch(r"[•·]?\s*" + line, margin_row[1]):
                        results[x] = Reading([], "")
                        continue
                if (
                    headings.get(tuple(prefix[:-1])) == (x, prefix[-1], line)
                    and any(k.isdigit() for k in prefix[:-1])
                    and out.cells[ci].text.strip() == prefix[-1]
                    and standalone[prefix[-1]] == 1
                ):
                    # A missing margin number need not orphan an equation
                    # with its entire caption, field code and adjacent total.
                    following = row[row.index(ci) + 1 :]
                    if (
                        not following
                        or _merged_cell(out, following[0])
                        or any(out.cells[k].text.strip() for k in following[1:])
                    ):
                        continue
                    cell = out.cells[following[0]]
                    if match := re.fullmatch(r"\s*=\s*([-+−]?\d[\d,]*\.\d{2})\s*", cell.text):
                        results[x] = Reading(_cell_tokens(out, following[0]), match[1])
    # An inline summary may repeat a table row. Both complete copies
    # must independently bind the same value to the same code and line.
    for x, matches in repeated.items():
        if len(matches) == seen[x] == 2 and matches[0][0] != matches[1][0] and matches[0][1] == matches[1][1]:
            seen[x] = 1
    # A bad margin still conflicts with a second copy even if that copy
    # lost its amount or code. Keep both out of the generic caption matcher.
    for x in conflicting_lines:
        if seen[x] > 1:
            results[x] = None
    final = {x: rd if seen[x] == 1 else None for x, rd in results.items()}
    for x, rd in calculations.items():
        # One inline row may also match after splitting at its colon.
        if x not in final or rd != final[x]:
            final[x] = rd if not seen[x] else None
    return final


def _wrapped_schedule_slot(out: Out, title: Cell, c: Cell, label: str, code: str) -> Reading | None:
    """Recover a caption | code | amount row interrupted by a printed citation or a line wrap."""
    grid = out.grids[c.table]
    if title.table != c.table or title.col or c.col > 1 or abs(c.row - title.row) > 1 or len(grid[c.row]) < 3:
        return None
    slot = grid[c.row][2]
    first = min(c.row, title.row)
    if slot >= 0 and out.cells[slot].rowspanned:
        first = c.row - 1
    if first < 0:
        return None
    rows = grid[first : max(c.row, title.row) + 1]
    if any(len(r) < 3 or -1 in r for r in rows):
        return None
    amounts = [r[2] for r in rows if not out.cells[r[2]].rowspanned and not _spacer(out.cells[r[2]])]
    names = [word for r in rows for word in _cell_keys(out, r[0])]
    remainder = [word for r in rows for k in [r[1], *r[3:]] for word in _cell_keys(out, k)]
    printed = word_keys(label)[1:]
    owner = names if not c.col else remainder
    if len(amounts) != 1 or len(printed) < 6 or owner.count(code) != 1:
        return None
    owner.remove(code)
    # A detached citation may precede the end of the caption. Every
    # character must belong to that caption once the code is removed.
    full, citation = "".join(printed), "".join(remainder)
    if citation and (full.count(citation) != 1 or not any(ch.isalpha() for ch in citation)):
        return None
    if full.replace(citation, "", 1) != "".join(names):
        return None
    slot = amounts[0]
    amount = re.fullmatch(r"([-+−]?\d[\d ]*[.,]\d{2})(?: +\.)?", out.cells[slot].text.strip())
    return Reading(_cell_tokens(out, slot), amount[1]) if amount else None


def _schedule_amounts(ref: Reference, out: Out, occ: list[Occ | None], ids: Counter[str]) -> dict[int, Reading]:
    """Bind the amount immediately following each standalone code in a printed schedule."""
    if not ref.page_text or ref.source != "rules":
        return {}
    fields = {
        m[1]: x
        for x, it in enumerate(ref.items)
        if it.kind == "text"
        and it.table < 0
        and not (it.location or it.indexed_cell)
        and (m := re.match(r"(\d{3,5}) [^\W\d_]", it.label))
        and ids[m[1]] == 1
    }
    if len(fields) < 3:
        return {}
    # Form order can differ from rule order. Use the printed column of
    # codes, including lines with a blank value, to verify the neighbours.
    codes = [k for k in re.findall(r" (\d{3,5})(?: [-+−]?\d[\d ]*[.,]\d{2})? *$", ref.page_text, re.M) if k in fields]
    if len(codes) < 3 or len(codes) != len(set(codes)):
        return {}
    places = [(c.text.strip(), i) for i, c in enumerate(out.cells) if c.text.strip() in fields]
    seen = Counter(k for k, _ in places)
    order = {k: j for j, k in enumerate(codes)}
    results: dict[int, Reading] = {}
    if out.grids:
        positions: dict[str, list[int]] = {}
        for j, t in enumerate(out.toks):
            if t.key in order:
                positions.setdefault(t.key, []).append(j)
        for previous, key, following in zip(codes, codes[1:], codes[2:], strict=False):
            if not all(len(positions.get(k, [])) == 1 for k in (previous, key, following)):
                continue
            at = positions[key][0]
            x = fields[key]
            if not (positions[previous][0] < at < positions[following][0] and (hit := occ[x])):
                continue
            cell = out.cells[out.tcell[at]]
            if (
                cell.table < 0
                or cell.last != at
                or any(out.cells[out.tcell[positions[k][0]]].table != cell.table for k in (previous, following))
            ):
                continue
            if answered := _wrapped_schedule_slot(out, out.cells[out.tcell[hit.end]], cell, ref.items[x].label, key):
                results[x] = answered
    for i, (code, ci) in enumerate(places):
        x = fields[code]
        if code not in order or seen[code] != 1 or (o := occ[x]) is None:
            continue
        j = order[code]
        near = [d for d in (-1, 1) if 0 <= j + d < len(codes)]
        if any(not (0 <= i + d < len(places)) or places[i + d][0] != codes[j + d] for d in near):
            continue
        c = out.cells[ci]
        caption = out.tcell[o.end]
        if c.table < 0:
            if out.cells[caption].table >= 0 or _next_cell(out, caption) != ci:
                continue
            slot = _next_cell(out, ci)
            if (
                slot >= 0
                and (nxt := _next_cell(out, slot)) >= 0
                and not any(ch.isalpha() for ch in out.cells[nxt].text)
            ):
                continue
        else:
            row = out.grids[c.table][c.row]
            title = out.cells[caption]
            if title.table != c.table or title.col != c.col - 1 or c.col + 1 >= len(row):
                continue
            # A wrapped caption can share the next row with its neighbour.
            # Only trust such a split between two confirmed codes, in the same column.
            if title.row != c.row and (
                any(k >= 0 and not _spacer(out.cells[k]) for k in row[: c.col])
                or len(near) != 2
                or abs(title.row - c.row) > 2
                or any(
                    out.cells[places[i + d][1]].table != c.table or out.cells[places[i + d][1]].col != c.col
                    for d in near
                )
            ):
                continue
            slot = row[c.col + 1]
            if any(k >= 0 and not _spacer(out.cells[k]) for k in row[c.col + 2 :]):
                continue
        if slot >= 0 and (amount := re.fullmatch(r"([-+−]?\d[\d ]*[.,]\d{2})(?: +\.)?", out.cells[slot].text.strip())):
            results[x] = Reading(_cell_tokens(out, slot), amount[1])
    return results


def _numbered_amount(
    it: Item, out: Out, o: Occ, stop: list[bool], owned: set[int], ids: Counter[str]
) -> Reading | None:
    """A row with an exact caption, spacer cells, its own printed ID and a single amount."""
    cell = out.tcell[o.end]
    c = out.cells[cell]
    if c.table < 0 or o.start != c.first or o.end != c.last:
        return None
    match = re.fullmatch(r"([0-9]{4,5}) +(?:\(([0-9]{1,3})\) +)?(.+)", it.label)
    if not match or ids[match[1]] != 1 or word_keys(match[3]) != _cell_keys(out, cell):
        return None
    row = out.grids[c.table][c.row]
    pos = c.col + 1
    while pos < len(row) and row[pos] >= 0 and row[pos] not in owned and _spacer(out.cells[row[pos]]):
        pos += 1
    if pos == c.col + 1 or pos + 1 >= len(row):
        return None
    code, amount = row[pos : pos + 2]
    if code < 0 or amount < 0 or code in owned or amount in owned or _strip(out.cells[code].text) != match[1]:
        return None
    # Some forms repeat the caption's parenthesized row number after the amount.
    extra = [i for i in row[pos + 2 :] if i >= 0 and not _spacer(out.cells[i])]
    if extra and (len(extra) != 1 or _strip(out.cells[extra[0]].text) != match[2]):
        return None
    value = out.cells[amount]
    if any(stop[t] for i in (code, amount) for t in range(out.cells[i].first, out.cells[i].last + 1)):
        return None
    if not re.fullmatch(r"[+−-]?[0-9][0-9,. ]*[.,][0-9]{2}", _strip(value.text)):
        return None
    return Reading(_cell_tokens(out, amount), _strip(value.text))


def _repeated_id_reading(ref: Reference, out: Out, occ: list[Occ | None], x: int) -> Reading | None:
    """Read an explicit ID-only value line below an instruction-bearing caption.

    The identifier and local field boundary choose the slot, never the expected value.
    Ambiguous repeated IDs, other fields and tables end the search conservatively.
    """
    it, o = ref.items[x], occ[x]
    if o is None or it.kind != "text" or it.table >= 0:
        return None
    cell = out.tcell[o.end]
    c = out.cells[cell]
    if out.tcell[o.start] != cell:
        return None
    keys = word_keys(it.label)
    # A rule may lead with a code that the form places after the caption.
    # Require the exact printed order and a single numeric answer on that line.
    if (
        ref.source == "rules"
        and c.table < 0
        and not (it.ctx or it.location or it.indexed_cell or it.printed_value_prefix)
        and c.first == o.start
        and len(keys) >= 3
        and re.fullmatch(r"[A-Z]\d{1,3} .*:", it.label)
        and _span_keys(out, o) == keys[1:]
        and o.end + 1 < c.last
        and out.toks[o.end + 1].key == keys[0]
    ):
        code_and_value = c.text[out.toks[o.end].end :]
        form = [*keys[1:], keys[0]]
        if (
            re.fullmatch(r"[*)\s]*:\s*[A-Z]\d{1,3}\s+(?:\d+|(?:\d\s+)+\d)\s*", code_and_value)
            and sum(word_keys(line) == form for line in ref.page_text.splitlines()) == 1
            and sum(t.key == keys[0] for t in out.toks) == 1
            and sum(_cell_keys(out, ci)[: len(keys) - 1] == keys[1:] for ci in range(len(out.cells))) == 1
        ):
            return _line_reading(out, c, out.toks[o.end + 1].end)
    pid = it.pid or (keys[0] if len(keys) > 1 and _BOX_CODE.fullmatch(keys[0]) else "")
    if not pid or not any(ch.isdigit() for ch in pid):
        return None
    tail = [out.toks[t].key for t in range(o.end + 1, c.last + 1)]
    if tail and (tail[0] not in {"check", "enter", "see", "include", "attach", "select", "tick"}):
        return None
    # An instruction may itself contain printed form numbers. The opening
    # instruction word above distinguishes it from a directly entered amount.
    if c.table >= 0:
        if not tail:
            return None

        # One printed row ID cannot select among multiple GT column slots.
        # Preserve the table resolver for direct/indirect or A/B/C expenses.
        def row_caption(label: str) -> list[str]:
            return [k for k in word_keys(label.split("—", 1)[0]) if len(k) > 1 and not _digits(k)][:2]

        caption = row_caption(it.label)
        if caption and any(
            y != x
            and other.kind == "text"
            and (other.pid or (word_keys(other.label) or [""])[0]) == pid
            and row_caption(other.label) == caption
            for y, other in enumerate(ref.items)
        ):
            return None
        row = list(dict.fromkeys(out.grids[c.table][c.row]))
        right = row[row.index(cell) + 1 :]
        occupied = [ci for ci in right if ci >= 0 and out.cells[ci].last >= out.cells[ci].first]
        if not occupied or _cell_keys(out, occupied[0]) != word_keys(pid):
            return None
        position = right.index(occupied[0]) + 1
        if position >= len(right) or right[position] < 0:
            return None
        # Extra empty/value columns make the target column ambiguous. A
        # following prose instruction is safe, but another numeric cell is not.
        # Trailing empty padding does not invalidate a nonempty immediate value.
        later = right[position + 1 :]
        tokens = _cell_tokens(out, right[position])
        if any(
            ci >= 0
            and (
                (not tokens and not _cell_tokens(out, ci))
                or (_cell_tokens(out, ci) and _isdigits(out.toks[_cell_tokens(out, ci)[0]].key))
            )
            for ci in later
        ):
            return None
        if not tokens:
            return Reading([], "")
        if any(out.toks[t].box for t in tokens) or any(
            p is not None and y != x and p.start <= tokens[-1] and tokens[0] <= p.end for y, p in enumerate(occ)
        ):
            return None
        return Reading(tokens, _span_text(out, tokens))
    boundary = min(
        (
            p.start
            for y, p in enumerate(occ)
            if y != x
            and p is not None
            and p.start > c.last
            and (ref.items[y].kind in ("text", "sig") or ref.items[y].role in ("section", "context"))
        ),
        default=len(out.toks),
    )
    matches: list[Reading] = []
    for ci in range(cell + 1, len(out.cells)):
        nc = out.cells[ci]
        if nc.line - c.line > 24 or nc.table >= 0 or nc.first >= boundary:
            break
        match = _FIELD_LINE.match(nc.text) if ":" in nc.text else None
        if match is None:
            tokens = _cell_tokens(out, ci)
            if tail and len(tokens) >= 2 and [out.toks[tokens[0]].key] == word_keys(pid):
                value_tokens = tokens[1:]
                prefix = nc.text[: out.toks[tokens[0]].start]
                gap = nc.text[out.toks[tokens[0]].end : out.toks[value_tokens[0]].start]
                # A grouping comma in "$12,400" does not turn 12 into a line ID.
                if (
                    not prefix.strip(" \t*_")
                    and gap
                    and not gap.strip(" \t*_")
                    and all(_isdigits(out.toks[t].key) for t in value_tokens)
                ):
                    matches.append(Reading(value_tokens, _span_text(out, value_tokens)))
            continue
        key = word_keys(match.group("key"))
        if key != word_keys(pid):
            # Checkboxes may be printed between a heading and its value, but another
            # key:value field starts a new slot even when it is absent from the GT.
            break
        toks = [t for t in _cell_tokens(out, ci) if out.toks[t].start >= match.start("val")]
        if any(out.toks[t].box for t in toks):
            return None
        matches.append(Reading(toks, _span_text(out, toks)))
    return matches[0] if len(matches) == 1 else None


def _rule_subfield_reading(it: Item, out: Out) -> tuple[bool, Reading | None]:
    """Read an explicit section/column path from a flattened form block.

    A unique section heading owns numbered subfields until the next section.
    A standalone subfield ID must be followed by a numeric value cell; prose
    and duplicate sections remain ambiguous. The flag prevents fallback to
    a bare heading when the output distinguishes numbered code entries.
    """
    path = re.fullmatch(r"([A-Za-z]+[0-9]+) col\. ([0-9]+) — (.+)", it.label)
    if path is None:
        return False, None
    code = bool(it.location and it.location.code_entry)
    heading = word_keys(f"{path[1]} {path[3]}")
    heads = out.line_positions.get(tuple(heading), [])
    if len(heads) != 1:
        return code and bool(heads), None
    numbered = False
    matches: list[Reading] = []
    for i in range(heads[0] + 1, len(out.cells)):
        cell = out.cells[i]
        keys = _cell_keys(out, i)
        if cell.table >= 0 or (keys and re.fullmatch(r"[a-z]+[0-9]+", keys[0])):
            break
        field = _FIELD_LINE.match(cell.text)
        if field and field["key"].strip().isdigit():
            numbered = True
        if field is not None and word_keys(field["key"]) == [path[2]]:
            # A selected glyph in a code field is itself a claim.
            raw = range(cell.first, cell.last + 1) if code else _cell_tokens(out, i)
            toks = [t for t in raw if out.toks[t].box or out.toks[t].start >= field.start("val")]
            matches.append(Reading(toks, _span_text(out, toks)))
        elif keys[:1] == [path[2]] and (m := re.fullmatch(r"\d+\s+([-+−]?\d[\d.]*|\[_{2,}\])\s+,00\s*", cell.text)):
            tokens = [t for t in _cell_tokens(out, i) if m.start(1) <= out.toks[t].start < m.end(1)]
            matches.append(Reading(tokens, m[1]))
        elif (
            code
            and keys[:1] == [path[2]]
            and re.fullmatch(rf"\s*\d+\s+(?:\[_{{2,}}\]|[{CHECKED_CHARS}{UNCHECKED_CHARS}]|\d+)\s*", cell.text)
        ):
            # A numbered marker can omit its colon. The next numbered
            # amount is a separate field, not a continuation of this one.
            toks = list(range(cell.first + 1, cell.last + 1))
            matches.append(Reading(toks, _span_text(out, toks)))
        elif keys == [path[2]]:
            following = next((j for j in range(i + 1, len(out.cells)) if out.cells[j].last >= out.cells[j].first), -1)
            if following < 0 or out.cells[following].table >= 0:
                continue
            toks = _cell_tokens(out, following)
            if toks and all(_isdigits(out.toks[t].key) for t in toks):
                matches.append(Reading(toks, _span_text(out, toks)))
    return code and (numbered or bool(matches)), matches[0] if len(matches) == 1 else None


def _numbered_choice_cell(label: str, out: Out) -> int | None:
    """Resolve a dotted row ID with a caption and a binary column in a form grid."""
    match = re.fullmatch(r"(?:\d+ )?(\d+)[.](\d+) ([^:]+): (Ja|Nein|Yes|No)", label)
    if not match:
        return None
    col = match[4].lower()
    pair = {"ja", "nein"} if col in {"ja", "nein"} else {"yes", "no"}
    # The option ID and the caption can occupy one or two cells.
    # A trailing parenthesis holds examples or units in the printed row.
    row_id = match[1] + "." + match[2]
    caption = word_keys(re.sub(r"\s+\([^()]*\)$", "", match[3]))
    if not caption:
        return None
    candidates = []
    for grid in out.grids:
        columns: dict[str, int] = {}
        for row in grid:
            cells = [
                (i, _cell_keys(out, c)) for i, c in enumerate(row) if c >= 0 and out.cells[c].last >= out.cells[c].first
            ]
            headers = [(keys[0], i) for i, keys in cells if len(keys) == 1 and keys[0] in pair]
            if headers:
                columns = dict(headers) if len(headers) == len(pair) and set(dict(headers)) == pair else {}
                continue
            if not columns or columns[col] >= len(row):
                continue
            left = " ".join(out.cells[ci].text for ci in row[: min(columns.values())] if ci >= 0).strip()
            left = re.sub(r"\s+\([^()]*\)$", "", left)
            if left.startswith(row_id + " ") and word_keys(left[len(row_id) :]) == caption:
                candidates.append(row[columns[col]])
    if len(candidates) != 1 or candidates[0] < 0:
        return None
    target = out.cells[candidates[0]]
    # An empty slot in the right column remains missing. Falling back to
    # a caption search can otherwise borrow a mark from the notes column.
    if not target.text.strip() and not target.rowspanned and not target.colspanned:
        return candidates[0]
    if target.first != target.last or not (out.toks[target.first].box or target.text.strip() in {"X", "x"}):
        return None
    return candidates[0]


def _logical_cells(out: Out, start: Cell) -> list[int]:
    """Cells after the row label. Spans from another row cannot establish ownership."""
    row = out.grids[start.table][start.row][start.col + 1 :]
    if any(ci < 0 or out.cells[ci].rowspanned for ci in row):
        return []
    return [ci for ci in row if not out.cells[ci].colspanned]


def _amount_reading(it: Item, out: Out) -> Reading | None:
    """Read an explicitly unit-labelled matrix without searching for expected amounts.

    Some transcriptions keep a separate unit column per value, merge the
    first amount into the label, or transpose the matrix. Preserve internal
    blanks. Only trailing unit/blank padding may exceed the printed width.
    """
    if not it.indexed_cell or not it.location or not it.location.unit:
        return None
    label, ordinal, width = it.indexed_cell
    caption, unit = word_keys(label), word_keys(it.location.unit)
    if len(caption) < 2 or not unit:
        return None
    matches = []
    for ci in range(len(out.cells)):
        keys = _cell_keys(out, ci)
        if keys[: len(caption)] == caption:
            matches.append((ci, len(caption)))
        elif caption[0].isdigit() and len(caption) >= 4 and keys == caption[1:]:
            matches.append((ci, len(keys)))
    if len(matches) != 1:
        return None
    ci, skip = matches[0]
    marker = out.cells[ci]
    inline = _cell_tokens(out, ci)[skip:]
    if marker.table < 0:
        # A flattened list needs a printed unit for each column. Blank
        # lines are formatting, but a unit on its own can be an empty slot.
        cells = []
        for j in range(ci + 1, min(len(out.cells), ci + 4 * width + 2)):
            if out.cells[j].table >= 0:
                break
            keys = _cell_keys(out, j)
            if (
                keys
                and keys != unit
                and not all(k.isdigit() for k in (keys[: -len(unit)] if keys[-len(unit) :] == unit else keys))
            ):
                break
            if keys:
                cells.append(j)
    elif marker.row == 0 and not _logical_cells(out, marker) and marker.col == len(out.grids[marker.table][0]) - 1:
        cells = [_grid_cell(out, marker.table, r, marker.col) for r in range(1, len(out.grids[marker.table]))]
        if any(j < 0 or out.cells[j].rowspanned or out.cells[j].colspanned for j in cells):
            return None
    else:
        cells = _logical_cells(out, marker)
    groups = ([inline] if inline else []) + [_cell_tokens(out, j) for j in cells]
    slots: list[list[int]] = []
    units = 0
    pending = False
    for tokens in groups:
        keys = [out.toks[t].key for t in tokens]
        has_unit = keys[-len(unit) :] == unit
        if has_unit:
            units += 1
            tokens = tokens[: -len(unit)]
        if any(not out.toks[t].key.isdigit() for t in tokens):
            return None
        # A detached unit terminates the preceding numeric cell. A second
        # consecutive unit is a separate blank slot.
        if not (pending and has_unit and not tokens and (marker.table < 0 or len(groups) > width)):
            slots.append(tokens)
        pending = bool(tokens) and not has_unit
    if not units or any(slots[width:]) or ordinal > len(slots):
        return None
    if marker.table < 0 and (units != width or len(slots) != width):
        return None
    if len(slots) < width and (len(slots) < 2 or units < 2):
        return None
    toks = slots[ordinal - 1]
    return Reading(toks, _span_text(out, toks))


def _coded_caption_mark(out: Out, items: list[Item], x: int, loc: FieldLocation, prior: int) -> int:
    """A numbered line can put the answer beside the code instead of in the printed margin."""
    it = items[x]
    example = bool(loc.number) and it.label.count("☒") == 1
    split = -1
    if example:
        caption = word_keys(it.label)
        split = len(word_keys(it.label.partition("☒")[0]))
        if caption[:1] != [loc.number] or not 1 < split < len(caption):
            return prior
    elif prior < 0 and loc.after and loc.anchor and not loc.choices and word_keys(it.label) == [loc.option]:
        caption = word_keys(it.ctx.rsplit(" > ", 1)[-1])
        suffix = word_keys(loc.anchor)
        if not suffix or caption[:1] != [loc.option] or caption[-len(suffix) :] != suffix:
            return prior
    else:
        return prior
    marked_copy = False
    # A margin mark may split a wrapped instruction. Require the complete
    # caption, including its code at both ends, around the isolated mark.
    if not example:
        for i in range(1, len(out.cells) - 1):
            left, middle, right = out.cells[i - 1 : i + 2]
            if middle.first != middle.last or not out.toks[middle.first].box:
                continue
            if (
                max(left.table, middle.table, right.table) >= 0
                or min(left.last - left.first, right.last - right.first) < 1
            ):
                continue
            if _cell_keys(out, i - 1) + _cell_keys(out, i + 1) == [*caption, loc.option]:
                if marked_copy or any(out.toks[t].box for t in range(left.first, right.last + 1) if t != middle.first):
                    return -1
                marked_copy = True
                prior = middle.first
    for c in out.cells:
        if c.table >= 0 or c.last - c.first not in (len(caption), len(caption) + 1):
            continue
        keys = _cell_keys(out, out.tcell[c.first])
        repeated = keys == [*caption, loc.option]
        if (
            keys != caption
            and not repeated
            and (
                example
                or len(keys) != len(caption)
                or keys[0] != loc.option
                or _ratio("".join(keys), "".join(caption)) < 0.99
            )
        ):
            continue
        marks = [j for j in range(c.first, c.last + 1) if out.toks[j].box]
        # An instruction glyph is internal to its sentence and can be
        # omitted. It must not supply the actual leading or trailing state.
        if example:
            marks = [j for j in marks if j != c.first + split + int(bool(out.toks[c.first].box))]
            # A lone answer below the full instruction cannot be a
            # leading box for the next numbered text question.
            if not marks and keys == caption and x + 1 < len(items) and items[x + 1].kind == "text":
                mid = _next_cell(out, out.tcell[c.first])
                end = _next_cell(out, mid) if mid >= 0 else -1
                following = word_keys(items[x + 1].label)
                if (
                    end >= 0
                    and out.cells[mid].first == out.cells[mid].last
                    and out.toks[out.cells[mid].first].box
                    and len(loc.number) <= 6
                    and loc.number.isdecimal()
                    and following[:1] == [str(int(loc.number) + 1)]
                    and [t.key for t in out.toks[out.cells[end].first : out.cells[end].last + 1]] == following
                ):
                    if marked_copy or prior >= 0:
                        return -1
                    marked_copy = True
                    prior = out.cells[mid].first
        # A conflicting copy may put its answer beside a repeated
        # code in the margin. Count both forms before picking a marker.
        if not marks:
            continue
        if marked_copy:
            return -1
        marked_copy = True
        if prior < 0 and not repeated and len(marks) == 1 and marks[0] in (c.first, c.last if example else c.first + 1):
            prior = marks[0]
    return prior


def _printed_box(out: Out, loc: FieldLocation, ref: Reference) -> tuple[bool, int]:
    """Return whether the printed scope was found and its unique mark, if any.

    Once the scope is resolved an absent mark stays absent. A generic
    caption search could otherwise steal the next branch's selection.
    """
    lo, hi = 0, len(out.toks)
    keys = [t.key for t in out.toks]

    def starts(label: str) -> list[int]:
        words = word_keys(label)
        return [i for i in range(lo, hi - len(words) + 1) if words and keys[i : i + len(words)] == words]

    if loc.row:
        row = word_keys(loc.row)
        cells = out.cells
        packed: list[str] = []
        if loc.header and loc.other_header:
            # A single-owner list can retain its leading boxes. Once the other
            # column is printed, a free mark cannot identify either owner.
            matches = starts(loc.row)

            def owner_title(p: int) -> bool:
                c = out.cells[out.tcell[p]]
                if c.last + 1 != p + len(word_keys(loc.header)):
                    return False
                # A title in prose cannot assign a later list. Accept the
                # title itself or a marked field explicitly naming this owner.
                return (
                    c.first == p
                    or bool(out.toks[c.first].box)
                    and any(
                        it.location
                        and it.location.header == loc.header
                        and word_keys(it.label) == keys[c.first + 1 : c.last + 1]
                        for it in ref.items
                    )
                )

            if (
                matches
                and any(p < matches[0] and owner_title(p) for p in starts(loc.header))
                and not any(p < matches[-1] for p in starts(loc.other_header))
                and (loc.anchor or len(matches) == 1)
                and all(
                    c.table < 0 and c.first + 1 == j and c.last == j + len(row) - 1 and out.toks[c.first].box
                    for j in matches
                    for c in [cells[out.tcell[j]]]
                )
            ):
                return False, -1
            if loc.anchor:
                # The column header can precede both sections. Bound only
                # the repeated caption, keeping the shared header visible.
                def boundaries(title: str) -> list[int]:
                    words = word_keys(title)
                    return [j for j, c in enumerate(cells) if keys[c.first : c.last + 1][: len(words)] == words]

                begins = boundaries(loc.anchor)
                ends = boundaries(loc.until) if loc.until else [len(cells)]
                if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
                    return True, -1
                matches = [j for j in matches if begins[0] <= out.tcell[j] < ends[0]]
                if len(matches) == 1 and out.tcell[matches[0]] == begins[0]:
                    # A compact table can put all labels in the stub. Require the
                    # complete ordered section and exactly one mark per label.
                    packed = [
                        q.row
                        for it in ref.items
                        if (q := it.location)
                        and q.anchor == loc.anchor
                        and q.header == loc.header
                        and q.other_header == loc.other_header
                    ]
                    row = word_keys(" ".join([loc.anchor, *packed]))
                    if len(packed) < 2 or len(set(packed)) != len(packed) or loc.row not in packed:
                        return True, -1
            if len(matches) != 1:
                return True, -1
            cells = [out.cells[out.tcell[matches[0]]]]
            if packed or cells[0].table >= 0:
                if (
                    cells[0].table < 0
                    or keys[cells[0].first : cells[0].last + 1] != row
                    or _merged_cell(out, out.tcell[matches[0]])
                ):
                    return True, -1
            elif cells[0].first != matches[0] or cells[0].last < matches[0] + len(row):
                return True, -1
        rows = [c for c in cells if c.table >= 0 and row and word_keys(c.text)[: len(row)] == row]
        # In a flattened row with explicit column titles, the box before
        # a title can belong to the previous owner. Require trailing marks
        # and a unique title, rejecting conflicting copies of the row.
        if not rows and row and loc.header and not (loc.option or loc.body_row):
            flat = [
                c
                for c in cells
                if c.table < 0
                and c.first + len(row) <= c.last + 1
                and keys[c.first : c.first + len(row)] == row
                and any(t.box for t in out.toks[c.first : c.last + 1])
            ]
            # A detached summary can repeat a section code, numbered
            # row and column in each caption. Once identified, require
            # the full owner and one trailing glyph for each numbered row.
            if not loc.other_header and len(row) > 1 and row[-1].isdigit():
                full = next((word_keys(it.label) for it in ref.items if it.location is loc), [])
                if full and re.fullmatch(r"[a-z]+\d+", full[0]) and full[1:] == row + word_keys(loc.header):
                    group = [
                        c
                        for c in cells
                        if c.table < 0
                        and c.first + len(row) <= c.last
                        and keys[c.first : c.first + len(row)] == full[: len(row)]
                        and keys[c.first + len(row)].isdigit()
                        and any(t.box for t in out.toks[c.first : c.last + 1])
                    ]
                    if group:
                        matching_rows = [c for c in group if keys[c.first + len(row)] == row[-1]]
                        if flat or len(matching_rows) != 1:
                            return True, -1
                        line = matching_rows[0]
                        if keys[line.first : line.last] != full or not out.toks[line.last].box:
                            return True, -1
                        return True, line.last
            if flat:
                if len(flat) != 1:
                    return True, -1
                lo, hi = flat[0].first + len(row), flat[0].last + 1
                labels = starts(loc.header)
                if len(labels) != 1 or not out.toks[hi - 1].box:
                    return True, -1
                mark = labels[0] + len(word_keys(loc.header))
                if mark >= hi or not out.toks[mark].box or (mark + 1 < hi and out.toks[mark + 1].box):
                    return True, -1
                if loc.other_header:
                    rival = word_keys(loc.other_header)
                    # A second owner may have its own trailing control.
                    # Reject intervening instructions or unexplained marks.
                    if labels[0] != lo and (keys[lo : lo + len(rival)] != rival or not out.toks[labels[0] - 1].box):
                        return True, -1
                    if mark + 1 != hi and keys[mark + 1 : mark + 1 + len(rival)] != rival:
                        return True, -1
                    if sum(bool(t.box) for t in out.toks[lo:hi]) > 2:
                        return True, -1
                return True, mark
        if len(rows) != 1:
            return bool(rows or loc.other_header), -1
        marker = rows[0]
        if loc.header:
            heads = [
                c
                for c in out.cells
                if c.table == marker.table and c.row < marker.row and word_keys(c.text) == word_keys(loc.header)
            ]
            if len(heads) != 1 or heads[0].col <= marker.col:
                return True, -1
            if loc.other_header and _merged_cell(out, out.tcell[heads[0].first]):
                return True, -1
            if loc.body_row:
                from .forms_v2_grids import _band_cell, _compact_band_mark

                ci = _band_cell(out, marker, heads[0].col, loc)
                if ci >= 0 and (mark := _compact_band_mark(out, ci, loc)) >= 0:
                    header = _grid_cell(out, marker.table, heads[0].row, heads[0].col)
                    return True, mark if header >= 0 and not _merged_cell(out, header) else -1
            else:
                ci = _grid_cell(out, marker.table, marker.row, heads[0].col)
            if ci < 0 or out.cells[ci].rowspanned or out.cells[ci].colspanned:
                return True, -1
            if loc.other_header and _merged_cell(out, ci):
                return True, -1
            if packed:
                slots = range(out.cells[ci].first, out.cells[ci].last + 1)
                if len(slots) != len(packed) or not all(out.toks[j].box for j in slots):
                    return True, -1
                return True, slots[packed.index(loc.row)]
        else:
            columns = _logical_cells(out, marker)
            if len(columns) != loc.width or not 1 <= loc.column <= len(columns):
                return True, -1
            ci = columns[loc.column - 1]
        lo, hi = out.cells[ci].first, out.cells[ci].last + 1
    elif loc.anchor:
        anchors = starts(loc.anchor)
        # A question above named columns may precede a short vertical
        # list. Require a unique owner and adjacent glyph on its own line
        # between the option and the next printed question.
        if loc.until and loc.option and not loc.after and not loc.choices and len(anchors) > 1:
            prompts = starts(loc.option)
            if len(prompts) == 1 and (ends := [j for j in starts(loc.until) if j > prompts[0]]):
                lines = [c for c in out.cells[out.tcell[prompts[0]] + 1 : out.tcell[ends[0]]] if c.text.strip()]
                if ends[0] - prompts[0] <= 80 and all(c.table < 0 and ":" in c.text for c in lines):
                    owner_lines = [c for c in lines if c.first in anchors]
                    if len(owner_lines) == 1:
                        [owner] = owner_lines
                        mark = owner.first + len(word_keys(loc.anchor))
                        if (
                            owner.last == mark
                            and out.toks[mark].box
                            and owner.text[: out.toks[mark].start].rstrip().endswith(":")
                        ):
                            return True, mark
        # A heading may introduce one option per line, then repeat above
        # a separate amount. Require every option name in printed order.
        if len(anchors) == 2 and loc.after and loc.choices:
            a, b = [out.tcell[t] for t in anchors]
            first_prompt, second_prompt = out.cells[a], out.cells[b]
            if (
                first_prompt.table < 0
                and second_prompt.table < 0
                and b - a <= 20
                and re.fullmatch(
                    re.escape(first_prompt.text.strip()) + r"\s+(?:\[_{2,}\]|[-+−]?\d[\d,.]*)",
                    second_prompt.text.strip(),
                )
            ):
                options = word_keys(loc.choices)
                options_at = [i for i in range(a + 1, b) if out.cells[i].text.strip()]
                label = word_keys(loc.option)
                if (
                    len(label) == 1
                    and options.count(label[0]) == 1
                    and [_cell_keys(out, i) if out.cells[i].table < 0 else [] for i in options_at]
                    == [[opt] for opt in options]
                ):
                    item = out.cells[options_at[options.index(label[0])]]
                    if item.first + 1 == item.last and out.toks[item.first].box:
                        return True, item.first
                    return True, -1
        if len(anchors) > 1:
            standalone = [i for i in anchors if _cell_keys(out, out.tcell[i]) == word_keys(loc.anchor)]
            if len(standalone) == 1:
                anchors = standalone
            elif loc.until:
                # A repeated summary may reproduce only the prompt. Prefer
                # the sole complete section bounded by both printed headings.
                ends = starts(loc.until)
                anchors = [i for i in anchors if any(i < j <= i + len(word_keys(loc.anchor)) + 80 for j in ends)]
        if len(anchors) != 1:
            return True, -1
        lo = anchors[0] + len(word_keys(loc.anchor))
        hi = min(hi, lo + 80)
        if loc.until and (ends := starts(loc.until)):
            hi = ends[0]
            # A leading checkbox on the next option's line belongs
            # to that sibling even if both options are marked.
            if loc.exclusive_pair and hi > lo and out.toks[hi - 1].box and out.cells[out.tcell[hi]].first == hi - 1:
                hi -= 1
        if loc.after:
            # Stop before a new question, even when the intervening
            # optional section is omitted from a compact transcription.
            hi = next(
                (
                    k
                    for k in range(lo, hi)
                    if "?" in out.cells[out.tcell[k]].text[out.toks[k].end : out.toks[k].end + 2]
                ),
                hi,
            )
    elif not loc.number:
        return False, -1

    def marked(t: int) -> bool:
        if not lo <= t < hi:
            return False
        tok = out.toks[t]
        # An instruction can start with the example glyph and then
        # enumerate parenthesized codes, e.g. "(☒ one of (i), (ii) ...)".
        if tok.box and loc.after and not loc.choices:
            text = out.cells[out.tcell[t]].text
            if text[: tok.start].rstrip().endswith("(") and re.match(r"[^()]+\(\w+\)\s*,", text[tok.end :]):
                return False
        if loc.choices:
            # A parenthesized example mark in an instruction can touch
            # the last option, reversing otherwise complete pairs.
            ci = out.tcell[t]
            text = out.cells[ci].text
            if text[: tok.start].rstrip().endswith("("):
                tail = text[tok.end :].strip()
                if not tail and ci + 1 < len(out.cells):
                    tail = out.cells[ci + 1].text
                if re.match(r"[^()]{2,60}\)", tail):
                    return False
        return bool(tok.box) or (tok.key == "x" and out.cells[out.tcell[t]].text[tok.start : tok.end] == "X")

    if loc.anchor and not loc.row and 1 <= loc.column <= loc.width and lo:
        # A question may have an example mark inside its printed prompt
        # and a complete unlabelled run of answer boxes at its end.
        end = out.cells[out.tcell[lo - 1]].last + 1
        if lo < end and marked(lo):
            if end - lo == loc.width and all(marked(j) for j in range(lo, end)):
                return True, lo + loc.column - 1
            if all(marked(j) for j in range(lo, end)):
                return True, -1
    if loc.row and loc.option and not (loc.number or loc.after):
        # A leading box needs one unambiguous caption in this cell.
        # Taking the nearest of two marks would hide a conflicting state.
        copies = starts(loc.option)
        if len(copies) != 1:
            return True, -1
        left = copies[0] - 1
        if marked(left) and marked(left - 1) and (out.toks[left].box == 2) != (out.toks[left - 1].box == 2):
            return True, -1
    if loc.header:
        if loc.option and not loc.number:
            label = word_keys(loc.option)
            end = lo + 1 + len(label)
            match = label and end <= hi and marked(lo) and keys[lo + 1 : end] == label
            return True, lo if match and not any(marked(i) for i in range(lo + 1, hi)) else -1
        # A numbered suboption shares its cell with other marks. Its code,
        # mark and caption must all be adjacent within the named column.
        if loc.number and loc.option:
            hits = [t - 1 for t in starts(loc.option) if t >= lo + 2 and keys[t - 2] == loc.number and marked(t - 1)]
            if len(hits) == 1 and not marked(hits[0] + 1 + len(word_keys(loc.option))):
                return True, hits[0]
            return True, -1
        return True, lo if hi == lo + 1 and marked(lo) else -1
    if loc.choices:
        options = word_keys(loc.choices)
        label = word_keys(loc.option)
        if len(label) != 1 or options.count(label[0]) != 1 or len(options) < 2:
            return True, -1
        # A compact row may print all labels then all marks, or alternate
        # them. Only an entire ordered group establishes the direction.
        candidates = set()
        paired = set()
        disputed = set()
        n = len(options)
        index = options.index(label[0])

        def extra_answer(edge: int, step: int) -> bool:
            # Reject an adjacent answer on the same line. A new line
            # can start another question with its own leading box.
            ci = out.tcell[edge]
            t = edge + step
            if not lo <= t < hi:
                return False
            if out.tcell[t] != ci:
                # A detached extra option still conflicts when its entire
                # line is another mark and one of this question's labels.
                line = out.cells[out.tcell[t]]
                return (
                    line.table < 0
                    and line.last == line.first + 1
                    and _cell_keys(out, out.tcell[t]) == label
                    and (marked(line.first) or marked(line.last))
                )
            # A bare tick may reinforce the preceding checked box.
            tok = out.toks[t]
            if step == 1 and out.toks[edge].box == 1 and out.cells[ci].text[tok.start : tok.end] in ("✓", "✔", "X"):
                t += 1
                if t >= hi or out.tcell[t] != ci:
                    return False
            return marked(t) or (keys[t] in options and marked(t + step) and out.tcell[t + step] == ci)

        # Stacked boxes may precede one shared number and all labels.
        # Require the full ordered group on its own line.
        if loc.number:
            for k in starts(loc.number):
                c = out.cells[out.tcell[k]]
                if k >= c.first + 2 and marked(k - 1) and marked(k - 2):
                    if (
                        c.first != k - n
                        or keys[k + 1 : c.last + 1] != options
                        or not all(marked(t) for t in range(c.first, k))
                    ):
                        return True, -1
                    candidates.add(c.first + index)
        for k in range(lo, hi - 2 * n + 1):
            for start, stride, offset in ((k, 1, k + n), (k, 2, k + 1), (k + 1, 2, k)):
                if [keys[start + j * stride] for j in range(n)] != options:
                    continue
                if all(marked(offset + j * stride) for j in range(n)):
                    # A trailing mark moved to its own line may answer this
                    # option. A leading mark on the next prompt belongs there.
                    edge = k + 2 * n - 1
                    if (
                        loc.after
                        and offset > start
                        and index == n - 1
                        and out.tcell[edge] != out.tcell[edge - 1]
                        and out.cells[out.tcell[edge]].last > edge
                        and keys[edge + 1 : edge + 3] != ["if", label[0]]
                    ):
                        disputed.add(edge)
                    if loc.after and (extra_answer(k, -1) or extra_answer(edge, 1)):
                        disputed.add(offset + index * stride)
                    candidates.add(offset + index * stride)
                    # A following question may begin with another mark.
                    # Prefer pairs kept together on their own option lines.
                    if all(out.tcell[start + j * stride] == out.tcell[offset + j * stride] for j in range(n)):
                        paired.add(offset + index * stride)
        if paired:
            candidates = paired
        if candidates:
            return True, next(iter(candidates)) if len(candidates) == 1 and not candidates & disputed else -1
    # A two-part option can keep its mark in a separate cell before
    # the prompt, or immediately after the colon on the option line.
    if loc.after and loc.anchor and loc.until and ":" in loc.option:
        prompt, option = loc.option.split(":", 1)
        marks = [j for j in range(lo, hi) if marked(j)]
        if len(marks) == 1 and word_keys(prompt) and word_keys(option):
            j = marks[0]
            box = out.cells[out.tcell[j]]
            if box.first == j == box.last and j + 1 in starts(loc.option):
                return True, j
            if j - len(word_keys(prompt)) in starts(prompt) and j + 1 in starts(option):
                if j == box.first and out.tcell[j + 1] == out.tcell[j]:
                    return True, j
    choices = starts(loc.option)
    found: set[int] = set()
    alternate: set[int] = set()
    for left in choices:
        right = left + len(word_keys(loc.option))
        cell = out.cells[out.tcell[left]]
        # Some parsers emit a series of explicit "option Name: [x]" fields.
        if left > lo and keys[left - 1] == "option" and marked(right) and cell.first <= left - 1 and cell.last >= right:
            found.add(right)
            continue
        if loc.number:
            # Number and caption can trade places. A leading glyph in
            # the same cell belongs to this option, not the preceding one.
            first = max(lo, cell.first)
            prefix = left > lo and keys[left - 1] == loc.number
            suffix = right < hi and keys[right] == loc.number
            if (
                prefix
                and left - 1 == cell.first
                and cell.table >= 0
                and marked(left - 2)
                and not (marked(right) and out.tcell[right] == out.tcell[left])
            ):
                previous = out.cells[out.tcell[left - 2]]
                if (previous.table, previous.row, previous.col) == (
                    cell.table,
                    cell.row,
                    cell.col - 1,
                ) and previous.first == previous.last:
                    found.add(left - 2)
            elif marked(first) and left >= first + 2 and prefix and marked(left - 2):
                found.add(left - 2)
            elif marked(first) and left > first and suffix and marked(left - 1):
                found.add(left - 1)
            elif left >= lo + 2 and keys[left - 2] == loc.number and marked(left - 1):
                found.add(left - 1)
            elif suffix and marked(right + 1) and out.tcell[right + 1] == out.tcell[right] and not marked(first):
                found.add(right + 1)
            elif prefix and marked(right) and out.tcell[right] == out.tcell[left] and not marked(first):
                found.add(right)
            elif right + 1 < hi and keys[right + 1] == loc.number and marked(right):
                found.add(right)
            elif (
                not prefix
                and not suffix
                and left > first
                and marked(left - 1)
                and marked(first)
                and (left == first + 1 or not keys[left - 2].isdigit())
            ):
                alternate.add(left - 1)
            continue
        before = marked(left - 1)
        after = marked(right)
        if (
            loc.after
            and before
            and right + 1 < hi
            and keys[right] == "if"
            and keys[right + 1] == keys[left]
            and out.cells[out.tcell[left - 1]].first == left - 1
        ):
            # A detached mark before "Yes | If Yes" is followed by
            # its own routing instruction, so it cannot start a second option.
            found.add(left - 1)
        elif before and left == cell.first + 1 and not loc.row:
            found.add(left - 1)
        elif (
            loc.after
            and after
            and (
                out.tcell[right] == out.tcell[right - 1]
                or (right + 1 < hi and keys[right + 1] == "if")
                or out.cells[out.tcell[right]].first == out.cells[out.tcell[right]].last
            )
        ):
            # A lone cross between the last option and the next
            # caption could be a leading mark for the latter.
            if (
                loc.until
                and not loc.choices
                and right + 1 == hi < len(keys)
                and out.tcell[right] != out.tcell[left]
                and out.cells[out.tcell[right]].table < 0
                and out.cells[out.tcell[right]].text.strip() == "X"
                and _cell_keys(out, out.tcell[hi]) == word_keys(loc.until)
            ):
                continue
            # A second mention ("If No") describes routing, not an option.
            if left == lo or keys[left - 1] != "if":
                found.add(right)
        elif before and (not loc.after or out.tcell[left - 1] == out.tcell[left]):
            alternate.add(left - 1)
        elif left >= lo + 2 and keys[left - 1].isdigit() and marked(left - 2) and left - 2 >= cell.first:
            alternate.add(left - 2)
    # For a leading option inside a named section an inline copy has
    # the same owner as a line-initial copy. Both marks must count.
    if loc.anchor and not (loc.after or loc.number or loc.choices):
        found.update(alternate)
    elif not found and (not loc.number or len(choices) == 1):
        found = alternate
    return bool(choices) or bool(loc.row or loc.anchor), next(iter(found)) if len(found) == 1 else -1


def _inline_option_marks(
    out: Out, prompt: list[str], options: list[list[str]], *, full_prompt: bool = False
) -> list[int] | None:
    """Read one question followed by alternating options and marks on a single line.

    A rule list may put an optional final choice after all the other questions.
    Keep the local sequence intact even if the last mark is missing. Require
    two complete pairs to establish direction before accepting a partial line.
    """
    matches = []
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last < c.first:
            continue
        start = c.first
        if out.toks[start].key.isdigit() and not prompt[0].isdigit():
            start += 1
        # A shortened prompt must still identify the question, independently of
        # the option words. The caller rejects competing owners of the same line.
        pos = start
        while pos <= c.last and pos - start < len(prompt) and out.toks[pos].key == prompt[pos - start]:
            pos += 1
        if pos - start < (len(prompt) if full_prompt else 2) or pos > c.last:
            continue
        leading = bool(out.toks[pos].box)
        marks: list[int] = []
        for option in options:
            if pos > c.last:
                break
            mark = pos if leading else pos + len(option)
            first = pos + int(leading)
            if first + len(option) > c.last + 1 or [t.key for t in out.toks[first : first + len(option)]] != option:
                break
            if mark <= c.last and not out.toks[mark].box:
                break
            marks.append(mark if mark <= c.last else -1)
            pos += len(option) + 1
        if pos > c.last and len(marks) >= 2 and marks[1] >= 0 and len(marks) >= len(options) - 1:
            if len(marks) < len(options) or marks[-1] < 0:
                # The last option or its mark can wrap onto the next line.
                following = next((row for row in out.cells[ci + 1 :] if row.first <= row.last), None)
                if following is not None:
                    first = following.first
                    following_keys = [t.key for t in out.toks[first : following.last + 1] if not t.box]
                    if out.toks[first].box or any(
                        following_keys[i : i + len(options[-1])] == options[-1] for i in range(len(following_keys))
                    ):
                        continue
                if len(marks) < len(options):
                    marks.append(-1)
            matches.append(marks)
    return matches[0] if len(matches) == 1 else None


def _rating_header(tokens: list[Tok], text: str, expected: list[str]) -> bool:
    """A shortened word needs a printed period. A lone initial needs a second word."""
    return len(tokens) == len(expected) and all(
        t.key == word
        or ((len(t.key) >= 3 or len(expected) > 1) and word.startswith(t.key) and text[t.end : t.end + 1] == ".")
        for t, word in zip(tokens, expected, strict=True)
    )


def _rating_mark(out: Out, c: Cell) -> int:
    """One rating per cell. A tick may be drawn over the printed radio circle."""
    if c.first == c.last and out.toks[c.first].box:
        return c.first
    if re.fullmatch(r"\$[ \t]*\\bigcirc[ \t]*\$[ \t]*[✓✔]?", c.text.strip()):
        # A bare math circle is an unchecked slot, with a tick it is checked.
        return c.last
    if re.fullmatch(r"[○◯☑☒][ \t]*[✓✔]", c.text.strip()):
        return c.last
    return -1


def _rating_marks(out: Out, rows: dict[str, list[int]], options: list[list[str]]) -> dict[int, int]:
    """Bind a repeated option scale by its complete header and unique row captions."""
    width = len(options)
    by_caption: dict[tuple[str, ...], list[tuple[str, list[int]]]] = {}
    for label, xs in rows.items():
        words = word_keys(label)
        if len(words) >= 3 and words[0].isdigit():
            by_caption.setdefault(tuple(words[1:]), []).append((words[0], xs))
    if len(by_caption) < 2:
        return {}

    candidates: dict[str, list[tuple[list[int], list[int]]]] = {}

    def add(words: list[str], marks: list[int], order: list[int]) -> None:
        number = words.pop(0) if words and words[0].isdigit() else ""
        matches = by_caption.get(tuple(words), [])
        # A printed example can follow the full reference caption. The caption
        # before the example must still be unique and any printed ID must agree.
        if not matches:
            for i in range(2, len(words) - 2):
                if words[i : i + 2] == ["such", "as"]:
                    matches = by_caption.get(tuple(words[:i]), [])
                    break
        if len(matches) != 1:
            return
        identifier, xs = matches[0]
        if number and number != identifier:
            return
        candidates.setdefault(identifier, []).append(([xs[i] for i in order], marks))

    order: list[int] = []
    previous_end = -1
    for grid in out.grids:
        # A detached header can directly precede a separate body table. Only
        # carry an actual last-row header across whitespace between the tables.
        if not grid or not grid[0] or grid[0][0] < 0 or out.cells[grid[0][0]].first != previous_end:
            order = []
        previous_end = -1
        for row in grid:
            if len(row) not in (width, width + 1) or any(
                ci < 0 or out.cells[ci].rowspanned or out.cells[ci].colspanned for ci in row[-width:]
            ):
                order = []
                continue
            cells = [out.cells[ci] for ci in row[-width:]]
            if order and len(row) == width + 1 and row[0] >= 0:
                marks = [_rating_mark(out, c) for c in cells]
                if -1 not in marks:
                    add(_cell_keys(out, row[0]), marks, order)
                    continue
            order = []
            for c in cells:
                tokens = out.toks[c.first : c.last + 1]
                cols = [i for i, opt in enumerate(options) if _rating_header(tokens, c.text, opt)]
                if len(cols) != 1 or cols[0] in order:
                    order = []
                    break
                order.append(cols[0])
            if order:
                previous_end = cells[-1].last + 1

    # Flattened rows have no cell boundaries. Require the complete ordered header
    # immediately before the block and an uninterrupted run of exactly N marks.
    active = False
    header_size = sum(map(len, options))
    for c in out.cells:
        if c.last < c.first and not c.text.strip():
            continue
        if c.table >= 0 or c.last < c.first:
            active = False
            continue
        tokens = out.toks[c.first : c.last + 1]
        if (
            active
            and len(tokens) > width
            and all(t.box for t in tokens[-width:])
            and not any(t.box for t in tokens[:-width])
        ):
            add([t.key for t in tokens[:-width]], list(range(c.last - width + 1, c.last + 1)), list(range(width)))
        else:
            active = False
            start = len(tokens) - header_size
            if start < 0 or any(t.box for t in tokens):
                continue
            for expected in options:
                chunk = tokens[start : start + len(expected)]
                if [opt for opt in options if _rating_header(chunk, c.text, opt)] != [expected]:
                    break
                start += len(expected)
            else:
                active = True

    return {
        x: mark
        for matches in candidates.values()
        if len(matches) == 1
        for xs, marks in matches
        for x, mark in zip(xs, marks, strict=True)
    }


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
            if not c.text.startswith("#") or any(t.box for t in out.toks[c.first : c.last + 1]):
                continue
            if heading_seen:
                return {}
            heading_seen = True
            pos = c.last + 1
        if pos > c.last:
            # A bare number is too weak to own choices on another line.
            following = _next_cell(out, ci)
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


def _numbered_option_caption(expected: list[str], words: list[str], ids: list[str], paper: str) -> bool:
    # A single missing word can negate an option. Without the printed
    # page, require the entire label in order before any descriptive tail.
    if words == expected:
        return True
    if not paper:
        return words[: len(expected)] == expected and not any(_digits(key) for key in words[len(expected) :])
    # Condensed captions may rearrange words and inflect terms. Verify
    # the output against the printed row with its original group of IDs.
    missing = [key for key in expected if key not in words]
    if len(missing) > len(expected) * (1 - CLEAN_Q) or any(_digits(key) for key in missing):
        return False
    codes, caption = " ".join(ids), " ".join(words)
    return f" {codes} {caption} " in paper or f" {caption} {codes} " in paper


def _column_option_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind boxes by person and row caption, including separately numbered boxes."""
    if not out.grids:
        return {}
    rules: dict[tuple[str, ...], list[tuple[int, str, list[str]]]] = {}
    row_ids: dict[tuple[str, ...], list[str]] = {}
    options: dict[int, str] = {}
    headings = {tuple(_cell_keys(out, ci)) for grid in out.grids if grid for ci in grid[0] if ci >= 0}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location or it.indexed_cell or it.group >= 0:
            continue
        section, number, label = _caption_identity(_rule_path(it))
        if section:
            continue
        owner, sep, caption = label.partition(" — ")
        if number:
            if sep:
                owner, caption = caption, owner
                if choice := re.fullmatch(r"([^:]+): (\w+)", owner):
                    owner = choice[1]
                    options[x] = choice[2].casefold()
            else:
                owner, sep, caption = label.partition(":")
        elif sep and it.ctx and tuple(word_keys(caption)) in headings:
            # A nested rule can name the row in its context and the owner
            # in its label. Require the exact row after the printed number.
            rules.setdefault(tuple(word_keys(caption)), []).append((x, "", word_keys(owner)))
        if sep and (header := tuple(word_keys(owner))) and (keys := word_keys(caption)):
            rules.setdefault(header, []).append((x, number, keys))
            if number and x not in options:
                row_ids.setdefault(tuple(keys), []).append(number)
    if len(rules) < 2:
        return {}

    paper = " " + " ".join(word_keys(ref.page_text)) + " " if row_ids and ref.page_text else ""

    # The same printed ID beside two boxes is ambiguous even if only one
    # occurrence happens to sit under the expected header.
    numbered = Counter(
        out.toks[c.first].key
        for c in out.cells
        if c.table >= 0 and c.last == c.first + 1 and out.toks[c.first].key.isdigit() and out.toks[c.last].box
    )
    hits: dict[int, list[int]] = {}
    for grid in out.grids:
        if not grid or -1 in grid[0]:
            continue
        # The header must name each owner once, leaving only the row caption.
        # A two-cell band may cover a printed number followed by its box.
        heads = [col for col, ci in enumerate(grid[0]) if not out.cells[ci].colspanned]
        owners = [tuple(word_keys(out.cells[grid[0][j]].text.partition("(")[0])) for j in heads]
        stubs = [col for col, key in zip(heads, owners, strict=True) if key not in rules]
        if len(stubs) != 1 or len(heads) < 3 or len(set(owners)) != len(heads):
            continue
        if not any(
            out.toks[t].box
            for row in grid[1:]
            for ci in row
            if ci >= 0
            for t in range(out.cells[ci].first, out.cells[ci].last + 1)
        ):
            continue
        grid_hits: list[tuple[int, int]] = []
        for row in grid[1:]:
            if len(row) != len(grid[0]) or -1 in row:
                continue
            if any(tuple(_cell_keys(out, ci)) in rules for ci in row):
                if [_cell_keys(out, ci) for ci in row] != [_cell_keys(out, ci) for ci in grid[0]]:
                    break
                continue
            stub = out.cells[row[stubs[0]]]
            words = _cell_keys(out, row[stubs[0]])
            shortened = word_keys(stub.text.partition("(")[0])
            for i, col in enumerate(heads):
                if col == stubs[0]:
                    continue
                end = heads[i + 1] if i + 1 < len(heads) else len(row)
                cell = out.cells[row[end - 1]]
                if _merged_cell(out, row[end - 1]):
                    continue
                if end - col == 2:
                    code = out.cells[row[col]]
                    if code.first != code.last or not out.toks[code.first].key.isdigit():
                        continue
                elif end - col != 1:
                    continue
                for x, number, expected in rules[owners[i]]:
                    pos = cell.first
                    if x in options:
                        # Two named marks in one owner cell, for example Yes [ ] No [x].
                        if (
                            not words
                            or words[0] != number
                            or not any(words[j : j + len(expected)] == expected for j in range(1, len(words)))
                        ):
                            continue
                        ts = out.toks[cell.first : cell.last + 1]
                        if len(ts) == 4 and ts[1].box and ts[3].box and ts[0].key != ts[2].key:
                            for offset in (0, 2):
                                if ts[offset].key == options[x]:
                                    grid_hits.append((x, pos + offset + 1))
                        continue
                    if number:
                        if end - col != 1 or numbered[number] != 1 or _cell_keys(out, row[col]) != [number]:
                            continue
                        if not _numbered_option_caption(expected, words, row_ids[tuple(expected)], paper):
                            continue
                        pos += 1
                    elif stub.rowspanned:
                        # A shared stub can introduce several choices per person.
                        # Read the row heading from its rowspan origin and the
                        # sub-option from the current person's own cell.
                        origin = _grid_cell(out, stub.table, stub.row - 1, stub.col)
                        while origin >= 0 and out.cells[origin].rowspanned:
                            origin = _grid_cell(out, stub.table, out.cells[origin].row - 1, stub.col)
                        sub = _cell_keys(out, row[col])
                        if origin < 0 or not sub or expected != _cell_keys(out, origin) + sub:
                            continue
                    elif expected != words and expected != shortened:
                        if not ref.items[x].ctx or not words or not words[0].isdigit() or expected != words[1:]:
                            continue
                    marks = [t for t in range(cell.first, cell.last + 1) if out.toks[t].box]
                    grid_hits.append((x, pos if marks == [pos] else -1))
        else:
            # A different header can reassign earlier marks to a different owner.
            for x, mark in grid_hits:
                hits.setdefault(x, []).append(mark)
    return {x: marks[0] if len(marks) == 1 else -1 for x, marks in hits.items()}


def _coded_row_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Read [row, "ID instruction (column)"] as a matrix row or a line per code."""
    rows: dict[tuple[int, str, str], list[int]] = {}
    codes: dict[int, str] = {}
    columns: dict[int, list[str]] = {}
    for x, item in enumerate(ref.items):
        if item.kind != "box" or item.location or not item.ctx:
            continue
        label, _, column = item.label.partition(" (")
        if not column.endswith(")"):
            continue
        words = word_keys(label)
        if len(words) != 2 or not _digits(words[0]) or words[0].isdigit() or not word_keys(column):
            continue
        columns[x] = word_keys(column)
        codes[x] = words[0]
        rows.setdefault((item.page, item.ctx, words[1]), []).append(x)
    counts = Counter(codes.values())
    result: dict[int, int] = {}
    for (_, row, instruction), xs in rows.items():
        prompt = word_keys(row)
        if len(xs) < 3 or len(prompt) < 2 or any(counts[codes[x]] != 1 for x in xs):
            continue
        by_code = {codes[x]: x for x in xs}
        seen: dict[int, int] = {}
        # An expanded line repeats the full row and column between its code
        # and mark. Contradictory codes, columns or repeated marks fail closed.
        matched = 0
        for cell in out.cells:
            if cell.table >= 0 or cell.first >= cell.last:
                continue
            row_item = by_code.get(out.toks[cell.first].key)
            if row_item is None:
                continue
            tokens = out.toks[cell.first + 1 : cell.last + 1]
            if not any(t.box for t in tokens):
                continue
            caption = prompt + columns[row_item]
            keys = [t.key for t in tokens[:-2]]
            mark = -1
            if len(tokens) >= 2 and keys in (caption, prompt):
                if tokens[-1].key == instruction and tokens[-2].box:
                    mark = cell.last - 1
                elif tokens[-2].key == instruction and tokens[-1].box:
                    mark = cell.last
            if mark >= 0:
                matched += 1
            seen[row_item] = mark if row_item not in seen else -1
        if matched >= 2:
            result.update({row_item: seen.get(row_item, -1) for row_item in xs})
        elif not seen:
            marks = _inline_option_marks(out, prompt, [[codes[x], instruction] for x in xs], full_prompt=True)
            if marks:
                result.update(zip(xs, marks, strict=True))
    return result


def _flattened_checklist(
    out: Out, heading: tuple[str, ...], option: tuple[str, ...], paper: str, candidates: list[int]
) -> int | None:
    """One checkbox, a complete instruction and a following printed note."""
    if len(heading) < 3 or len(option) < 3 or not paper:
        return None
    marks = []
    for ci in candidates:
        cell = out.cells[ci]
        words = tuple(_cell_keys(out, ci))
        if words[: len(heading)] != heading:
            continue
        boxes = [t for t in range(cell.first, cell.last + 1) if out.toks[t].box]
        if cell.table < 0 and words == heading and boxes == [cell.first]:
            # Some lists place the mark on the heading and both bullets
            # immediately beneath it. Neither bullet can have a second mark.
            following = _next_cell(out, ci)
            note = _next_cell(out, following) if following >= 0 else -1
            if note < 0 or tuple(_cell_keys(out, following)) != option:
                continue
            # A coded amount and a separate option can be serialized as
            # consecutive list items, with the printed amount unit last.
            answer = out.cells[following]
            units = _cell_keys(out, note)
            if (
                out.toks[cell.first].box == 2
                and re.fullmatch(r"[a-z]+\d+", heading[0])
                and answer.table < 0
                and out.cells[note].table < 0
                and out.toks[answer.first].box
                and answer.last - answer.first == len(option)
                and len(units) == 1
                and _BLANK_MARK.search(out.cells[note].text)
                and out.cells[note].first == out.cells[note].last
                and " " + " ".join((*heading, *units, *option)) + " " in paper
            ):
                if len(candidates) != 1:
                    return -1
                marks.append(answer.first)
                continue
            if any(t.box for t in out.toks[out.cells[following].first : out.cells[note].last + 1]):
                return -1
            words += option + tuple(_cell_keys(out, note))
        if words[: len(heading) + len(option)] != heading + option:
            continue
        rest = words[len(heading) + len(option) :]
        if len(rest) < 3 or " " + " ".join(rest) + " " not in paper:
            continue
        # Sparse rules may annotate just one of two inline choices. Its
        # glyph sits after the question and immediately before that answer.
        first = cell.first + len(heading)
        if (
            cell.table >= 0
            and boxes[:2] == [first, first + 1 + len(option)]
            and "?" in cell.text[out.toks[first - 1].end : out.toks[first].start]
        ):
            row = out.grids[cell.table][cell.row]
            if any(
                out.toks[t].box == 1 or (other < ci and out.toks[t].box)
                for other in row
                if other >= 0 and other != ci
                for t in range(out.cells[other].first, out.cells[other].last + 1)
            ):
                return -1
            # A denominator blank may occur inside the second option.
            if len(boxes) > 2 and not (
                len(boxes) == 3
                and out.toks[boxes[2]].box == 2
                and re.search(r"\d/\s*$", cell.text[: out.toks[boxes[2]].start])
            ):
                return -1
            if sum(tuple(_cell_keys(out, k)[: len(heading)]) == heading for k in candidates) != 1:
                return -1
            marks.append(first)
            continue
        if cell.table >= 0 and cell.col > 0:
            previous = out.grids[cell.table][cell.row][cell.col - 1]
            if previous < 0 or _merged_cell(out, previous) or _merged_cell(out, ci) or boxes:
                return -1
            boxes = _only_glyphs(out, previous)
        # A mark inside the trailing instruction or after the last
        # bullet cannot answer the question in this cell.
        elif boxes and boxes[0] != cell.first and (cell.table < 0 or boxes[0] != cell.first + len(heading)):
            return -1
        if len(boxes) != 1:
            return -1
        marks.append(boxes[0])
    if not marks:
        return None
    return marks[0] if len(marks) == 1 else -1


def _checklist_rows(ref: Reference, out: Out) -> dict[tuple[tuple[str, ...], ...], list[int]]:
    """One column of marks next to a question and its bulleted answers."""
    found: dict[tuple[tuple[str, ...], ...], list[int]] = {}
    for grid in out.grids:
        for row in grid:
            for i, ci in enumerate(row):
                if i == 0 or ci < 0 or row[i - 1] < 0 or "•" not in out.cells[ci].text:
                    continue
                # Some serializers leave a literal newline escape before a bullet.
                text = out.cells[ci].text.replace(r"\n•", "•")
                lines = tuple(tuple(word_keys(line)) for line in text.split("•"))
                if len(lines) < 3 or not all(lines):
                    continue
                # A duplicated list or unmatched count cannot assign a
                # particular box to a bullet. Keep the whole group unbound.
                marks = _only_glyphs(out, row[i - 1])
                if len(marks) == 1 and len(lines) == 3:
                    # A trailing bulleted instruction can share the one
                    # marked cell. Verify the entire note on the source page.
                    note = " ".join(lines[-1])
                    if len(lines[-1]) >= 3 and " " + note + " " in " " + " ".join(word_keys(ref.page_text)) + " ":
                        lines = lines[:2]
                # Caption tokens exclude boxes. Check the original span
                # so contradictory inline marks invalidate the list.
                cell = out.cells[ci]
                if len(marks) == len(lines) - 1 and any(t.box for t in out.toks[cell.first : cell.last + 1]):
                    found[lines] = [-1] * (len(lines) - 1)
                    continue
                valid = len(marks) == len(lines) - 1
                if lines in found or _merged_cell(out, ci) or _merged_cell(out, row[i - 1]):
                    valid = False
                found[lines] = marks if valid else []
    return found


def _coded_instruction_marks(ref: Reference, out: Out) -> dict[int, int]:
    """Bind a repeated '4AB tick [ ]' pattern by the printed field code."""
    codes: dict[str, list[int]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "box" and it.table < 0 and not it.location:
            words = word_keys(it.label)
            if len(words) > 1 and re.fullmatch(r"[0-9]{1,3}[a-z]{2,3}", words[0]):
                codes.setdefault(words[0], []).append(x)
    if len(codes) < 2:
        return {}
    # Require the same instruction on multiple distinct fields. A duplicate
    # ID or adjacent pair of marks makes that code ambiguous.
    seen: dict[int, list[tuple[str, int]]] = {}
    short: set[int] = set()
    for t, tok in enumerate(out.toks):
        xs = codes.get(tok.key)
        if not xs or len(xs) != 1:
            continue
        cell = out.cells[out.tcell[t]]
        end = cell.last
        # A second printing may omit the instruction. A standalone
        # code and mark still contradict a fully labelled copy.
        if (
            (t < end and out.toks[t + 1].box)
            or (t + 1 == end and cell.text[out.toks[end].start :].strip() == "X")
            or (t == end and cell.first < t and out.toks[t - 1].box)
        ):
            short.add(xs[0])
        word = out.toks[t + 1].key if t < end else ""
        if word.isalpha() and len(word) > 2:
            valid = t + 2 <= end and out.toks[t + 2].box and (t + 2 == end or out.toks[t + 3].key in codes)
            # A terminal capital cross is a mark only once other IDs establish
            # the same instruction with explicit checkboxes.
            cross = t + 2 == end and cell.text[out.toks[end].start :].strip() == "X"
            # A code and its instruction can occupy the cell immediately
            # left of the mark in the same row.
            if t == cell.first and t + 1 == end and cell.table >= 0 and not _merged_cell(out, out.tcell[t]):
                left = _grid_cell(out, cell.table, cell.row, cell.col - 1)
                right = _grid_cell(out, cell.table, cell.row, cell.col + 1)
                after = _grid_cell(out, cell.table, cell.row, cell.col + 2)
                if right >= 0 and not _merged_cell(out, right):
                    mark = out.cells[right]
                    # Two adjacent marks leave direction ambiguous unless
                    # the preceding one already follows another coded pair.
                    before = left >= 0 and any(u.box for u in out.toks[out.cells[left].first : t])
                    previous = cell.col >= 2 and t >= 3 and out.toks[t - 3].key in codes and out.toks[t - 2].key == word
                    extra = after >= 0 and any(u.box for u in out.toks[mark.last + 1 : out.cells[after].last + 1])
                    if mark.first == mark.last and out.toks[mark.first].box and (not before or previous) and not extra:
                        seen.setdefault(xs[0], []).append((word, mark.first))
                        continue
            seen.setdefault(xs[0], []).append((word, t + 2 if valid or cross else -1))
    counts = Counter(
        word for hits in seen.values() for word in {w for w, mark in hits if mark >= 0 and out.toks[mark].box}
    )
    return {
        x: hits[0][1] if len(hits) == 1 and x not in short else -1
        for x, hits in seen.items()
        if any(counts[word] >= 2 for word, _ in hits)
    }


def _question_grid_marks(ref: Reference, out: Out, claimed: list[bool]) -> dict[int, int]:
    """Bind a repeated two-option heading to complete, distinct question rows."""
    if not out.grids:
        return {}
    pairs: dict[tuple[str, ...], dict[tuple[str, ...], list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or not it.ctx:
            continue
        prompt = tuple(word_keys(it.ctx))
        option = tuple(word_keys(it.label))
        if (loc := it.location) and (
            not loc.choices or tuple(word_keys(loc.anchor)) != prompt or tuple(word_keys(loc.option)) != option
        ):
            continue
        if len(prompt) >= 3 and option:
            pairs.setdefault(prompt, {}).setdefault(option, []).append(x)
    if len(pairs) < 2:
        return {}
    tokens = " " + " ".join(tok.key for tok in out.toks) + " "

    def cell_tokens(ci: int) -> tuple[str, ...]:
        cell = out.cells[ci]
        return tuple(t.key for t in out.toks[cell.first : cell.last + 1])

    hits: dict[int, int] = {}
    for grid in out.grids:
        if len(grid) < 3 or len(grid[0]) != 3 or any(ci < 0 or _merged_cell(out, ci) for ci in grid[0]):
            continue
        # Include every token so a data row with repeated labels
        # and inline marks cannot masquerade as the header.
        heads = [cell_tokens(ci) for ci in grid[0][1:]]
        if not all(heads) or heads[0] == heads[1]:
            continue
        for row in grid[1:]:
            if len(row) != 3 or any(ci < 0 or _merged_cell(out, ci) for ci in row):
                continue
            # A printed row letter can precede the full question.
            words = cell_tokens(row[0])
            if words not in pairs and re.match(r"^\s*\([a-zA-Z]\)", out.cells[row[0]].text):
                words = words[1:]
            owners = pairs.get(words, {})
            if set(owners) != set(heads) or any(len(xs) != 1 for xs in owners.values()):
                continue
            marks = [_rating_mark(out, out.cells[ci]) for ci in row[1:]]
            if -1 in marks or tokens.count(" " + " ".join(words) + " ") != 1:
                continue
            hits.update((owners[head][0], mark) for head, mark in zip(heads, marks, strict=True))
    # A flattened grid may have one table per answer column after all
    # lettered prompts. Require complete, consecutive prompts, a repeated
    # label in every row, and uniform states within each detached column.
    for left, right in zip(out.grids, out.grids[1:], strict=False):
        count = len(left)
        if not 3 <= count == len(right) <= 26 or count > len(pairs):
            continue
        if any(len(row) != 2 or any(ci < 0 or _merged_cell(out, ci) for ci in row) for row in left + right):
            continue
        if out.cells[left[-1][1]].last + 1 != out.cells[right[0][0]].first:
            continue
        heads = [cell_tokens(grid[0][0]) for grid in (left, right)]
        if len(set(heads)) != 2 or any(
            cell_tokens(row[0]) != heads[j] for j, g in enumerate((left, right)) for row in g
        ):
            continue
        # A third occurrence of either column leaves its copy ambiguous.
        if any(sum(cell_tokens(ci) == head for ci in range(len(out.cells))) != count for head in heads):
            continue
        # Ownership is clear even if a damaged or mixed column cannot
        # establish row states. Keep its glyphs away from earlier prompts.
        if any(_cell_keys(out, j) for _, j in left + right):
            continue
        columns = []
        for grid in (left, right):
            column_marks = [out.cells[j].first if out.cells[j].first == out.cells[j].last else -1 for _, j in grid]
            states = {out.toks[t].box if t >= 0 else 0 for t in column_marks}
            columns.append(column_marks if len(states) == 1 else [-1] * count)
        pending: dict[int, int] = {}
        end = out.cells[left[0][0]].first
        for n in reversed(range(count)):
            if not end:
                break
            ci = out.tcell[end - 1]
            line = out.cells[ci]
            if line.table >= 0 or not line.text.lstrip().startswith(f"({chr(97 + n)})"):
                break
            prompt = cell_tokens(ci)[1:]
            owners = pairs.get(prompt, {})
            if (
                list(owners) != heads
                or any(len(xs) != 1 for xs in owners.values())
                or tokens.count(" " + " ".join(prompt) + " ") != 1
            ):
                break
            pending.update((owners[head][0], col[n]) for head, col in zip(heads, columns, strict=True))
            end = line.first
        else:
            for _, j in left + right:
                for t in _only_glyphs(out, j):
                    claimed[t] = True
            hits.update(pending)
    # Two consecutive questions can share a vertically merged prompt
    # cell while their labeled marks stay in separate physical rows.
    if len(pairs) == 2 and ref.page_text:
        first, second = pairs
        choices = list(pairs[first])
        if (
            len(choices) != 2
            or list(pairs[second]) != choices
            or any(len(xs) != 1 for group in pairs.values() for xs in group.values())
        ):
            return hits
        # The printed text can interleave neighboring columns. Verify a
        # unique numbered start for each complete reference prompt.
        codes = [
            re.findall(
                r"(?<!\S)(\d{1,3}\.\d{1,3})\s+" + r"\s+".join(map(re.escape, q[:3])) + r"\b", ref.page_text, re.I
            )
            for q in pairs
        ]
        if any(len(numbers) != 1 for numbers in codes):
            return hits
        labels = [tuple(word_keys(numbers[0])) + q for numbers, q in zip(codes, pairs, strict=True)]
        row_owners = [xs[0] for group in pairs.values() for xs in group.values()]
        for grid in out.grids:
            if not grid:
                continue
            for col, ci in enumerate(grid[0]):
                if ci < 0:
                    continue
                cell = out.cells[ci]
                span = (
                    len(grid) >= 2 and col < len(grid[1]) and grid[1][col] >= 0 and out.cells[grid[1][col]].rowspanned
                )
                if not span and (len(grid) > 2 or cell.text.count("?") < 2):
                    continue
                keys = cell_tokens(ci)
                cells = [j for row in grid for j in row[col + 1 :]]
                # Even a damaged or omitted caption can leave two
                # complete answer rows. Block fallback to reading order.
                if not any(keys[:2] == label[:2] for label in labels) and not (
                    len(cells) == 4
                    and all(j >= 0 for j in cells)
                    and [tuple(_cell_keys(out, j)) for j in cells] == choices * 2
                ):
                    continue
                duplicate = any(x in hits for x in row_owners)
                hits.update(dict.fromkeys(row_owners, -1))
                if (
                    duplicate
                    or len(grid) != 2
                    or not span
                    or cell.colspanned
                    or keys != labels[0] + labels[1]
                    or re.findall(r"\d+\.\d+", cell.text) != [numbers[0] for numbers in codes]
                    or any(tokens.count(" " + " ".join(q) + " ") != 1 for q in pairs)
                    or any(len(row) != col + 3 or -1 in row for row in grid)
                ):
                    continue
                if all(
                    not _merged_cell(out, j)
                    and cell_tokens(j)[:-1] == caption
                    and out.toks[out.cells[j].last].box
                    and "√" not in out.cells[j].text
                    for j, caption in zip(cells, choices * 2, strict=True)
                ):
                    hits.update((x, out.cells[j].last) for x, j in zip(row_owners, cells, strict=True))
    return hits


def _rule_box_marks(ref: Reference, out: Out, claimed: list[bool]) -> tuple[dict[int, int], set[int]]:
    """Resolve rule-owned box tokens before the generic reading-order matcher can claim them."""
    if ref.source != "rules":
        return {}, set()
    groups: dict[tuple[int, str], list[int]] = {}
    numbered: dict[tuple[int, str], dict[int, tuple[str, ...]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "box" or it.location:
            continue
        if it.ctx:
            groups.setdefault((it.page, it.ctx), []).append(x)
            continue
        section, number, caption = _caption_identity(it.label)
        if number and not section:
            question, _, option = caption.rpartition(":")
            prompt = (number + " " + question).strip()
            numbered.setdefault((it.page, prompt), {})[x] = tuple(word_keys(option))
    scales: dict[tuple[int, tuple[str, ...]], dict[str, list[int]]] = {}
    from .forms_v2_grids import numbered_cjk_marks
    from .forms_v2_options import circled_option_marks, printed_option_marks, section_option_marks, section_pair_marks

    circles, unmarked = circled_option_marks(ref, out)
    proposals = [
        numbered_cjk_marks(ref, out),
        printed_option_marks(ref, out),
        circles,
        _column_option_marks(ref, out),
        _question_grid_marks(ref, out, claimed),
        _coded_row_marks(ref, out),
        section_option_marks(ref, out),
        section_pair_marks(ref, out),
    ]
    for (_, prompt), choices in numbered.items():
        # Flat rules repeat the shared number on each consecutive option.
        if len(choices) >= 2 and max(choices) - min(choices) + 1 == len(choices):
            proposals.append(_numbered_option_marks(out, word_keys(prompt), choices))
    checklists = _checklist_rows(ref, out) if groups else {}
    # Index the minimum heading prefix once. Delay normalizing the full
    # source page until a cell can actually own a checklist instruction.
    prefixes: dict[tuple[str, ...], list[int]] = {}
    if ref.page_text and any(len(xs) == 1 for xs in groups.values()):
        for ci, cell in enumerate(out.cells):
            if cell.last - cell.first >= 2:
                prefixes.setdefault(tuple(_cell_keys(out, ci)[:3]), []).append(ci)
    paper = ""
    for (page, prompt), xs in groups.items():
        heading = tuple(word_keys(prompt)) if prefixes and len(xs) == 1 else ()
        if len(heading) >= 3 and (cells := prefixes.get(heading[:3])):
            option_keys = tuple(word_keys(ref.items[xs[0]].label))
            if not paper:
                paper = " " + " ".join(word_keys(ref.page_text)) + " "
            mark = _flattened_checklist(out, heading, option_keys, paper, cells)
            if mark is not None:
                # The two readers may resolve the same table mark.
                # A second, differently laid out copy remains ambiguous.
                grid = checklists.get((heading, option_keys))
                if grid is None or grid != [mark]:
                    proposals.append({xs[0]: mark if grid is None else -1})
                    continue
        if checklists:
            options = [tuple(word_keys(ref.items[x].label)) for x in xs]
            heading = tuple(word_keys(prompt))
            marks = checklists.get((heading, *options))
            if len(xs) == 1:
                # A bullet under another heading or alongside mixed marks
                # is not an independent field line. Block generic fallback.
                candidates = [k for k in checklists if k[1] == options[0]]
                if candidates and (len(candidates) != 1 or not marks):
                    proposals.append({xs[0]: -1})
                    continue
            if marks and len(set(options)) == len(xs):
                proposals.append(dict(zip(xs, marks, strict=True)))
        if len(xs) < 3:
            continue
        labels = tuple(ref.items[x].label for x in xs)
        if len(set(labels)) != len(xs) or not all(word_keys(label) for label in labels):
            continue
        scales.setdefault((page, labels), {})[prompt] = xs
        # Contiguous options already have a single question anchor. Only split
        # runs can introduce multiple anchors for the same inline prompt.
        if xs[-1] - xs[0] + 1 > len(xs) and word_keys(prompt):
            marks = _inline_option_marks(out, word_keys(prompt), [word_keys(label) for label in labels])
            if marks:
                proposals.append(dict(zip(xs, marks, strict=True)))
    for (_, labels), rows in scales.items():
        if len(rows) >= 2:
            proposals.append(_rating_marks(out, rows, [word_keys(label) for label in labels]))
    owners = Counter(t for proposal in proposals for t in proposal.values() if t >= 0)
    targets = Counter(x for proposal in proposals for x in proposal)
    resolved = {
        x: t
        for proposal in proposals
        if all(targets[x] == 1 and (t < 0 or owners[t] == 1) for x, t in proposal.items())
        for x, t in proposal.items()
    }
    return resolved, unmarked & resolved.keys()


_DOTTED_BOX_ID = re.compile(r"\s*([0-9]{1,3}\.[0-9]{1,3})(?=\s|[$€£¥]|$)")


def _merged_cell(out: Out, ci: int) -> bool:
    c = out.cells[ci]
    right = _grid_cell(out, c.table, c.row, c.col + 1)
    below = _grid_cell(out, c.table, c.row + 1, c.col)
    return (
        c.rowspanned
        or c.colspanned
        or (right >= 0 and out.cells[right].colspanned)
        or (below >= 0 and out.cells[below].rowspanned)
    )


def _dedupe_question_grid(out: Out, grid: list[list[int]]) -> list[list[int]]:
    """Accept an exact repeat of the entire header and body, including cell spans."""
    half = len(grid) // 2
    if half < 2 or len(grid) % 2:
        return grid
    for first, second in zip(grid[:half], grid[half:], strict=True):
        if len(first) != len(second):
            return grid
        for a, b in zip(first, second, strict=True):
            if a < 0 or b < 0:
                return grid
            left, right = out.cells[a], out.cells[b]
            if (left.text.strip(), left.rowspanned, left.colspanned) != (
                right.text.strip(),
                right.rowspanned,
                right.colspanned,
            ):
                return grid
    return grid[:half]


def _question_column(out: Out, grid: list[list[int]], col: int, header: list[str]) -> bool:
    """A column title may start in the stub or in a neighboring instruction spanning the data rows."""
    keys = _cell_keys(out, grid[0][col])
    if keys == header:
        return True
    if len(keys) < 2 or header[-len(keys) :] != keys or grid[0][col - 1] < 0:
        return False
    prefix = header[: -len(keys)]
    left = _cell_keys(out, grid[0][col - 1])
    if col == 1:
        return left == prefix
    # A vertically merged, empty column may carry explanatory text above
    # it. Allow intervening words there but require the prefix in order.
    if len(prefix) < 2 or len(grid) < 3 or any(len(row) <= col or row[col - 1] < 0 for row in grid[1:]):
        return False
    if _cell_keys(out, grid[1][col - 1]) or not all(out.cells[row[col - 1]].rowspanned for row in grid[2:]):
        return False
    words = iter(left)
    return all(key in words for key in prefix)


def _question_grid_id(out: Out, first: int) -> str:
    # One instruction can intervene. A different question, heading
    # or preceding table terminates the search for the printed number.
    preceding = [c for c in out.cells[:first] if c.last >= c.first][-2:]
    for c in reversed(preceding):
        if c.table >= 0:
            break
        number = re.match(r"^(?:#{1,6}\s+)?(?:\*\*)?([0-9]{1,3})[.)]?(?:\*\*)?\s+", c.text)
        if number:
            return number[1]
        if c.text.startswith("#"):
            break
    return ""


def _numbered_grid_slot(it: Item, out: Out) -> tuple[int, int] | None:
    """Unique cell and count of leading ID tokens for sparse form layouts.

    "2a (b) Gross amount" gives the row ID and lettered column heading.
    "4.20 Parts — Cost" prints the dotted ID inside the answer cell.
    "8. Plan 1 — Start date" prints the question number above the grid.
    Cell -1 denotes conflicting coordinates. None leaves other layouts alone.
    """
    lettered = None if it.ctx else re.fullmatch(r"([0-9]{1,3}[a-z]?)\s+\(([a-z])\)\s+(.+)", it.label, re.I)
    path = f"{it.ctx} — {it.label}" if it.ctx else it.label
    dotted = re.fullmatch(r"([0-9]{1,3}\.[0-9]{1,3})\s+(.+?) — (.+)", path)
    question = re.fullmatch(r"([0-9]{1,3})[.)]?\s+([^—]+ [0-9]{1,3}) — (.+)", path)
    if question:
        row = word_keys(question[2])
        header = word_keys(question[3])
    elif lettered:
        row = [lettered[1].casefold()]
        header = [lettered[2].casefold(), *word_keys(lettered[3])]
    elif dotted:
        row = word_keys(dotted[2])
        header = word_keys(dotted[3])
    else:
        return None
    if not row or not header:
        return None

    matches = []
    conflict = False
    for table, grid in enumerate(out.grids):
        if not grid:
            continue
        prompt_id = ""
        if question:
            if not grid[0] or grid[0][0] < 0:
                continue
            prompt_id = _question_grid_id(out, grid[0][0])
            if not prompt_id:
                continue
            grid = _dedupe_question_grid(out, grid)
        headings = grid[0]
        rows = grid[1:]
        # A subtotal can split an amount table. Inherit the preceding header
        # only across equal-width grids with printed IDs on both sides.
        if dotted and table and len(headings) >= 3:
            previous = out.grids[table - 1]
            if (
                len(previous) >= 2
                and len(previous[0]) == len(previous[-1]) == len(headings)
                and all(
                    ci >= 0 and _DOTTED_BOX_ID.match(out.cells[ci].text)
                    for line in (previous[-1], headings)
                    for ci in line[1:]
                )
            ):
                headings, rows = previous[0], grid
        columns = []
        wrong_letter = False
        for col, ci in enumerate(headings):
            if col == 0 or ci < 0:
                continue
            if question:
                # Multi-row headings stay with the existing table matcher.
                # They cannot establish a conflict from a different data row.
                if not _merged_cell(out, ci) and _question_column(out, grid, col, header):
                    columns.append(col)
                continue
            keys = _cell_keys(out, ci)
            # Lettered headers can continue with printed instructions.
            if (keys[: len(header)] if lettered else keys) == header:
                columns.append(col)
            elif lettered and keys and re.fullmatch("[a-z]", keys[0]) and keys[1 : len(header)] == header[1:]:
                wrong_letter = True
        if not columns and not wrong_letter:
            continue
        for cells in rows:
            if len(cells) != len(headings) or cells[0] < 0:
                continue
            stub = _cell_keys(out, cells[0])
            if lettered:
                if (
                    not stub
                    or not re.fullmatch(r"[0-9]{1,3}[a-z]?", stub[0])
                    or _DOTTED_BOX_ID.match(out.cells[cells[0]].text)
                ):
                    continue
                if stub[:1] != row:
                    conflict |= bool(columns)
                    continue
            elif stub != row:
                if question and prompt_id == question[1] and stub and stub[-1].isdigit() and stub[:-1] == row[:-1]:
                    conflict = True
                continue
            if len(columns) != 1 or (question and prompt_id != question[1]):
                conflict = True
                continue
            col = columns[0]
            target = cells[col]
            if target < 0 or _merged_cell(out, headings[col]) or _merged_cell(out, target):
                continue
            if dotted:
                code = _DOTTED_BOX_ID.match(out.cells[target].text)
                if not code:
                    continue
                if code[1] != dotted[1]:
                    conflict = True
                    continue
            matches.append((target, 2 if dotted else 0))
    if len(matches) == 1:
        return matches[0]
    return (-1, 0) if matches or conflict else None


def _rule_path(it: Item) -> str:
    return " — ".join([*it.ctx.split(" > "), it.label]) if it.ctx else it.label


def _header_path(out: Out, grid: list[list[int]], row: int, col: int) -> list[list[str]]:
    """Read the printed path above one column, resolving its horizontal header bands."""
    path = []
    for cells in grid[:row]:
        if col >= len(cells) or cells[col] < 0:
            continue
        left = col
        while left and cells[left] >= 0 and out.cells[cells[left]].colspanned:
            left -= 1
        if cells[left] >= 0 and (keys := _cell_keys(out, cells[left])):
            path.append(keys)
    return path


_ROW_COLUMN = re.compile(r"([A-Za-z]+[0-9]+)(?: col\. ([0-9]+))? — ([^—]+) — ([^—]+)")


def _captioned_row_slot(out: Out, code: str, column: str, caption: str, header: str) -> tuple[int, int] | None:
    """Resolve 'AB2 col. 1 — Inventory — Opening' from a stub and a named column."""
    label = word_keys(caption)
    title = word_keys(header)
    matches = []
    for grid in out.grids:
        if not grid or not grid[0] or -1 in grid[0] or _cell_keys(out, grid[0][0]):
            continue
        heads = [_cell_keys(out, ci) for ci in grid[0]]
        columns = [i for i, keys in enumerate(heads) if keys in (title, [column, *title], [*title, column])]
        # A conflicting printed number on a matching header must not
        # fall back to a caption match on a different row.
        named = any(
            keys and (keys[1:] == title and _isdigits(keys[0]) or keys[:-1] == title and _isdigits(keys[-1]))
            for keys in heads
        )
        if not title or not (columns or named):
            continue
        for r, row in enumerate(grid[1:], 1):
            if not row or row[0] < 0 or _cell_keys(out, row[0])[:1] != [code]:
                continue
            if len(columns) != 1 or len(row) != len(heads) or -1 in row:
                return -1, 0
            col = columns[0]
            # A two-cell header can place its ID above the amount and
            # its caption above a separate, fixed cents suffix.
            if _merged_cell(out, grid[0][col]):
                continue
            if col and len(heads[col - 1]) == 1 and _isdigits(heads[col - 1][0]):
                if (
                    heads[col - 1] != [column]
                    or _merged_cell(out, grid[0][col - 1])
                    or _merged_cell(out, row[col])
                    or not re.fullmatch(r"\s*[,.]00\s*", out.cells[row[col]].text)
                ):
                    continue
                col -= 1
            # A code can span several rows under the same headers.
            # The printed subfield number distinguishes their blank slots.
            end = r + 1
            while end < len(grid) and grid[end] and grid[end][0] >= 0 and out.cells[grid[end][0]].rowspanned:
                end += 1
            if end > r + 1:
                if not column or not any(not heads[j] and _cell_keys(out, row[j]) == label for j in range(1, col)):
                    return -1, 0
                numbered = []
                for sub in grid[r:end]:
                    if len(sub) != len(heads) or -1 in sub or _merged_cell(out, sub[col]):
                        return -1, 0
                    if re.match(r"\s*" + column + r"\s+\[_{2,}\]", out.cells[sub[col]].text):
                        numbered.append((sub[col], 1))
                if len(numbered) != 1:
                    return -1, 0
                matches.extend(numbered)
                continue
            # A row caption may include its category, printed once down a
            # vertical band. Only blank header cells belong to the stub.
            stub = _cell_keys(out, row[0])[1:]
            band: list[str] = []
            for c in range(1, col):
                if heads[c]:
                    break
                above = r
                while above and c < len(grid[above]) and grid[above][c] >= 0 and out.cells[grid[above][c]].rowspanned:
                    above -= 1
                if c >= len(grid[above]) or grid[above][c] < 0:
                    return -1, 0
                part = _cell_keys(out, grid[above][c])
                below = _grid_cell(out, out.cells[row[0]].table, r + 1, c)
                if above < r or (below >= 0 and out.cells[below].rowspanned):
                    band.extend(part)
                else:
                    stub.extend(part)
            # Some rules transcribe just part of a shared vertical heading.
            if not stub or label[-len(stub) :] != stub:
                continue
            category = label[: -len(stub)]
            if category and not any(band[i : i + len(category)] == category for i in range(len(band))):
                continue
            cell = row[col]
            if _merged_cell(out, cell) or _merged_cell(out, row[0]):
                return -1, 0
            # A flattened row may repeat its printed cents suffix in one
            # cell. Leave one format hint for the ordinary blank check.
            if re.fullmatch(r"\s*[.,]00(?:\s+[.,]00)+\s*", out.cells[cell].text):
                matches.append((cell, len(_cell_tokens(out, cell)) - 1))
                continue
            # Only an explicit placeholder separates a printed column
            # number from a value. A bare integer is still an answer.
            prefix = re.match(r"\s*(\d+)\s+\[_{2,}\]", out.cells[cell].text)
            if prefix and prefix[1] != column:
                return -1, 0
            matches.append((cell, int(bool(prefix))))
    return matches[0] if len(matches) == 1 else (-1, 0) if matches else None


def _stacked_column(out: Out, row_id: str, column: str, caption: str, code_entry: bool) -> tuple[int, int] | None:
    """Map 'AA2 col. 3 — Net' through a numbered header to a stacked data row."""
    matches = []
    caption_keys = word_keys(caption)
    for grid in out.grids:
        # A blank, vertically merged stub spans the header. Each data stub
        # spans its own block, whose subrows share the header's bottom edge.
        if not grid or not grid[0] or grid[0][0] < 0 or _cell_keys(out, grid[0][0]):
            continue
        start = next((r for r, cells in enumerate(grid) if cells and cells[0] >= 0 and _cell_keys(out, cells[0])), 0)
        if not start:
            continue
        for r, cells in enumerate(grid):
            if not cells or cells[0] < 0 or _cell_keys(out, cells[0]) != [row_id]:
                continue
            end = r + 1
            while end < len(grid) and grid[end] and grid[end][0] >= 0 and out.cells[grid[end][0]].rowspanned:
                end += 1
            if end - r > start:
                continue
            for offset in range(end - r):
                h = start - (end - r) + offset
                targets = grid[r + offset]
                if len(targets) != len(grid[h]) or -1 in targets or -1 in grid[h]:
                    continue
                for col in range(1, len(targets)):
                    top = h
                    while top and col < len(grid[top]) and grid[top][col] >= 0 and out.cells[grid[top][col]].rowspanned:
                        top -= 1
                    if col >= len(grid[top]) or grid[top][col] < 0:
                        continue
                    title = _cell_keys(out, grid[top][col])
                    target = targets[col]
                    # Some grids put the number in superscript inside each
                    # code cell. Keep a plain digit as a potential answer.
                    prefix = code_entry and title == caption_keys
                    if prefix:
                        cell = out.cells[target]
                        if (
                            _merged_cell(out, target)
                            or cell.first > cell.last
                            or out.toks[cell.first].key != column
                            or not cell.text.lstrip().startswith(column.translate(_SUPERSCRIPT))
                        ):
                            matches.append((-1, 0))
                            continue
                        title = [column, *title]
                    elif title[:1] != [column]:
                        continue
                    if out.cells[target].rowspanned or out.cells[target].colspanned:
                        continue
                    # A split header can place a shared caption above the
                    # number. A percent sign identifies a unit, whereas a strip
                    # of bare numbers may be repeated as IDs in the body.
                    ancestors = _header_path(out, grid, top, col)
                    if title[1:] != caption_keys and (not ancestors or ancestors[-1] + title[1:] != caption_keys):
                        continue
                    if len(title) == 1 and not (caption.endswith("%") and "%" in out.cells[grid[top][col]].text):
                        matches.append((-1, 0))
                        continue
                    if any(
                        out.cells[a].colspanned != out.cells[b].colspanned
                        for a, b in zip(grid[h], targets, strict=True)
                    ):
                        continue
                    matches.append((target, int(prefix)))
    # A bare column heading in a damaged grid cannot certify a blank row.
    if (
        code_entry
        and not matches
        and any(c.table >= 0 and _cell_keys(out, ci) == caption_keys for ci, c in enumerate(out.cells))
    ):
        return -1, 0
    return matches[0] if len(matches) == 1 else (-1, 0) if matches else None


def _band_title(headers: list[list[str]], columns: list[str]) -> bool:
    """A rule may abbreviate a wrapped header or qualify its leaf with a band name."""
    if headers[-len(columns) :] == [word_keys(c) for c in columns]:
        return True
    if not headers:
        return False
    if len(columns) == 1 and len(headers) > 1 and (m := re.fullmatch(r"(.+) \(([^()]+)\)", columns[0])):
        return headers[-1] == word_keys(m[1]) and headers[-2][-1:] == word_keys(m[2])
    title = word_keys(" ".join(columns))
    leaf = headers[-1]
    if len(title) < 6 or title[:2] != leaf[:2] or title[-2:] != leaf[-2:]:
        return False
    # Extra digits can identify another rate or plan.
    terms = iter(leaf)
    return [t for t in leaf if _isdigits(t)] == [t for t in title if _isdigits(t)] and all(t in terms for t in title)


def _banded_slot(out: Out, section: str, row_label: str, columns: list[str], checkbox: bool) -> int | None:
    """Find a specific row and leaf under the printed question and optional parent column."""
    targets = []
    for grid in out.grids:
        if not grid or not grid[0] or grid[0][0] < 0:
            continue
        heading = next((c for c in reversed(out.cells[: grid[0][0]]) if c.last >= c.first), None)
        if heading is None or heading.table >= 0 or out.toks[heading.first].key != section:
            continue
        row = word_keys(row_label)
        start = next(
            (
                r
                for r, cells in enumerate(grid)
                if cells and cells[0] >= 0 and _cell_keys(out, cells[0])[:-1] == row[:-1]
            ),
            0,
        )
        if not start:
            continue
        for cells in grid[start:]:
            if not cells or cells[0] < 0 or _cell_keys(out, cells[0]) != row:
                continue
            for col, ci in enumerate(cells[1:], 1):
                if ci < 0 or _merged_cell(out, ci):
                    continue
                headers = _header_path(out, grid, start, col)
                if _band_title(headers, columns):
                    targets.append(ci)
    if len(targets) != 1:
        return -1 if targets else None
    if not checkbox:
        return targets[0]
    cell = out.cells[targets[0]]
    return targets[0] if cell.first == cell.last and out.toks[cell.first].box else -1


def _lettered_slot(out: Out, path: str, checkbox: bool) -> int | None:
    """Resolve either axis of a rectangular grid with lettered rows or columns."""
    if m := re.fullmatch(r"(\d+\.\d+) (.+) \(([A-Z])\)", path):
        # The first two columns carry the row number and caption.
        corner: list[list[str]] = [[], []]
        stub = [word_keys(m[1]), word_keys(m[2])]
        header = word_keys(m[3])
    elif m := re.fullmatch(r"(\d+) (\([a-z]\) .+) — ([A-Z])", path):
        # The table number sits above the row letters.
        corner = [[m[1]]]
        stub = [word_keys(m[3])]
        header = word_keys(m[2])
    else:
        return None

    width = len(stub)
    targets = []
    for grid in out.grids:
        if len(grid) < 2 or len(grid[0]) <= width or -1 in grid[0]:
            continue
        top = [_cell_keys(out, ci) for ci in grid[0]]
        if top[:width] != corner or not any(top[width:]):
            continue
        columns = [j for j in range(width, len(top)) if top[j][:1] == header[:1]]
        for row in grid[1:]:
            if len(row) < width or -1 in row[:width] or [_cell_keys(out, ci) for ci in row[:width]] != stub:
                continue
            if (
                (width == 2 and out.cells[row[0]].text.strip(" *\n\t") != m[1])
                or len(columns) != 1
                or top[columns[0]] != header
                or len(row) != len(top)
                or -1 in row
                or any(_merged_cell(out, ci) for ci in grid[0][width:] + row)
            ):
                return -1
            targets.append(row[columns[0]])
    if len(targets) != 1:
        return -1 if targets else None
    cell = out.cells[targets[0]]
    if checkbox and not (cell.first == cell.last and out.toks[cell.first].box):
        return -1
    return targets[0]


def _signature_slot(out: Out, owner: str, header: str, ordinal: str) -> int | None:
    """Resolve a repeated signature ordinal inside a single applicant's row span."""
    targets = []
    for grid in out.grids:
        if not grid:
            continue
        cols = [col for col, ci in enumerate(grid[0]) if ci >= 0 and _cell_keys(out, ci) == word_keys(header)]
        if len(cols) != 1:
            continue
        col = cols[0]
        active = False
        for ri, row in enumerate(grid[1:], 1):
            if not row or row[0] < 0:
                active = False
                continue
            if not out.cells[row[0]].rowspanned:
                # A single collapsed cell can include ordinals from
                # several lines. Require a real span and one local ordinal.
                active = (
                    ri + 1 < len(grid)
                    and bool(grid[ri + 1])
                    and grid[ri + 1][0] >= 0
                    and out.cells[grid[ri + 1][0]].rowspanned
                    and _cell_keys(out, row[0])[: len(word_keys(owner))] == word_keys(owner)
                )
            if (
                active
                and col < len(row)
                and row[col] >= 0
                and len(re.findall(r"\(\d+\)", out.cells[row[col]].text)) == 1
                and re.match(r"\s*\(" + ordinal + r"\)\s+", out.cells[row[col]].text)
            ):
                targets.append(row[col])
    return targets[0] if len(targets) == 1 else -1 if targets else None


def _lettered_stub(ref: Reference, out: Out, ci: int) -> tuple[int, list[int]] | None:
    """Identify a complete numbered side caption and its own trailing code or boxes."""
    if ci < 0 or _merged_cell(out, ci):
        return None
    cell = out.cells[ci]
    tokens = list(range(cell.first, cell.last + 1))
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
    if len(words) > 1 and " " + " ".join(words) + " " in " " + " ".join(word_keys(ref.page_text)) + " ":
        return None
    return fields[0]


def _line_reading(out: Out, c: Cell, offset: int) -> Reading:
    toks = [j for j in range(c.first, c.last + 1) if out.toks[j].start >= offset]
    return Reading(toks, _strip(c.text[offset:]))


def _repeated_total_codes(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Some total rows repeat their last caption letter as a printed transfer code."""
    results: dict[int, Reading | None] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.table >= 0 or not re.search(" [A-Z]$", it.label):
            continue
        caption = word_keys(it.label)
        if len(caption) < 3 or f"{it.label} {it.label[-1]}" not in " ".join(ref.page_text.split()):
            continue
        for grid in out.grids:
            for row in grid:
                if len(row) < 3 or -1 in row or _cell_keys(out, row[0]) != [*caption, caption[-1]]:
                    continue
                if any(not out.cells[j].colspanned for j in row[1:-1]) or _merged_cell(out, row[-1]):
                    continue
                results[x] = _line_reading(out, out.cells[row[-1]], 0) if x not in results else None
    return results


def _caption_code_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve 'Caption **2AB** 3 400' when the rule puts the field code first."""
    codes: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.location or it.indexed_cell:
            continue
        path = _rule_path(it) if re.fullmatch(r"[A-Z0-9][A-Z]{2}", it.ctx) else it.label
        if match := re.match(r"([A-Z0-9][A-Z]{2}) (.+)", path):
            codes.setdefault(match[1], []).append((x, word_keys(match[2])))
    if len(codes) < 2:
        return {}

    results: dict[int, Reading | None] = {}
    seen: set[int] = set()
    heading: list[str] = []
    for ci, c in enumerate(out.cells):
        if c.table >= 0:
            heading = []
            continue
        if c.first > c.last:
            continue
        # A series of years may share a heading. Keep it only across
        # adjacent year rows and require the printed year when specified.
        ids = [t for t in out.toks[c.first : c.last + 1] if c.text[t.start : t.end] in codes]
        first = out.toks[c.first].key
        year = c.first < c.last and re.fullmatch(r"(?:19|20)\d\d", first) and out.toks[c.first + 1] in ids
        if not year:
            heading = _cell_keys(out, ci) if c.text.rstrip().endswith(":") else []
        if len(ids) != 1:
            continue
        tok = ids[0]
        fields = codes[c.text[tok.start : tok.end]]
        if len(fields) != 1:
            continue
        x, caption = fields[0]
        if not caption:
            continue
        if year:
            # Parenthesized years identify rows. An unqualified year in a
            # shared caption can be the reporting year for several source years.
            if re.search(r"\((?:19|20)\d\d\)$", ref.items[x].label) and caption[-1] != first:
                results[x] = None
                seen.add(x)
                continue
            title = caption[:-1] if caption[-1] == first else caption
            if title and title != heading[: len(title)] and title != heading[-len(title) :]:
                continue
        else:
            prefix = c.text[: tok.start].removesuffix("**").rstrip(". ")
            # A separately italicized instruction may precede the field code.
            if word_keys(prefix) != caption:
                before, _, note = prefix.removesuffix("*").rpartition(" *")
                if not prefix.endswith("*") or not any(ch.isalpha() for ch in note) or word_keys(before) != caption:
                    continue
        slot = re.fullmatch(r"(?:\*\*)?(?:\s*:)?\s+(\[_{2,}\]|[-+−]?\d[\d .,]*)", c.text[tok.end :].rstrip())
        if x in seen:
            results[x] = None
        elif slot:
            results[x] = _line_reading(out, c, tok.end + slot.start(1))
        seen.add(x)
    return results


def _coded_column_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Resolve flattened rows like 'Income 123 [___] 500' under 'Local USD | Federal USD'."""
    headers: list[tuple[int, list[str]]] = []
    for ci, c in enumerate(out.cells):
        if c.table < 0 and "|" in c.text:
            parts = [word_keys(part) for part in c.text.split("|")]
            if all(parts) and all(part[1:] == parts[0][1:] for part in parts):
                headers.append((ci, [part[0] for part in parts]))
    if not headers:
        return {}

    rows: dict[str, dict[str, list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        row, sep, owner = _rule_path(it).rpartition(" — ")
        keys = word_keys(owner) if sep else []
        if len(keys) == 1:
            rows.setdefault(row, {}).setdefault(keys[0], []).append(x)

    results: dict[int, Reading | None] = {}
    claimed: dict[int, list[int]] = {}
    for row, fields in rows.items():
        if len(fields) < 2 or any(len(xs) != 1 for xs in fields.values()):
            continue
        matches = [(ci, cols) for ci, cols in headers if len(cols) == len(fields) and set(cols) == fields.keys()]
        if len(matches) != 1:
            continue
        header, cols = matches[0]
        if m := re.fullmatch(r"(\d{3,5}) (.+)", row):
            code, caption = m[1], m[2]
        elif m := re.fullmatch(r"(.+) (\d{3,5})", row):
            code, caption = m[2], m[1]
        else:
            continue
        keys = word_keys(caption)
        if not any(k.isalpha() for k in keys):
            continue
        # The identifier may be reused on a later numbered line. Match
        # leading line numbers in place, even when cross-references repeat them.
        starts = re.match(r"\d+(?:\.\d+)?\.? ", caption)
        nums = word_keys(starts[0]) if starts else []
        candidates = []
        end_header = next((ci for ci, _ in headers if ci > header), len(out.cells))
        for ci in range(header + 1, end_header):
            c = out.cells[ci]
            if c.table >= 0:
                continue
            # A value can itself equal the row code. Split only once.
            words = [out.toks[j].key for j in range(c.first, c.last + 1)]
            if code not in words:
                continue
            prefix = words[: words.index(code)]
            tok = out.toks[c.first + len(prefix)]
            before = c.text[: tok.start].rstrip("*")
            if before and not before[-1].isspace():
                continue
            # A bare code may introduce a vertical layout. Only bind rows
            # that actually contain an inline slot after the code.
            if not re.match(r"\**\s+(?:–\s+)?(?:\[_{2,}\]|[-+−]?\d)", c.text[tok.end :]):
                continue
            if nums and prefix and _isdigits(prefix[0]) and prefix[: len(nums)] != nums:
                continue
            title = keys[len(nums) :]
            if not title:
                continue
            # Ignore a printed line number. An italic caption may trail a
            # person number. Otherwise require the caption to begin the row.
            if line := re.match(r"^[* ]*(\d+(?:\.\d+)?\.?)\s+", before):
                prefix = prefix[len(word_keys(line[1])) :]
            if prefix and before.rstrip().endswith("*") and prefix[-1] == title[0]:
                prefix = [prefix[-1], *prefix[:-1]]
            if not prefix or prefix[0] != title[0]:
                continue
            if re.search(r"\s\d{3,5}\s+$", before) and prefix[-1] != title[-1]:
                continue
            remaining = iter(prefix)
            if all(key in remaining for key in title):
                candidates.append((ci, tok.end))
        if not candidates:
            continue
        # A partial or repeated row cannot determine which column owns a slot.
        results.update({xs[0]: None for xs in fields.values()})
        if len(candidates) != 1:
            continue
        ci, end = candidates[0]
        if ci in claimed:
            results.update(dict.fromkeys(claimed[ci]))
            continue
        claimed[ci] = [xs[0] for xs in fields.values()]
        c = out.cells[ci]
        tail = c.text[end:].lstrip("*")
        if not tail or not tail[0].isspace():
            continue
        offset = len(c.text) - len(tail)
        slots = list(re.finditer(r"\S+", tail))
        if len(slots) == 2 * len(cols) and all(slot[0] == "–" for slot in slots[::2]):
            slots = slots[1::2]
        if len(slots) != len(cols) or not all(re.fullmatch(r"\[_{2,}\]|[-+−]?\d+(?:[.,]\d+)*", s[0]) for s in slots):
            continue
        for owner, slot in zip(cols, slots, strict=True):
            tokens = [j for j in range(c.first, c.last + 1) if slot.start() <= out.toks[j].start - offset < slot.end()]
            results[fields[owner][0]] = Reading(tokens, slot[0])
    return results


def _paired_column_readings(
    ref: Reference, out: Out, groups: dict[tuple[str, str, str], dict[str, list[int]]]
) -> dict[int, Reading | None]:
    """Two printed owners can head a run of rows of the form 'Caption: 123 | [___]'.

    Bind columns in header order. Before the first numbered section (a
    continuation page) only a unique, complete caption can identify a row.
    """
    pairs = [
        (section, word_keys(label), siblings)
        for (kind, section, label), siblings in groups.items()
        if kind == "column" and len(siblings) == 2 and all(len(xs) == 1 for xs in siblings.values())
    ]
    if not pairs:
        return {}
    headers: dict[tuple[str, ...], set[tuple[str, str]]] = {}
    for a, b in {tuple(siblings) for _, _, siblings in pairs}:
        for left, right in ((a, b), (b, a)):
            headers.setdefault(tuple(word_keys(left) + word_keys(right)), set()).add((left, right))
    duplicates = {tuple(word_keys(owner) * 2) for _, _, siblings in pairs for owner in siblings}
    section = ""
    owners: tuple[str, str] | None = None
    results: dict[int, Reading | None] = {}
    paper = " " + " ".join(word_keys(ref.page_text)) + " "
    slot = r"(\[_{2,}\]|[-+−]?\d+|[A-Z]+\d+)(?:\s+[.,]00)?"
    for ci, c in enumerate(out.cells):
        if c.table < 0:
            if heading := re.match(r"^[#* ]*(\d+)\s+-\s+", c.text):
                section = heading[1]
            head = tuple(_cell_keys(out, ci))
            if head in duplicates:
                owners = None
            if choices := headers.get(head):
                owners = (
                    next(iter(choices))
                    if len(choices) == 1 and not any(out.toks[t].box for t in range(c.first, c.last + 1))
                    else None
                )
        elif c.col == 0 and c.row == 0 and ":" not in c.text:
            # A local table header replaces any earlier prose column order.
            row = out.grids[c.table][0]
            owners = None
            if len(row) == 2 and -1 not in row:
                first_keys, second_keys = (_cell_keys(out, j) for j in row)
                choices = headers.get(tuple(first_keys + second_keys), set())
                if len(choices) == 1:
                    candidate = next(iter(choices))
                    if word_keys(candidate[0]) == first_keys and word_keys(candidate[1]) == second_keys:
                        owners = candidate
        # In a two-cell row each amount can repeat its owner before a
        # printed cents mask. A shortened owner must uniquely identify
        # one of the two columns of the exact numbered caption.
        if c.table >= 0 and not c.col and section and ":" in c.text:
            caption, _, first = c.text.rpartition(":")
            row = out.grids[c.table][c.row]
            twins = [siblings for number, keys, siblings in pairs if number == section and keys == word_keys(caption)]
            if len(twins) == 1 and len(row) == 2 and all(j >= 0 and not _merged_cell(out, j) for j in row):
                by_name = {word_keys(name)[0]: xs[0] for name, xs in twins[0].items() if word_keys(name)}
                cells = [first, out.cells[row[1]].text]
                inline = [re.fullmatch(r"\s*([^\W\d_]{3,})\s+`(,\s*\.00|\d[\d,.]*)`\s*", text) for text in cells]
                if len(by_name) == 2 and {m[1].casefold() for m in inline if m} == by_name.keys():
                    for m, j in zip(inline, row, strict=True):
                        assert m
                        x = by_name[m[1].casefold()]
                        offset = out.cells[j].text.index("`") + 1
                        tokens = _line_reading(out, out.cells[j], offset).toks
                        reading = Reading([], "") if m[2].startswith(",") else Reading(tokens, m[2])
                        results[x] = reading if x not in results else None
                    continue
        if not owners or c.col:
            continue
        label, colon, tail = c.text.rpartition(":")
        if not colon:
            # Printed cents can delimit two entries without a colon.
            # Require both intact masks and the whole printed caption.
            if c.table >= 0 or not section or not re.search(r"[.,]00\b", c.text):
                continue
            framed = re.fullmatch(r"(.+?) ((?:\[_{2,}\]|(?:[-+−]?\d+[ \t]*)?[.,]\d{2}\b).*)", c.text)
            if not framed or " " + " ".join(word_keys(framed[1])) + " " not in paper:
                continue
            label, tail = framed[1], framed[2]
            # A mask before a lone blank belongs to the repeated
            # one-line-per-owner reader, not to an inline pair.
            if re.fullmatch(r"[.,]00\s+\[_{2,}\]\s*", tail):
                continue
        words = word_keys(label)
        if any(words[-len(word_keys(owner)) :] == word_keys(owner) for owner in owners):
            continue  # An explicit owner on each line takes precedence over the shared header.
        matches = [
            (siblings, keys)
            for number, keys, siblings in pairs
            if (not section or number == section)
            and siblings.keys() == set(owners)
            and (words == keys or (section and len(keys) >= 3 and keys in (words[: len(keys)], words[-len(keys) :])))
        ]
        if len(matches) != 1:
            continue
        siblings, keys = matches[0]
        if colon and words != keys and len(keys) < 5:
            continue
        # A pipe may have been split into grid cells already. In prose,
        # a whitespace separator needs at least one explicit placeholder.
        second = c
        offset = len(label) + 1
        if c.table >= 0:
            row = out.grids[c.table][c.row]
            if len(row) != 2 or row[1] < 0 or out.cells[row[1]].rowspanned:
                continue
            second = out.cells[row[1]]
            offset = -len(tail) - 1
            tail += "|" + second.text
        value = slot if colon else r"(\[_{2,}\]\s*[.,]00|[-+−]?\d+\s*[.,]\d{2})"
        pair = re.fullmatch(rf"\s*{value}(\s*\|\s*|\s+){value}\s*", tail)
        if not colon and any(t.box for t in out.toks[c.first : c.last + 1]):
            pair = None
        if not pair or (colon and "|" not in pair[2] and not any(pair[i].startswith("[") for i in (1, 3))):
            # A lone placeholder cannot supply both owners.
            if not colon or "|" in tail or re.fullmatch(rf"\s*{slot}\s*", tail):
                results.update({xs[0]: None for xs in siblings.values()})
            continue
        for owner, index, target, base in ((owners[0], 1, c, len(label) + 1), (owners[1], 3, second, offset)):
            [x] = siblings[owner]
            start = base + pair.start(index)
            toks = [
                t for t in range(target.first, target.last + 1) if start <= out.toks[t].start < base + pair.end(index)
            ]
            results[x] = Reading(toks, pair[index]) if x not in results else None
    return results


def _printed_table_prefix(ref: Reference, it: Item, out: Out, c: Cell) -> Reading | None:
    """Strip a printed currency box ID or a footnote tied to the mapped row."""
    if it.pid:
        m = re.match(r"\s*(.*?)\b" + re.escape(it.pid) + r"\s*[$£€¥]\s*", c.text, re.I)
        if m:
            # A total can repeat a short printed instruction above its
            # identifier. Numeric material could be a conflicting amount.
            prefix = " ".join(m[1].split())
            if not prefix or (prefix in ref.page_text and all(x.isalpha() for x in prefix.split())):
                return _line_reading(out, c, m.end())
    elif ref.page_text and (mark := re.match(r"\s*([a-z])\s+(?=[\d−+-]|\[__)", c.text)):
        # A note letter is also printed at the end of the source row.
        # The caption can continue on a second line after the letter.
        tag = mark[1]
        name = word_keys(it.label.partition(" / ")[0])
        if name and re.search(r"(?:^|  )" + tag + r"\.\s+\w", ref.page_text, re.M):
            for row in re.findall(r"^(.+?)  +" + tag + r"\s*$", ref.page_text, re.M):
                keys = word_keys(row)
                if keys and keys == name[: len(keys)] and (len(keys) >= 3 or keys == name):
                    return _line_reading(out, c, mark.end())
    return None


def _currency_lines(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """A dotted box number can follow its caption and a printed calculation."""
    results: dict[int, Reading | None] = {}
    labels = {
        it.label.partition(" ")[0]: (x, it.label.partition(" ")[2])
        for x, it in enumerate(ref.items)
        if it.kind == "text" and it.table < 0 and re.match(r"^\d+\.\d+[A-Z]? ", it.label)
    }
    if not labels:
        return results
    for c in out.cells:
        if c.table >= 0 or not (m := re.search(r"\s(\d+\.\d+[A-Z]?)\s*[$£€¥]\s*", c.text)) or m[1] not in labels:
            continue
        x, title = labels[m[1]]
        keys = word_keys(title)
        caption = c.text[: m.start()]
        if not keys or word_keys(caption)[: len(keys)] != keys:
            continue
        tail = caption[out.toks[c.first + len(keys) - 1].end :].strip(" *)")
        if tail and tail not in ref.page_text.splitlines():
            continue
        results[x] = _line_reading(out, c, m.end()) if x not in results else None
    return results


def _numbered_field_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind separate label: value lines to printed questions and their subheadings."""
    fields: dict[str, dict[tuple[str, ...], list[int]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.ctx or it.location or it.indexed_cell:
            continue
        if m := re.fullmatch(r"(Step \d+ — Option \d+|\d+ [a-z]\)|\d+[A-Z]\.) (.+)", it.label):
            owner, key = " ".join(word_keys(m[1])), tuple(word_keys(m[2]))
        elif m := re.fullmatch(r"(\d+)\. (?:\$ (.+) \(dollar amount\)|(.+) % \(percentage\))", it.label):
            # Symbols disappear during word tokenization, but distinguish
            # two inputs with the same caption in the same question.
            owner = m[1]
            key = (*word_keys(m[2] or m[3]), "$" if m[2] else "%")
        elif 0 < x < len(ref.items) - 1 and (m := re.match(r"(\d+[A-Z])\. ", ref.items[x - 1].label)):
            # An unnumbered caption between peers with the same ID belongs
            # to that block. Otherwise the next block can look like a copy.
            if not ref.items[x + 1].label.startswith(m[0]):
                continue
            owner, key = m[1].casefold(), tuple(word_keys(it.label))
        else:
            continue
        fields.setdefault(owner, {}).setdefault(key, []).append(x)
    if not any(len(group) >= 2 for group in fields.values()):
        return {}

    hits: dict[str, dict[int, Reading | None]] = {}
    section = owner = ""
    for c in out.cells:
        if c.table >= 0:
            section = owner = ""
            continue
        line = c.text.strip("*# ")
        if m := re.match(r"(Step \d+|\d+[A-Z]?\.)(?:[ *]+|$)", line):
            section = owner = m[1].removesuffix(".").casefold()
        elif m := re.match(r"^(?:[☐☒☑]\s+)?[*]*(Option \d+|[a-z]\))(?=[ *]|$)", line):
            owner = section + " " + m[1].removesuffix(")").casefold()
        elif c.text.startswith("#"):
            section = owner = ""
        elif owner in fields and c.text.count(":") == 1:
            title, _, tail = c.text.partition(":")
            if not tail.strip() or any(out.toks[j].box for j in range(c.first, c.last + 1)):
                continue
            key = (*word_keys(title), *re.findall(r"[$%]", title))
            matches = fields[owner].get(key, [])
            if len(matches) == 1:
                x = matches[0]
                block = hits.setdefault(owner, {})
                block[x] = None if x in block else _line_reading(out, c, len(title) + 1)
    # A second exact caption in the same block confirms the heading.
    return {x: rd for block in hits.values() if len(block) >= 2 for x, rd in block.items()}


def _printed_arrow_totals(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Read a total after its printed arrow and short identifier below a tree grid."""
    if "►" not in ref.page_text:
        return {}
    labels: dict[str, list[tuple[int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and it.table < 0 and not it.location and not it.indexed_cell:
            if m := re.fullmatch(r"([a-zA-Z]{1,3}) (.+)", it.label.rsplit(" — ", 1)[-1]):
                labels.setdefault(m[1], []).append((x, word_keys(m[2])))
    result: dict[int, Reading | None] = {}
    lines = ref.page_text.splitlines()
    for c in out.cells:
        if c.table >= 0 or "►" not in c.text:
            continue
        m = re.fullmatch(r"(.+)►\s*([a-zA-Z]{1,3})\**:?\s+(\[_{2,}\]|[-−]?\d[\d,]*\.\d{2})\s*", c.text)
        if not m or len(labels.get(m[2], [])) != 1:
            continue
        x, title = labels[m[2]][0]
        prefix = word_keys(m[1])
        words = iter(prefix)
        if len(title) < 3 or not all(k in words for k in title):
            continue
        # Wrapped notes may continue on the next line below the printed code.
        for j, line in enumerate(lines):
            text, arrow, code = line.partition("►")
            if (
                arrow
                and code.strip() == m[2]
                and prefix in (word_keys(text), word_keys(text + " " + "".join(lines[j + 1 : j + 2])))
            ):
                result[x] = _line_reading(out, c, m.start(3)) if x not in result else None
    return result


def _scoped_line_readings(ref: Reference, out: Out) -> dict[int, Reading | None]:
    """Bind repeated labels to printed owners before comparing any answers.

    Each keyed group has sibling rules with different owners. A recognized
    group with a missing or duplicate owner leaves that field unresolved.
    """
    results = _caption_code_readings(ref, out)
    if ref.source != "rules":
        from .forms_v2_records import _continuation_blanks

        results.update(_continuation_blanks(ref, out))
        results.update(_printed_arrow_totals(ref, out))
        results.update(_currency_lines(ref, out))
        results.update(_repeated_total_codes(ref, out))
        return results
    groups: dict[tuple[str, str, str], dict[str, list[int]]] = {}
    results.update(_coded_column_readings(ref, out))
    results.update(_numbered_field_readings(ref, out))
    row_counts = Counter(_rule_path(it).partition(" ")[0].casefold() for it in ref.items)
    for x, it in enumerate(ref.items):
        # Exact section, caption and owner can be supplied separately
        # when sparse rules abbreviate the shared printed instruction.
        loc = it.location
        if it.kind == "text" and loc and loc.number and loc.anchor and loc.option and not loc.row and not loc.header:
            groups.setdefault(("column", loc.number, loc.anchor), {}).setdefault(loc.option, []).append(x)
            continue
        if it.kind != "text" or it.location or it.indexed_cell:
            continue
        # A numbered currency field may repeat its heading after its
        # checklist. Only the second copy has a value slot, and only
        # explicit option lines may intervene.
        if match := re.fullmatch(r"(\d+)\. (.+☒.+[$£€¥])", it.label):
            section = ""
            headings = []
            for ci, cell in enumerate(out.cells):
                line = cell.text.lstrip(" -*#")
                if number := re.match(r"(\d+)\.\s", line):
                    section = number[1]
                if cell.table < 0 and section == match[1] and line.startswith(match[2] + ":"):
                    headings.append(ci)
            if len(headings) >= 2:
                results[x] = None
            if len(headings) == 2:
                a, b = headings
                first, second = out.cells[a], out.cells[b]
                options = [c for c in out.cells[a + 1 : b] if c.text.strip()]
                tail = second.text.removeprefix(first.text).strip()
                # A missing check does not remove a separate amount.
                # Require the complete ordered list of printed options.
                listed = " ".join(c.text.strip(" -*").lstrip("☐☒").strip() for c in options)
                marks = [c.first < c.last and bool(out.toks[c.first].box) for c in options]
                complete = all(marks) or (
                    marks.count(False) == 1
                    and x >= len(options)
                    and all(
                        option.kind == "box"
                        and (p := option.location)
                        and p.anchor
                        and match[2].startswith(p.anchor + " ")
                        and p.choices == listed
                        and c.text.strip(" -*").lstrip("☐☒").strip() == p.option
                        for option, c in zip(ref.items[x - len(options) : x], options, strict=True)
                    )
                )
                if (
                    first.text.strip(" -*#") == match[2] + ":"
                    and len(options) >= 2
                    and complete
                    and all(c.table < 0 for c in options)
                    and re.fullmatch(r"\[_{2,}\]|[-+−]?\d[\d,.]*", tail)
                ):
                    results[x] = _line_reading(out, second, len(first.text))
            continue
        path = _rule_path(it)
        # A flattened row with only one field needs no column heading
        # when the exact ID and caption precede a printed cents box.
        if (pair := _ROW_COLUMN.fullmatch(path)) and row_counts[pair[1].casefold()] == 1:
            code = pair[1].casefold()
            rows = [c for c in out.cells if c.first <= c.last and out.toks[c.first].key == code]
            if len(rows) == 1 and rows[0].table < 0:
                c = rows[0]
                amount_line = re.fullmatch(r"(.+?)\s+[.,]00\s+(\[_{2,}\]|[-+−]?\d[\d .,]*)", c.text.strip())
                if amount_line and word_keys(amount_line[1]) == [code, *word_keys(pair[3])]:
                    results[x] = _line_reading(out, c, c.text.rindex(amount_line[2]))
            continue
        if m := re.fullmatch(r"(Part \w+) — (\d+)\. (.+)", path):
            group = ("block", m[1], m[3])
            owner = m[2]
        elif m := re.fullmatch(r"(\d+) - ([^—]+) — ([^—]+)", path):
            group = ("column", m[1], m[2])
            owner = m[3]
        elif m := re.fullmatch(r"(\d{2,4})\. (.+)", path):
            group = ("line", "", m[2])
            owner = m[1]
        elif m := re.fullmatch(r"([A-Z]) — (.+) ([1-9]\d?) \(([A-Z])\)", path):
            group = ("list", m[1] + m[4], m[2])
            owner = m[3]
        else:
            continue
        groups.setdefault(group, {}).setdefault(owner, []).append(x)
    for (kind, section, caption), siblings in groups.items():
        if len(siblings) < 2 or any(len(xs) != 1 for xs in siblings.values()):
            continue
        keys = word_keys(caption)
        if len(keys) < 2:
            continue
        candidates: dict[str, list[Reading]] = {}
        active = False
        block = ""
        previous = ""
        blanks: list[int] = []
        for ci, c in enumerate(out.cells):
            if c.table >= 0:
                if kind == "line":
                    active = False
                block = previous = ""
                continue
            if c.last < c.first:
                continue
            words = _cell_keys(out, ci)
            if kind == "line":
                # One caption followed by several numbered amounts or
                # explicit blanks. A new caption ends the run.
                number = re.fullmatch(r"\s*(\d{2,4})\.\s+(\[_{2,}\]|[-+−]?\d[\d .,]*)\s*", c.text)
                if active and number and number[1] in siblings:
                    candidates.setdefault(number[1], []).append(_line_reading(out, c, number.start(2)))
                else:
                    active = words == keys
            elif kind == "column":
                if heading := re.match(r"^[#* ]*(\d+)\s+-\s+", c.text):
                    active = heading[1] == section
                if (
                    active
                    and c.text.rstrip().endswith("]")
                    and (blank := re.fullmatch(r"(.+?)\s+(?:[.,]00\s+)?\[_{2,}\]\s*", c.text))
                ):
                    if word_keys(blank[1]) == keys:
                        blanks.append(ci)
                # A bare row name immediately followed by the next
                # printed checkbox instruction has no column entries.
                if active and c.text.strip().removesuffix(":") == caption and (nxt := _next_cell(out, ci)) >= 0:
                    following = out.cells[nxt]
                    intro, box, tail = following.text.partition("☒")
                    if box and following.table < 0 and len(word_keys(tail)) >= 4:
                        # Printed text may encode the example cross as T.
                        prefix = keys + word_keys(intro) + ["t"] + word_keys(tail)[:4]
                        if " " + " ".join(prefix) + " " in " " + " ".join(word_keys(ref.page_text)) + " ":
                            results.update({xs[0]: None for xs in siblings.values()})
                if active and ":" in c.text:
                    label, _, _ = c.text.partition(":")
                    prefix = word_keys(re.sub(r"\s+[.,]00\s+", " ", label))
                    for owner in siblings:
                        if prefix == keys + word_keys(owner):
                            candidates.setdefault(owner, []).append(_line_reading(out, c, len(label) + 1))
            elif kind == "block":
                if re.match(r"^[* ]*part\s+\w+\b", c.text, re.I) or c.text.startswith("#"):
                    active = words[:2] == word_keys(section)
                    block = ""
                if not active:
                    continue
                if number := re.match(r"^[* ]*(\d+)\.\s+", c.text):
                    block = number[1]
                # A parenthesized instruction can separate the printed
                # caption from the colon that introduces its answer.
                if block in siblings and ":" in c.text:
                    label, _, _ = c.text.partition(":")
                    if word_keys(re.sub(r"\s*\([^()]*\)\s*$", "", label)) == keys:
                        candidates.setdefault(block, []).append(_line_reading(out, c, len(label) + 1))
            else:
                if c.text.startswith("#"):
                    active = words[:1] == [section[0].lower()]
                # The preceding count line ends in the code and a count.
                # Preserve every explicit blank as one positional slot.
                # Split once from the right. Dot leaders can be extremely
                # long on OCR output, especially in flattened HTML tables.
                leader, dots, tail = c.text.rpartition("..")
                if active and previous == section[1] and dots and word_keys(leader) in (keys, keys[:-1]):
                    slots = list(re.finditer(r"\S+", tail))
                    if len(word_keys(leader)) >= 2 and all(re.fullmatch(r"\d{4}|\[_{2,}\]", slot[0]) for slot in slots):
                        for index, slot in enumerate(slots, 1):
                            start = len(leader) + 2 + slot.start()
                            tokens = [t for t in range(c.first, c.last + 1) if out.toks[t].start == start]
                            candidates.setdefault(str(index), []).append(Reading(tokens, slot[0]))
                code = re.fullmatch(r"\s*([A-Z])\s+(?:\d+|\[_{2,}\])\s*", tail) if dots else None
                previous = code[1] if code else ""
        # No column names are needed when every sibling has an explicit
        # empty slot and all the lines are adjacent and interchangeable.
        if (
            not candidates
            and len(blanks) == len(siblings)
            and all(_next_cell(out, a) == b for a, b in zip(blanks, blanks[1:], strict=False))
        ):
            candidates = {owner: [Reading([], "")] for owner in siblings}
        if kind == "column" and candidates.keys() != siblings.keys():
            continue
        if candidates.keys() & siblings.keys():
            for owner, [x] in siblings.items():
                readings = candidates.get(owner, [])
                results[x] = readings[0] if len(readings) == 1 else None
    from .forms_v2_slots import structured_readings

    for x, reading in _paired_column_readings(ref, out, groups).items():
        results[x] = reading if x not in results else None
    for x, reading in structured_readings(ref, out, groups).items():
        if x not in results:
            results[x] = reading
    return results


def _numbered_stub_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Standalone fields may describe a row whose output repeats only its column IDs."""
    by_code: dict[str, list[tuple[int, str, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind == "text" and it.table < 0 and (m := _ROW_COLUMN.fullmatch(_rule_path(it))) and m[2]:
            by_code.setdefault(m[1].casefold(), []).append((x, m[2], word_keys(m[3])))
    slots: dict[int, int] = {}
    for code, group in by_code.items():
        labels = [caption for _, _, caption in group]
        numbers = [str(j + 1) for j in range(len(group))]
        if len(group) < 2 or [col for _, col, _ in group] != numbers or any(label != labels[0] for label in labels):
            continue
        rows = [
            (grid[0], row)
            for grid in out.grids
            for row in grid[1:]
            if row and row[0] >= 0 and _cell_keys(out, row[0]) == [code]
        ]
        if len(rows) != 1:
            continue
        head, row = rows[0]
        if len(head) != len(row) or any(ci < 0 or _merged_cell(out, ci) for ci in head + row):
            continue
        if [_cell_keys(out, ci) for ci in head] != [[], [], *[[n] for n in numbers]]:
            continue
        # A long citation can follow a section title in the same stub.
        caption = _cell_keys(out, row[1])
        if caption != labels[0]:
            title = next((c for c in reversed(out.cells[: head[0]]) if c.last >= c.first), None)
            if not title or title.table >= 0 or not title.text.startswith("#") or not labels[0]:
                continue
            prefix = caption[: -len(labels[0])]
            if not prefix or word_keys(title.text)[-len(prefix) :] != prefix or caption[len(prefix) :] != labels[0]:
                continue
        slots.update({x: ci for (x, _, _), ci in zip(group, row[2:], strict=True)})
    return slots


def _superscript_row_slots(ref: Reference, out: Out) -> dict[int, int]:
    """Two printed column ordinals can appear as superscripts in the response cells."""
    fields: dict[str, list[tuple[str, int, list[str]]]] = {}
    for x, it in enumerate(ref.items):
        if it.kind != "text" or it.table >= 0 or it.indexed_cell or (it.location and not it.location.code_entry):
            continue
        if m := re.fullmatch(r"([a-zA-Z]+\d+) col\. (\d+) — ([^—]+?)(?: — .+)?", _rule_path(it)):
            fields.setdefault(m[1].casefold(), []).append((m[2], x, word_keys(m[3])))
    if not fields:
        return {}
    counts = Counter(t.key for t in out.toks)
    result: dict[int, int] = {}
    for c in out.cells:
        if c.table < 0 or c.first != c.last or (code := out.toks[c.first].key) not in fields or counts[code] != 1:
            continue
        pair = sorted(fields[code])
        if [col for col, _, _ in pair] != ["1", "2"] or pair[0][2] != pair[1][2] or len(pair[0][2]) < 2:
            continue
        row = _logical_cells(out, c)
        if (
            len(row) < 3
            or [t.key for j in row[:-2] for t in out.toks[out.cells[j].first : out.cells[j].last + 1]] != pair[0][2]
        ):
            continue
        # A plain digit can itself be a valid answer. Require the exact
        # superscript sequence in distinct cells after the full caption.
        for (col, _, _), j in zip(pair, row[-2:], strict=True):
            cell = out.cells[j]
            if (
                cell.first > cell.last
                or out.toks[cell.first].key != col
                or not cell.text.lstrip().startswith(col.translate(_SUPERSCRIPT))
            ):
                break
        else:
            result.update({pair[0][1]: row[-2], pair[1][1]: row[-1]})
    return result


def _code_beside_group(it: Item, ref: Reference, out: Out) -> int | None:
    """A code cell can sit beside a two-tier heading with its own subcolumns."""
    label = word_keys(it.label)
    if len(label) < 3 or it.ctx or not ref.page_text:
        return None
    hits = [
        j
        for j, t in enumerate(out.toks)
        if t.key == label[0] and [tok.key for tok in out.toks[j : j + len(label)]] == label
    ]
    if len(hits) != 1:
        return None
    ci = out.tcell[hits[0]]
    c = out.cells[ci]
    if c.table < 0 or c.fill or c.first != hits[0] or c.last - c.first + 1 != len(label) or _merged_cell(out, ci):
        return None
    target = _grid_cell(out, c.table, c.row + 1, c.col)
    if target < 0 or _merged_cell(out, target):
        return None
    head = _logical_cells(out, c)
    lower = _logical_cells(out, out.cells[target])
    if len(head) != 1 or not _merged_cell(out, head[0]) or sum(bool(_cell_keys(out, j)) for j in lower) < 2:
        return None
    # The complete adjacent group must be printed. Its title does
    # not supply an answer to the code prompt in the previous cell.
    sequence = label + [t.key for j in head + lower for t in out.toks[out.cells[j].first : out.cells[j].last + 1]]
    printed = " " + " ".join(word_keys(ref.page_text)) + " "
    return target if _cell_keys(out, head[0]) and " " + " ".join(sequence) + " " in printed else None


def _rule_table_slots(ref: Reference, out: Out) -> tuple[dict[int, int], set[int], dict[int, int]]:
    """Resolve explicit row/column rule paths without consulting expected values.

    Return unique cells, conflicting row IDs and the number of printed ID tokens
    for each recognized numbered coordinate. A coordinate missing from the
    unique cells is unresolved and must not borrow a neighboring amount.
    """
    slots: dict[int, int] = {}
    conflicting: set[int] = set()
    id_tokens: dict[int, int] = {}
    if ref.source != "rules":
        if out.grids:
            slots.update(_numbered_stub_slots(ref, out))
            id_tokens.update(dict.fromkeys(slots, 0))
        return slots, conflicting, id_tokens
    from .forms_v2_grids import (
        _coded_axis_slots,
        _compact_band_mark,
        _lettered_row_slots,
        _ordinal_row_slots,
        _paired_id_slot,
        _positioned_cell,
        _rate_id_slots,
        _rate_row_slots,
        _repeated_line_slots,
        _section_records,
        _section_row_slots,
        legend_slots,
    )

    if out.grids:
        slots.update(_repeated_line_slots(ref, out))
        slots.update(_section_row_slots(ref, out))
        slots.update(_ordinal_row_slots(ref, out))
        slots.update(_section_records(ref, out))
        slots.update(_rate_row_slots(ref, out))
        slots.update(_rate_id_slots(ref, out))
        slots.update(_coded_axis_slots(ref, out))
        slots.update(_lettered_row_slots(ref, out))
        id_tokens.update(dict.fromkeys(slots, 0))
        for x, ci in _superscript_row_slots(ref, out).items():
            slots[x], id_tokens[x] = ci, 1
        for x, (ci, skip) in legend_slots(ref, out).items():
            slots[x], id_tokens[x] = ci, skip
    sections: dict[int, str] = {}
    for table, grid in enumerate(out.grids):
        first = min((ci for row in grid for ci in row if ci >= 0), default=-1)
        if first < 0:
            continue
        preceding = [c for c in out.cells[:first] if c.last >= c.first][-3:]
        for context in reversed(preceding):
            if context.table >= 0:
                break
            heading = re.match(r"^#{1,6}[ \t]+([0-9]{1,3})[ \t]+", context.text)
            if heading is not None:
                sections[table] = heading[1]
                break
            # A parser may emit a short, word-only column-header fragment
            # before its grid. Prose, another heading or values end this scope.
            keys = word_keys(context.text)
            if len(keys) > 6 or any(_digits(k) for k in keys) or context.text.startswith("#"):
                break
    caption_scopes: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for peer in ref.items:
        if peer.kind == "text":
            peer_section, peer_id, peer_caption = _caption_identity(peer.label)
            caption_scopes.setdefault(tuple(word_keys(peer_caption)), []).append((peer_id, peer.ctx or peer_section))
    for x, it in enumerate(ref.items):
        if it.kind == "text" and it.location and it.location.header:
            positioned_index = _positioned_cell(ref, out, it.location)
            if positioned_index is not None:
                prefix = len(word_keys(it.location.option)) if it.location.body_row else 0
                if positioned_index >= 0 and prefix:
                    cell = out.cells[positioned_index]
                    tokens = _cell_tokens(out, positioned_index)
                    if (mark := _compact_band_mark(out, positioned_index, it.location)) >= 0:
                        prefix += sum(t < mark for t in tokens)
                    if len(tokens) == prefix:
                        tail = cell.text[out.toks[tokens[-1]].end :]
                        if not _BLANK_MARK.search(tail.replace("…", "...")):
                            positioned_index = -1
                slots[x], id_tokens[x] = positioned_index, prefix
                continue
        if x in slots:
            continue
        if out.grids and (not it.location or it.location.code_entry) and not it.indexed_cell:
            path = _rule_path(it)
            if it.kind == "text" and it.location and (code_cell := _code_beside_group(it, ref, out)) is not None:
                slots[x], id_tokens[x] = code_cell, 0
                continue
            if it.kind == "text" and (paired := _paired_id_slot(out, path)) is not None:
                slots[x], id_tokens[x] = paired, 0
                continue
            if it.kind == "text" and (pair := _ROW_COLUMN.fullmatch(path)):
                slot = _captioned_row_slot(out, pair[1].casefold(), pair[2] or "", pair[3], pair[4])
                if slot is not None:
                    slots[x], id_tokens[x] = slot
                    continue

            target = None
            if it.kind in ("text", "box") and (
                numbered_col := re.fullmatch(r"([A-Za-z]+[0-9]+) col\. ([0-9]+[A-Za-z]?) — (.+)", path)
            ):
                stacked = _stacked_column(
                    out,
                    numbered_col[1].casefold(),
                    numbered_col[2].casefold(),
                    numbered_col[3],
                    bool(it.location and it.location.code_entry),
                )
                if stacked is not None:
                    target, skip = stacked
                    if it.kind == "text":
                        slots[x], id_tokens[x] = target, skip
                        continue
                if it.kind == "box" and target is not None and target >= 0:
                    cell = out.cells[target]
                    if cell.first != cell.last or not out.toks[cell.first].box:
                        target = None
            elif it.kind in ("text", "box") and (grouped := re.fullmatch(r"([0-9]+) — ([^—]+ [0-9]+) — (.+)", path)):
                target = _banded_slot(out, grouped[1], grouped[2], grouped[3].split(" — "), it.kind == "box")
            elif it.kind == "sig" and (sign := re.fullmatch(r"(.+?\([0-9]+\)) (.+) \(([0-9]+)\)", path)):
                target = _signature_slot(out, sign[1], sign[2], sign[3])
            elif it.kind in ("text", "box"):
                target = _lettered_slot(out, path, it.kind == "box")
            if target is not None:
                slots[x] = target
                id_tokens[x] = int(it.kind == "sig")
                continue
        if it.kind not in ("text", "box") or it.table >= 0:
            continue
        if out.grids and it.kind == "text" and not it.indexed_cell and not it.location:
            numbered = _numbered_grid_slot(it, out)
            if numbered is not None:
                slots[x], id_tokens[x] = numbered
                continue
        # A two-row form grid can print the ID and caption above its value.
        # The exact ID/caption pair owns that cell even in interleaved output;
        # duplicate grids remain ambiguous and expected answers are not used.
        field_section, identifier, field_caption = _caption_identity(it.label)
        field_scope = it.ctx or field_section
        peers = caption_scopes.get(tuple(word_keys(field_caption)), [])
        # A scoped grid can cross printed-column order only when the GT gives
        # each repeated caption a distinct ID across known, distinct scopes.
        # A lone scoped field or a reused ID keeps contextual matching.
        distinct_scopes = (
            len(peers) >= 2
            and all(peer_id and scope for peer_id, scope in peers)
            and len({peer_id for peer_id, _ in peers}) == len(peers)
            and len({scope for _, scope in peers}) >= 2
        )
        if it.kind == "text" and identifier and (not field_scope or distinct_scopes):
            field_targets: set[int] = set()
            for grid in out.grids:
                if len(grid) != 2 or any(len(row) != 2 or any(ci < 0 for ci in row) for row in grid):
                    continue
                if (
                    _cell_keys(out, grid[0][0]) == [identifier]
                    and _cell_keys(out, grid[0][1]) == word_keys(field_caption)
                    and not _cell_keys(out, grid[1][0])
                ):
                    field_targets.add(grid[1][1])
            if len(field_targets) == 1:
                slots[x] = next(iter(field_targets))
                continue
        if it.kind == "box" and not it.ctx and (choice := _numbered_choice_cell(it.label, out)) is not None:
            slots[x] = choice
            continue
        if it.indexed_cell:
            # Empty inputs count toward width. The extra slots covered by
            # a colspan do not. Duplicate rows and ragged data keep legacy matching.
            row_label, ordinal, width = it.indexed_cell
            row_words = word_keys(row_label)
            matches = [c for c in out.cells if c.table >= 0 and word_keys(c.text) == row_words]
            # A printed row number sometimes occupies its own narrow cell.
            if len(row_words) >= 3 and row_words[0].isdigit():
                for grid in out.grids:
                    for row in grid:
                        if (
                            len(row) == width + 2
                            and -1 not in row[:2]
                            and _cell_keys(out, row[0]) == row_words[:1]
                            and _cell_keys(out, row[1]) == row_words[1:]
                        ):
                            matches.append(out.cells[row[1]])
            if len(matches) == 1 and len(row_words) >= 2:
                marker = matches[0]
                trailing = out.grids[marker.table][marker.row][marker.col + 1 :]
                cells = [ci for ci in trailing if ci >= 0 and not out.cells[ci].colspanned]
                if len(cells) == width and -1 not in trailing and not any(out.cells[ci].rowspanned for ci in cells):
                    slots[x] = cells[ordinal - 1]
            continue
        parts = [*it.ctx.split(" > "), it.label] if it.ctx else it.label.split(" — ")
        if len(parts) < 2:
            continue
        # Some rule paths name an indexed data row rather than a printed
        # row caption. The question band and option header identify its column;
        # the explicit row number identifies its cell, independent of tick state.
        descriptor = re.fullmatch(r".+? table row ([0-9]+) — (.+)", it.ctx, re.IGNORECASE)
        if it.kind == "box" and descriptor is not None:
            targets: set[int] = set()
            for band in out.cells:
                if band.table < 0 or word_keys(band.text) != word_keys(descriptor[2]):
                    continue
                end_col = band.col + 1
                while (right := _grid_cell(out, band.table, band.row, end_col)) >= 0 and out.cells[right].colspanned:
                    end_col += 1
                headers = [
                    h
                    for h in out.cells
                    if h.table == band.table
                    and h.row == band.row + 1
                    and band.col <= h.col < end_col
                    and word_keys(h.text) == word_keys(it.label)
                ]
                if len(headers) != 1:
                    continue
                for row in out.grids[band.table][band.row + 2 :]:
                    if not row or row[0] < 0 or _cell_keys(out, row[0]) != [descriptor[1]]:
                        continue
                    target = _grid_cell(out, band.table, out.cells[row[0]].row, headers[0].col)
                    if target < 0:
                        continue
                    cell = out.cells[target]
                    if sum(bool(out.toks[t].box) for t in range(cell.first, cell.last + 1)) == 1:
                        targets.add(target)
            if len(targets) == 1:
                slots[x] = next(iter(targets))
            continue
        row_label = " ".join(parts[:-1])
        _, row_id, row_caption = _caption_identity(row_label)
        row_keys = [row_id, *word_keys(row_caption)] if row_id else word_keys(row_label)
        column = word_keys(parts[-1])
        if len(row_keys) < 3 or not _LINE_NO.fullmatch(row_keys[0]) or not column:
            continue
        candidates: set[int] = set()
        wrong_id = False
        caption = set(row_keys[1:])
        for ci, cell in enumerate(out.cells):
            if cell.table < 0 or cell.col != 0:
                continue
            words = _cell_keys(out, ci)
            if not words:
                continue
            if not _LINE_NO.fullmatch(words[0]):
                # A numbered section directly above the table can own several
                # unnumbered rows. Require the complete row caption in that grid.
                if sections.get(cell.table) != row_keys[0] or words != row_keys[1:]:
                    continue
                words = [sections[cell.table], *words]
            caption_col = cell.col
            if len(words) == 1:
                # A dedicated first column may hold only the row number; the
                # next cell then supplies its caption, not its answer.
                adjacent = _grid_cell(out, cell.table, cell.row, cell.col + 1)
                if adjacent < 0:
                    continue
                words += _cell_keys(out, adjacent)
                caption_col += 1
            if len(caption.intersection(words[1:])) / len(caption) < CLEAN_Q:
                continue
            headers = [
                h
                for h in out.cells
                if h.table == cell.table and h.row <= cell.row and h.col > caption_col and word_keys(h.text) == column
            ]
            if not headers:
                continue
            # Repeated labels on the same row can belong to side-by-side forms.
            # Without a local column-group boundary, neither label owns the slot.
            if len({h.col for h in headers if h.row == cell.row}) > 1:
                continue
            # A band spanning code and answer cells does not identify one value
            # column. Keep the existing matcher for this ambiguous structure.
            headers = [
                h
                for h in headers
                if (right := _grid_cell(out, h.table, h.row, h.col + 1)) < 0 or not out.cells[right].colspanned
            ]
            if not headers:
                continue
            # Same-row option labels also occur in ordinary data rows. Treat
            # them as headers only when a separate, unlabelled value row follows.
            leading = [_grid_cell(out, cell.table, cell.row + 1, c) for c in range(caption_col + 1)]
            if any(c < 0 or _cell_keys(out, c) for c in leading):
                headers = [h for h in headers if h.row < cell.row]
            if not headers:
                continue
            nearest = max(h.row for h in headers)
            cols = {h.col for h in headers if h.row == nearest}
            if len(cols) != 1:
                continue
            value_row = cell.row + int(nearest == cell.row)
            target = _grid_cell(out, cell.table, value_row, next(iter(cols)))
            if target < 0 or target == ci:
                continue
            target_cell = out.cells[target]
            # A separate code printed after the row caption precedes the input
            # boxes. A column before that code may contain printed allowances.
            if _isdigits(row_keys[-1]):
                code_cells = [
                    out.cells[c]
                    for c in set(out.grids[cell.table][cell.row])
                    if c >= 0 and _cell_keys(out, c) == [row_keys[-1]]
                ]
                if any(c.col >= target_cell.col for c in code_cells):
                    continue
            if (
                it.kind == "box"
                and sum(bool(out.toks[t].box) for t in range(target_cell.first, target_cell.last + 1)) != 1
            ):
                continue
            if words[0] != row_keys[0]:
                # A lettered sub-row can inherit its numeric question ID from a
                # heading. These two identifier levels are not contradictory.
                wrong_id |= words[0][0].isdigit() and row_keys[0][0].isdigit()
            else:
                candidates.add(target)
        if len(candidates) == 1:
            slots[x] = next(iter(candidates))
        elif not candidates and wrong_id:
            conflicting.add(x)
    counts = Counter(slots.values())
    return {x: c for x, c in slots.items() if c >= 0 and counts[c] == 1}, conflicting, id_tokens


def _between_tables(ref: Reference, it: Item, out: Out, ci: int) -> Reading | None:
    """A full-width instruction can close a table immediately above a single response line."""
    c = out.cells[ci]
    if c.table < 0 or c.col or c.row + 1 != len(out.grids[c.table]):
        return None
    title = (it.label + " " + it.printed_value_prefix).casefold()
    if c.text.strip().casefold() != title or sum(v.text.strip().casefold().startswith(title) for v in out.cells) != 1:
        return None
    row = out.grids[c.table][-1]
    if len(row) < 2 or any(j < 0 or not out.cells[j].colspanned for j in row[1:]):
        return None
    pos = _next_cell(out, row[-1])
    if pos < 0 or _next_cell(out, pos) >= 0:
        return None
    # Require another labeled table to close the response.
    t = out.cells[pos].last + 1
    if t >= len(out.toks) or out.cells[out.tcell[t]].table <= c.table:
        return None
    head = _cell_keys(out, out.tcell[t])
    return _line_reading(out, out.cells[pos], 0) if any(word_keys(q.label) == head for q in ref.items) else None


def _printed_continuation(out: Out, o: Occ, rd: Reading, form: str) -> Reading | None:
    """Isolate a typed answer inserted into a line of printed instructions.

    Anchor on the caption and require the remaining prose to follow it
    verbatim on the source form. The boundary comes from printed tokens,
    independent of the value supplied by the annotation.
    """
    if (
        len(rd.toks) > 100
        or not rd.toks
        or rd.toks[0] != o.end + 1
        or rd.toks[-1] - o.end != len(rd.toks)
        or o.q < CLEAN_Q
    ):
        return None
    cell = out.cells[out.tcell[o.end]]
    if out.tcell[o.end] != out.tcell[rd.toks[-1]]:
        # Some transcriptions repeat a numbered heading's title as a
        # key after its parenthesized instructions. Require the complete
        # numbered heading to occur once on the source page.
        row = out.cells[out.tcell[rd.toks[-1]]]
        if (
            cell.table == row.table == -1
            and cell.first == o.start
            and cell.last == o.end
            and o.q == 1
            and row.first == rd.toks[0]
            and row.last == rd.toks[-1]
            and (title := re.match(r"^\d+\s+([^():]+)\s+\(", cell.text))
            and (prompt := word_keys(title[1]))
            and len(prompt) >= 2
            and ":" in row.text
            and word_keys(row.text.partition(":")[0]) == prompt
            and len(rd.toks) > len(prompt)
            and form.count(" " + " ".join(word_keys(cell.text)) + " ") == 1
        ):
            return _line_reading(out, row, row.text.index(":") + 1)
        return None
    keys = [out.toks[j].key for j in rd.toks]
    # A printed duration unit can sit before the empty box in a
    # transcription even when the form prints it after the box.
    if (
        len(keys) == 1
        and keys[0] in {"years", "months", "weeks", "days", "hours", "minutes"}
        and rd.toks[-1] == cell.last
        and re.fullmatch(r"\s*\[_{2,}\]\s*", cell.text[out.toks[cell.last].end :])
        and " " + " ".join(t.key for t in out.toks[o.start : cell.last + 1]) + " " in form
    ):
        return Reading([], "", exact=True)
    if len(keys) < 2 or keys[0] in DATE_UNITS or any(out.toks[j].box for j in rd.toks):
        return None
    context = " " + " ".join(t.key for t in out.toks[max(o.start, o.end - 5) : o.end + 1]) + " "
    # When a long caption ends with a phrase repeated by its instruction,
    # anchor on the full caption before looking for an inserted answer.
    if o.end - o.start >= 6 and form.count(context) > 1:
        full = " " + " ".join(t.key for t in out.toks[o.start : o.end + 1]) + " "
        if form.count(full) == 1:
            context = full
    # Some PDF text layers fuse spaces inside the caption or instruction.
    # Require the entire trailing clause immediately after a unique caption.
    if len(keys) >= 12 and len(context) >= 12 and rd.toks[-1] == cell.last:
        flat = "".join(form.split())
        head = "".join(context.split())
        if head in flat:
            for i in range(1, len(keys) - 9):
                if flat.count(head + "".join(keys[i:])) == 1:
                    keep = rd.toks[:i]
                    return Reading(keep, _span_text(out, keep), exact=True)
    if len(context) < 6 or context not in form:
        return None
    if form.count(context) > 1:
        # A declaration can repeat under multiple signers. Only trim a
        # substantial printed suffix shared by every copy of the clause.
        tails = form.split(context)[1:]
        clause = tails[0].split(maxsplit=len(keys))[: len(keys)]
        for i in range(1, len(keys) - 4):
            if keys[i:] == clause[: len(keys) - i] and all(tail.startswith(" ".join(keys[i:]) + " ") for tail in tails):
                keep = rd.toks[:i]
                return Reading(keep, _span_text(out, keep), exact=True)
        return None
    printed = form.partition(context)[2].split(maxsplit=len(keys))[: len(keys)]
    if not printed:
        return None
    # Allow a leading instruction or a trailing qualifier. Keep a
    # numeric code intact unless it is part of a printed phrase.
    n = 0
    while n < len(printed) and keys[n] == printed[n]:
        n += 1
    if n == len(keys):
        raw = cell.text[out.toks[o.end].end :]
        if not _BLANK_MARK.search(raw) or rd.toks[-1] != cell.last:
            return None
        keep = []
    elif n >= 2 and any(k.isalpha() for k in keys[:n]):
        keep = rd.toks[n:]
    else:
        pos = next(
            (i for i in range(1, len(keys) - 1) if keys[i] == printed[0] and keys[i:] == printed[: len(keys) - i]), None
        )
        if pos is None:
            return None
        keep = rd.toks[:pos]
    return Reading(keep, _span_text(out, keep), exact=True)


def _unnumbered_subfields(ref: Reference, out: Out, occ: list[Occ | None], used: list[bool]) -> dict[int, Reading]:
    """Recover a missing dotted ID between its two neighbours under an exact section heading."""
    result: dict[int, Reading] = {}
    if ref.source != "rules":
        return result
    for x, it in enumerate(ref.items):
        if occ[x] or it.kind != "text" or it.location or it.indexed_cell or not it.ctx:
            continue
        if not (m := re.fullmatch(r"(\d+)\.([b-y])\. (.+ .+)", it.label)):
            continue
        cells = [c for c in out.cells if c.text.strip()]
        headings = [j for j, c in enumerate(cells) if c.text.startswith("#") and word_keys(c.text) == word_keys(it.ctx)]
        if len(headings) != 1:
            continue
        block = cells[headings[0] + 1 :]
        block = block[: next((j for j, c in enumerate(block) if c.text.startswith("#")), len(block))]
        lines = [c.text.lstrip("- ") for c in block]
        matches = [j for j, line in enumerate(lines) if m[3].casefold() in line.casefold()]
        if len(matches) != 1 or any(c.table >= 0 for c in block):
            continue
        j = matches[0]
        # The previous field may have a detached answer of its own.
        # Only the single line after this caption can be its response.
        prev = j - 2 if j and lines[j - 1].isalnum() else j - 1
        left = m[1] + "." + chr(ord(m[2]) - 1) + ". "
        right = m[1] + "." + chr(ord(m[2]) + 1) + ". "
        if (
            prev >= 0
            and j + 2 < len(block)
            and block[j].text == m[3]
            and block[j + 1].text.isalnum()
            and not any(used[block[j].first : block[j + 1].last + 1])
            and lines[prev].startswith(left)
            and lines[j + 2].startswith(right)
            and sum(line.startswith((left, right, m[1] + "." + m[2] + ".")) for line in lines) == 2
        ):
            result[x] = _line_reading(out, block[j + 1], 0)
    return result


def _captioned_pairs(ref: Reference, out: Out, occ: list[Occ | None]) -> dict[int, Reading]:
    """Two side-by-side slots above their captions retain both em-space dividers."""
    result: dict[int, Reading] = {}
    if not any(c.table >= 0 and "\u2003" in c.text for c in out.cells):
        return result
    for x in range(len(occ) - 1):
        a, b = occ[x : x + 2]
        if a is None or b is None or a.end + 1 != b.start or out.tcell[a.start] != out.tcell[b.end]:
            continue
        cell = out.cells[out.tcell[a.start]]
        if cell.table < 0 or b.end != cell.last or cell.text.count("\u2003") != 2:
            continue
        first, second = ref.items[x : x + 2]
        owner, _, left = _rule_path(first).rpartition(" — ")
        other, _, right = _rule_path(second).rpartition(" — ")
        if first.kind != "text" or second.kind != "text" or not owner or owner != other:
            continue
        labels = cell.text[out.toks[a.start].start :].split("\u2003")
        values = cell.text[: out.toks[a.start].start].split("\u2003")
        if (
            len(values) != 2
            or [word_keys(label) for label in labels] != [word_keys(left), word_keys(right)]
            or not all(v.strip() for v in values)
        ):
            continue
        divider = len(values[0])
        idx = range(cell.first, a.start)
        result[x] = Reading([j for j in idx if out.toks[j].end <= divider], values[0].strip())
        result[x + 1] = Reading([j for j in idx if out.toks[j].start > divider], values[1].strip())
    return result


def _infer_exclusive_siblings(
    items: list[Item], out: Out, occ: list[Occ | None], got_state: dict[int, bool | None]
) -> None:
    # A single-valued control can lose both outlines in a flattened
    # form. A selected sibling settles the state of a separate, unmarked
    # option line. Keep missing captions and ambiguous marks unresolved.
    pairs: dict[tuple[int, str], list[int]] = {}
    for x in got_state:
        it = items[x]
        if it.location and it.location.exclusive_pair:
            pairs.setdefault((it.page, it.location.exclusive_pair), []).append(x)
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        selected, other = pair
        if got_state[selected] is not True:
            selected, other = other, selected
        if got_state[selected] is not True or got_state[other] is not None:
            continue
        mark, o = occ[selected], occ[other]
        if mark is None or o is None or o.q < 1 or mark.end + 1 != o.start:
            continue
        ci = out.tcell[o.start]
        c = out.cells[ci]
        if c.table >= 0 or c.first != o.start or out.tcell[mark.end] == ci:
            continue
        loc = items[other].location
        keys = word_keys(loc.option if loc and loc.option else items[other].label)
        if _cell_keys(out, ci) != keys or _cells_with(out, keys) != {ci}:
            continue
        # The printed line may add date hints after the option itself.
        # A second copy of the shorter caption conflicts with inference.
        caption = word_keys(items[other].label)
        if caption != keys and _cells_with(out, caption) != {ci}:
            continue
        nearby = out.toks[max(0, c.first - 1) : c.last + 2]
        if not any(t.box or t.key == "x" for t in nearby):
            got_state[other] = False


def _unmarked_claims(ref: Reference, out: Out, claimed: list[bool], used: list[bool]) -> list[Event]:
    """Report only positive claims on exact, independently audited lines.

    An absent control is not a scorable atom. An invented selection can
    affect the severity floor, like a spurious field on an exhaustive form.
    """
    if ref.source != "rules" or not ref.unmarked_options:
        return []
    labels = {tuple(word_keys(s)): s for s in ref.unmarked_options}
    remaining = Counter(ref.unmarked_options)
    events = []
    for ci, first in enumerate(out.cells):
        words: list[str] = []
        mark = ""
        # A printed prompt and its options may wrap across a short list
        # or consecutive cells of one row. A detached mark has no owner.
        for cell in out.cells[ci : ci + 4]:
            if (cell.table, cell.row) != (first.table, first.row):
                break
            span = range(cell.first, cell.last + 1)
            if any(claimed[j] or used[j] for j in span):
                break
            tokens = out.toks[cell.first : cell.last + 1]
            keys = [t.key for t in tokens if not t.box and t.key != "x"]
            if keys and keys[-1] in ("checked", "selected"):
                mark = keys.pop()
            if not keys:
                break
            mark = next((t.key for t in tokens if t.box == 1 or t.key == "x"), mark)
            words.extend(keys)
            label = labels.get(tuple(words))
            if label:
                # A line may describe multiple options without enough
                # evidence to name a particular owner or count its ticks.
                if mark and remaining[label]:
                    remaining[label] -= 1
                    kind = "invented selection"
                    events.append(Event(kind, "critical", "extra", label, "no visible selection", mark, kind))
                break
            if not any(seq[: len(words)] == tuple(words) for seq in labels):
                break
    return events


def score_reference(ref: Reference, out: Out) -> FormsResult:  # noqa: C901 - mirrored in JavaScript
    items = ref.items
    occ, used = locate(ref, out)
    if exact_fields := _section_field_captions(ref, out):
        for x, exact in exact_fields.items():
            occ[x] = exact
            if exact is not None:
                # The generic matcher can swallow one field's answer in
                # a fuzzy caption spanning the next line. Clear those stops.
                field_cell = out.cells[out.tcell[exact.start]]
                for j in range(exact.start, field_cell.last + 1):
                    used[j] = j <= exact.end
    stop = [used[j] or bool(out.toks[j].box) for j in range(len(out.toks))]
    # A standalone question number below a date field can look like
    # a day. Require the exact printed number and the adjacent prompt
    # in both the table and the source before reserving those digits.
    for x, it in enumerate(items):
        if it.role != "context" or not (hit := occ[x]) or hit.q != 1 or hit.end < hit.start + 2:
            continue
        prompt = out.cells[out.tcell[hit.start]]
        if prompt.table < 0 or prompt.col < 1 or prompt.first != hit.start or hit.end > prompt.last:
            continue
        ci = _grid_cell(out, prompt.table, prompt.row, prompt.col - 1)
        if ci < 0 or not _DOTTED_BOX_ID.fullmatch((code := out.cells[ci]).text.strip()):
            continue
        prefix = " ".join(prompt.text.split()[:3])
        if (
            len(prefix.split()) == 3
            and f" {code.text.strip()} {prefix} " in " " + " ".join(ref.page_text.split()) + " "
        ):
            for j in range(code.first, code.last + 1):
                stop[j] = True
    if _indexed_sections(ref):
        # Sparse annotations omit some sibling fields. A printed "6.a." in
        # an adjacent column still ends the preceding field's value.
        for j, tok in enumerate(out.toks):
            if _bracketed_id(out, j) or (
                tok.key.isdigit() and _DOTTED_FIELD.match(out.cells[out.tcell[j]].text, tok.start)
            ):
                stop[j] = True
    others: dict[str, str] = {}
    for it in items:
        if it.kind == "text" and it.value is not None:
            ce = "".join(word_keys(it.value))
            if len(ce) >= 2:
                others.setdefault(ce, ce)
    values = frozenset(others)
    captions = {c for c in ("".join(word_keys(it.label)) for it in items if it.label) if len(c) >= 2}
    printed = _printed_words(ref)
    printed_keys = word_keys(ref.page_text)
    form = " " + " ".join(printed_keys) + " "
    page_words = _page_words(printed_keys)
    value_words = frozenset(k for it in items if it.kind == "text" and it.value for k in word_keys(it.value))
    events: list[Event] = []
    loss: dict[int, float] = {}
    located: set[int] = set()
    states: list[dict[str, Any]] = []
    ok_toks: dict[int, set[int]] = {}  # tokens of each correct reading
    ok_before: set[int] = set()  # items credited with a value printed before their caption
    blank_reads: list[
        tuple[int, int, set[int], bool]
    ] = []  # (item, event index, tokens, past a [___]) read into a blank

    def ev(x: int, kind: str, cls: str, got: str, group: str = "") -> None:
        it = items[x]
        events.append(Event(kind, cls, _lane(it), it.label, _show(it), got, group or kind, x))
        loss[x] = max(loss.get(x, 0.0), LOSS[cls])

    # ---- tables: output grid per reference table ----
    totals, repeated_totals = _table_totals(ref, out, occ)
    tmaps = [map_table(ref, t, out, occ, stop, totals) for t in range(len(ref.tables))]
    stub_entries: set[int] = set()
    for t, (ot, stub_cols, _, _) in enumerate(tmaps):
        rt = ref.tables[t]
        if ot < 0 or rt.ncols < 2 or stub_cols != {c: c + int(c > 0) for c in range(rt.ncols)}:
            continue
        if not rt.captions or rt.captions[0] < 0 or not (hit := occ[rt.captions[0]]):
            continue
        hdr = out.cells[out.tcell[hit.start]]
        grid = out.grids[ot]
        if (
            hdr.table == ot
            and hdr.col == 0
            and len(grid[hdr.row]) == rt.ncols + 1
            and grid[hdr.row][1] >= 0
            and out.cells[grid[hdr.row][1]].colspanned
            and _matching_stub_ids(ref, t, out, grid, hdr.row)
        ):
            stub_cols[0] = 1
            mapped_rows = {r: hdr.row + 1 + r for r in range(rt.nrows)}
            tmaps[t] = ot, stub_cols, mapped_rows, False
            stub_entries.update(grid[y][1] for y in mapped_rows.values())
    for t, tm in enumerate(tmaps):
        if tm[3]:
            rt = ref.tables[t]
            x0 = next((x for x in rt.captions if x >= 0), -1)
            events.append(
                Event(
                    "form table rows reordered",
                    "minor",
                    "filled",
                    ref.items[x0].label if x0 >= 0 else "table",
                    "table",
                    "",
                    "table order",
                )
            )
    table_flat: set[int] = set()
    ref_cells = {(it.table, it.row, it.col) for it in items if it.kind != "anchor" and it.table >= 0}
    ref_neighbours = {
        x: ((it.table, it.row, it.col + 1) in ref_cells, (it.table, it.row + 1, it.col) in ref_cells)
        for x, it in enumerate(items)
        if it.kind != "anchor" and it.table >= 0 and it.phrase
    }
    owned: set[int] = set()
    for it in items:
        if it.kind != "anchor" and it.table >= 0 and not it.phrase:
            ot, colmap, rowmap, _ = tmaps[it.table]
            if ot >= 0 and it.col in colmap and it.row in rowmap and colmap[it.col] >= 0:
                owned.add(_grid_cell(out, ot, rowmap[it.row], colmap[it.col]))

    _rebind_table_captions(ref, out, occ, tmaps)
    ids_at = {o.start: "".join(word_keys(items[x].pid)) for x, o in enumerate(occ) if o is not None and items[x].pid}
    for x, o in enumerate(occ):
        if o is None or items[x].pid:
            continue
        lead = word_keys(items[x].label)[:1]
        if lead and _LINE_NO.match(lead[0]) and out.toks[o.start].key != lead[0]:
            ids_at.setdefault(o.start, lead[0])  # a section printed as "14 Self-employment earnings"
    # next-line slots of captions that end their line: not read as a value written above another caption
    next_line_slots: set[int] = set()
    taken: set[int] = set()  # next-line slots holding their caption's expected value
    for x, o in enumerate(occ):
        if o is not None and items[x].kind in ("text", "sig") and o.end == out.cells[out.tcell[o.end]].last:
            # a caption whose own value sits on the line above it (value / caption / value / caption) leaves its next
            # line to the caption below, unless that line above is an earlier caption's slot holding its value
            val = items[x].value

            def ok(toks: list[int], val: str | None = val, prefix: str = items[x].printed_value_prefix) -> bool:
                return (
                    compare_value(
                        val, [out.toks[t].key for t in toks], {}, _span_text(out, toks), printed_value_prefix=prefix
                    ).cls
                    == "ok"
                )

            nxt = _next_cell(out, out.tcell[o.end])
            if not "".join(word_keys(val or "")) or not any(ok(rd.toks) for rd in read_before(out, o, stop, taken)):
                next_line_slots.add(nxt)
                if val and nxt >= 0 and ok(_cell_tokens(out, nxt)):
                    taken.add(nxt)

    # ---- text fields and signatures ----
    stacked: dict[int, dict[tuple[int, int], int]] = {}  # reference table -> repeated-block cells, built on demand
    subfields: dict[tuple[int, int, int], list[int]] = {}  # (table, row, col) -> text items sharing that cell
    for x, it in enumerate(items):
        if it.kind == "text" and it.table >= 0:
            subfields.setdefault((it.table, it.row, it.col), []).append(x)
    for (stab, _, scol), sibs in subfields.items():
        # sub-field captions found only in their column's caption cell (``Date of birth (DD/MM/YY)``) are hints
        heads = ref.tables[stab].captions
        head = heads[scol] if scol < len(heads) else -1
        ho = occ[head] if len(sibs) > 1 and head >= 0 else None
        for y in sibs:
            if ho is not None and (oy := occ[y]) is not None and out.tcell[oy.start] == out.tcell[ho.start]:
                occ[y] = None

    # Some forms preprint the currency and a pair of fixed cent boxes.
    # Require the repeated mask on both sides and a unique numbered line.
    masks = Counter(re.findall(r"([$£€¥])\s*[•.,]\s*0\s*0\b", ref.page_text))
    repeated = {
        unit
        for unit, count in masks.items()
        if count >= 2
        and sum(bool(re.search(re.escape(unit) + r"\s+[.,]00\b", c.text)) for c in out.cells if c.table < 0) >= 2
    }
    numbered = (
        [_cell_keys(out, i) for i, c in enumerate(out.cells) if re.match(r"[ #*]*\d", c.text)] if repeated else []
    )

    code_marks: set[int] = set()
    code_slots: dict[int, list[int]] = {}

    def judge(x: int, it: Item, o: Occ | None, readings: list[Reading]) -> tuple[int, Verdict, Reading]:
        """The most favourable reading of item ``x`` among ``readings``: (severity rank, verdict, reading)."""
        # most favourable reading among the candidates
        best: tuple[int, Verdict, Reading] | None = None
        if it.kind == "text" and it.value is None and (x in code_slots or (it.location and it.location.code_entry)):
            positions = code_slots.get(x)
            if positions is None:
                positions = _code_entry_tokens(out, o, ref, used) if o else []
            elif not any(out.toks[t].box == 1 for t in positions):
                # Longer answers, including ordinary empty markers like N/A,
                # retain the usual text comparison.
                code_words = [out.toks[t].key for t in positions if not out.toks[t].box]
                if not all(k.isdigit() for k in code_words) and not (len(code_words) == 1 and len(code_words[0]) == 1):
                    positions = [t for t in positions if out.toks[t].box]
            code_marks.update(j for j in positions if out.toks[j].box)
            if any(out.toks[j].box != 2 for j in positions):
                code_reading = Reading(positions, _span_text(out, positions))
                return SEV_ORDER["critical"], Verdict("critical", "invented value"), code_reading
        variants: list[tuple[Reading, list[str], str]] = []
        ids = _printed_ids(it, out, o)
        inserted_answer = False
        for rd in readings:
            if rd.contradicted:
                return SEV_ORDER["critical"], Verdict("critical", "contradicting copy"), rd
            # When the printed text is known, compare the actual cell
            # with that literal so trailing answers remain visible.
            if rd.padding_only and it.printed_value_prefix:
                continue
            # A digit at the end of an entry can merge with the first
            # word of an adjacent instruction. Require the complete caption
            # and the remaining clause to be contiguous in the source.
            if rd.padding_only and o and o.q >= CLEAN_Q and ref.page_text:
                cell = out.cells[out.tcell[o.end]]
                caption_prefix = " " + " ".join(t.key for t in out.toks[o.start : o.end + 1]) + " "
                clause = [t.key for t in out.toks[o.end + 1 : cell.last + 1]]
                # A second column can interrupt a printed instruction
                # that quotes its own caption. Verify the whole first
                # column and the empty answer row below the merged cell.
                if (
                    cell.table >= 0
                    and cell.col == 0
                    and o.start == cell.first
                    and len(clause) >= 12
                    and caption_prefix in " " + " ".join(clause) + " "
                ):
                    column = " ".join(line.partition("  ")[0] for line in ref.page_text.splitlines())
                    paper = " " + " ".join(word_keys(column)) + " "
                    if caption_prefix + " ".join(clause[:6]) + " " in paper:
                        grid = out.grids[cell.table]
                        if (
                            caption_prefix + " ".join(clause) + " " not in paper
                            or cell.row + 1 >= len(grid)
                            or any(
                                i < 0 or out.cells[i].text.strip() or out.cells[i].rowspanned
                                for i in grid[cell.row + 1]
                            )
                        ):
                            continue
                        rd = Reading([], "")
                if caption_prefix + " ".join(clause) + " " not in form and any(
                    (joined := re.fullmatch(r"\d+([^\W\d_]{3,})", key))
                    and caption_prefix + joined[1] + " " + " ".join(clause[i + 1 :]) + " " in form
                    for i, key in enumerate(clause[:-6])
                ):
                    continue
            words = [t for t in rd.toks if not out.toks[t].box]
            # Individually transcribed characters inside a code belong to the
            # answer even when their concatenation resembles a cents mask.
            if rd.stacked_code and it.value is None:
                code_marks.update(t for t in rd.toks if out.toks[t].box)
                return SEV_ORDER["critical"], Verdict("critical", "invented value"), rd
            keys = word_keys(rd.text) if rd.token_fragment else [out.toks[t].key for t in words]
            # A write-in bounded by a named checkbox and the next caption
            # has a complete slot count. Even a repeated heading is an answer.
            if it.value is None and (loc := it.location) and loc.inline and loc.width and scoped_readings.get(x) is rd:
                verdict = compare_value(it.value, keys, others, rd.text)
                return SEV_ORDER[verdict.cls], verdict, rd
            variants.append((rd, keys, rd.text))
            # A date can precede a signature on the same ruled line.
            # Read the complete suffix so a second number or correction
            # stays visible, even when the candidate stops before it.
            if (
                it.location
                and it.location.shared_signature
                and o
                and o.q >= CLEAN_Q
                and len(words) >= 3
                and rd.toks == words
                and words[0] == o.end + 1
                and out.tcell[words[0]] == out.tcell[words[-1]]
            ):
                line = out.cells[out.tcell[words[0]]]
                suffix = line.text[out.toks[words[0]].start :]
                date = re.fullmatch(
                    r"(\d{1,2}[./-]\d{1,2}[./-]\d{4})\**(?:[,;]?\s+(?:[—–-]\s+)?"
                    r"(?:\[signature: )?\*?[^\W\d_][^\d:;=/]*)?\s*",
                    suffix,
                    re.I,
                )
                if words[-1] == line.last and date:
                    # The directly attached date outranks a previous line's answer.
                    variants = [(Reading(words[:3], date[1]), keys[:3], date[1])]
                    break
            # The token span of individual boxed digits drops leading
            # punctuation, including minus signs. Read the complete
            # currency suffix of the field before joining its digits.
            if o and o.q == 1 and it.value and "][" in rd.text.replace(" ", "") and keys[-2:] == ["0", "0"]:
                line = out.cells[out.tcell[o.end]]
                suffix = line.text[out.toks[o.end].end :]
                if bracket := re.fullmatch(
                    r"\s*[$£€¥]\s*([−-]?)\s*(?:\[\s*\]\s*)*((?:\[\s*\d\s*\]\s*){2,})"
                    r"[.,•·]\s*(?:0\s+0|\[\s*0\s*\]\s*\[\s*0\s*\])\s*",
                    suffix,
                ):
                    digits = "".join(word_keys(bracket[2]))
                    variants.append((rd, [digits], bracket[1] + digits))
            if repeated and o and it.value and len(keys) == 2 and keys[0] == "00" and keys[1].isdigit():
                c = out.cells[out.tcell[o.end]]
                if (
                    c.table < 0
                    and c.last == words[-1]
                    and c.first == o.start
                    and (mask := re.fullmatch(r"(.+?)\s+([$£€¥])\s+[.,]00\s+([0-9]+)\s*", c.text))
                    and mask[2] in repeated
                    and (title := word_keys(mask[1])) == word_keys(it.label)
                    and sum(t[: len(title)] == title for t in numbered) == 1
                ):
                    variants.append((rd, keys[1:], mask[3]))

            # A printed instruction can appear between a caption and its
            # answer. Strip only the annotated literal, keeping signs and
            # every remaining word in the answer.
            if it.value and it.printed_value_prefix and it.printed_value_prefix not in {"-", "−"}:
                prefix = it.printed_value_prefix
                if rd.text[: len(prefix)].casefold() == prefix.casefold():
                    tail_text = rd.text[len(prefix) :].lstrip("*_: ")
                    if tail_text and rd.text[len(prefix)] in "*_: ":
                        variants.append((rd, keys[len(word_keys(prefix)) :], tail_text))
                if o and keys == word_keys(prefix) and len(keys) >= 3:
                    answer = _between_tables(ref, it, out, out.tcell[o.end])
                    if answer:
                        variants.append((answer, [out.toks[j].key for j in answer.toks], answer.text))
            if (
                it.kind == "text"
                and ref.page_text
                and o is not None
                and (part := _printed_continuation(out, o, rd, form))
            ):
                variants.append((part, [out.toks[j].key for j in part.toks], part.text))
                # A merged cell can hold both the answer and a separate
                # printed instruction. An entry isolated before or after a
                # verbatim clause overrides the empty colspan fallback.
                if (
                    part.toks
                    and (part.toks[0] == o.end + 1 or part.toks[-1] == rd.toks[-1])
                    and len(rd.toks) - len(part.toks) >= 6
                    and rd.toks[-1] == out.cells[out.tcell[o.end]].last
                ):
                    inserted_answer = True
            # A sparse record can omit the next caption from its rules.
            # Bound a zero-padded code by a known caption from another
            # record, preserving every digit in the printed boxes.
            if it.value in ("00", "000"):
                # Reading spans end at the last token, before a closing brace.
                plain = re.sub(r"\\?underline\{(\d)(?:\}|$)", r"\1", rd.text).replace("$", " ").strip()
                digits_match = re.match(r"(\d(?:\s*\d)*)(?:\s+\**([^\W\d_]+)\s*:|$)", plain)
                if digits_match and (not digits_match[2] or "".join(word_keys(digits_match[2])) in captions):
                    digits = "".join(digits_match[1].split())
                    variants.append((rd, [digits], digits))
            _, printed_id, _ = _caption_identity(it.label)
            # A numbered sub-item can head its own line below the shared
            # caption. Its ordinal takes precedence over the section number.
            if len(words) > 1 and o and (ordinal := re.fullmatch(r"(.+) \((\d+)\)", it.label)):
                cell = out.cells[out.tcell[words[0]]]
                if (
                    cell.table < 0
                    and words[0] == cell.first
                    and words[0] == o.end + 1
                    and re.match(r"\s*\(\d+\)\s+", cell.text)
                    and _cell_keys(out, out.tcell[o.end]) == word_keys(ordinal[1])
                ):
                    printed_id = ordinal[2]
            if printed_id and len(words) > 1:
                first, second, last = (out.toks[t] for t in (words[0], words[1], words[-1]))
                if out.tcell[words[0]] == out.tcell[words[1]] and first.key == printed_id:
                    gap = out.cells[out.tcell[words[0]]].text[first.end : second.start]
                    text_answer = not _isdigits(second.key)
                    empty_cents = keys[1:] == ["00"] and re.fullmatch(r"[ \t]+(?:\[_{2,}\])?[.,]", gap)
                    if text_answer or empty_cents:
                        variants.append((rd, keys[1:], _span_text(out, words[1:])))
                if (
                    last.key == printed_id
                    and out.tcell[words[-2]] == out.tcell[words[-1]]
                    and _MONEY_MARK.search(it.value or "")
                    and _amount(it.value or "") is not None
                ):
                    cell_text = out.cells[out.tcell[words[-1]]].text
                    gap = cell_text[out.toks[words[-2]].end : last.start]
                    bold_id = gap.endswith("**") and gap[:-2].isspace() and cell_text[last.end :].startswith("**")
                    if gap.isspace() or bold_id:
                        variants.append((rd, keys[:-1], _span_text(out, words[:-1])))
            if keys and keys[0] in ids and (len(keys) > 1 or not rd.before):
                # A line number seen inside the caption cannot serve as an empty answer.
                variants.append((rd, keys[1:], _span_text(out, words[1:])))
        blank_due = it.value is None if it.kind == "text" else not it.state
        own_caption = "".join(word_keys(it.label))
        for rd, keys, got_text in variants:
            if inserted_answer and rd.padding_only:
                continue
            # Printed prefixes cannot hide a numeric continuation on the next
            # line. Use the existing longer reading; located captions and owned
            # cells remain boundaries, so another field's value is untouched.
            if (
                blank_due
                and it.printed_value_prefix not in {"", "-", "−"}
                and _prefix_key(got_text) == _prefix_key(it.printed_value_prefix)
                and rd.toks
                and any(
                    longer.toks[: len(rd.toks)] == rd.toks
                    and (tail := longer.toks[len(rd.toks) :])
                    and all(_isdigits(out.toks[t].key) and not stop[t] and out.tcell[t] not in owned for t in tail)
                    and out.cells[out.tcell[tail[0]]].line == out.cells[out.tcell[rd.toks[-1]]].line + 1
                    for longer in readings
                )
            ):
                continue
            if blank_due and "".join(keys) in captions and not (it.location and it.location.header and x in rule_slots):
                keys = []  # a blank slot read as a printed caption (a repeated block the reference lists fewer times)
            elif it.kind == "text" and keys and "".join(keys) == own_caption != "".join(word_keys(it.value or "")):
                keys = []  # the caption repeated in its own value slot: no value
            # A legend can explicitly define a code otherwise treated
            # as a blank marker (for example, N in a list of types).
            if not it.value and it.location and it.location.header and len(keys) == 1 and keys[0] in BLANK_WORDS:
                codes = set(re.findall(r"\b([A-Z])\s*=", ref.page_text))
                if len(codes) > 1 and keys[0].upper() in codes:
                    return SEV_ORDER["critical"], Verdict("critical", "invented value"), rd
            if it.kind == "sig":
                has = (bool(keys) and not _is_blank(keys)) or any(out.toks[t].box == 1 for t in rd.toks)
                if it.state:
                    v = Verdict("ok", "") if has else Verdict("major", "signature lost")
                else:
                    v = Verdict("critical", "signature invented") if has else Verdict("ok", "")
            else:
                v = compare_value(
                    it.value,
                    keys,
                    others,
                    got_text if keys else "",
                    rd.date_order or orders[x],
                    it.printed_value_prefix,
                )
                if v.cls == "ok" and it.value and "\n" in it.value and _multiline_conflict(it.value, got_text):
                    v = Verdict("critical", "wrong value")
                # Word tokens alone equate different addresses like a.b and a-b.
                if (
                    v.cls == "ok"
                    and it.value
                    and (
                        (it.location and it.location.unit == "@")
                        or (
                            "@" in it.value
                            and re.fullmatch(r"[\w.+-]+@[\w.-]+", it.value)
                            and ("@" in got_text or len({out.tcell[t] for t in rd.toks}) == 1)
                        )
                    )
                    and _mail_key(it.value) != _mail_key(got_text, it.label, ref.page_text)
                ):
                    v = Verdict("critical", "wrong value")
                # A second unlabelled mailbox immediately below a complete
                # inline answer is extra content in the same response.
                if (
                    v.cls == "ok"
                    and it.value
                    and "@" in it.value
                    and "@" in got_text
                    and o
                    and rd.toks
                    and out.tcell[o.end] == (ci := out.tcell[rd.toks[-1]])
                    and out.cells[ci].table < 0
                    and out.cells[ci].last == rd.toks[-1]
                    and (nxt := _next_cell(out, ci)) == ci + 1
                    and nxt not in owned
                    and re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", extra := out.cells[nxt].text.strip())
                    and extra not in ref.page_text
                    and _mail_key(extra) != _mail_key(got_text, it.label, ref.page_text)
                ):
                    v = Verdict("minor", "extra text in value")
                    rd = Reading(rd.toks + _cell_tokens(out, nxt), got_text + " / " + extra)
                # past a blank marker ([___] SQ FT), up to 3 words of printed form text: each printed on the form,
                # a unit or format hint, a _FORM_TEXT_WORDS word or a 1-2 letter code (CT, OR), not all numbers
                # (after_blank admits digits only inside a worded hint), no email or web address. A name, a
                # spelled-out number or a free word ([___] John Smith, ........ Engineer) stays an invented value.
                form_text = (
                    rd.after_blank
                    and 0 < len(keys) <= 3
                    and not _ADDRESS.search(got_text)
                    and any(not _isdigits(k) for k in keys)
                    and all(
                        _isdigits(k) or len(k) <= 2 or k in printed or k in HINT_WORDS or k in _FORM_TEXT_WORDS
                        for k in keys
                    )
                )
                own_words = set(word_keys(it.label))
                # a sentence past the marker (digits only in hints and cross-references), a date's printed century
                prose_after_blank = rd.after_blank and len(keys) >= PROSE_WORDS
                year = keys in (["19"], ["20"]) or (
                    rd.after_blank and len(keys) == 1 and _TEMPLATE_YEAR.fullmatch(keys[0])
                )
                century = bool(year) and any(k in DATE_UNITS or k == "date" for k in own_words)
                if v.kind == "invented value" and (
                    _printed_reading(keys, printed)
                    or (it.location and it.location.code_entry and _code_caption_fragment(items, x, out, rd))
                    or form_text
                    or prose_after_blank
                    or century
                    or all(k in own_words for k in keys)
                ):
                    v = Verdict("minor", "printed text in a blank field")
                # the reading is the form's own printed text (an instruction, a neighbouring caption, a line code),
                # not a value the output claims: a blank field is not filled, a filled field's value is not found
                if v.kind in ("invented value", "wrong value") and _form_text_reading(keys, page_words, value_words):
                    v = (
                        Verdict("minor", "printed text in a blank field")
                        if v.kind == "invented value"
                        else Verdict("major", "value lost")
                    )
            if (rd.before and SEV_ORDER[v.cls] > SEV_ORDER["minor"]) or (rd.exact and v.cls != "ok"):
                continue
            if rd.lines and (rd.lines > _value_lines(it.value) + PARA_SLACK or v.kind not in PARA_KINDS):
                continue  # a long paragraph reading only shows where a matching multi-line value ends
            rank = SEV_ORDER[v.cls]
            if best is None or rank < best[0]:
                best = (rank, v, rd)
            if rd.weak and v.cls != "ok":
                # an adjacent line may not belong to this field: reading it blank is allowed
                vb = compare_value(it.value, [], others) if it.kind == "text" else v
                if it.kind == "sig":
                    vb = Verdict("major", "signature lost") if it.state else Verdict("ok", "")
                if SEV_ORDER[vb.cls] < best[0]:
                    best = (SEV_ORDER[vb.cls], vb, Reading([], ""))
        assert best is not None
        return best

    orders = date_orders(items)
    caption_keys = ["".join(word_keys(it.label)) for it in items]
    caption_count = [caption_keys.count(k) for k in caption_keys]

    blocks: dict[int, RowBlocks] = {}  # reference table -> caption/value row blocks, built on demand
    # text fields outside reference tables that share one caption (PREMIUM beside each line of business) read the
    # cells under that caption where the output prints it once per column as a grid header, column by column. A
    # field maps only when its preceding box or caption sits left of its cell in that row; half the fields must.
    column_cells: dict[int, int] = {}
    shared: dict[str, list[int]] = {}
    for x, it in enumerate(items):
        if it.kind == "text" and it.table < 0 and it.label:
            shared.setdefault("".join(word_keys(it.label)), []).append(x)
    for cap, xs in shared.items():
        header_positions: dict[tuple[int, int], list[int]] = {}
        for ci, c in enumerate(out.cells):
            if len(xs) > 1 and c.table >= 0 and "".join(_cell_keys(out, ci)) == cap:
                header_positions.setdefault((c.table, c.row), []).append(c.col)
        for (ot, hrow), cols in header_positions.items():
            slots = [_grid_cell(out, ot, row, col) for col in cols for row in range(hrow + 1, len(out.grids[ot]))]
            if len(slots) != len(xs) or min(slots) < 0:
                continue
            verified: dict[int, int] = {}
            for x, cell in zip(xs, slots, strict=True):
                po = occ[x - 1] if x > 0 and items[x - 1].kind in ("box", "anchor") else None
                pc = out.cells[out.tcell[po.start]] if po is not None else None
                if pc is None or pc.table != ot:
                    continue
                if pc.row != out.cells[cell].row or pc.col >= out.cells[cell].col:
                    break
                verified[x] = cell
            else:
                if 2 * len(verified) >= len(xs):
                    column_cells.update(verified)
                    break
    row_shared: dict[str, list[int]] = {}
    for x, it in enumerate(items):
        if it.kind in ("text", "box") and it.table < 0 and it.label:
            row_shared.setdefault("".join(word_keys(it.label)), []).append(x)
    for cap, xs in row_shared.items():
        # K sibling sections sharing a caption written once as a row label with K value cells (| Phone | p1 | p2 |).
        # A later sibling placed outside every table (a footer line opening with the caption) reads its cell too.
        for ctx in {items[x].ctx for x in xs}:
            reps = [x for x in xs if items[x].ctx == ctx]
            o = occ[reps[0]]
            if len(reps) < 2 or o is None:
                continue
            c = out.cells[out.tcell[o.start]]
            if c.table < 0 or "".join(_cell_keys(out, out.tcell[o.start])) != cap:
                continue
            # a sibling located in another table keeps that reading when its column here is empty; one on its own
            # row of this table keeps that row when that row fills as many value cells as the caption row (a notes
            # row repeating the caption fills fewer)
            if any(
                x in column_cells
                or (
                    (p := occ[x]) is not None
                    and (pc := out.cells[out.tcell[p.start]]).table >= 0
                    and (
                        (pc.table == c.table and pc.row != c.row and _filled(out, pc) == _filled(out, c))
                        or (g := _grid_cell(out, c.table, c.row, c.col + k)) < 0
                        or out.cells[g].last < out.cells[g].first
                    )
                )
                for k, x in enumerate(reps[1:], 2)
            ):
                continue
            grid = out.grids[c.table]
            # the value columns' headers, if any, differ only by a number or letter (Person 1 | Person B), unlike
            # Value | Notes
            hdrs = {
                tuple(k for k in _cell_keys(out, h) if not _isdigits(k) and len(k) > 1) for h in grid[0][c.col + 1 :]
            }
            if len(grid[c.row]) - c.col - 1 == len(reps) and (c.row == 0 or len(hdrs) == 1):
                for k, x in enumerate(reps[1:], 2):
                    if (cell := _grid_cell(out, c.table, c.row, c.col + k)) >= 0:
                        column_cells[x] = cell
    for cap, xs in row_shared.items():
        # labelled sibling sections (``(INCOME STATEMENT B)``) sharing a row label: each reads the cell under the
        # header that names its section, when every section's header is in that table's first row
        xs = [x for x in xs if items[x].kind == "text" and " > " in items[x].ctx and x not in column_cells]
        rows = [
            out.cells[out.tcell[p.start]]
            for x in xs
            if (p := occ[x]) is not None
            and out.cells[out.tcell[p.start]].table >= 0
            and "".join(_cell_keys(out, out.tcell[p.start])) in (cap, "".join(word_keys(items[x].pid)) + cap)
        ]
        if len(xs) < 2 or len({items[x].ctx for x in xs}) != len(xs) or not rows:
            continue
        c = rows[0]
        named = {"".join(_cell_keys(out, h)): k for k, h in enumerate(out.grids[c.table][0]) if k > c.col}
        named_columns = [named.get("".join(word_keys(items[x].ctx.rsplit(" > ", 1)[1]))) for x in xs]
        if None not in named_columns and len(set(named_columns)) == len(named_columns):
            for x, named_col in zip(xs, named_columns, strict=True):
                if named_col is not None and (cell := _grid_cell(out, c.table, c.row, named_col)) >= 0:
                    column_cells[x] = cell
    # A two-row footer grid may put values ABOVE their captions (place/date | signature).
    # Require a bottom row of explicit parenthesised word-only captions. Select by geometry, never by expected values.
    footer_caps: dict[int, dict[int, int]] = {}
    for x, it in enumerate(items):
        o = occ[x]
        if it.kind not in ("text", "sig") or it.table >= 0 or o is None:
            continue
        ci = out.tcell[o.start]
        c = out.cells[ci]
        if c.table < 0 or c.row != 1 or len(out.grids[c.table]) != 2:
            continue
        if _cell_keys(out, ci) != word_keys(it.label):
            continue
        footer_caps.setdefault(c.table, {})[ci] = x
    for table, caps in footer_caps.items():
        upper, lower = out.grids[table]
        if len(lower) < 2 or len(upper) != len(lower) or len(set(lower)) != len(lower):
            continue

        def footer_caption(ci: int) -> bool:
            # A matching GT label is not sufficient: ordinary blank forms stack
            # label rows, or put declaration prose above signature labels. Require
            # explicit parenthesised captions even for annotated neighbours.
            text = clean_text(out.cells[ci].text).strip() if ci >= 0 else ""
            words = word_keys(text)
            return bool(_PAREN_ALL.fullmatch(text)) and 0 < len(words) <= 8 and not any(_digits(w) for w in words)

        if not all(footer_caption(ci) for ci in lower) or len(set(upper)) != len(upper):
            continue
        if any(ci < 0 or out.cells[ci].row != 0 or any(stop[t] for t in _cell_tokens(out, ci)) for ci in upper):
            continue
        for above, below in zip(upper, lower, strict=True):
            if below in caps:
                column_cells[caps[below]] = above

    rule_slots, conflicting_rows, id_tokens = _rule_table_slots(ref, out)
    column_cells.update(rule_slots)
    owned.update(rule_slots.values())
    # A recognized but unresolved coordinate must not fall through to a
    # caption-only match, which can read the first amount under that header.
    for x in id_tokens.keys() - rule_slots.keys():
        column_cells.pop(x, None)
        occ[x] = None
    for x in conflicting_rows:
        column_cells.pop(x, None)
        occ[x] = None
        ev(x, "field row id mismatch", "major", "conflicting printed row identifier")

    from .forms_v2_dates import month_year_answers, partial_date_answers
    from .forms_v2_grids import _positioned_cell, owner_grid_answers
    from .forms_v2_options import abbreviated_option_lines, option_identifiers

    grid_answers, grid_marks = owner_grid_answers(ref, out)
    line_answers, line_marks = abbreviated_option_lines(ref, out)
    grid_marks.update(line_marks)
    details, detail_marks = option_identifiers(ref, out)
    line_answers.update(details)
    grid_marks.update(detail_marks)
    # A row already resolved under its own column headings is not
    # a duplicate of a similarly named field outside the table.
    grid_stubs = set()
    for rd in grid_answers.values():
        if rd and rd.toks:
            answer = out.cells[out.tcell[rd.toks[0]]]
            if answer.table >= 0 and answer.col > 0:
                grid_stubs.add(out.grids[answer.table][answer.row][0])
    copy_bounds = _copy_boundaries(ref, out) if ref.source == "rules" and ref.page_text else {}
    scoped_readings: dict[int, Reading | None] = dict(_captioned_pairs(ref, out, occ))
    scoped_readings.update(_binary_details(ref, out, occ))
    scoped_readings.update(_unnumbered_subfields(ref, out, occ, used))
    scoped_readings.update(_scoped_line_readings(ref, out))
    # A missing or altered subrow ID can break the amount pair.
    # The other ID, the printed intervening captions and a separate
    # decimal still establish the boundary between the two panels.
    for ci, c in enumerate(out.cells):
        if c.table < 0 or not c.col or not c.row:
            continue
        row_id = re.fullmatch(r"\s*(?:(\d+)[A-Z]?\s+)?[^\W\d_][^\d]*", c.text)
        if not row_id:
            continue
        prior = _grid_cell(out, c.table, c.row - 1, c.col)
        if prior < 0 or not (prior_id := re.fullmatch(r"(?:(\d+)[A-Z]?)?", out.cells[prior].text.strip())):
            continue
        if not (prior_id[1] or row_id[1]):
            continue
        row = out.grids[c.table][c.row]
        amount_cell = next((j for j in row[c.col + 1 :] if j >= 0 and not out.cells[j].colspanned), -1)
        if amount_cell < 0:
            continue
        # A spanning title ending in the first ID and a matching second
        # ID establish the boundary even when the amount cell is empty.
        spanning = (
            out.cells[prior].rowspanned
            and row_id[1] is not None
            and _cell_keys(out, ci)[:1] == [row_id[1] + "b"]
            and (head := _grid_cell(out, c.table, c.row - 2, c.col)) >= 0
            and _cell_keys(out, head)[-1:] == [row_id[1] + "a"]
        )
        if not spanning and not re.fullmatch(r"[-+−]?\d[\d,]*\.\d{2}", out.cells[amount_cell].text.strip()):
            continue
        left = row[c.col - 1]
        if (stub := _lettered_stub(ref, out, left)) and (spanning or not stub[1]):
            side_prefix = [k for j in row[: c.col - 1] if j >= 0 for k in _cell_keys(out, j)]
            side_prefix.extend(word_keys(items[stub[0]].label))
            if any(
                " " + " ".join([n + "a", *side_prefix, n + "b"]) + " " in form for n in {prior_id[1], row_id[1]} if n
            ):
                owned.add(ci)
                grid_stubs.add(left)
                if stub[1]:
                    code_slots[stub[0]] = stub[1]
    side_entries: dict[int, Reading] = {}
    # Reserve the complete lettered subrow for its own answer. A
    # preceding caption can otherwise claim it on the first or a repeated reading.
    for y, reading in scoped_readings.items():
        if not reading or not reading.toks or not re.fullmatch(r"\d+B [^—]+ \([^)]+\)", items[y].label):
            continue
        ci = out.tcell[reading.toks[0]]
        c = out.cells[ci]
        if (
            c.table >= 0
            and c.col > 0
            and reading.toks[0] == c.first + 1
            and reading.toks[-1] == c.last
            and out.toks[c.first].key == items[y].label.split()[0].lower()
        ):
            left = out.grids[c.table][c.row][c.col - 1]
            if left >= 0 and any(_cell_keys(out, left) == word_keys(i.label) for i in items if i.kind == "text"):
                owned.add(ci)
                grid_stubs.add(left)
            # A second panel may repeat a side caption on both subrows.
            # Keep its entries with that caption and out of its neighbors.
            if side_stub := _lettered_stub(ref, out, left):
                x, side_tail = side_stub
                prior_tail: list[int] = []
                if c.row and len(side_prior := out.grids[c.table][c.row - 1]) > c.col:
                    side_first = side_prior[c.col]
                    if (
                        side_first >= 0
                        and _cell_keys(out, side_first) == [out.toks[c.first].key[:-1] + "a"]
                        and (side_above := _lettered_stub(ref, out, side_prior[c.col - 1]))
                        and side_above[0] == x
                        and side_above[1]
                    ):
                        prior_tail = side_above[1]
                        owned.add(side_prior[c.col - 1])
                if combined_tail := prior_tail + side_tail:
                    owned.update((ci, left))
                    code_slots[x] = combined_tail
                    # Keep one reading for identical repeats. Conflicting
                    # codes must fail even if another copy is correct.
                    if any(not out.toks[j].box and not out.toks[j].key.isdigit() for j in combined_tail):
                        side_conflict = bool(prior_tail and side_tail) and [out.toks[j].key for j in prior_tail] != [
                            out.toks[j].key for j in side_tail
                        ]
                        side_entry = combined_tail if side_conflict else prior_tail or side_tail
                        side_entries[x] = Reading(side_entry, _span_text(out, side_entry), contradicted=side_conflict)
    scoped_readings.update(_interrupted_paragraphs(ref, out, occ, stop))
    scoped_readings.update(_paragraph_amounts(ref, out))
    scoped_readings.update(grid_answers)
    scoped_readings.update(line_answers)
    bound_dates = month_year_answers(ref, out)
    bound_dates.update(partial_date_answers(ref, out))
    scoped_readings.update(bound_dates)
    line_ids = Counter(it.label.split(" ", 1)[0] for it in items if it.kind == "text")
    scheduled = _schedule_amounts(ref, out, occ, line_ids)
    scoped_readings.update(_inline_numbered_amounts(ref, out, line_ids))

    # A flat or compact transcription cannot overwrite a separate grid
    # answer at the same row code and column. A reading inside the grid
    # cell itself may refine it by stripping a printed prefix or unit.
    for x in rule_slots.keys() & scoped_readings.keys():
        loc, rd, ci = items[x].location, scoped_readings[x], rule_slots[x]
        if not rd or not loc or not loc.row or not loc.header or not loc.column or loc.unit or loc.option:
            continue
        if any(out.tcell[t] == ci for t in rd.toks) or (loc.column == 1 and _cell_keys(out, ci) == word_keys(loc.row)):
            continue
        if (_cell_tokens(out, ci) or rd.toks) and _strip(out.cells[ci].text) != _strip(rd.text):
            scoped_readings[x] = None

    item_readings: dict[int, list[Reading]] = {}
    for x, it in enumerate(items):
        if it.kind not in ("text", "sig"):
            continue
        readings: list[Reading] = []
        o = occ[x]
        required, subfield = False, None
        if ref.source == "rules" and it.kind == "text":
            required, subfield = _rule_subfield_reading(it, out)
        amount = _amount_reading(it, out)
        if amount is None and ref.source == "rules" and it.kind == "text":
            amount = _range_total(it, out)
        if x in copy_bounds and (not copy_bounds[x] or (o and out.tcell[o.start] >= copy_bounds[x])):
            scoped_readings[x] = None
        if x in scoped_readings:
            o = None
            scoped_reading = scoped_readings[x]
            if scoped_reading is not None:
                located.add(x)
                readings = [scoped_reading]
        elif o is None and x in side_entries:
            located.add(x)
            readings = [side_entries[x]]
        elif x in totals:
            located.add(x)
            if x in repeated_totals:
                o = None
            else:
                ci = totals[x]
                readings = [Reading(_cell_tokens(out, ci), out.cells[ci].text.strip())]
        elif amount is not None:
            located.add(x)
            readings = [amount]
        elif subfield is not None:
            located.add(x)
            readings = [subfield]
            if it.location and it.location.code_entry:
                code_slots[x] = subfield.toks
        elif required:
            o = None
        elif x in column_cells:
            if x in id_tokens and it.kind == "sig":
                o = None
            located.add(x)
            toks = _cell_tokens(out, column_cells[x])
            if x in rule_slots:
                # A uniquely mapped text cell containing only check marks
                # owns those marks. Keep them out of adjacent choice fields.
                ci = rule_slots[x]
                slot_cell = out.cells[ci]
                isolated = (
                    not toks
                    and slot_cell.first <= slot_cell.last
                    and not _merged_cell(out, ci)
                    and not (it.location and (it.location.option or it.location.body_span > 1))
                )
                # Fixed decimal separators can be solid squares on both
                # sides of a printed tax calculation.
                if isolated and slot_cell.text.strip() == "■":
                    right = _grid_cell(out, slot_cell.table, slot_cell.row, slot_cell.col + 1)
                    if right >= 0 and (m := re.fullmatch(r"\s*(× 0[.,]\d+ =)\s*■\s*", out.cells[right].text)):
                        if m[1] in ref.page_text:
                            code_marks.add(slot_cell.first)
                            isolated = False
                if isolated or (it.location and it.location.code_entry):
                    code_slots[x] = list(range(slot_cell.first + id_tokens.get(x, 0), slot_cell.last + 1))
                elif id_tokens.get(x) == 1 and slot_cell.text.lstrip().startswith(("¹", "²")):
                    # An inserted check is an answer even beside fixed cents.
                    code_slots[x] = [t for t in range(slot_cell.first + 1, slot_cell.last + 1) if out.toks[t].box]
            if (
                x in rule_slots
                and it.location
                and it.location.body_span > 1
                and _positioned_cell(ref, out, it.location) == rule_slots[x]
            ):
                # A fallback caption can resolve just one cell in a wider, compact
                # table. Extend only the exact physical grid validated by the rule.
                first = out.cells[rule_slots[x]]
                area_rows = out.grids[first.table][first.row : first.row + it.location.body_span]
                area_cells = [row[first.col] for row in area_rows]
                owned.update(area_cells)
                toks = [t for ci in area_cells for t in _cell_tokens(out, ci)]
            if (
                x in rule_slots
                and it.location
                and it.location.unit
                and re.fullmatch(
                    r"\s*\[_{2,}\]\s*" + re.escape(it.location.unit) + r"\s*", out.cells[column_cells[x]].text
                )
            ):
                readings = [Reading([], "")]
            elif id_tokens.get(x):
                # Start a new numeric span after the printed ID so a spaced
                # minus sign is unary, even without an intervening currency.
                suffix = out.cells[column_cells[x]].text[out.toks[toks[id_tokens[x] - 1]].end :]
                toks = toks[id_tokens[x] :]
                readings = [Reading(toks, _strip(suffix))]
            else:
                readings = [Reading(toks, _span_text(out, toks))]
            # some outputs repeat the column caption in each cell (Premium: 100); a value may also start with it
            ck = word_keys(it.label)
            if [out.toks[t].key for t in toks[: len(ck)]] == ck:
                readings.append(Reading(toks[len(ck) :], _span_text(out, toks[len(ck) :])))
        elif (
            o is not None
            and it.table < 0
            and (subrow := re.fullmatch(r"(\d+[A-Z]) [^—]+ — amount", it.label, re.I))
            and (owner_cell := out.cells[out.tcell[o.start]]).table >= 0
            and owner_cell.text.strip().casefold() == "amount"
            and not any(tok.key == subrow[1].casefold() for tok in out.toks)
        ):
            # A bare column title cannot identify a lettered amount. The
            # first value under it may belong to a different line entirely.
            o = None
        elif o is not None:
            located.add(x)
            readings = read_slot(out, o, stop, owned, ref_neighbours.get(x, (False, False)), ids_at, values=values)
            # Within a digit mask an inserted check belongs to this date,
            # even if a separate checkbox question follows on the same line.
            if ref.source == "rules" and it.ctx and it.label.endswith(":") and o.q == 1:
                line = out.cells[out.tcell[o.end]]
                if line.table < 0 and (date_entry := _DATE_ENTRY.match(line.text, out.toks[o.end].end)):
                    code_slots[x] = [j for j in range(o.end + 1, line.last + 1) if out.toks[j].start < date_entry.end()]
            positioned = (
                scheduled.get(x)
                or _numbered_amount(it, out, o, stop, owned, line_ids)
                or _repeated_id_reading(ref, out, occ, x)
            )
            if positioned is None and it.kind == "sig" and _unsigned_instruction(ref, it, out, o, stop):
                positioned = Reading([], "")
            if positioned is None and ref.source == "rules":
                positioned = _segmented_answer(it, out, o, stop, owned)
            if positioned is not None:
                readings = [positioned]
            # a filled field only: a blank field never takes its value from before its caption
            if it.value is not None and positioned is None:
                if it.table < 0 and "\n" in it.value:
                    if paragraph := _paragraph_value(out, o, it.value, stop):
                        readings.append(paragraph)
                # the field's printed id before its caption in its own cell (``12 Quantity``) is no value
                pid = "".join(word_keys(it.pid))
                before = [
                    rd
                    for rd in read_before(out, o, stop, next_line_slots)
                    if not pid or out.tcell[rd.toks[0]] != out.tcell[o.start] or "".join(word_keys(rd.text)) != pid
                ]
                if it.location and _section_caption(it):
                    # A preceding cell normally belongs to another prompt. A
                    # standalone value immediately below the section title can
                    # still precede its bare caption when there is no other entry.
                    owner = out.cells[out.tcell[o.start]]
                    title = word_keys(it.location.anchor)
                    following = _next_cell(out, out.tcell[o.start])
                    if (
                        owner.table < 0
                        and (o.start, o.end) == (owner.first, owner.last)
                        and not any(rd.toks for rd in readings)
                        and not _BLANK_MARK.search(owner.text)
                        and (following < 0 or not out.cells[following].fill)
                    ):
                        readings.extend(
                            rd
                            for rd in before
                            if rd.toks[0] >= len(title)
                            and [t.key for t in out.toks[rd.toks[0] - len(title) : rd.toks[0]]] == title
                        )
                else:
                    readings += before + read_inside(out, o, it.label, stop)
            if o.q < CLEAN_Q - 1e-9:
                ev(x, "caption garbled", "minor", _span_text(out, list(range(o.start, o.end + 1))))
        elif it.table >= 0:
            ot, colmap, rowmap, _ = tmaps[it.table]
            if it.table not in stacked:
                stacked[it.table] = stacked_cells(ref, it.table, out)
            if ot >= 0 and it.table not in blocks:
                blocks[it.table] = row_blocks(ref, it.table, out, occ, ot, colmap, rowmap)
            if ot >= 0 and it.row in blocks[it.table].blocks:
                # captions and values alternate within each reference row's block of output rows
                located.add(x)
                mapped = (
                    _grid_cell(out, ot, rowmap[it.row], colmap[it.col])
                    if it.col in colmap and it.row in rowmap
                    else None
                )
                blk = block_reading(blocks[it.table], out, ot, it.row, it.col, mapped)
                readings = [blk] if blk is not None else []
            elif ot >= 0 and it.col in colmap and it.row in rowmap:
                located.add(x)
                cell = _grid_cell(out, ot, rowmap[it.row], colmap[it.col])
                sibs = subfields.get((it.table, it.row, it.col), [])
                head = ref.tables[it.table].captions[it.col]
                if len(sibs) <= 1 and head >= 0 and (ho := occ[head]) is not None and cell >= 0:
                    amounts = _spanned_amount_cells(out, ho, ot, it.row, it.col, colmap, rowmap, it.pid)
                    if len(amounts) > 1:
                        ev(x, "contradicting copy", "critical", " | ".join(out.cells[i].text.strip() for i in amounts))
                        continue
                    if amounts:
                        cell = amounts[0]
                if len(sibs) > 1 and head >= 0 and (ho := occ[head]) is not None and cell >= 0:
                    # a caption whose colspan covers one slot per sub-field (Date to (DD/MM/YY) over 3 slots)
                    hc, k = out.tcell[ho.start], 1
                    while (sc := _grid_cell(out, ot, out.cells[hc].row, out.cells[hc].col + k)) >= 0 and out.cells[
                        sc
                    ].colspanned:
                        k += 1
                    if k == len(sibs) and out.cells[hc].table == ot:
                        cell = _grid_cell(out, ot, rowmap[it.row], colmap[it.col] + sibs.index(x))
                        sibs = []
                if cell in stub_entries:
                    code_slots[x] = list(range(out.cells[cell].first, out.cells[cell].last + 1))
                toks = _cell_tokens(out, cell) if cell >= 0 else []
                if toks and len(sibs) > 1 and all(occ[y] is None for y in sibs):
                    parts = _split_subfields(out, cell, toks, len(sibs))
                    toks = parts[sibs.index(x)] if parts else toks
                readings = [Reading(toks, _span_text(out, toks))]
                if (
                    cell >= 0
                    and len(sibs) <= 1
                    and (entry := _printed_table_prefix(ref, it, out, out.cells[cell])) is not None
                ):
                    readings = [entry]
                if ref.tables[it.table].nrows == 1 and head >= 0 and (ho := occ[head]) is not None:
                    # a one-row table may write its value after the caption, in the caption cell (``% OWNED<br>25``),
                    # when its mapped data cell is empty, is that caption cell, or spans past its column
                    after = [t for t in _cell_tokens(out, out.tcell[ho.start]) if t > ho.end]
                    nx = _grid_cell(out, ot, rowmap[it.row], colmap[it.col] + 1)
                    own = not toks or cell == out.tcell[ho.start] or (nx >= 0 and out.cells[nx].colspanned)
                    if after and own and out.cells[out.tcell[ho.start]].table == ot:
                        readings.append(Reading(after, _span_text(out, after)))
            elif (it.row, it.col) in stacked[it.table]:
                located.add(x)
                toks = _cell_tokens(out, stacked[it.table][(it.row, it.col)])
                readings = [Reading(toks, _span_text(out, toks))]
            elif ot < 0:
                table_flat.add(it.table)
        elif it.kind == "text" and it.value is not None:
            # the only field of a section, its caption unprinted (``Please fill in``): the value written after the
            # section caption counts, but only when it is the expected value. The field's section path is deeper
            # than the section's own, so a top-level field after the section does not qualify.
            a = max((y for y in range(x) if items[y].kind == "anchor" and items[y].role == "section"), default=-1)
            end = next((y for y in range(x + 1, len(items)) if items[y].role == "section"), len(items))
            ao = occ[a] if a >= 0 and it.ctx != items[a].ctx else None
            if ao is not None and all(items[y].kind == "anchor" for y in range(a + 1, end) if y != x):
                readings = [
                    rd
                    for rd in read_slot(out, ao, stop, owned, (False, False), ids_at, values=values)
                    if compare_value(
                        it.value,
                        [out.toks[t].key for t in rd.toks],
                        {},
                        rd.text,
                        printed_value_prefix=it.printed_value_prefix,
                    ).cls
                    == "ok"
                ]
                if readings:
                    located.add(x)
        item_readings[x] = readings
        if o is None and not readings:
            if it.kind == "sig":
                if it.state:
                    ev(x, "signature field missing", "major", "")
                else:
                    ev(x, "empty field omitted", "minor", "")
                continue
            if it.value is None:
                if it.table >= 0 and it.table in table_flat:
                    continue  # blank cell of a table the output did not keep as a grid: not checkable
                ev(x, "empty field omitted", "minor", "")
                continue
            if it.table >= 0 and it.table in table_flat:
                exp = word_keys(it.value)
                if _contains(out, exp) or _in_row_cells(out, ref, x, exp):
                    loss.setdefault(x, 0.0)
                    located.add(x)
                    continue
            exp = word_keys(it.value)
            ev(x, "value without its caption" if _contains(out, exp) else "field missing", "major", "")
            continue
        best = judge(x, it, o, readings)
        if o is not None and it.kind == "text" and it.table < 0 and caption_count[x] == 1:
            # a second field line with the same caption: the better version counts, and a copy that states a
            # wrong value where that version does not is a contradiction (as for a chart's second copy)
            versions = [best] + [
                judge(x, it, c, read_slot(out, c, stop, owned, (False, False), ids_at, values=values))
                for c in _copies(ref, out, x, o, used, occ)
                if out.tcell[c.start] < copy_bounds.get(x, len(out.cells)) and out.tcell[c.start] not in grid_stubs
            ]
            if x in side_entries:
                versions.append(judge(x, it, o, [side_entries[x]]))
            best = min(versions, key=lambda b: b[0])
            if best[1].kind == "value lost":
                # the better version states no value (printed form text read where it is due): a copy that does
                # state one is the field's claim, charged once as itself rather than as a contradiction
                best = max(versions, key=lambda b: b[0])
            for other in versions:
                if other is not best and other[1].cls == "critical" and best[1].cls != "critical":
                    ev(x, "contradicting copy", "critical", other[2].text)
        if o is not None and caption_count[x] > 1 and ref.source == "rules" and best[1].cls == "ok":
            if conflict := _conflicting_local_copy(ref, out, it, o, used):
                ev(x, "contradicting copy", "major" if it.state or it.value else "critical", conflict)
        assert best is not None
        _, v, rd = best
        states.append({"item": x, "reading": rd.text, "verdict": v.cls, "kind": v.kind})
        if v.cls == "ok":
            loss.setdefault(x, 0.0)
            if rd.toks:
                ok_toks[x] = set(rd.toks)
            if rd.before:
                ok_before.add(x)
        else:
            if it.kind == "text" and it.value is None and v.cls == "critical" and rd.toks:
                blank_reads.append((x, len(events), set(rd.toks), rd.after_blank))
            ev(x, v.kind, v.cls, rd.text)
    # a blank field reading the very value another field is credited with: the value is credited once, and the
    # blank field's own caption is merged or dropped (a minor omission)
    charged_items = {e.item for e in events}
    credited_twins: set[int] = set()
    words = [t.key for t in out.toks if not t.box]
    for x, at, blank_tokens, marked in blank_reads:
        # a value printed before its own caption takes a blank field's reading only past that field's [___]
        owners = {y for y in ok_toks if marked or y not in ok_before}
        got = "".join(out.toks[t].key for t in sorted(blank_tokens) if not out.toks[t].box)
        once = sum(1 for i in range(len(words)) if "".join(words[i : i + len(blank_tokens)]) == got) == 1
        credited = any(
            y != x and it.kind == "text" and it.value and "".join(word_keys(it.value)) == got
            for y, it in enumerate(items)
            if loss.get(y) == 0.0 and y not in charged_items and (marked or y not in ok_before)
        )
        # or a field sharing this caption that read nothing, with no occurrence of its own or the same one (blank
        # "précisez" slot, amount 7G) or one the chain crossed (block 2's caption before block 1's): it takes the
        # value. A value shifted into an earlier block, with both blocks in order, stays charged.
        ox = occ[x]
        twin = [
            y
            for y in charged_items
            if y != x
            # Separate resolved slots remain distinct even if tokenization
            # drops the only difference between the labels (e.g. $ and %).
            and not (scoped_readings.get(x) and scoped_readings.get(y))
            and caption_keys[y] == caption_keys[x]
            and items[y].ctx == items[x].ctx
            and ox is not None
            and ((oy := occ[y]) is None or (oy.start, oy.end) == (ox.start, ox.end) or (y < x and ox.start < oy.start))
            and "".join(word_keys(items[y].value or "")) == got
            and all(e.kind in _LOST_KINDS for e in events if e.item == y)
        ]
        if any(y != x and blank_tokens <= ok_toks[y] for y in owners) or (once and credited) or twin:
            e = events[at]
            events[at] = Event(
                "empty field omitted", "minor", e.lane, e.label, e.expected, "", "empty field omitted", x
            )
            loss[x] = max(LOSS[ex.cls] for ex in events if ex.item == x)
            for field_state in states:
                if field_state["item"] == x:
                    field_state.update(verdict="minor", kind="empty field omitted")
        if twin:
            loss[twin[0]] = 0.0
            charged_items.discard(twin[0])
            credited_twins.add(twin[0])
            for field_state in states:
                if field_state["item"] == twin[0]:
                    field_state.update(reading=items[twin[0]].value, verdict="ok", kind="")
    events[:] = [e for e in events if e.item not in credited_twins]
    # a date written as one field on one side and as day / month / year parts on the other: either is right
    date_ok, part_lines = _split_dates(
        ref, out, occ, stop, item_readings, {e.item for e in events}, orders, set(bound_dates)
    )
    if date_ok:
        events[:] = [e for e in events if e.item not in date_ok]
        for x in date_ok:
            loss[x] = 0.0
            located.add(x)
        for field_state in states:
            if field_state["item"] in date_ok:
                field_state.update(verdict="ok", kind="")
    for t in sorted(table_flat):
        rt = ref.tables[t]
        filled = [x for x, it in enumerate(items) if it.table == t and it.kind == "text" and it.value is not None]
        if filled and any(x >= 0 for x in rt.captions + rt.rowheads):
            x0 = rt.captions[0] if rt.captions and rt.captions[0] >= 0 else filled[0]
            events.append(
                Event("form table not kept as a grid", "minor", "filled", items[x0].label, "table", "", "table flat")
            )

    # ---- boxes ----
    el = _box_elements(out, occ, ref)
    claimed = [False] * len(out.toks)
    for pos in code_marks:
        claimed[pos] = True
    bound_marks = _coded_instruction_marks(ref, out)
    crosses = {m for m in bound_marks.values() if m >= 0 and out.toks[m].key == "x"}
    # Preserve coverage for a located caption whose instruction lacks a
    # glyph. The missing state stays charged, with no neighboring fallback.
    located.update(x for x, mark in bound_marks.items() if mark < 0 and occ[x] is not None)
    rule_marks, unmarked = _rule_box_marks(ref, out, claimed)
    located.update(unmarked)
    bound_marks.update(rule_marks)
    bound_marks.update(grid_marks)
    for mark in bound_marks.values():
        if mark >= 0:
            claimed[mark] = True
    stacked_marks = _stacked_binary_marks(ref, out, occ)
    got_state: dict[int, bool | None] = {}
    for x, it in enumerate(items):
        if it.kind != "box":
            continue
        o = occ[x]
        st: bool | None = None
        scoped, mark = _printed_box(out, it.location, ref) if it.location else (False, -1)
        if scoped and it.location:
            mark = _coded_caption_mark(out, items, x, it.location, mark)
        # A flattened checkbox can repeat the full printed owner
        # at the end of its own caption instead of above the group.
        if scoped and mark < 0 and (loc := it.location) and loc.anchor and loc.option and loc.until:
            title = word_keys(it.label)
            ends = (word_keys(loc.anchor), word_keys(loc.option))
            if len(title) >= 5 and any(end and title[-len(end) :] == end for end in ends):
                hits = [c for c in out.cells if c.first <= c.last and c.table < 0 and word_keys(c.text) == title]
                if len(hits) == 1 and out.toks[hits[0].first].box:
                    cells = out.toks[hits[0].first + 1 : hits[0].last + 1]
                    if sum(bool(t.box) for t in cells) == it.label.count("☒"):
                        mark = hits[0].first
        if x in bound_marks:
            mark = bound_marks[x]
            if mark >= 0:
                located.add(x)
                st = out.toks[mark].box == 1 or mark in crosses
        elif scoped:
            if mark >= 0 or o is not None:
                located.add(x)
            if mark >= 0 and not claimed[mark]:
                claimed[mark] = True
                st = out.toks[mark].box != 2
        elif x in column_cells:
            located.add(x)
            c = out.cells[column_cells[x]]
            g = next((t for t in range(c.first, c.last + 1) if out.toks[t].box and not claimed[t]), -1)
            if g >= 0:
                claimed[g] = True
                st = out.toks[g].box == 1
            elif x in rule_slots and _cell_keys(out, column_cells[x]) == ["x"]:
                st = True
        elif stacked_marks.get(x) == -1:
            located.add(x)
        elif x in stacked_marks and not claimed[stacked_marks[x]]:
            located.add(x)
            claimed[stacked_marks[x]] = True
            token = out.toks[stacked_marks[x]]
            st = token.box == 1 or token.key == "x"
        elif o is not None:
            located.add(x)
            g = find_glyph(out, o, el, claimed, used, len(word_keys(it.label)))
            if g >= 0:
                claimed[g] = True
                st = out.toks[g].box == 1
            else:
                st = _state_word(out, o, stop, it.group < 0)
                if st is None and ref.source == "rules" and _marked_declaration(out, o, it, items):
                    st = True
        elif it.table >= 0:
            ot, colmap, rowmap, _ = tmaps[it.table]
            if ot >= 0 and it.col in colmap and it.row in rowmap:
                cell = _grid_cell(out, ot, rowmap[it.row], colmap[it.col])
                same_cell = [
                    y
                    for y, z in enumerate(items)
                    if z.kind == "box" and z.table == it.table and z.row == it.row and z.col == it.col
                ]
                if cell >= 0 and len(same_cell) == 1:
                    located.add(x)
                    c = out.cells[cell]
                    for t in range(c.first, c.last + 1):
                        if out.toks[t].box and not claimed[t]:
                            claimed[t] = True
                            st = out.toks[t].box == 1
                            break
                    # A captionless checkbox owns its mapped table cell.
                    # Only a single unmerged cross can supply the missing glyph.
                    if st is None and not it.phrase and c.text.strip() == "X":
                        right = _grid_cell(out, ot, c.row, c.col + 1)
                        below = _grid_cell(out, ot, c.row + 1, c.col)
                        if (
                            not c.colspanned
                            and not c.rowspanned
                            and (right < 0 or not out.cells[right].colspanned)
                            and (below < 0 or not out.cells[below].rowspanned)
                        ):
                            st = True
        got_state[x] = st
    _infer_exclusive_siblings(items, out, occ, got_state)
    # options listed after their select caption (no glyphs there): listed = checked
    groups: dict[int, list[int]] = {}
    for x, it in enumerate(items):
        if it.kind == "box" and it.group >= 0:
            groups.setdefault(it.group, []).append(x)
    for gid, opts in groups.items():
        group_caption = next(
            (x for x, it in enumerate(items) if it.kind == "anchor" and it.role == "group" and it.group == gid), -1
        )
        if group_caption < 0 or occ[group_caption] is None:
            continue
        co = occ[group_caption]
        assert co is not None
        cell = out.tcell[co.end]
        c = out.cells[cell]
        if any(out.toks[t].box for t in range(c.first, c.last + 1)):
            continue
        listed = [x for x in opts if (xo := occ[x]) is not None and out.tcell[xo.start] == cell and xo.start > co.end]
        if listed and len(listed) < len(opts):
            for x in opts:
                if got_state.get(x) is None:
                    got_state[x] = x in listed
                    located.add(x)
    for opts in groups.values():
        if any(got_state.get(x) is True for x in opts):
            for x in opts:
                if got_state.get(x) is None and occ[x] is None and items[x].single:
                    got_state[x] = False  # a single choice shown implies the other options are not chosen
                    located.add(x)
    flipped_groups: set[int] = set()
    # a single choice shown with every box empty: the answer is lost, no other option is claimed
    cleared = {
        gid
        for gid, opts in groups.items()
        if any(items[x].single for x in opts)
        and not any(got_state.get(x) is True for x in opts)
        and any(got_state.get(x) is False and items[x].state for x in opts)
    }
    for x, it in enumerate(items):
        if it.kind != "box":
            continue
        st = got_state.get(x)
        if st is None:
            if occ[x] is not None or x in unmarked:
                ev(
                    x,
                    "checked state lost" if it.state else "unchecked state lost",
                    "major" if it.state else "minor",
                    "",
                )
            else:
                ev(
                    x,
                    "checked option missing" if it.state else "unchecked option omitted",
                    "major" if it.state else "minor",
                    "",
                )
            continue
        states.append({"item": x, "reading": "[x]" if st else "[ ]", "verdict": "ok" if st == it.state else "critical"})
        if st == it.state:
            loss.setdefault(x, 0.0)
            continue
        if it.single and it.group in cleared:
            ev(x, "choice lost (no option ticked)", "major", "[ ]")
            continue
        if it.single and it.group >= 0:
            group_key = f"select {it.group}"
            ev(x, "selected option changed", "critical", "[x]" if st else "[ ]", group_key)
            if it.group in flipped_groups:
                events[-1].charged = False
            flipped_groups.add(it.group)
        else:
            ev(x, "box state flipped", "critical", "[x]" if st else "[ ]")

    # ---- printed ids ----
    # A field's printed number (1a, 7, Box 11) must come back with its caption. Dropped or wrong is a
    # small error on the floor, never a loss on the atom: the value itself is scored above, and the
    # downstream consumers match fields by these numbers.
    with_pid = [
        x
        for x, it in enumerate(items)
        if it.kind != "anchor" and it.pid and occ[x] is not None and "".join(word_keys(it.pid))
    ]
    ids_found = 0
    for x in with_pid:
        it = items[x]
        o = occ[x]
        assert o is not None
        want = "".join(word_keys(it.pid))
        if _id_near_caption(out, o, want):
            ids_found += 1
            continue
        prev = _prev_key_same_cell(out, o)
        wrong = bool(prev) and bool(_LINE_NO.match(prev)) and prev != want
        kind = "printed id wrong" if wrong else "printed id dropped"
        events.append(Event(kind, "minor", "ids", it.label, it.pid, prev if wrong else "", kind, x))

    # ---- extra fields ----
    # Fields the output invents: page furniture written as a field (OMB No.: 1545-0112) or a field that is
    # not on the form. Only an exhaustive reference (the tree) can tell; a spot reference lists some
    # fields and cannot. A small error on the floor, no atom loss.
    extras = _extra_fields(out, used, captions, others, part_lines) if ref.source == "tree" and ref.exhaustive else []
    for key_text, val_text in extras:
        events.append(Event("extra field", "minor", "extra", key_text, "", val_text, "extra field", -1))

    selections = _unmarked_claims(ref, out, claimed, used)
    events.extend(selections)

    # ---- aggregation ----
    scored = [x for x, it in enumerate(items) if it.kind != "anchor"]
    n_atoms = len(scored)
    for x in scored:
        loss.setdefault(x, 0.0)
    by_group: dict[str, list[Event]] = {}
    for e in events:
        by_group.setdefault(e.group, []).append(e)
    instances = _instances(items)
    for grp, es in by_group.items():
        if es[0].cls != "critical" and len(es) >= SYSTEMATIC_MIN and len(es) >= instances.get(grp, 10**9):
            # charged as the events one short of systematic: a quirk on every instance never costs less than the
            # same quirk with one instance right, so one more error never raises the score
            for e in es[max(SYSTEMATIC_MIN, instances[grp]) - 1 :]:
                e.charged = False
            es[0].kind += f" (systematic, {len(es)}x)"
    cnt = {"critical": 0, "major": 0, "minor": 0}
    for e in events:
        if e.charged:
            cnt[e.cls] += 1
    scale = min(1.0, FLOOR_K / max(1, n_atoms))

    def fix(c: int) -> float:
        return min(c, 1) + max(0, c - 1) * scale

    floor = _clamp01(
        1
        - FLOOR["critical"] * fix(cnt["critical"])
        - FLOOR["major"] * fix(cnt["major"])
        - min(FLOOR["minor_cap"], FLOOR["minor"] * cnt["minor"])
    )
    total_loss = sum(loss[x] for x in scored)
    proportional = _clamp01(1 - total_loss / (n_atoms + PRIOR_ATOMS))
    n_located = sum(1 for x in scored if x in located)
    # Coverage is the better of all fields located and content fields (a value, a signature, a ticked box)
    # located. Blank fields and unticked boxes are minor events above; a form whose filled fields all came back
    # is not a lost form because its blank rows were dropped. An empty output still scores 0.
    content = [x for x in scored if (items[x].value is not None if items[x].kind == "text" else items[x].state)]
    n_content_located = sum(1 for x in content if x in located)
    # Blank table cells not located while their table's captions are (rows written as lines, header-only or
    # with fewer blank rows) leave the count: they cost a minor event at most and hold nothing to lose.
    n_checkable = n_atoms - sum(1 for x in scored if x not in located and _blank_cell_of_found_table(ref, occ, x))
    coverage = n_located / n_checkable if n_checkable else 1.0
    if content:
        coverage = max(coverage, n_content_located / len(content))
    score = min(proportional, floor)
    if coverage < COVERAGE_FREE:
        score = min(score, coverage / COVERAGE_FREE)
        events.append(
            Event(
                f"form fields missing ({n_checkable - n_located} of {n_checkable} not found)",
                "major",
                "coverage",
                "",
                "",
                "",
                "coverage",
                -1,
                False,
            )
        )
    lanes: dict[str, float | None] = {}
    for lane in ("filled", "empty", "checkboxes", "signatures"):
        lane_loss = [loss[x] for x in scored if _lane(items[x]) == lane]
        lanes[lane] = _clamp01(1 - sum(lane_loss) / len(lane_loss)) if lane_loss else None
    # share of located fields whose printed id came back; share of the output's fields that are on the form
    lanes["ids"] = ids_found / len(with_pid) if with_pid else None
    lanes["extra"] = (
        _clamp01(1 - len(extras) / (n_located + len(extras)))
        if ref.source == "tree" and ref.exhaustive and (n_located + len(extras)) > 0
        else None
    )
    return FormsResult(
        score=score,
        proportional=proportional,
        floor=floor,
        coverage=coverage,
        lanes=lanes,
        atoms=n_atoms,
        located=n_located,
        events=events,
        source=ref.source,
        unscorable=ref.unscorable,
        states=states,
        extras=len(extras) + len(selections),
        ids_found=ids_found,
        ids_total=len(with_pid),
    )


_LINE_NO = re.compile(r"^(?:[0-9]{1,3}[a-z]?|[a-z])(?![\s\S])")


def _blank_cell_of_found_table(ref: Reference, occ: list[Occ | None], x: int) -> bool:
    """Whether item ``x`` is a blank text or unsigned signature cell of a table with a caption located."""
    it = ref.items[x]
    if it.table < 0 or (it.value is not None if it.kind == "text" else it.kind != "sig" or it.state):
        return False
    rt = ref.tables[it.table]
    return any(c >= 0 and occ[c] is not None for c in rt.captions + rt.rowheads)


def _id_near_caption(out: Out, o: Occ, want: str) -> bool:
    """Whether the field's printed id is written with its caption: just before it in the same cell
    (``- [1a] **Wages**``, ``**1a Wages**``, ``1.10 TIN``), baked onto the first caption word, or right after it."""
    cell = out.tcell[o.start]
    for j in range(o.start - 1, max(out.cells[cell].first, o.start - 4) - 1, -1):
        if out.toks[j].key == want or "".join(t.key for t in out.toks[j : o.start]) == want:
            return True
    first = out.toks[o.start].key
    if len(first) > len(want) and first.startswith(want):
        return True
    j = o.end + 1
    return j < len(out.toks) and out.tcell[j] == cell and out.toks[j].key == want


def _prev_key_same_cell(out: Out, o: Occ) -> str:
    if o.start > 0 and out.tcell[o.start - 1] == out.tcell[o.start] and not out.toks[o.start - 1].box:
        return out.toks[o.start - 1].key
    return ""


# A field line: an optional bullet, an optional [id], a bold or plain key, a colon, a value. Only a
# bulleted or bold key counts as a field claim; ``Note: see instructions`` in prose does not.
_FIELD_LINE = _rx(
    r"^[ \t]*(?P<bullet>[-*•][ \t]+)?(?:\[[^\]\n]*\][ \t]*)?(?P<bold>\*\*|__)?"
    r"(?P<key>[^:*_\n]{1,80}?)(?:\*\*|__)?[ \t]*:[ \t]*(?P<val>[^\n]*?)[ \t]*$"
)
EXTRA_MAX_KEY_WORDS = 6
EXTRA_MAX_VAL_WORDS = 12


def _extra_fields(
    out: Out, used: Sequence[bool], captions: set[str], others: dict[str, str], skip: set[int]
) -> list[tuple[str, str]]:
    """Field lines the output writes that no reference field accounts for: page furniture written as a
    field (``**OMB No.**: 1545-0112``) or an invented field. Only ``key: value`` lines outside tables with
    a bullet or a bold key, a short key and a short non-empty value count. A line that holds a located
    caption, a reference caption or value, or a fragment of a caption is never an extra, nor is a line in
    ``skip`` (the day / month / year lines of a reference date, see ``_split_dates``)."""
    found: list[tuple[str, str]] = []
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last < c.first or ci in skip:
            continue
        if any(used[t] for t in range(c.first, c.last + 1)):
            continue
        m = _FIELD_LINE.match(c.text) if ":" in c.text else None
        if not m or not (m.group("bullet") or m.group("bold")):
            continue
        key_keys = word_keys(m.group("key"))
        val_keys = word_keys(m.group("val"))
        if not key_keys or len(key_keys) > EXTRA_MAX_KEY_WORDS or all(_isdigits(k) for k in key_keys):
            continue
        if not val_keys or len(val_keys) > EXTRA_MAX_VAL_WORDS:
            continue
        kk = "".join(key_keys)
        if kk in captions or kk in others:
            continue
        if any(len(kk) >= 3 and (kk in cap or cap in kk) for cap in captions):
            continue
        found.append((m.group("key").strip(), m.group("val").strip()))
    return found


# ---------------------------------------------------------------------------
# Dates written as day / month / year parts on one side only
# ---------------------------------------------------------------------------


def _date_unit(caption: str) -> str:
    """The date part every word of ``caption`` names ("d", "m" or "y": ``DD``, ``d d``, ``(Tag)``, ``Année``,
    ``年``), else ""."""
    units = {DATE_UNITS.get(k, "") for k in word_keys(caption)}
    return units.pop() if len(units) == 1 else ""


def _unit_runs(units: Sequence[str]) -> list[list[int]]:
    """Positions of ``units`` cut into date sets: consecutive parts, each unit one run (``d d m m y y y y``: one
    set of digit boxes), a unit seen again starts the next set. Sets with fewer than two units are dropped."""
    sets: list[list[int]] = []
    cur: list[int] = []
    for i, u in enumerate(units):
        if not u or (cur and u != units[cur[-1]] and u in {units[j] for j in cur}):
            if len({units[j] for j in cur}) >= 2:
                sets.append(cur)
            cur = []
        if u:
            cur.append(i)
    if len({units[j] for j in cur}) >= 2:
        sets.append(cur)
    return sets


def _unit_values(units: Sequence[str], values: Sequence[str]) -> dict[str, str] | None:
    """Per unit, its boxes' compact values joined, blank units left out; None when a filled part is not all
    digits (a date part reading ``X``: no date to compare)."""
    got: dict[str, str] = {}
    for u, v in zip(units, values, strict=True):
        if v and not _isdigits(v):
            return None
        if v:
            got[u] = got.get(u, "") + v
    return got


def _same_part(unit: str, a: str, b: str) -> bool:
    """Two digit strings name the same day, month or year: ``3`` = ``03``; a year ``26`` = ``2026``."""
    if unit != "y":
        return int(a) == int(b)
    if len(a) > len(b):
        a, b = b, a
    return a == b or (len(a) == 2 and len(b) == 4 and b.endswith(a))


def _valid_date(order: str, groups: Sequence[str]) -> bool:
    """Whether ``groups`` read in ``order`` (one unit per group) give a day 1-31 and a month 1-12."""
    if len(order) != len(groups):
        return False
    parts = dict(zip(order, (int(g) for g in groups), strict=True))
    return 1 <= parts.get("d", 1) <= 31 and 1 <= parts.get("m", 1) <= 12


def _date_match(parts: dict[str, str], groups: Sequence[str], printed: str) -> bool:
    """Whether the digit groups of a date written in one field (``groups``, in writing order) are the day /
    month / year ``parts`` written in separate fields. Blank parts are left out of both. The form's
    ``printed`` order ("dmy", "mdy", "ymd") always counts; another common order counts only when the groups
    read in the printed order are no date (13/08 printed month first), so a swapped day and month is no match."""
    if not parts:
        return not groups
    for order in (printed, *[o for o in DATE_ORDERS if o != printed]):
        seq = [u for u in order if u in parts]
        if len(seq) != len(groups) or not all(_same_part(u, parts[u], g) for u, g in zip(seq, groups, strict=True)):
            continue
        if order == printed or not _valid_date("".join(u for u in printed if u in parts), groups):
            return True
    return False


def _printed_order(units: Sequence[str], hint: str = "") -> str:
    """The order a date's parts are printed in: a caption's hint ("dmy" / "mdy"), else the order of ``units``."""
    if hint:
        return hint
    seen = "".join(dict.fromkeys(units))
    return seen + "".join(u for u in "dmy" if u not in seen)


def _part_lines(out: Out) -> list[list[tuple[int, str, str]]]:
    """Day / month / year sets the output writes one part per line (``- **dd**: 12`` / ``- **mm**: 03`` /
    ``- **yyyy**: 1990``), as (cell, unit, compact value) per line, value "" when blank."""
    lines: list[tuple[int, str, str]] = []
    for ci, c in enumerate(out.cells):
        if c.table >= 0 or c.last < c.first:
            continue
        m = _FIELD_LINE.match(c.text) if ":" in c.text else None
        if m is None:
            m = re.fullmatch(r"\*{0,2}(?P<key>Day|Month|Year|D D|M M|Y Y Y Y)\*{0,2}\s+(?P<val>\d{1,4})", c.text)
        key = word_keys(m.group("key")) if m else []
        if m is None or not key or any(k not in DATE_UNITS for k in key):
            continue
        unit = DATE_UNITS[key[-1]]  # a printed hint before the part's name: ``dd-mm-jjjj (dag-maand-jaar). dd``
        keys = word_keys(m.group("val"))
        lines.append((ci, unit, "" if _is_blank(keys) else "".join(keys)))
    sets: list[list[tuple[int, str, str]]] = []
    run: list[tuple[int, str, str]] = []
    for line in lines:
        if run and _next_cell(out, run[-1][0]) != line[0]:
            sets += [[run[i] for i in s] for s in _unit_runs([u for _, u, _ in run])]
            run = []
        run.append(line)
    sets += [[run[i] for i in s] for s in _unit_runs([u for _, u, _ in run])]
    return sets


def _digit_groups(keys: Sequence[str]) -> list[str] | None:
    """The numbers of a reading that holds a date and nothing else (blank words, part names and format hints may
    surround it), else None."""
    if any(not _isdigits(k) and k not in BLANK_WORDS and k not in HINT_WORDS and k not in DATE_UNITS for k in keys):
        return None
    return [k for k in keys if _isdigits(k)]


def _masked_date_fields(items: Sequence[Item], out: Out, occ: Sequence[Occ | None], charged: set[int]) -> set[int]:
    """Match sibling rules such as “Date (month/day/year) — month”, “Date — day”, “Date — year”.

    The printed mask and the entire answer must share one cell. Each part's
    assigned caption must point into that mask, even when two dates agree.
    """
    ok: set[int] = set()
    for x in sorted(charged):
        if " — " not in items[x].label:
            continue
        unit = items[x].label.rsplit(" — ", 1)[1]
        if not (u := _date_unit(unit)):
            continue
        marker = occ[x]
        if marker is None:
            continue
        cell = out.tcell[marker.end]
        keys = _cell_keys(out, cell)
        if len(keys) <= 6 or not all(_isdigits(k) for k in keys[-3:]):
            continue
        order = "".join(DATE_UNITS.get(k, "") for k in keys[-6:-3])
        if order not in DATE_ORDERS:
            continue
        pos = order.index(u)
        start = x - pos
        if start < 0 or start + 3 > len(items) or marker.end != out.cells[cell].last - 5 + pos:
            continue
        group = items[start : start + 3]
        if any(it.kind != "text" or it.table >= 0 or it.ctx != items[x].ctx for it in group):
            continue
        labels = [it.label.rpartition(" — ") for it in group]
        if [_date_unit(part) for _, _, part in labels] != list(order) or labels[1][0] != labels[2][0]:
            continue
        owner, _, local = labels[1][0].rpartition(" — ")
        if word_keys(local) != keys[:-6] or word_keys(labels[0][0]) != word_keys(owner) + keys[:-3]:
            continue
        if owner and not any(
            _cell_keys(out, c)[: len(word_keys(owner))] == word_keys(owner) for c in range(max(0, cell - 2), cell)
        ):
            continue
        value = items[x].value or ""
        if max(len(value), len(keys[pos - 3])) <= 4 and _isdigits(value) and _same_part(u, value, keys[pos - 3]):
            ok.add(x)
    return ok


def _split_dates(
    ref: Reference,
    out: Out,
    occ: list[Occ | None],
    stop: list[bool],
    readings: dict[int, list[Reading]],
    charged: set[int],
    orders: list[str],
    bound_dates: set[int],
) -> tuple[set[int], set[int]]:
    """Dates the reference and the output write in different shapes: one field (``Date of birth: 12/03/1990``)
    on one side, day / month / year part fields on the other. Either shape is a correct transcription.

    * Reference parts (consecutive text fields captioned ``DD`` / ``MM`` / ``YYYY``, ``Day`` / ``Month`` /
      ``Year``, ``jour`` / ``mois`` / ``année``, ``日`` / ``月`` / ``年``, ...), output one field: a part's own
      reading, or the reading of the caption just before the parts, holding the parts' digits.
    * Reference one field holding a date, output part lines right under its caption.
    * Reference date caption over unlabelled boxes (``Item.parts``), output part lines right under it: the
      boxes are not scored, the lines are only kept out of the extra fields.

    Digits compare per part (``3`` = ``03``, a two-digit year = its four-digit form) in the form's printed order,
    or another common order when the printed one reads as no date (see ``_date_match``). Blank parts are left
    out; an all-blank date matches a blank field. Returns (reference items now read correctly, output part
    lines that are no extra fields). A mismatch changes nothing."""
    items = ref.items
    ok = _masked_date_fields(items, out, occ, charged)
    lines: set[int] = set()
    line_sets = {s[0][0]: s for s in _part_lines(out)}

    def lines_after(o: Occ | None) -> list[tuple[int, str, str]]:
        return line_sets.get(_next_cell(out, out.tcell[o.end]), []) if o is not None else []

    def blank_date_slot(rd: Reading, keys: list[str]) -> bool:
        if _digit_groups(keys) == []:
            return True
        if rd.weak:
            return len(keys) != 1 or keys[0] not in MONTHS
        # A note may follow the date mask inside one table cell. Require
        # the footnote mark and the full note as printed on the page.
        if len(keys) < 2 or not rd.toks or not ref.page_text:
            return False
        first = rd.toks[0]
        cell = out.cells[out.tcell[first]]
        prefix = cell.text[: out.toks[first].start]
        return (
            cell.table >= 0
            and first > cell.first
            and out.toks[first - 1].key in DATE_UNITS
            and prefix.rstrip().endswith("(*)")
            and "(*) " + rd.text.strip() in ref.page_text
        )

    units = [_date_unit(it.label) if it.kind == "text" and it.table < 0 else "" for it in items]
    for group in _unit_runs(units):
        # A conflicting explicit date cannot be rescued by one matching copy.
        if not charged & set(group) or bound_dates.intersection(group):
            continue
        parts = _unit_values([units[x] for x in group], ["".join(word_keys(items[x].value or "")) for x in group])
        if parts is None:
            continue
        head = group[0] - 1
        ho = occ[head] if head >= 0 and items[head].kind == "anchor" else None
        cands = [rd for x in group for rd in readings.get(x, [])]
        cands += read_slot(out, ho, stop) if ho is not None else []
        candidate_keys = [[out.toks[t].key for t in rd.toks if not out.toks[t].box] for rd in cands]
        if not parts:
            # A month can be written in words. Only blank readings or printed
            # date units may occupy a part. Adjacent prose can be a weak
            # continuation, but digits there still contradict a blank date.
            if (
                ho is not None
                and not any(items[x].location for x in group)
                and not any(_isdigits(k) for ks in candidate_keys for k in ks)
                and all(blank_date_slot(rd, ks) for rd, ks in zip(cands, candidate_keys, strict=True))
            ):
                ok.update(group)
            continue
        printed = _printed_order([units[x] for x in group], _label_order(items[head].label) if ho else "")
        n_own = sum(len(readings.get(x, [])) for x in group)
        # the part captions written as one caption (``Date Mois Année: 97``) read one field; apart, a part's slot
        # counts only when it holds two or more numbers (one number there is the parts' own shape)
        part_cells = [out.tcell[o.start] for x in group if (o := occ[x]) is not None]
        one_caption = len(part_cells) == len(group) and len(set(part_cells)) == 1
        for i, ks in enumerate(candidate_keys):
            g = _digit_groups(ks)
            if g is not None and (i >= n_own or len(g) >= 2 or one_caption) and _date_match(parts, g, printed):
                ok.update(group)
                break
    for x, it in enumerate(items):
        if x in bound_dates or it.table >= 0 or units[x] or (it.kind != "text" and not it.parts):
            continue
        found = lines_after(occ[x])
        if not found:
            continue
        got = [v for _, _, v in found]
        if it.kind == "anchor":
            if [v for v in got if v] == [v for v in it.parts if v]:
                lines.update(c for c, _, _ in found)
            continue
        keys = word_keys(it.value or "")
        if any(not _isdigits(k) for k in keys) or len(keys) > 3:
            continue
        line_units = [u for _, u, _ in found]
        parts = _unit_values(line_units, got)
        caption = occ[x]
        if (
            parts is not None
            and "".join(line_units) in DATE_ORDERS
            and len(keys) == 1
            and caption is not None
            and caption.end == out.cells[out.tcell[caption.end]].last
        ):
            # Compact dates preserve the printed order. A rule covering
            # just the leading DD boxes requires that explicit unit label.
            if [len(v) for v in got] == [4 if u == "y" else 2 for u in line_units]:
                if keys[0] == "".join(got):
                    keys = got
                elif line_units[0] == "d" and keys[0] == got[0] and _cell_keys(out, found[0][0])[:2] == ["d", "d"]:
                    parts = {"d": got[0]}
                    found = found[:1]
        # In a Date / Month / Year block the first line can hold the day.
        # Two blank lines below it cannot erase its own entered value.
        if (
            not parts
            and "d" not in line_units
            and caption is not None
            and caption.end < out.cells[out.tcell[caption.end]].last
        ):
            continue
        if parts is not None and _date_match(parts, keys, _printed_order(line_units, orders[x])):
            lines.update(c for c, _, _ in found)
            if x in charged:
                ok.add(x)
    return ok, lines


def _printed_ids(it: Item, out: Out, o: Occ | None) -> set[str]:
    """The field's printed id, and a line number printed just before its caption (``**38** Amount …``)."""
    ids = {"".join(word_keys(it.pid))} if it.pid else set()
    if o is not None and o.start > 0 and out.tcell[o.start - 1] == out.tcell[o.start]:
        k = out.toks[o.start - 1].key
        if _LINE_NO.match(k):
            ids.add(k)
    if it.kind == "text" and _is_blank(word_keys(it.value or ""), it.value or ""):
        _, printed_id, _ = _caption_identity(it.label)
        if printed_id and not _isdigits(printed_id):
            ids.add(printed_id)
    ids.discard("")
    return ids


_SUB_LINE = re.compile(r"^(?:[0-9]{1,3}[a-z]|[a-z])$")


def _printed_words(ref: Reference) -> set[str]:
    """Words printed on the form as the reference records them: captions, anchors, sections and printed ids.
    Expected values are left out."""
    words: set[str] = set()
    for it in ref.items:
        words.update(word_keys(it.label))
        words.update(word_keys(it.ctx))
        words.update(word_keys(it.pid))
    return words


def _printed_reading(keys: Sequence[str], printed: set[str]) -> bool:
    """A blank field read as printed text: every word is printed on the form, a sub-line label (``2a``, ``b``)
    or printed cents (``0``, ``00``), and at least one word is not a bare number (a number alone may be an
    invented amount). ``Tax-exempt interest`` read as ``2a b``, ``Net refund`` read as ``This is your net
    refund. 53``."""
    return any(not _isdigits(k) for k in keys) and all(
        k in printed or _SUB_LINE.match(k) or not k.strip("0") for k in keys
    )


# words a form prints right after a blank box: connectors, units and worded hints ("[___] and/or", "per year",
# "(5 digits)"), and the role or field words of signature and amount lines ("By ____ Deputy", "____ Corporate Seal")
_DIGIT_LETTER = _rx(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)")


def _page_words(keys: Sequence[str]) -> frozenset[str]:
    """The words of the page's printed text, with box numbers printed against their caption (``415Calif.``)
    also read apart."""
    return frozenset(keys).union(p for k in keys for p in _DIGIT_LETTER.split(k) if p)


def _form_text_reading(keys: Sequence[str], page_words: frozenset[str], value_words: frozenset[str]) -> bool:
    """A reading made only of the page's printed form text: every word is on the page, none is a word of any
    expected value (a filled form prints its values too), and it holds a word, or is a number the form prints
    as a code. Needs the page text (``Reference.page_text``); without it nothing is form text.
    ``jeżeli kwota w poz. 185 jest równa 0`` read for an amount, ``42900`` (a line code) read for ``1,252.32``."""
    if not page_words or not keys:
        return False
    if any(k not in page_words or k in value_words for k in keys):
        return False
    return any(not _isdigits(k) for k in keys) or all(len(k) >= 3 for k in keys)


_FORM_TEXT_WORDS = frozenset(
    {"or", "and", "per", "plus", "of", "as", "a", "an", "the", "to", "by", "for", "at", "on"}
    | {"sq", "digits", "digit", "characters", "letters", "only", "week"}
    | {"signature", "seal", "corporate", "deputy", "deponent", "affiant", "witness", "clerk", "notary"}
    | {"taxpayer", "preparer", "spouse", "value", "amount", "total", "costs", "street", "marked"}
    | {"see", "go", "page", "clause", "item", "note", "section", "line", "part", "question"}
)
_ADDRESS = _rx(r"@|https?:|www\.|\.(?:com|org|net|gov|edu)\b", re.IGNORECASE)


def _contains(out: Out, keys: Sequence[str]) -> bool:
    """Whether the folded value occurs as consecutive output tokens (compact comparison)."""
    target = "".join(keys)
    if len(target) < 2:
        return False
    words = [t.key for t in out.toks if not t.box]
    for i in range(len(words)):
        acc = ""
        j = i
        while j < len(words) and len(acc) < len(target):
            acc += words[j]
            j += 1
        if acc == target:
            return True
    return False


def _rebind_table_captions(
    ref: Reference, out: Out, occ: list[Occ | None], tmaps: list[tuple[int, dict[int, int], dict[int, int], bool]]
) -> None:
    """Captions repeated inside form table cells (``EACH OCCURRENCE`` in every coverage row) are bound to their
    occurrences in reading order; when the table's rows were matched to other output rows, swap two such
    occurrences so each caption is read in the output cell of its own row."""
    items = ref.items

    def target(x: int) -> int:
        it = items[x]
        ot, colmap, rowmap, _ = tmaps[it.table]
        if ot < 0 or it.col not in colmap or it.row not in rowmap:
            return -1
        return _grid_cell(out, ot, rowmap[it.row], colmap[it.col])

    keys = {x: "".join(word_keys(it.label)) for x, it in enumerate(items) if it.table >= 0 and it.phrase}
    for x in sorted(keys):
        o = occ[x]
        tx = target(x)
        if o is None or tx < 0 or out.tcell[o.start] == tx:
            continue
        for y in sorted(keys):
            oy = occ[y]
            if y == x or oy is None or keys[y] != keys[x] or out.tcell[oy.start] != tx:
                continue
            ty = target(y)
            if ty < 0 or ty == out.tcell[o.start]:
                occ[x], occ[y] = Occ(x, oy.start, oy.end, oy.q), Occ(y, o.start, o.end, o.q)
                break


def _in_row_cells(out: Out, ref: Reference, x: int, keys: Sequence[str]) -> bool:
    """A value too short to search the whole page for (``7``, ``A``), found as a word of an output line that
    holds another value of its reference table row (a form table flattened to lines)."""
    target = "".join(keys)
    if not target or len(target) >= 2:
        return False
    it = ref.items[x]
    cells: set[int] = set()
    for z in ref.items:
        if z is it or z.table != it.table or z.row != it.row or z.kind != "text" or z.value is None:
            continue
        cells |= _cells_with(out, word_keys(z.value))
    return any(out.toks[t].key == target for c in cells for t in _cell_tokens(out, c))


def _cells_with(out: Out, keys: Sequence[str]) -> set[int]:
    """Output cells where the folded value starts (compact comparison, at least two characters)."""
    target = "".join(keys)
    found: set[int] = set()
    if len(target) < 2:
        return found
    idx = [j for j, t in enumerate(out.toks) if not t.box]
    for i in range(len(idx)):
        acc = ""
        j = i
        while j < len(idx) and len(acc) < len(target):
            acc += out.toks[idx[j]].key
            j += 1
        if acc == target:
            found.add(out.tcell[idx[i]])
    return found


def _instances(items: Sequence[Item]) -> dict[str, int]:
    """How many reference items a systematic event kind must hit."""
    filled = sum(1 for it in items if it.kind == "text" and it.value is not None)
    blank = sum(
        1 for it in items if it.kind in ("text", "sig") and (it.value is None if it.kind == "text" else not it.state)
    )
    checked = sum(1 for it in items if it.kind == "box" and it.state)
    unchecked = sum(1 for it in items if it.kind == "box" and not it.state)
    signed = sum(1 for it in items if it.kind == "sig" and it.state)
    return {
        "empty field omitted": blank,
        "value lost": filled,
        "field missing": filled,
        "value without its caption": filled,
        "value typo": filled,
        "extra text in value": filled,
        "value truncated": filled,
        "checked state lost": checked,
        "checked option missing": checked,
        "unchecked state lost": unchecked,
        "unchecked option omitted": unchecked,
        "signature lost": signed,
        "caption garbled": len([it for it in items if it.kind != "anchor"]),
    }


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _inline_control_labels(ref: Reference) -> dict[str, set[str]]:
    # Sparse or hierarchical rules need not name the adjacent field
    # verbatim. Keep each printed column with its left neighbour to
    # avoid using a conjunction or caption from an unrelated line.
    labels: dict[str, set[str]] = {}
    for it in ref.items:
        if it.kind != "anchor" and (keys := word_keys(it.label)):
            labels[" ".join(keys)] = {""}
    for line in ref.page_text.splitlines():
        columns = re.split(r"[ \t]{2,}", line.strip())
        for i in range(1, len(columns)):
            left = word_keys(columns[i - 1])
            right = columns[i]
            if i + 1 < len(columns) and re.fullmatch(r"\d+[.a-zA-Z]*", right):
                right += " " + columns[i + 1]
            if left and (keys := word_keys(right)):
                labels.setdefault(" ".join(keys), set()).add(" ".join(left))
    return labels


def _paired_outlines(ref: Reference, text: str) -> str:
    """Combine the printed outline and overlaid tick in a complete pair of options."""
    labels: dict[str, list[str]] = {}
    for it in ref.items:
        if it.kind == "box" and it.ctx:
            labels.setdefault(it.ctx, []).append(it.label.casefold())
    pairs = Counter(tuple(names) for names in labels.values() if len(names) == 2 and names[0] != names[1])
    words = word_keys(text)
    glyph = re.compile(r"[☐□◯○☒☑]")
    parts = re.split(r"(\n|\||<br[ \t]*/?>|</?t[hd]>)", text, flags=re.IGNORECASE)
    for i in range(0, len(parts), 2):
        line = _OUTLINE_TICK.sub(CHECKED, parts[i])
        fields = glyph.split(line)
        if len(fields) != 3 or fields[0].strip():
            continue
        captions = [v.strip().casefold() for v in fields[1:]]
        # An HTML boundary may fall between the last outline and its
        # caption. Move it only between two complete copies of the pair.
        split = not captions[1] and parts[i + 1 : i + 4] == ["</td>", "", "<td>"]
        if split:
            right = _OUTLINE_TICK.sub(CHECKED, parts[i + 4])
            if line == parts[i] and right == parts[i + 4]:
                continue
            name, *other = glyph.split(right)
            captions[1] = name.strip().casefold()
            if pairs[tuple(captions)] != 2 or [v.strip().casefold() for v in other] != captions:
                continue
            # A heading may wrap into the next column. Require both
            # heading starts, in order, in the preceding physical row.
            titles = [" " + " ".join(word_keys(ctx)[:4]) + " " for ctx, names in labels.items() if names == captions]
            rows = re.split(r"<tr\b[^<>]*>", "".join(parts[:i]), flags=re.IGNORECASE)
            if len(rows) < 3:
                continue
            prefix = " " + " ".join(word_keys(rows[-2])) + " "
            if any(prefix.count(title) != 1 for title in titles) or prefix.index(titles[0]) >= prefix.index(titles[1]):
                continue
        # A solitary outline and a separate tick may express a
        # contradiction. Check both labels and reject surplus copies.
        if tuple(captions) not in pairs or (not split and line == parts[i]):
            continue
        phrase = word_keys(" ".join(captions))
        if sum(words[j : j + len(phrase)] == phrase for j in range(len(words))) != pairs[tuple(captions)]:
            continue
        if split:
            line += " " + name.strip()
            parts[i + 4] = right[len(name) :]
        parts[i] = line
    return "".join(parts)


def score_forms(ref: Reference, output_markdown: str) -> FormsResult:
    """Score an output document's Markdown against its forms reference."""
    heads = [tuple("".join(word_keys(ref.items[a].label)) if a >= 0 else "" for a in t.captions) for t in ref.tables]
    shared = frozenset(h for h in heads if heads.count(h) > 1)
    lists: dict[tuple[str, int, int], dict[int, str]] = {}
    for it in ref.items:
        p = it.location
        if p and p.prefix and p.header and p.until and p.body_rows > 1 and p.body_row == 1:
            lists.setdefault((p.prefix, p.width, p.body_rows), {})[p.column] = "".join(word_keys(p.header))
    multiline = frozenset(
        (tuple(cols[i] for i in range(1, width + 1)), depth)
        for (_, width, depth), cols in lists.items()
        if cols.keys() == set(range(1, width + 1))
    )
    # A parenthesized circle copied from an option caption is a printed
    # hint. Leave actual answer glyphs to the usual conflict and ownership checks.
    if "○" in (output_markdown or ""):
        options = {
            it.label.rsplit(" ", 1)[-1][:-3]
            for it in ref.items
            if it.kind == "box" and it.label.endswith(("（○）", "(○)"))
        }
        if options:
            output_markdown = re.sub(
                r"(?<![一-鿿ぁ-ヿ])([一-鿿ぁ-ヿ]+)(?:（○）|\(○\))",
                lambda m: m[1] if m[1] in options else m[0],
                output_markdown,
            )
    if ("✓" in (output_markdown or "") or "✔" in (output_markdown or "")) and _OUTLINE_TICK.search(output_markdown):
        output_markdown = _paired_outlines(ref, output_markdown)
    # A printed field-end dot can follow a leading checkbox and its
    # option. Require the same literal separator on distinct text fields
    # and keep any additional checkbox for the conflict check.
    if "●:" in (output_markdown or ""):
        captions = {tuple(word_keys(it.label)) for it in ref.items if it.kind == "text"}
        dotted = {
            tuple(word_keys(line.rstrip()[:-2]))
            for line in output_markdown.splitlines()
            if line.rstrip().endswith("●:")
        }
        if len(captions & dotted) >= 3:
            options = {it.label.rsplit(": ", 1)[-1] for it in ref.items if it.kind == "box"}
            output_markdown = re.sub(
                r"(?m)^([ \t]*(?:- )?\[[xX ]\][ \t]+([\w-]+(?: [\w-]+){0,3})[ \t]+)●(?=[ \t]*(?:$|\[|[☐☑✓]))",
                lambda m: m[1] if m[2] in options else m[0],
                output_markdown,
            )
    inline_labels = _inline_control_labels(ref) if _TEXT_CONTROL.search(output_markdown or "") else None
    binary = []
    if (
        ref.source == "rules"
        and len(ref.items) >= 6
        and all(
            it.kind == "anchor" or (it.kind == "box" and it.ctx and it.label.lower() in {"yes", "no"})
            for it in ref.items
        )
    ):
        binary = [it.label for it in ref.items if it.kind == "anchor"]
    out = read_output(output_markdown, shared, frozenset(heads), multiline, inline_labels, binary)
    return score_reference(ref, out)


def forms_v2_applies(ref: Reference | None) -> bool:
    return ref is not None and any(it.kind != "anchor" for it in ref.items)


def forms_v2_metrics(ref: Reference, output_markdown: str) -> list[MetricValue]:
    """``forms_v2`` headline plus its lane diagnostics as metric values: ``filled``, ``empty``,
    ``checkboxes``, ``signatures``, ``ids`` (printed ids read back) and ``extra`` (fields on the form
    among the fields written), each omitted when the page has nothing of that kind."""
    res = score_forms(ref, output_markdown)
    metrics = [MetricValue(metric_name="forms_v2", value=res.score, metadata=res.metadata())]
    for lane, value in res.lanes.items():
        if value is not None:
            metrics.append(MetricValue(metric_name=f"forms_v2_{lane}", value=float(value)))
    return metrics


# ---------------------------------------------------------------------------
# Rendering a reference (oracle check)
# ---------------------------------------------------------------------------


def _md_escape(text: str) -> str:
    return " ".join(t for t in _WS_RUN.split(text) if t).replace("|", "\\|").replace("*", "\\*")


def render_reference(ref: Reference) -> str:
    """The reference written as a plain key-value page: the output a perfect parser could give."""
    items = ref.items
    lines: list[str] = []
    done_tables: set[int] = set()
    for it in items:
        if it.table >= 0:
            if it.table in done_tables:
                continue
            done_tables.add(it.table)
            lines.extend(_render_table(ref, it.table))
            continue
        label = _md_escape(it.label)
        pid = (it.pid + " ") if it.pid else ""
        if it.kind == "anchor":
            if it.role == "section":
                lines.append("")
                lines.append("## " + label)
            elif it.role == "group":
                lines.append("- **" + pid + label + "**")
            else:
                lines.append(label)
        elif it.kind == "box":
            lines.append(("  " if it.group >= 0 else "") + "- " + ("[x] " if it.state else "[ ] ") + pid + label)
        elif it.kind == "sig":
            lines.append("- **" + pid + label + "**: " + ("[signed]" if it.state else ""))
        else:
            lines.append("- **" + pid + label + "**: " + (_md_escape(it.value).replace("\n", " ") if it.value else ""))
    return _strip("\n".join(lines)) + "\n"


def _render_table(ref: Reference, tid: int) -> list[str]:
    rt = ref.tables[tid]
    items = ref.items
    cells: dict[tuple[int, int], list[str]] = {}
    for it in items:
        if it.table != tid or (it.kind == "anchor" and it.role not in ("rowhead", "static")):
            continue
        key = (it.row, it.col)
        # A cell that writes its own caption writes the printed id before it (``[ ] a Yes``), as
        # outside tables. A cell that inherits its caption from the row or column writes no id:
        # a bare id alone in a blank cell reads as a value.
        label = (it.pid + " " if it.pid else "") + _md_escape(it.label) if it.phrase else ""
        if it.kind == "anchor":
            cells.setdefault(key, []).append(_md_escape(it.label))
        elif it.kind == "box":
            cells.setdefault(key, []).append(("[x] " if it.state else "[ ] ") + label)
        elif it.kind == "sig":
            cells.setdefault(key, []).append("[signed]" if it.state else "")
        else:
            own = (label + ": ") if it.phrase else ""
            cells.setdefault(key, []).append(own + (_md_escape(it.value).replace("\n", " ") if it.value else ""))
    head = ["" if x < 0 else _md_escape(items[x].label) for x in rt.captions]
    ncols = max(rt.ncols, 1)
    head = head + [""] * (ncols - len(head))
    out = ["", "| " + " | ".join(head) + " |", "|" + "---|" * ncols]
    for r in range(rt.nrows):
        row = [_strip(" ".join(cells.get((r, c), []))) for c in range(ncols)]
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    return out
