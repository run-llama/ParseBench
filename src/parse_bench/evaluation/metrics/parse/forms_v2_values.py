"""Compare an owned response with its own field and distinguish entries from printed text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from .forms_v2_inputs import (
    _BLANK,
    _CURRENCY,
    DATE_UNITS,
    MONTHS,
    Item,
    Occ,
    Out,
    Reading,
    Reference,
    _digits,
    _isdigits,
    _rx,
    _signed_span,
    _strip,
    tokenize,
    word_keys,
)
from .forms_v2_score import SEV_ORDER

PROSE_WORDS = 4  # a blank field read as this many words without digits: printed text (minor)
TYPO_EDITS = 0.15  # text values within this share of edits (at least one) are a typo
TRUNC_RATIO = 0.5  # a value read as its first whole words, at least this share of its characters, is truncated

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

# a value replaced by an "unreadable" marker: the parser abstains (a lost value), it does not misread
ILLEGIBLE_WORDS = {"illegible", "unreadable", "unclear", "indecipherable", "handwritten", "handwriting"}
ILLEGIBLE_FILLER = {"text", "value", "entry", "field", "word", "words"}

DATE_FILLER = {"de", "of", "the", "le", "du", "del"}

_TEMPLATE_YEAR = _rx(r"[ \t*/]*(?:19|20)[0-9]{2}[ \t*]*")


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
        digit_boxes = bool(
            re.fullmatch(r"[+−(\-]?\s*\d(?:[ \t]+\d){2,}(?:[ \t]*[.,•·][ \t]*0[ \t]*0)?\)?", text.replace(_BLANK, " "))
        )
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
        if _amount(line) is not None and compare_value(line, keys, frozenset(), raw).cls != "ok":
            return True
    return False


def _prefix_key(text: str) -> str:
    """A printed instruction may use typeset apostrophes around a quoted phrase."""
    return "".join(text.replace(_BLANK, " ").split()).casefold().replace("‘", "'").replace("’", "'")


def compare_value(
    expected: str | None,
    keys: Sequence[str],
    others: frozenset[str],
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
    expected: str | None, keys: Sequence[str], others: frozenset[str], got: str = "", order: str = ""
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
    if ae is not None and ag is not None and (_CURRENCY.match(got.lstrip()) or not _isdigits(_strip(expected or ""))):
        # A currency sign disambiguates a numeric answer from an ID.
        # Compare the amount before dropping punctuation from the tokens.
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
    if len(cr) >= 2 and cr in others:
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


def _code_caption_fragment(items: list[Item], x: int, out: Out, rd: Reading) -> bool:
    """Distinguish a corrupted printed caption from an entered code."""
    if not rd.toks or out.tcell[rd.toks[0]] != out.tcell[rd.toks[-1]]:
        return False
    cell = out.token_cell(rd.toks[0])
    if cell.marks:
        return False
    keys = word_keys(rd.text.replace("\u00ad", ""))
    if not keys or not keys[0].isalpha() or len(keys[0]) < 3:
        return False
    current = items[x].label_words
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


_SUB_LINE = re.compile(r"^(?:[0-9]{1,3}[a-z]|[a-z])$")


def _printed_words(ref: Reference) -> set[str]:
    """Words printed on the form as the reference records them: captions, anchors, sections and printed ids.
    Expected values are left out."""
    words: set[str] = set()
    for it in ref.items:
        words.update(it.label_words)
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


def _signature(expected: bool | None, present: bool) -> Verdict:
    if bool(expected) == present:
        return Verdict("ok", "")
    return Verdict("critical", "signature invented") if present else Verdict("major", "signature lost")


# Whole units can have two fixed cents on the form, sometimes
# printed with the caption. Other punctuation can carry a sign.
_BOXED_INTEGER = _rx(
    r"[\s*:)]*(?:[$€£¥]\s*(?:[.,·•]\s*00[*\s]+)?)?(?:\[_{2,}\]\s*)*"
    r"([0-9]+)(?:[ \t]*[.,·•][ \t]*00)?(?=\**(?:\s*$|\s+\w))"
)


class _ValueChecks:
    """Compare one candidate with its own field, after the reader has established ownership."""

    def __init__(self, ref: Reference, out: Out, owned: set[int]) -> None:
        self.ref, self.out, self.owned = ref, out, owned
        words = [word_keys(it.value) for it in ref.items if it.kind == "text" and it.value]
        self.values = frozenset(v for v in map("".join, words) if len(v) >= 2)
        self.value_words = frozenset(w for parts in words for w in parts)
        self.printed = _printed_words(ref)
        self.page_words = _page_words(ref.printed_words.split())
        self.orders = date_orders(ref.items)

    def _integer_reading(self, it: Item, o: Occ | None, rd: Reading, text: str, keys: list[str]) -> Verdict | None:
        """Only remove padding from the entire signed reading of a declared whole number."""
        out = self.out
        cell = out.token_cell(rd.toks[0])
        last = out.toks[rd.toks[-1]].end
        if out.token_cell(rd.toks[-1]) is not cell:
            return None
        # The generic text comparison allows punctuation as a printed frame.
        # A sign or percent changes a declared amount, even without padding.
        if (_amount(text) or "").startswith("-") or re.fullmatch(r"\s*[%−-]\**\s*", cell.text[last:]):
            return Verdict("critical", "wrong value")
        start = out.toks[o.end].end if o and out.token_cell(o.end) is cell else 0
        number = _BOXED_INTEGER.match(cell.text, start)
        if rd.before or not number or len(number[1]) > it.integer_boxes:
            return None
        digits = number[1].lstrip("0") or "0"
        if number.end() == last and digits == it.value:
            return Verdict("ok", "")
        # Keep the entire continuation in flattened rows. The normal
        # comparison distinguishes a following prompt from a second answer.
        if number.start(1) == out.toks[rd.toks[0]].start and keys and keys[0] == number[1] and digits != number[1]:
            return compare_value(it.value, [digits, *keys[1:]], self.values, text.replace(number[1], digits, 1))
        return None

    def compare(self, x: int, o: Occ | None, rd: Reading, keys: list[str], text: str) -> tuple[Verdict, Reading]:
        it = self.ref.items[x]
        if it.kind == "sig":
            present = (bool(keys) and not _is_blank(keys)) or any(self.out.toks[j].box == 1 for j in rd.toks)
            return _signature(it.state, present), rd

        if it.integer_boxes and it.value and it.value.isdecimal() and rd.toks:
            if integer := self._integer_reading(it, o, rd, text, keys):
                return integer, rd
        verdict = compare_value(
            it.value, keys, self.values, text if keys else "", rd.date_order or self.orders[x], it.printed_value_prefix
        )
        if verdict.cls == "ok" and it.value:
            # Words alone discard signs, newlines and mailbox punctuation.
            if "\n" in it.value and _multiline_conflict(it.value, text):
                return Verdict("critical", "wrong value"), rd
            if (it.location and it.location.unit == "@") or "@" in it.value:
                return self._mailbox(it, o, rd, text)
        if verdict.kind in ("invented value", "wrong value"):
            if _form_text_reading(keys, self.page_words, self.value_words):
                if verdict.kind == "wrong value":
                    return Verdict("major", "value lost"), rd
                return Verdict("minor", "printed text in a blank field"), rd
            if verdict.kind == "invented value" and self._printed_hint(x, rd, keys, text):
                return Verdict("minor", "printed text in a blank field"), rd
        return verdict, rd

    def _mailbox(self, it: Item, o: Occ | None, rd: Reading, text: str) -> tuple[Verdict, Reading]:
        out = self.out
        assert it.value
        address = _mail_key(text, it.label, self.ref.page_text)
        complete = re.fullmatch(r"[\w.+-]+@[\w.-]+", it.value) and (
            "@" in text or len({out.tcell[t] for t in rd.toks}) == 1
        )
        if ((it.location and it.location.unit == "@") or complete) and _mail_key(it.value) != address:
            return Verdict("critical", "wrong value"), rd
        # A second unlabelled mailbox immediately below a complete
        # inline answer is extra content in the same response.
        if (
            "@" in it.value
            and "@" in text
            and o
            and rd.toks
            and out.tcell[o.end] == (ci := out.tcell[rd.toks[-1]])
            and out.cells[ci].table < 0
            and out.cells[ci].last == rd.toks[-1]
            and (nxt := out.next_line(ci)) == ci + 1
            and nxt not in self.owned
            and re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", extra := out.cells[nxt].text.strip())
            and extra not in self.ref.page_text
            and _mail_key(extra) != address
        ):
            return Verdict("minor", "extra text in value"), Reading(
                rd.toks + out.cells[nxt].word_tokens, text + " / " + extra
            )
        return Verdict("ok", ""), rd

    def _printed_hint(self, x: int, rd: Reading, keys: list[str], text: str) -> bool:
        """Distinguish printed labels, units and date masks from invented answers."""
        it = self.ref.items[x]
        if _printed_reading(keys, self.printed) or (
            it.location and it.location.code_entry and _code_caption_fragment(self.ref.items, x, self.out, rd)
        ):
            return True
        own = set(it.label_words)
        if all(k in own for k in keys):
            return True
        year = keys in (["19"], ["20"]) or (rd.after_blank and len(keys) == 1 and _TEMPLATE_YEAR.fullmatch(keys[0]))
        if year and any(k in DATE_UNITS or k == "date" for k in own):
            return True
        # After an explicit blank, a short printed hint can contain digits.
        # A number on its own or a new address remains an answer.
        return rd.after_blank and (
            len(keys) >= PROSE_WORDS
            or (
                0 < len(keys) <= 3
                and not _ADDRESS.search(text)
                and any(not _isdigits(k) for k in keys)
                and all(
                    _isdigits(k) or len(k) <= 2 or k in self.printed or k in HINT_WORDS or k in _FORM_TEXT_WORDS
                    for k in keys
                )
            )
        )
