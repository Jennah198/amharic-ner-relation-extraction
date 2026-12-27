"""Amharic text normalization and cleaning.

``normalize`` runs one ordered table of regex steps (``_STEPS``).
``normalize_with_offsets`` runs the *same* table while remembering which raw
characters each output character came from, so results can be highlighted in the
text the user actually typed.
"""

from __future__ import annotations

import html
import re
import unicodedata

# ---------------------------------------------------------------------------
# 1. Homophone normalization tables
# ---------------------------------------------------------------------------
# Each Fidel family has 7 (sometimes 8) vowel orders laid out contiguously in
# Unicode. We map an entire family onto a canonical family order by order.
# Canonical choice follows common Amharic IR practice:
#   ሐ, ኀ  -> ሀ      (h)
#   ሠ      -> ሰ      (s)
#   ዐ      -> አ      (glottal)
#   ፀ      -> ጸ      (ts')
_FAMILY_MAP = {
    "ሐ": "ሀ",
    "ኀ": "ሀ",
    "ሠ": "ሰ",
    "ዐ": "አ",
    "ፀ": "ጸ",
}

_CHAR_MAP: dict[str, str] = {}
for src, dst in _FAMILY_MAP.items():
    s, d = ord(src), ord(dst)
    for order in range(7):  # orders 1..7 (ä, u, i, a, e, ə, o)
        _CHAR_MAP[chr(s + order)] = chr(d + order)

# Fourth-order (-a) of the h and glottal families is pronounced the same as the
# first order, writers use them interchangeably: ሃ == ሀ, ኣ == አ.
_CHAR_MAP.update(
    {
        "ሃ": "ሀ",
        "ሓ": "ሀ",
        "ኃ": "ሀ",
        "ኣ": "አ",
        "ዓ": "አ",
    }
)

# Rare / archaic labialized spellings -> their common modern forms
_CHAR_MAP.update(
    {
        "ቍ": "ቁ",
        "ኵ": "ኩ",
        "ጕ": "ጉ",
        "ዃ": "ኳ",
    }
)

# Two-character sequences that writers use instead of a labialized letter.
# e.g. "ሉዋ" -> "ሏ", "ቱዋ" -> "ቷ". Applied with regex on the 2nd-order + ዋ.
_LABIAL_BASES = "ለመረሰሸቀበተቸነኘከዘዠደጀገጠጨጰፈ"


def _build_labial_map() -> dict[str, str]:
    m = {}
    for base in _LABIAL_BASES:
        b = ord(base)
        second = chr(b + 1)  # -u order
        labial = chr(b + 7)  # -wa order (8th slot in the block)
        if unicodedata.name(labial, "").endswith("WA"):
            m[second + "ዋ"] = labial
    return m


_LABIAL_MAP = _build_labial_map()
_LABIAL_RE = re.compile("|".join(map(re.escape, _LABIAL_MAP))) if _LABIAL_MAP else None

# Ethiopic numerals are not positional: ፲፪ is 10+2 and ፳፻፲፯ is 20*100+10+7, so a
# whole run has to be converted at once.
_ETH_VALUES = {chr(0x1369 + i): i + 1 for i in range(9)}
_ETH_VALUES.update({chr(0x1372 + i): (i + 1) * 10 for i in range(9)})
ETH_NUMBER_RE = re.compile(r"[፩-፼]+")


def ethiopic_to_int(run: str) -> int:
    """Value of a run of Ethiopic numerals (፳፻፲፯ -> 2017)."""
    total = hundreds = units = 0
    for ch in run:
        if ch == "፻":
            hundreds += (units or 1) * 100
            units = 0
        elif ch == "፼":
            total = (total + hundreds + units or 1) * 10000
            hundreds = units = 0
        else:
            units += _ETH_VALUES[ch]
    return total + hundreds + units

# Punctuation normalization
_PUNCT_MAP = {
    "፡፡": "።",  # two word-separators typed instead of full stop
    "::": "።",
    "፡": " ",  # traditional word separator -> space
    "፥": "፣",  # colon-like comma variant
    "“": '"',
    "”": '"',
    "„": '"',
    "«": '"',
    "»": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
}

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟꬀-꬯]")
LATIN_WORD_RE = re.compile(
    r"(?<![A-Za-z])[A-Za-z][A-Za-z'\-]*(?![A-Za-z])"
)  # no \b: Fidel letters are \w too
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Bounded repeats: the former \S+@\S+\.\S+ took seconds on long text without spaces.
EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63})+"
)
MENTION_RE = re.compile(r"(?<!\w)[@#][\wሀ-፿]+")
HTML_TAG_RE = re.compile(r"</?[A-Za-z!][^<>]*>")
EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\U00002700-\U000027bf\U0001f900-\U0001f9ff"
    "\U00002600-\U000026ff️‍]+"
)
MULTISPACE_RE = re.compile(r"[ \t ​]+")
REPEAT_PUNCT_RE = re.compile(r"([።፣፤!?.,])\1+")
SENT_SPLIT_RE = re.compile(r"(?<=[።!?፧])\s+|\n+")


def _sub_chars(text: str) -> str:
    return "".join(_CHAR_MAP.get(ch, ch) for ch in text)


def normalize_chars(text: str) -> str:
    """Character-level homophone + labial + numeral normalization.

    Never inserts or deletes whitespace, so it is safe on a single
    pre-tokenized, BIO-labelled token.
    """
    text = unicodedata.normalize("NFC", text)
    if _LABIAL_RE is not None:
        text = _LABIAL_RE.sub(lambda m: _LABIAL_MAP[m.group(0)], text)
    text = ETH_NUMBER_RE.sub(lambda m: str(ethiopic_to_int(m.group(0))), text)
    return _sub_chars(text)


def normalize_token(token: str) -> str:
    """Normalize a single token from a labelled dataset (never returns '')."""
    out = normalize_chars(token)
    for k, v in (("፡፡", "።"), ("::", "።")):
        out = out.replace(k, v)
    return out or token


def _drop_control(m: re.Match) -> str:
    return "" if unicodedata.category(m.group(0))[0] == "C" else m.group(0)


# (pattern, replacement) in order. Both normalize() and normalize_with_offsets()
# use this table, so the two can never disagree.
_CLEAN_STEPS = [
    (re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});?"),
     lambda m: html.unescape(m.group(0))),
    (HTML_TAG_RE, " "),
    (URL_RE, " "),
    (EMAIL_RE, " "),
    (MENTION_RE, " "),
    (EMOJI_RE, " "),
    (re.compile(r"[^ \n\tሀ-፿A-Za-z0-9]"), _drop_control),
]
_CHAR_STEPS = [
    # base letter + combining marks -> composed form
    (re.compile(r"[^\W\d_][\u0300-\u036f]+"),
     lambda m: unicodedata.normalize("NFC", m.group(0))),
    *([(_LABIAL_RE, lambda m: _LABIAL_MAP[m.group(0)])] if _LABIAL_RE else []),
    (ETH_NUMBER_RE, lambda m: str(ethiopic_to_int(m.group(0)))),
    (re.compile("[" + "".join(_CHAR_MAP) + "]"), lambda m: _CHAR_MAP[m.group(0)]),
]
_SPACE_STEPS = [
    (MULTISPACE_RE, " "),
    (re.compile(r" ?\n ?"), "\n"),
    (re.compile(r"\n+"), "\n"),
]
_PUNCT_STEPS = [
    (re.compile("|".join(map(re.escape, _PUNCT_MAP))), lambda m: _PUNCT_MAP[m.group(0)]),
    (REPEAT_PUNCT_RE, lambda m: m.group(1)),
    # Space around Ethiopic punctuation so a whitespace tokenizer separates it.
    # A line break after it is kept: it is a sentence boundary.
    (re.compile(r" ?([።፣፤፦፧])"), lambda m: f" {m.group(1)} "),
]
_STEPS = _CLEAN_STEPS + _CHAR_STEPS + _SPACE_STEPS + _PUNCT_STEPS + _SPACE_STEPS


def _run(text: str, steps) -> str:
    for rx, repl in steps:
        text = rx.sub(repl, text)
    return text


def clean_text(text: str) -> str:
    """Strip markup and social-media noise from scraped text."""
    return _run(text, _CLEAN_STEPS)


def ethiopic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(bool(ETHIOPIC_RE.match(c)) for c in letters) / len(letters)


def handle_code_switching(text: str, mode: str = "keep") -> str:
    """Policy for Latin-script words inside Amharic text.

    keep : leave them (names like "WHO", "IMF" are often entities!)
    tag  : wrap as <lat>word</lat> for downstream inspection
    drop : remove Latin words entirely
    """
    if mode == "keep":
        return text
    if mode == "tag":
        return LATIN_WORD_RE.sub(lambda m: f"<lat>{m.group(0)}</lat>", text)
    if mode == "drop":
        return LATIN_WORD_RE.sub(" ", text)
    raise ValueError(f"unknown code-switch mode: {mode}")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def normalize(text: str, code_switch: str = "keep") -> str:
    """Full normalization used for raw corpora *and* at inference time."""
    text = _run(text, _STEPS)
    if code_switch != "keep":
        text = _run(handle_code_switching(text, code_switch), _SPACE_STEPS)
    return text.strip()


def normalize_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """``normalize(text)`` plus, for every output character, the ``(start, end)``
    range of raw characters it came from."""
    spans = [(i, i + 1) for i in range(len(text))]
    for rx, repl in _STEPS:
        out, out_spans, pos = [], [], 0
        for m in rx.finditer(text):
            a, b = m.span()
            new = repl(m) if callable(repl) else repl
            if new == m.group(0):
                continue
            out.append(text[pos:a])
            out_spans += spans[pos:a]
            whole = (spans[a][0], spans[b - 1][1])
            for ch in new:
                k = m.group(0).find(ch)
                out_spans.append(spans[a + k] if k >= 0 else whole)
            out.append(new)
            pos = b
        if pos:
            out.append(text[pos:])
            out_spans += spans[pos:]
            text, spans = "".join(out), out_spans
    lead = len(text) - len(text.lstrip())
    text = text.strip()
    return text, spans[lead : lead + len(text)]


def is_good_sentence(sent: str, min_tokens: int = 4, min_ethiopic: float = 0.6) -> bool:
    """Corpus filter: long enough and predominantly Amharic script."""
    return len(sent.split()) >= min_tokens and ethiopic_ratio(sent) >= min_ethiopic
