"""Keep well-known two-word place names in one piece.

The tagger labels word by word, so it can end an entity in the middle of a name:
``በአዲስ/LOC  አበባ ከዓለም ባንክ ተወካዮች/ORG``. No entity border can fall inside
አዲስ አበባ, so such a border is moved to the edge of the name. Nothing else is
touched: a name that lies inside one entity (የአዲስ አበባ ከተማ አስተዳደር/ORG), or
that the model did not mark at all, keeps the model's decision.
"""

from __future__ import annotations

from pathlib import Path

from .morphology import DEFAULT_ANALYZER, PREFIXES
from .normalize import normalize_chars


def _load() -> set[tuple[str, str]]:
    path = Path(__file__).parent / "resources" / "place_names.txt"
    lines = (x.split("#")[0].split() for x in path.read_text(encoding="utf-8").splitlines())
    return {tuple(normalize_chars(w) for w in x) for x in lines if x}


PLACES = _load()
_LAST = {b for _, b in PLACES}


def _is_place(first: str, second: str) -> bool:
    if not any(second.startswith(b) for b in _LAST):
        return False
    second = second if second in _LAST else DEFAULT_ANALYZER.strip_suffix(second)[0]
    return any((first[len(p):], second) in PLACES for p in ["", *PREFIXES] if first.startswith(p))


def repair_places(tokens: list[str], labels: list[str]) -> list[str]:
    """Return BIO ``labels`` in which no entity starts or ends inside a known place."""
    out = list(labels)
    for i in range(len(tokens) - 1):
        a, b = out[i], out[i + 1]
        whole = b.startswith("I-") and a[2:] == b[2:]
        if whole or a == b == "O" or not _is_place(tokens[i], tokens[i + 1]):
            continue
        if a.startswith("I-"):          # the name ends a longer entity: complete it
            typ = a[2:]
            out[i + 1] = "I-" + typ
        else:
            # A next word with its own clitic starts a new phrase (አዲስ አበባ ከዓለም ባንክ …);
            # without one it belongs to the name (አዲስ አበባ ዩኒቨርሲቲ).
            follows = i + 2 < len(tokens) and out[i + 2].startswith("I-") and b != "O"
            joined = follows and not DEFAULT_ANALYZER.strip_prefix(tokens[i + 2])[0]
            typ = out[i + 2][2:] if joined else "LOC"
            out[i], out[i + 1] = "B-" + typ, "I-" + typ
        if i + 2 < len(tokens) and out[i + 2].startswith("I-") and b != "O":
            cont = out[i + 2][2:]
            if cont != typ or DEFAULT_ANALYZER.strip_prefix(tokens[i + 2])[0]:
                out[i + 2] = "B-" + cont
    return out
