"""A title-only model-code baseline for catalogs with manufacturer identifiers."""

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata


SPECIFICATION = re.compile(
    r"(?:\d+(?:hz|ms|inch|in|mm|cm|cd|w|p|i|gb|bit|khz|nit|pcs|watts?|ratio|h|m|d|pt|port|ips|led|lcd)"
    r"|\d+x\d+[a-z]?|[a-z]+\d+(?:hz|ms))"
)


@dataclass(frozen=True)
class CodeProfile:
    dominant: str | None
    tokens: frozenset[str]


def model_codes(records):
    """Most frequent eligible model token in the catalog, first title position on ties."""
    tokens = {}
    for row in records:
        title = unicodedata.normalize("NFKC", row.get("title") or "").casefold()
        tokens[row["id"]] = [
            t
            for t in re.findall(r"[a-z0-9]+", title)
            if len(t) >= 4
            and sum(c.isdigit() for c in t) >= 2
            and any(c.isalpha() for c in t)
            and not SPECIFICATION.fullmatch(t)
        ]
    frequency = Counter(t for terms in tokens.values() for t in set(terms))
    return {
        i: CodeProfile(
            max(words, key=frequency.__getitem__, default=None), frozenset(words)
        )
        for i, words in tokens.items()
    }


def code_evidence(codes, key):
    a, b = (codes[i] for i in key)
    agree = int(bool(a.dominant) and a.dominant == b.dominant)
    conflict = int(bool(a.dominant and b.dominant) and a.dominant != b.dominant)
    alternative = int(bool(conflict) and not a.tokens.isdisjoint(b.tokens))
    return agree, conflict, alternative


def lexical_scores(records, keys):
    codes = model_codes(records)
    return {k: float(code_evidence(codes, k)[0]) for k in keys}
