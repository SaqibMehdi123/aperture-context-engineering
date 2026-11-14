"""aperture_lite.context_plane -- the Context Plane: drop-and-archive store.

Every span a curation operator removes from the window lands here, tagged
with the reason it was dropped and the step it was dropped at. Nothing is
ever silently destroyed: the round trip is drop -> archive -> retrieve, and
the retrieval half is what makes aggressive truncation safe.

Search is deliberately dependency-free lexical scoring (token overlap with
sublinear damping). It is deterministic, fast at agent scale (thousands of
spans), and needs no model and no embedding server. Swap in a vector index
behind the same interface when a deployment needs semantic recall.

Tokenization is multilingual: ASCII words minus stopwords, CJK character
bigrams (with the most common particles filtered), and whole-word tokens
for the world's other major scripts - accented Latin (Spanish, French,
German, Portuguese), Cyrillic, Greek, Hebrew, Arabic and Urdu, Devanagari
and the other Indic scripts, and more - so evidence in any of them is
searchable and re-admittable just like English evidence.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")

# Script word runs for search + re-admission. ASCII letters are included
# in the class so accented-Latin words ("bóveda", "café") stay whole -
# without them the run would fragment at the first ASCII letter. Pure-ASCII
# runs are filtered out below (already handled by _TOKEN_RE). Matched in
# explicit script BLOCKS rather than with \w because Python's \w does not
# match combining marks - a Devanagari word like "तिजोरी" would fragment
# into useless single characters (त ज र). Block ranges keep such words
# whole, matras included.
_SCRIPT_WORD_RE = re.compile(
    "[a-zA-Z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02AF"  # Latin incl. accents
    "\u0370-\u05FF"                               # Greek, Cyrillic, Armenian, Hebrew
    "\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"     # Arabic script (incl. Urdu letters)
    "\u0900-\u109F"                               # Devanagari .. Myanmar (marks incl.)
    "\u1200-\u137F\u1780-\u17FF\u1E00-\u1EFF"    # Ethiopic, Khmer, Vietnamese Latin
    "\u2D30-\u2D7F\u2DE0-\u2DFF"                  # Tifinagh, Cyrillic ext-A
    "]+"
)

# Words that carry no evidence value; stripped before scoring.
_STOPWORDS = frozenset(
    """a an and are as at be but by can do for from has have how i in is it
    its me my not of on or our please so that the their them they this to was
    we what when where which who why will with you your doest now next check
    any all one two about into over under again then once here there when
   """.split()
)

# Ultra-common CJK particles/suffixes: useless as single-character match
# signals (they appear in nearly every sentence), so single occurrences are
# filtered. Bigrams that CONTAIN them are kept - "代码" (code) matters even
# though "码" alone does not.
_CJK_STOPCHARS = frozenset("的一是不了在人有我他她它这那中也大来上个和地就去说要看会着时呢吧啊吗么之于以及所被把")

# Ultra-common function words of the other newly covered languages
# (NON-ASCII entries only, so English/ASCII tokenization is untouched -
# same role as _STOPWORDS above). They appear in nearly every sentence
# and carry no evidence value for search or re-admission.
_MULTILINGUAL_STOPWORDS = frozenset(
    " ".join(
        (
            # Spanish (accented function words only; ASCII ones like
            # "de/la/que" are left to the idf ranking)
            "más también él sí qué sólo ya aún",
            # Arabic
            "في من على إلى عن أن هذا هذه ذلك التي الذي مع قد بعد كل بين لكن هو هي ما لا إن إذا كما عند غير حتى منذ ثم أي هناك",
            # Hindi (Devanagari)
            "का की के को है हैं और यह वह पर से ने भी कि जो तो ही एक में था थी थे क्या",
            # Urdu
            "کا کی کو ہے ہیں اور یہ وہ پر سے نے بھی کہ جو تو ہی ایک میں تھا تھی تھے کیا",
        )
    ).split()
)


def _cjk_tokens(text: str) -> set[str]:
    """CJK character bigrams (plus singles minus stop-chars).

    Bigrams are built within contiguous CJK runs only, so adjacent words
    separated by spaces or punctuation do not create fake bigrams. Bigrams
    carry the lexical signal for Chinese/Japanese/Korean: single characters
    are too generic ("的" is in every sentence), but adjacent pairs like
    保险 / 险库 / 代码 are discriminative enough for idf ranking and the
    re-admission overlap check."""
    out: set[str] = set()
    for run in _CJK_RUN_RE.finditer(text):
        chars = run.group(0)
        for i, ch in enumerate(chars):
            if ch not in _CJK_STOPCHARS:
                out.add(ch)
            if i + 1 < len(chars):
                out.add(ch + chars[i + 1])
    return out


def tokenize(text: str) -> set[str]:
    """Lowercase ASCII word tokens minus stopwords, CJK bigrams, and
    non-CJK script words (Arabic, Devanagari, Cyrillic, accented Latin,
    ...) minus multilingual stopwords."""
    if not text:
        return set()
    ascii_tokens = {t.lower() for t in _TOKEN_RE.findall(text)} - _STOPWORDS
    script_tokens = {
        t.lower()
        for t in _SCRIPT_WORD_RE.findall(text)
        if not t.isascii()                     # ASCII runs: _TOKEN_RE's job
        and any(ch.isalpha() for ch in t)      # drop bare punctuation runs (؟ ، ۔)
    } - _MULTILINGUAL_STOPWORDS
    return ascii_tokens | script_tokens | _cjk_tokens(text)


def has_cjk(text: str) -> bool:
    """True when the text contains any CJK character (script detection)."""
    return bool(_CJK_RE.search(text or ""))


@dataclass(frozen=True)
class ArchivedSpan:
    """A span that left the window but remains retrievable."""

    span_id: str
    session_id: str
    span_class: str
    content: str
    reason: str
    dropped_at_step: int
    archived_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def tokens(self) -> set[str]:
        return tokenize(self.content)


class SpanArchive:
    """Append-only archive with lexical search (the context plane's store)."""

    def __init__(self) -> None:
        self._spans: dict[str, list[ArchivedSpan]] = {}
        self._keys: set[tuple[str, str, str]] = set()  # (session, span_id, reason)

    def __len__(self) -> int:
        return sum(len(v) for v in self._spans.values())

    def put(self, session_id: str, span, reason: str, step: int) -> ArchivedSpan:
        """Archive one dropped span (idempotent per span_id + reason).

        A span that is dropped, re-admitted, and dropped again must not
        duplicate its archive row - sticky evidence and re-admission loops
        would otherwise inflate the archive and skew search ranking."""
        key = (session_id, span.span_id, reason)
        if key in self._keys:
            return next(
                r
                for r in self._spans.get(session_id, [])
                if r.span_id == span.span_id and r.reason == reason
            )
        self._keys.add(key)
        rec = ArchivedSpan(
            span_id=span.span_id,
            session_id=session_id,
            span_class=span.span_class,
            content=span.content,
            reason=reason,
            dropped_at_step=step,
        )
        self._spans.setdefault(session_id, []).append(rec)
        return rec

    def recent(self, session_id: str, k: int = 10) -> list[ArchivedSpan]:
        """The k most recently archived spans for one session."""
        return list(self._spans.get(session_id, []))[-k:]

    def sessions(self) -> list[str]:
        return sorted(self._spans.keys())

    def search(
        self,
        session_id: str,
        query: str,
        top_k: int = 3,
        span_class: str | None = None,
        min_score: float = 1.0,
    ) -> list[ArchivedSpan]:
        """Rank archived spans by lexical relevance to `query` (best first)."""
        return [r for _, r in self.search_scored(session_id, query, top_k, span_class, min_score)]

    def search_scored(
        self,
        session_id: str,
        query: str,
        top_k: int = 3,
        span_class: str | None = None,
        min_score: float = 1.0,
    ) -> list[tuple[float, ArchivedSpan]]:
        """Like search(), but returns (score, span) pairs.

        Score = sum over shared tokens of idf(token) (rare shared words count
        more). Returns at most `top_k` spans scoring at least `min_score`
        (i.e. at least one meaningful shared token), best first."""
        rows = self._spans.get(session_id, [])
        if not rows:
            return []
        q = tokenize(query)
        if not q:
            return []

        # document frequency per token across this session's archive
        df: dict[str, int] = {}
        for r in rows:
            for t in r.tokens:
                df[t] = df.get(t, 0) + 1
        n = max(1, len(rows))

        scored: list[tuple[float, ArchivedSpan]] = []
        for r in rows:
            if span_class is not None and r.span_class != span_class:
                continue
            score = 0.0
            for t in q & r.tokens:
                score += math.log(1.0 + n / max(1, df.get(t, 1)))
            if score >= min_score:
                scored.append((score, r))
        scored.sort(key=lambda pair: (-pair[0], pair[1].span_id))
        return scored[:top_k]
