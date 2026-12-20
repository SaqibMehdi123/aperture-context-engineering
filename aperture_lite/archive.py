"""aperture_lite.context_plane -- the Context Plane: drop-and-archive store.

Every span a curation operator removes from the window lands here, tagged
with the reason it was dropped and the step it was dropped at. Nothing is
ever silently destroyed: the round trip is drop -> archive -> retrieve, and
the retrieval half is what makes aggressive truncation safe.

Search is deliberately dependency-free lexical scoring (token overlap with
sublinear damping). It is deterministic, fast at agent scale (thousands of
spans), and needs no model and no embedding server. It cannot see that
"giving the money back" means "refund"; pass a `Retriever` (for example
`EmbeddingRetriever` with your own embed function) to add that on top.

Tokenization is multilingual: ASCII words minus stopwords, CJK character
bigrams (with the most common particles filtered), and whole-word tokens
for the world's other major scripts - accented Latin (Spanish, French,
German, Portuguese), Cyrillic, Greek, Hebrew, Arabic and Urdu, Devanagari
and the other Indic scripts, and more - so evidence in any of them is
searchable and re-admittable just like English evidence.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from array import array
from dataclasses import dataclass, field
from datetime import datetime, timezone
from operator import mul
from typing import Any, Callable, NamedTuple, Protocol, Sequence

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

# -- folding: one spelling for matching --------------------------------------
# Accents, Arabic vowel marks and tatweel, Devanagari nukta, direction marks.
_FOLD_STRIP_RE = re.compile(
    "[\u0300-\u036f\u0610-\u061a\u0640\u064b-\u065f\u0670\u093c\u200d-\u200f]"
)
_FOLD_LETTERS = str.maketrans({
    "\u064a": "\u06cc", "\u0649": "\u06cc",  # Arabic yeh, alef maksura -> Persian yeh
    "\u0643": "\u06a9",                      # Arabic kaf -> Persian kaf
    "\u066b": ".", "\u066c": ",",            # Arabic decimal and thousands separators
    "\u200c": " ",                           # zero-width non-joiner
})
# Symbols that NFKD would spell out in letters or digits (sup. 2, 1/2, No., kg).
# Next to a number they would change it, so they become spaces.
_FOLD_SYMBOL_RE = re.compile(
    "[\u00aa\u00b2\u00b3\u00b9\u00ba\u00bc-\u00be\u2070-\u209f\u2100-\u218f\u2460-\u24ff\u3200-\u33ff]"
)
_NON_ASCII_DIGIT_RE = re.compile(r"[^\D0-9]")


def fold(text: str, merge_heh: bool = True) -> str:
    """`text` with one spelling per word, for matching only: lower case, no
    accents or vowel marks, Arabic letter variants merged, all digits 0-9.

    People type the same word differently ("\u0643\u062a\u0627\u0628" or
    "\u06a9\u062a\u0627\u0628", "\u06f4\u06f5" or "45", "boveda" for "b\u00f3veda").
    Both sides of every comparison are folded; stored and sent text never is.

    `merge_heh=False` keeps the Urdu heh apart from the Arabic and Persian
    one, for callers that must tell those languages apart."""
    if text.isascii():
        return text.lower()
    # a fullwidth comma separates items; NFKD would make "100\uff0c200" one number
    text = _FOLD_SYMBOL_RE.sub(" ", text.replace("\uff0c", "\u3001"))
    text = unicodedata.normalize("NFKD", text)
    text = _FOLD_STRIP_RE.sub("", text.translate(_FOLD_LETTERS))
    if merge_heh:
        text = text.replace("\u06c1", "\u0647")
    text = _NON_ASCII_DIGIT_RE.sub(lambda m: str(unicodedata.digit(m.group(0))), text)
    # recompose what was not stripped, so Hangul and kana stay whole
    return unicodedata.normalize("NFC", text).casefold()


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
            # "de/la" are left to the idf ranking)
            "más también él sí qué sólo ya aún",
            # Arabic (the word for "on": see _ARABIC_ON_RE)
            "في من إلى عن أن هذا هذه ذلك التي الذي مع قد بعد كل بين لكن هو هي ما لا إن إذا كما عند غير حتى منذ ثم أي هناك",
            # Hindi (Devanagari)
            "का की के को है हैं और यह वह पर से ने भी कि जो तो ही एक में था थी थे क्या",
            # Urdu
            "کا کی کو ہے ہیں اور یہ وہ پر سے نے بھی کہ جو تو ہی ایک میں تھا تھی تھے کیا",
        )
    ).split()
)


_MULTILINGUAL_STOPWORDS = frozenset(fold(w) for w in _MULTILINGUAL_STOPWORDS)
# Folded, the Arabic word for "on" is spelled like the name Ali, so it is
# dropped before folding and the name stays searchable.
_ARABIC_ON_RE = re.compile(r"\b\u0639\u0644\u0649\b")


_SPAN_ID_RE = re.compile(r"s(\d{5,})")


def _part_order(part_id: str) -> list[Any]:
    return [int(x) if x.isdigit() else x for x in part_id.split("-")]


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


# Word characters for script runs: Unicode letters (L*), combining marks
# (M* - Devanagari matras, Arabic harakat) and digits (N*). Everything
# else - the Arabic question mark "؟", comma "،", full stop "۔", the
# Devanagari danda "।", CJK punctuation - splits the run. Block ranges
# above INCLUDE those punctuation characters, so without this split a
# question like "ما هو رمز الدخول إلى عيادة؟" produces the token
# "عيادة؟" which never matches the fact token "عيادة" - exactly the
# class of silent multilingual recall bug this engine exists to prevent.
_WORDCHAR_CACHE: dict[str, bool] = {}


def _is_word_char(ch: str) -> bool:
    keep = _WORDCHAR_CACHE.get(ch)
    if keep is None:
        keep = unicodedata.category(ch)[0] in ("L", "M", "N")
        _WORDCHAR_CACHE[ch] = keep
    return keep


def _script_words(text: str) -> list[str]:
    """Script-block runs split on non-word characters (punctuation,
    symbols, separators). ASCII-only runs are skipped: _TOKEN_RE owns them."""
    out: list[str] = []
    for run in _SCRIPT_WORD_RE.findall(text):
        if run.isascii():
            continue
        buf: list[str] = []
        for ch in run:
            if _is_word_char(ch):
                buf.append(ch)
            elif buf:
                out.append("".join(buf))
                buf = []
        if buf:
            out.append("".join(buf))
    return out


def tokenize(text: str) -> set[str]:
    """Folded (see `fold`) ASCII word tokens minus stopwords, CJK bigrams,
    and non-CJK script words (Arabic, Devanagari, Cyrillic, ...) minus
    multilingual stopwords - with script punctuation (؟ ، ۔ । and friends)
    stripped from token edges and interiors."""
    if not text:
        return set()
    folded = fold(_ARABIC_ON_RE.sub(" ", text))
    tokens = set(_TOKEN_RE.findall(folded)) - _STOPWORDS
    if text.isascii():
        return tokens
    # folding turns "qu\u00e9" into "que"; plain English text keeps "solo"
    return (tokens | set(_script_words(folded))) - _MULTILINGUAL_STOPWORDS | _cjk_tokens(folded)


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
        # cached: search re-tokenizes constantly and the archive can hold
        # thousands of rows; frozen dataclasses keep a __dict__ for this
        ts = self.__dict__.get("_tokset")
        if ts is None:
            ts = tokenize(self.content)
            object.__setattr__(self, "_tokset", ts)
        return ts


class Match(NamedTuple):
    """One retriever hit. `passage` is the part of `row.content` that matched;
    when only an excerpt fits the budget, it is cut around the passage."""

    score: float
    row: ArchivedSpan
    passage: str = ""


class Retriever(Protocol):
    """A second way to search the archive, next to the keyword search.

    `search` gets every archived row of the session on each call, so there is
    no index to restore after a checkpoint. Return only rows you are confident
    in, best first: the curator puts them back in front of the model."""

    def search(self, query: str, rows: Sequence[ArchivedSpan], k: int) -> list[Match]: ...


_PASSAGE_END_RE = re.compile(r"\n|(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\u061f\u06d4\u0964])|\Z")


class EmbeddingRetriever:
    """Finds archived text by meaning, using your embedding function.

        def embed(texts: list[str]) -> list[list[float]]: ...
        Curator(retriever=EmbeddingRetriever(embed))

    `embed` must be synchronous and return one vector per text. Rows are split
    at lines and sentences, short ones joined up to `passage_chars`; a longer
    passage costs fewer embeddings but hides a fact among its neighbours. Each
    passage is embedded once, at the first search after it was archived.

    `min_similarity` (cosine) depends on the model: too low brings back
    unrelated text, too high finds nothing. The default suits
    all-MiniLM-L6-v2; `bench/paraphrase_recall.py` measures another model."""

    def __init__(
        self,
        embed: Callable[[list[str]], Sequence[Sequence[float]]],
        min_similarity: float = 0.3,
        passage_chars: int = 30,
        batch_size: int = 64,
    ) -> None:
        self.embed = embed
        self.min_similarity = min_similarity
        self.passage_chars = passage_chars
        self.batch_size = batch_size
        self._vectors: dict[str, array] = {}  # passage digest -> unit vector

    def _passages(self, text: str) -> list[str]:
        """Pieces of `text`, verbatim and in order."""
        out: list[str] = []
        start, longest = 0, self.passage_chars * 8
        for m in _PASSAGE_END_RE.finditer(text):
            while m.end() - start > longest:  # one very long line
                cut = text.rfind(" ", start + 1, start + longest)
                cut = cut if cut > 0 else start + longest
                out.append(text[start:cut].strip())
                start = cut
            if m.end() - start >= self.passage_chars or m.end() == len(text):
                out.append(text[start:m.end()].strip())
                start = m.end()
        return [p for p in out if p]

    def _embed(self, texts: list[str]) -> list[array]:
        out: list[array] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors = [[float(x) for x in v] for v in self.embed(batch)]
            if len(vectors) != len(batch):
                raise ValueError(f"embed returned {len(vectors)} vectors for {len(batch)} texts")
            for v in vectors:
                norm = math.sqrt(sum(map(mul, v, v))) or 1.0
                out.append(array("f", [x / norm for x in v]))
        return out

    def search(self, query: str, rows: Sequence[ArchivedSpan], k: int) -> list[Match]:
        passages = [(row, p, hashlib.sha256(p.encode("utf-8", "replace")).hexdigest())
                    for row in rows for p in self._passages(row.content)]
        if not passages:
            return []
        new = {d: p for _, p, d in passages if d not in self._vectors}
        self._vectors.update(zip(new, self._embed(list(new.values()))))
        q = self._embed([query[-2000:]])[0]  # models limit their input; a question ends a paste
        best: dict[str, Match] = {}  # one per distinct content
        for row, p, d in passages:
            score = sum(map(mul, q, self._vectors[d]))
            if score >= self.min_similarity and (row.content not in best or score > best[row.content].score):
                best[row.content] = Match(score, row, p)
        return sorted(best.values(), key=lambda m: (-m.score, m.row.span_id))[:k]


class SpanArchive:
    """Append-only archive with lexical search (the context plane's store).

    Search uses an incrementally maintained inverted index (token ->
    posting list) plus per-session document frequencies, so a search costs
    work proportional to the query's postings, not to a full re-tokenizing
    scan of every archived span. Same scoring formula as before: sum over
    shared tokens of idf(token) = ln(1 + n/df)."""

    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever
        self.retriever_error = ""  # why the last retriever call failed
        self._spans: dict[str, list[ArchivedSpan]] = {}
        self._keys: set[tuple[str, str, str]] = set()  # (session, span_id, reason)
        self._df: dict[str, dict[str, int]] = {}        # session -> token -> doc freq
        self._postings: dict[str, dict[str, list[int]]] = {}  # session -> token -> row idx

    def __len__(self) -> int:
        return sum(len(v) for v in self._spans.values())

    def rows(self, session_id: str) -> list[ArchivedSpan]:
        """All archived rows for a session, oldest first."""
        return list(self._spans.get(session_id, []))

    def get(self, session_id: str, span_id: str) -> ArchivedSpan | None:
        """Exact recall by archive id (v0.11). A span can be archived more
        than once (masked, elided, then dropped); the fullest copy wins."""
        hits = [r for r in self._spans.get(session_id, []) if r.span_id == span_id]
        return max(hits, key=lambda r: len(r.content)) if hits else None

    def recall(self, session_id: str, span_id: str) -> list[ArchivedSpan]:
        """Everything needed to restore span `span_id` verbatim (v0.11).

        A provider-native message (Anthropic/Bedrock/Gemini/Responses) has
        its oversized strings masked at ingest; the full originals are
        archived under part ids `raw-<n>-...` / `gpart-<n>-...` /
        `gfr-<n>-...`, where <n> is the span's counter (span id s<n>). When
        such parts exist they ARE the full output - the span's own row only
        holds the masked view - so they are returned in part order.
        Otherwise the span's fullest archived copy is returned."""
        m = _SPAN_ID_RE.fullmatch(span_id)
        if m:
            n = int(m.group(1))
            prefixes = tuple(f"{p}-{n}-" for p in ("raw", "gpart", "gfr"))
            seen: dict[str, ArchivedSpan] = {}
            for r in self._spans.get(session_id, []):
                if r.span_id == f"raw-{n}" or r.span_id.startswith(prefixes):
                    best = seen.get(r.span_id)
                    if best is None or len(r.content) > len(best.content):
                        seen[r.span_id] = r
            if seen:
                return [seen[k] for k in sorted(seen, key=_part_order)]
        row = self.get(session_id, span_id)
        return [row] if row is not None else []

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
        rec = ArchivedSpan(
            span_id=span.span_id,
            session_id=session_id,
            span_class=span.span_class,
            content=span.content,
            reason=reason,
            dropped_at_step=step,
        )
        return self.restore(rec)

    def restore(self, rec: ArchivedSpan) -> ArchivedSpan:
        """Append an existing ArchivedSpan row AND index it (v0.9).

        Used by `put()` and by checkpoint restore (`Curator.from_state`).
        Rows restored by appending to the private lists directly were
        invisible to search - the inverted index and document frequencies
        were never rebuilt. Idempotent per (session, span_id, reason)."""
        key = (rec.session_id, rec.span_id, rec.reason)
        if key in self._keys:
            return next(
                r
                for r in self._spans.get(rec.session_id, [])
                if r.span_id == rec.span_id and r.reason == rec.reason
            )
        self._keys.add(key)
        rows = self._spans.setdefault(rec.session_id, [])
        idx = len(rows)
        rows.append(rec)
        df = self._df.setdefault(rec.session_id, {})
        postings = self._postings.setdefault(rec.session_id, {})
        for t in rec.tokens:
            df[t] = df.get(t, 0) + 1
            postings.setdefault(t, []).append(idx)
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
        """Archived spans relevant to `query`, best first: the keyword ranking,
        merged with the retriever's when there is one."""
        k = top_k if self.retriever is None else max(top_k, 10)
        ranked = [r for _, r in self.search_scored(session_id, query, k, span_class, min_score)]
        similar = [m.row for m in self.similar(session_id, query, k, span_class)]
        if similar:
            # reciprocal rank fusion; on a tie the keyword match comes first
            score: dict[ArchivedSpan, float] = {}
            for ranking in (ranked, similar):
                for i, r in enumerate(ranking):
                    score[r] = score.get(r, 0.0) + 1.0 / (60 + i)
            ranked = sorted(score, key=lambda r: -score[r])
        return ranked[:top_k]

    def similar(
        self, session_id: str, query: str, top_k: int = 3, span_class: str | None = None
    ) -> list[Match]:
        """What the retriever finds ([] without one). A retriever that fails
        costs its matches, never the call: see `retriever_error`."""
        self.retriever_error = ""
        rows = [r for r in self.rows(session_id) if span_class is None or r.span_class == span_class]
        if self.retriever is None or not rows or not query.strip():
            return []
        try:
            return [Match(*m) for m in self.retriever.search(query, rows, top_k)][:top_k]
        except Exception as exc:  # noqa: BLE001 - user code and network calls
            self.retriever_error = f"{type(exc).__name__}: {exc}"
            return []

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
        (i.e. at least one meaningful shared token), best first. Uses the
        inverted index: work is proportional to the query's postings."""
        rows = self._spans.get(session_id, [])
        if not rows:
            return []
        q = tokenize(query)
        if not q:
            return []

        df = self._df.get(session_id, {})
        postings = self._postings.get(session_id, {})
        n = max(1, len(rows))

        # accumulate scores per row via the query's posting lists
        score_by_idx: dict[int, float] = {}
        for t in q:
            idf = math.log(1.0 + n / max(1, df.get(t, 1)))
            if idf <= 0.0:
                continue
            for idx in postings.get(t, ()):  # rows containing t
                score_by_idx[idx] = score_by_idx.get(idx, 0.0) + idf

        scored = [
            (score, rows[idx])
            for idx, score in score_by_idx.items()
            if score >= min_score and (span_class is None or rows[idx].span_class == span_class)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1].span_id))
        return scored[:top_k]
