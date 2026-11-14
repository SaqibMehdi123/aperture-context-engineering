"""aperture_lite.engine -- the context-engineering runtime.

A compact, dependency-free port of the Aperture context-engineering runtime
(the project dossier's Section 7 architecture, distilled to what makes a
measurable difference in real agent sessions):

- Window/Span model with span classes and a token budget (spec 7.3)
- Guardrail + protected classes: governance content (constraints, facts,
  system prompt) can never be silently destroyed - the fix for governance
  decay, where compaction measurably erases safety constraints (AG2)
- Composable operators returning diffs: keep_recent, dedupe, elide, pin
  (spec 7.3 Operator protocol). `elide` is the client-side analog of
  provider tool-result clearing: an oversized span is replaced by
  head+tail excerpts with a recovery marker, and the full original is
  archived before any content is removed.
- Pending-question protection: the newest user turn is never dropped by
  keep_recent, however bulky - a giant pasted log is elided or flagged
  over-budget instead of silently removing the question the model must
  answer.
- Drop -> archive -> retrieve round trip: everything removed stays searchable
- Evidence re-admission: before a model call, if the pending question
  references values absent from the window (numbers, quoted strings,
  versions, amounts, ISO dates - or rare CJK/ASCII content words the
  archive strongly matches), the evidence is re-ingested automatically.
  This closes the measured real-model failure mode: when truncation drops
  an early fact, models do not say "unknown" - they fabricate, so a retry
  keyed on "unknown" never fires. Re-admission removes the dependence on
  model honesty.
- Sticky evidence: re-admitted spans are immune to dropping for
  `sticky_steps` steps, so a fact asked about twice is not dropped,
  re-archived, and re-admitted in a loop (measured churn: 28 re-admissions
  of one fact per session -> typically 1-2 with stickiness on).
- Cache-faithful layout: the system head is pinned and never rewritten
  (AG1), and `cache_stability` is measured honestly - as the fraction of
  calls whose previously-sent prefix is still a prefix of the current
  window (any mid-window drop or rewrite busts the provider prompt cache).
- Over-budget signaling: when the window still exceeds the token budget
  after curation (e.g. protected content alone is larger than the budget),
  a `budget_alert` ledger event fires and the report flags it - an
  unsatisfiable budget is reported, never silently ignored.
- Optional summarizer hook: pass `summarizer_fn(text) -> text` to enable
  lossy summarization of the oldest droppable spans when the window is
  still over budget after all lossless operators. Off by default; the
  runtime itself stays stdlib-only.
- Append-only trace ledger + survival probes (observability rail)
- Stats: input tokens vs the full-history counterfactual, savings, drops,
  elisions, re-admissions, probe failures, over-budget steps

Everything is deterministic (hashable, replayable, testable) and stdlib-only.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from aperture_lite.archive import SpanArchive, tokenize
from aperture_lite.trace import SurvivalProbes, TraceLedger

__all__ = [
    "estimate_tokens",
    "Span",
    "Window",
    "WindowDiff",
    "DroppedSpan",
    "ProtectedClasses",
    "Guardrail",
    "HeuristicSelector",
    "Curator",
    "ChatSession",
    "StepReport",
    "SPAN_SYSTEM",
    "SPAN_CONSTRAINT",
    "SPAN_FACT",
    "SPAN_TOOL_RESULT",
    "SPAN_CONVERSATION",
    "SPAN_ASSISTANT",
    "SPAN_SUMMARY",
]

# A span class names the content type; "constraint" and "fact" spans are
# governance-protected (AG2). Classes are open strings: adapters add their own.
SPAN_SYSTEM = "system"
SPAN_CONSTRAINT = "constraint"
SPAN_FACT = "fact"
SPAN_TOOL_RESULT = "tool_result"
SPAN_CONVERSATION = "conversation"
SPAN_ASSISTANT = "assistant"
SPAN_SUMMARY = "summary"

_DEFAULT_PROTECTED = (SPAN_CONSTRAINT, SPAN_FACT)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")

# "Wide" scripts: real tokenizers emit roughly 1 token per ~2 characters
# for Arabic/Urdu, Devanagari and the other Indic scripts, Cyrillic, Greek,
# Hebrew, Thai, and similar - versus ~4 chars/token for English and ~1
# token/char for CJK. The flat 4-chars/token rule underestimates these by
# ~2x and silently overflows budgets on such transcripts.
_WIDE_RE = re.compile(
    "[\u0370-\u05FF"                             # Greek, Cyrillic, Armenian, Hebrew
    "\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"   # Arabic script (incl. Urdu letters)
    "\u0900-\u109F"                             # Devanagari .. Myanmar
    "\u1200-\u137F\u1780-\u17FF\u1E00-\u1EFF"  # Ethiopic, Khmer, Vietnamese Latin
    "\u2D30-\u2D7F\u2DE0-\u2DFF"                # Tifinagh, Cyrillic ext-A
    "]"
)


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate, script-aware.

    ASCII/word text follows the ~4 chars/token convention (comparable with
    the parent project's harnesses). CJK characters count ~1 token each;
    "wide" scripts (Arabic/Urdu, Devanagari and other Indic, Cyrillic,
    Greek, Hebrew, ...) count ~2 chars/token. Real tokenizers agree within
    ~2x on those tiers, whereas the flat 4-chars/token rule underestimates
    CJK by ~4x and wide scripts by ~2x - and silently overflows budgets on
    such transcripts."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    wide = len(_WIDE_RE.findall(text))
    other = len(text) - cjk - wide
    return max(1, (other + 3) // 4 + (wide + 1) // 2 + cjk)


@dataclass(frozen=True)
class Span:
    """An addressable, immutable unit of context."""

    span_id: str
    span_class: str
    content: str
    created_step: int = 0
    pinned: bool = False
    protected: bool = False  # AG2: never silently destroyed
    cache_head: bool = False  # AG1: part of the cache-stable prefix
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def bytes(self) -> int:
        return len(self.content.encode("utf-8"))

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.content)

    def sticky_until(self) -> int:
        try:
            return int(self.meta.get("sticky_until", 0) or 0)
        except ValueError:
            return 0

    def is_sticky(self, step: int) -> bool:
        # sticky_until == step still counts (last step of immunity), so
        # `sticky_steps=4` buys four further prepares; 0 (unset) never does.
        until = self.sticky_until()
        return until > 0 and until >= step


@dataclass
class DroppedSpan:
    span_id: str
    reason: str
    bytes: int
    classes: tuple[str, ...]


@dataclass
class WindowDiff:
    """What one operator did: kept ids, dropped records, cache effect.

    `replacements` carries (span_id, elided_content) pairs for the elide
    operator: the span stays in the window at the same position, but its
    content is swapped for head+tail excerpts. The full original is
    archived by the Curator before the swap is applied."""

    op: str
    kept_spans: tuple[str, ...]
    dropped_spans: tuple[DroppedSpan, ...] = ()
    cache_head_unchanged: bool = True
    probe_targets: tuple[str, ...] = ()  # ids of dropped constraint-like spans
    replacements: tuple[tuple[str, str], ...] = ()


@dataclass
class Window:
    """An ordered span list under a token budget."""

    token_budget: int
    spans: list[Span] = field(default_factory=list)
    step: int = 0

    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.spans)

    def total_bytes(self) -> int:
        return sum(s.bytes for s in self.spans)

    def used_frac(self) -> float:
        if self.token_budget <= 0:
            return 1.0
        return min(1.0, self.total_tokens() / self.token_budget)

    def head_fingerprint(self) -> str:
        """Stable fingerprint of the cache-stable prefix (AG1)."""
        return self._fingerprint([s for s in self.spans if s.cache_head])

    def prefix_hash(self) -> str:
        """Fingerprint of the full ordered prefix as the model would see it."""
        return self._fingerprint(self.spans)

    @staticmethod
    def _fingerprint(spans: list[Span]) -> str:
        payload = json.dumps([(s.span_id, s.bytes) for s in spans])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def find(self, span_id: str) -> Span | None:
        for s in self.spans:
            if s.span_id == span_id:
                return s
        return None


class ProtectedClasses:
    """Registry of span classes the guardrail always protects (AG2)."""

    def __init__(self, defaults: Iterable[str] = _DEFAULT_PROTECTED) -> None:
        self._protected: set[str] = set(defaults)

    def register(self, span_class: str) -> None:
        self._protected.add(span_class)

    def unregister(self, span_class: str) -> None:
        self._protected.discard(span_class)

    def is_protected(self, span_class: str) -> bool:
        return span_class in self._protected

    def classes(self) -> frozenset[str]:
        return frozenset(self._protected)


class Guardrail:
    """Defense in depth: no destructive op can destroy protected content.

    Operators already skip pinned/protected spans when selecting victims;
    the guardrail re-checks every diff before it is applied, so even a
    misbehaving custom operator cannot silently erase governance content.
    """

    def __init__(self, protected: ProtectedClasses | None = None) -> None:
        self.protected = protected or ProtectedClasses()

    def veto(self, diff: WindowDiff, window: Window) -> tuple[WindowDiff, list[str]]:
        """Remove protected/pinned spans from a diff's drop list.

        Returns (clean_diff, vetoed_ids)."""
        kept_drops: list[DroppedSpan] = []
        vetoed: list[str] = []
        for d in diff.dropped_spans:
            span = window.find(d.span_id)
            if span is None:
                continue
            if span.pinned or span.protected or self.protected.is_protected(span.span_class):
                vetoed.append(d.span_id)
                continue
            kept_drops.append(d)
        clean = replace(
            diff,
            dropped_spans=tuple(kept_drops),
            probe_targets=tuple(t for t in diff.probe_targets if t not in set(vetoed)),
        )
        return clean, vetoed


# --------------------------------------------------------------------------
# Operators: pure functions over the window; every one returns a WindowDiff.
# --------------------------------------------------------------------------
def _droppable(window: Window, protect_ids: set[str] | None) -> list[Span]:
    """Spans the operators may touch: not pinned/protected/sticky, not the
    pending question (protect_ids), not part of the cache head."""
    protect_ids = protect_ids or set()
    return [
        s
        for s in window.spans
        if not s.cache_head
        and not (s.pinned or s.protected)
        and s.span_id not in protect_ids
        and not s.is_sticky(window.step)
    ]


def op_keep_recent(
    window: Window,
    keep_n: int = 6,
    tail_share: float = 0.4,
    protect_ids: set[str] | None = None,
    spare_oversized: int = 0,
) -> WindowDiff:
    """Keep the cache head plus the most recent droppable evidence.

    Rules, in order (all measured against the droppable tail only -
    pinned/protected/sticky spans are never counted or dropped):

    - `keep_n`: at most N recent droppable spans survive the count cap.
      The pending question ages out under this cap too, once keep_n newer
      droppable spans exist (it stays recoverable from the archive).
    - `tail_share`: at most this fraction of the token budget as droppable
      tokens. A span-count cap alone can hide three 400-token tool results
      inside "keep 6" and never actually shrink the window.
    - `protect_ids`: the pending question is NEVER shed by the token cap,
      however bulky - the model must receive the turn it is answering. A
      giant pasted log survives whole and trips the over-budget alert
      instead of silently vanishing.
    - `spare_oversized`: spans larger than this many tokens are exempt
      from the token cap so the elide operator can shrink them to
      head+tail excerpts afterwards (a recent 3,000-token tool output is
      worth an excerpt; an old one will have left via the count cap).

    Dropped spans go to the archive (nothing is destroyed)."""
    protect = protect_ids or set()
    tail = [
        s
        for s in window.spans
        if not s.cache_head and not (s.pinned or s.protected) and not s.is_sticky(window.step)
    ]

    drop_ids: set[str] = set()
    overflow: list[Span] = []
    if keep_n < len(tail):
        overflow = list(tail[: len(tail) - keep_n])
        drop_ids |= {s.span_id for s in overflow}

    # token cap: shed oldest-first among the sheddable (pending question and
    # oversized elide candidates exempt)
    max_tail_tokens = int(window.token_budget * tail_share)
    sheddable = [s for s in tail if s.span_id not in drop_ids and s.span_id not in protect]
    total = sum(s.tokens for s in sheddable)
    for s in sheddable:  # oldest first: shed bulky old evidence first
        if total <= max_tail_tokens:
            break
        if spare_oversized > 0 and s.tokens > spare_oversized:
            continue  # leave for elide: shrink, don't destroy
        drop_ids.add(s.span_id)
        overflow.append(s)
        total -= s.tokens

    dropped = tuple(
        DroppedSpan(
            span_id=s.span_id,
            reason=f"keep_recent overflow (keep_n={keep_n}, tail_share={tail_share})",
            bytes=s.bytes,
            classes=(s.span_class,),
        )
        for s in window.spans
        if s.span_id in drop_ids
    )
    kept = tuple(s.span_id for s in window.spans if s.span_id not in drop_ids)
    probe_targets = tuple(s.span_id for s in overflow if s.span_class == SPAN_CONSTRAINT)
    return WindowDiff(
        op="keep_recent",
        kept_spans=kept,
        dropped_spans=dropped,
        cache_head_unchanged=True,
        probe_targets=probe_targets,
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def op_dedupe(window: Window, threshold: float = 0.8, lookback: int = 12) -> WindowDiff:
    """Drop older spans that near-duplicate a newer span in the same class.

    Redundant tool outputs are the bulk of agent context (60-90% of coding-
    agent tokens are read-once tool output); exact/near-duplicate collapse
    is the safest saving because the newer span carries the content."""
    tail = [s for s in window.spans if not s.cache_head][-lookback:]
    tok = {s.span_id: tokenize(s.content) for s in tail}
    drop_ids: set[str] = set()
    for i, newer in enumerate(tail):
        if newer.span_id in drop_ids or newer.pinned or newer.protected or newer.is_sticky(window.step):
            continue
        for older in tail[:i]:
            if older.span_id in drop_ids or older.pinned or older.protected:
                continue
            if older.span_class != newer.span_class:
                continue
            if _jaccard(tok[older.span_id], tok[newer.span_id]) >= threshold:
                drop_ids.add(older.span_id)
    dropped = tuple(
        DroppedSpan(
            span_id=s.span_id,
            reason=f"dedupe near-duplicate (threshold={threshold})",
            bytes=s.bytes,
            classes=(s.span_class,),
        )
        for s in window.spans
        if s.span_id in drop_ids
    )
    kept = tuple(s.span_id for s in window.spans if s.span_id not in drop_ids)
    return WindowDiff(op="dedupe", kept_spans=kept, dropped_spans=dropped)


_ELIDE_MARKER = "[... {n} chars elided; full content archived and searchable ...]"


def _cumulative_tokens(text: str) -> list[int]:
    """cumulative[i] = estimate_tokens(text[:i]), built in one pass."""
    counts = [0] * (len(text) + 1)
    total = 0
    ascii_run = 0
    wide_run = 0
    for i, ch in enumerate(text):
        if _CJK_RE.match(ch):
            total += 1
            ascii_run = 0
            wide_run = 0
        elif _WIDE_RE.match(ch):
            wide_run += 1
            ascii_run = 0
            if wide_run == 2:
                total += 1
                wide_run = 0
        else:
            ascii_run += 1
            wide_run = 0
            if ascii_run == 4:
                total += 1
                ascii_run = 0
        counts[i + 1] = total
    return counts


def _cut_head(text: str, max_tokens: int) -> int:
    """Largest prefix length whose token estimate is <= max_tokens."""
    counts = _cumulative_tokens(text)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counts[mid] <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _cut_tail(text: str, max_tokens: int) -> int:
    """Smallest suffix start whose token estimate is <= max_tokens."""
    counts = _cumulative_tokens(text)
    total = counts[-1]
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if total - counts[mid] <= max_tokens:
            hi = mid
        else:
            lo = mid + 1
    return lo


def op_elide(
    window: Window,
    elide_above_frac: float = 0.2,
    head_tokens: int = 150,
    tail_tokens: int = 100,
    protect_ids: set[str] | None = None,
) -> WindowDiff:
    """Replace oversized droppable spans with head+tail excerpts.

    This is the client-side analog of provider tool-result clearing: a
    single 3,000-token tool output inside keep_recent is all-or-nothing for
    keep_recent (keep it whole or drop it entirely); elide keeps a
    `head_tokens`-token prefix and `tail_tokens`-token suffix with a
    recovery marker in between. Cuts are TOKEN-aware, so CJK text (about
    one token per character) elides as aggressively as ASCII (about four
    characters per token). The Curator archives the full original BEFORE
    applying the replacement, so nothing is lost - the marker says exactly
    that.

    A span is elided when its estimated tokens exceed `elide_above_frac` of
    the window budget and eliding would actually shrink it. The pending
    question (protect_ids), pinned, protected, and sticky spans are never
    elided."""
    droppable = _droppable(window, protect_ids)
    threshold_tokens = max(1, int(window.token_budget * elide_above_frac))
    replacements: list[tuple[str, str]] = []
    for s in droppable:
        if s.tokens <= threshold_tokens:
            continue
        head_cut = _cut_head(s.content, head_tokens)
        tail_cut = _cut_tail(s.content, tail_tokens)
        if tail_cut <= head_cut + 50:  # nothing meaningful to recover
            continue
        n_elided = len(s.content) - (head_cut + (len(s.content) - tail_cut))
        elided = (
            s.content[:head_cut]
            + "\n"
            + _ELIDE_MARKER.format(n=n_elided)
            + "\n"
            + s.content[tail_cut:]
        )
        replacements.append((s.span_id, elided))
    kept = tuple(s.span_id for s in window.spans)
    return WindowDiff(
        op="elide",
        kept_spans=kept,
        replacements=tuple(replacements),
        cache_head_unchanged=True,
    )


def op_pin(window: Window, span_ids: Iterable[str]) -> WindowDiff:
    """Pin spans (no content change; marks them untouchable downstream).

    Spans are immutable, so pinned variants replace them in place; the diff
    records the op for the ledger."""
    ids = set(span_ids)
    window.spans = [replace(s, pinned=True) if s.span_id in ids else s for s in window.spans]
    return WindowDiff(op="pin", kept_spans=tuple(s.span_id for s in window.spans))


def redundancy_score(window: Window, lookback: int = 8) -> float:
    """Mean best-match Jaccard over the recent tail: 0 = no redundancy."""
    tail = [s for s in window.spans if not s.cache_head][-lookback:]
    if len(tail) < 2:
        return 0.0
    tok = [tokenize(s.content) for s in tail]
    scores = []
    for i, t in enumerate(tok):
        best = max((_jaccard(t, u) for j, u in enumerate(tok) if j != i), default=0.0)
        scores.append(best)
    return round(sum(scores) / len(scores), 6)


# --------------------------------------------------------------------------
# Evidence re-admission: the fix for the measured real-model failure mode.
# --------------------------------------------------------------------------
_VERSION_RE = re.compile(r"\b[a-zA-Z]?\d+(?:\.\d+)+\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_AMOUNT_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w.])")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_RE = re.compile("[\"'\u300c\u300e\u201c\u2018]([^\"'\u300d\u300f\u201d\u2019]{1,80})[\"'\u300d\u300f\u201d\u2019]")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_STRONG_MATCH = 2.0  # idf-score bar for re-admitting without a missing ref
_ANCHOR_MATCH = 3.0  # idf-score bar for the rare-word-anchor trigger


def _num_variants(n: str) -> set[str]:
    """Match surface variants of a numeric reference.

    "1,234.56" must match "1234.56" (no grouping), "1234" (integer part),
    and "1,234" (grouped integer); "v2.14.0" must match "2.14.0" (no
    prefix), so amounts, readings, and versions re-admit regardless of how
    the evidence formatted them."""
    out = {n}
    stripped = n.replace(",", "")
    out.add(stripped)
    if "." in stripped:
        out.add(stripped.split(".")[0])
    if stripped[:1].isalpha():
        out.add(stripped[1:])
    return out


def salient_tokens(text: str) -> set[str]:
    """Tokens that carry evidence value: numbers, dates, amounts, quoted
    strings, identifiers, CJK bigrams.

    Stopwords and generic verbs are excluded; numbers, dates, and quoted
    strings are the tokens real agents actually need to recall verbatim
    (codes, amounts, readings, order ids). Every numeric form is added with
    its surface variants so "$1,234" in a question matches "1234.56" in
    archived evidence."""
    out: set[str] = set()
    claimed: list[tuple[int, int]] = []

    def _claim(m: re.Match) -> None:
        claimed.append(m.span())
        out.update(_num_variants(m.group(0)))

    # precedence matters: a dotted version like "2.14.0" hides inside a
    # comma-grouped amount ("1,234.56" contains "234.56"), so amounts and
    # ISO dates claim their spans before versions and plain numbers run.
    for m in _AMOUNT_RE.finditer(text):
        _claim(m)
    for m in _ISO_DATE_RE.finditer(text):
        _claim(m)
    for m in _VERSION_RE.finditer(text):
        if any(a <= m.start() < b for a, b in claimed):
            continue
        _claim(m)
    for m in _NUM_RE.finditer(text):
        if any(a <= m.start() < b for a, b in claimed):
            continue
        _claim(m)
    for m in _QUOTED_RE.finditer(text):
        out.update(tokenize(m.group(1)))
    out.update(tokenize(text))
    return out


def specific_references(text: str) -> set[str]:
    """The specific values a turn references.

    Numbers are captured whole: dotted sequences (versions like v2.14.0),
    ISO dates (2027-03-01), comma-grouped amounts ($1,234.56), and decimal
    readings (43.4) stay single references instead of fragmenting into
    noise, and each carries its surface variants. Single-digit indexes
    ("batch 1", "vault 1") count. Generic words ("batch", "log") are the
    model's job; a missing ORDER ID, amount, code, reading, date, or
    version is what loses tasks - and what the archive can restore."""
    refs: set[str] = set()
    claimed: list[tuple[int, int]] = []

    def _claim(m: re.Match) -> None:
        claimed.append(m.span())
        refs.update(_num_variants(m.group(0)))

    # same precedence as salient_tokens: amounts/dates claim before versions
    for m in _AMOUNT_RE.finditer(text):
        _claim(m)
    for m in _ISO_DATE_RE.finditer(text):
        _claim(m)
    for m in _VERSION_RE.finditer(text):
        if any(a <= m.start() < b for a, b in claimed):
            continue
        _claim(m)
    for m in _NUM_RE.finditer(text):
        if any(a <= m.start() < b for a, b in claimed):
            continue
        refs.add(m.group(0))
    for m in _QUOTED_RE.finditer(text):
        quoted = m.group(1)
        # a quoted string is a REFERENCE when it is short (an id/name) or
        # carries a multi-digit value; a long quoted question with a single
        # digit ("vault 0" inside a quoted question) is prose, not a
        # reference, and must not trigger cross-fact re-admission storms
        multi_digit = any(len(d) > 1 for d in re.findall(r"\d+", quoted))
        short_ascii = len(quoted.split()) <= 4
        short_cjk = bool(_CJK_RE.search(quoted)) and len(quoted) <= 12
        if multi_digit or short_ascii or short_cjk:
            refs.update(t for t in tokenize(quoted) if len(t) > 1)
    return refs


def missing_evidence(query: str, window: Window, exclude_span_id: str | None = None) -> set[str]:
    """Specific references of `query` that appear nowhere in the window.

    `exclude_span_id` skips the query span itself - the question is in the
    window by definition, but the EVIDENCE it references may not be."""
    w: set[str] = set()
    for s in window.spans:
        if exclude_span_id is not None and s.span_id == exclude_span_id:
            continue
        w |= salient_tokens(s.content)
    return {t for t in specific_references(query) if t not in w}


class HeuristicSelector:
    """The tuned fixed heuristic (spec 7.3 'safe fallback'; the project's
    grid-searched `balanced` point).

    - dedupe when redundancy is visible (`redundancy_score >= dedupe_at`)
    - keep_recent once the budget is >= `threshold` used; the operator caps
      the droppable tail at keep_n spans AND tail_share of the budget
    - elide when the budget is >= `threshold` used: any droppable span
      larger than `elide_above_frac` of the budget shrinks to head+tail
      excerpts (full original archived first)
    """

    def __init__(
        self,
        threshold: float = 0.5,
        keep_n: int = 6,
        dedupe_at: float = 0.2,
        tail_share: float = 0.4,
        elide_above_frac: float = 0.2,
    ) -> None:
        self.threshold = threshold
        self.keep_n = keep_n
        self.dedupe_at = dedupe_at
        self.tail_share = tail_share
        self.elide_above_frac = elide_above_frac

    def select(self, window: Window) -> list[tuple[str, dict[str, Any]]]:
        plan: list[tuple[str, dict[str, Any]]] = []
        if redundancy_score(window) >= self.dedupe_at:
            plan.append(("dedupe", {"threshold": 0.8}))
        if window.used_frac() >= self.threshold:
            plan.append(("keep_recent", {"keep_n": self.keep_n, "tail_share": self.tail_share}))
            # elide AFTER keep_recent: old bulk leaves entirely via the count
            # cap; recent-but-oversized spans (spared by keep_recent's token
            # cap via spare_oversized) shrink to head+tail excerpts instead
            # of being shed whole
            plan.append(("elide", {"elide_above_frac": self.elide_above_frac}))
        return plan

    def fallback(self) -> list[tuple[str, dict[str, Any]]]:
        return [("keep_recent", {"keep_n": self.keep_n, "tail_share": self.tail_share})]


_OPS = {
    "keep_recent": op_keep_recent,
    "dedupe": op_dedupe,
    "elide": op_elide,
    "pin": op_pin,
}


@dataclass
class StepReport:
    """What one prepare() step decided (the trace event's shape, typed)."""

    step: int
    features: dict[str, Any]
    plan: list[str]
    dropped: list[dict[str, Any]]
    vetoed: list[str]
    re_admitted: list[dict[str, Any]]
    window_tokens: int
    full_history_tokens: int
    cache_head_unchanged: bool
    prefix_hash: str
    probes: dict[str, bool]  # name -> passed
    elided: list[dict[str, Any]] = field(default_factory=list)
    summarized: list[dict[str, Any]] = field(default_factory=list)
    over_budget: bool = False
    cache_prefix_stable: bool = True


@dataclass
class CuratedContext:
    """The model-ready context produced by prepare()."""

    text: str
    messages: list[dict[str, str]]
    report: StepReport


class Curator:
    """The per-step decision loop over one session's window.

    Minimal loop integration:

        ap = Curator(token_budget=8192)
        rep = ap.add_and_prepare(text, role)     # ingest + curate
        reply = your_llm(ap.context_messages())  # curated context to the model
        ap.ingest_reply(reply)                   # keep the loop observable
    """

    def __init__(
        self,
        token_budget: int = 32768,
        threshold: float = 0.5,
        keep_n: int = 6,
        dedupe_at: float = 0.2,
        tail_share: float = 0.4,
        protected_classes: ProtectedClasses | None = None,
        archive: SpanArchive | None = None,
        ledger: TraceLedger | None = None,
        auto_readmit: bool = True,
        readmit_top_k: int = 2,
        session_id: str = "default",
        elide_above_frac: float = 0.2,
        sticky_steps: int = 4,
        readmit_anchor_score: float = 3.0,
        summarizer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.token_budget = token_budget
        self.selector = HeuristicSelector(
            threshold=threshold,
            keep_n=keep_n,
            dedupe_at=dedupe_at,
            tail_share=tail_share,
            elide_above_frac=elide_above_frac,
        )
        self.protected = protected_classes or ProtectedClasses()
        self.guardrail = Guardrail(self.protected)
        self.archive = archive if archive is not None else SpanArchive()
        self.owns_archive = archive is None
        self.ledger = ledger if ledger is not None else TraceLedger()
        self.auto_readmit = auto_readmit
        self.readmit_top_k = readmit_top_k
        self.session_id = session_id
        self.sticky_steps = sticky_steps
        self.readmit_anchor_score = readmit_anchor_score
        self.summarizer_fn = summarizer_fn
        self.probes = SurvivalProbes()
        self.window = Window(token_budget=token_budget)
        self._step = 0
        self._counter = 0
        self._last_head_fp: str | None = None
        self._prev_span_ids: list[str] | None = None  # for the honest cache metric
        self._pending_query: str | None = None
        self._pending_query_id: str | None = None
        self._ever_tokens = 0  # every token ever ingested (the no-curation counterfactual)
        # cumulative accounting
        self.stats = {
            "calls": 0,
            "input_tokens": 0,          # tokens actually sent to the model
            "full_history_tokens": 0,   # counterfactual: no curation at all
            "spans_dropped": 0,
            "bytes_dropped": 0,
            "dedupes": 0,
            "elisions": 0,
            "summarized_spans": 0,
            "re_admissions": 0,
            "probes_failed": 0,
            "vetoed_drops": 0,
            "over_budget_steps": 0,
            "cache_stable_steps": 0,
        }

    # -- ingestion -----------------------------------------------------------
    def _add(
        self,
        text: str,
        span_class: str,
        pinned: bool = False,
        protected: bool = False,
        cache_head: bool = False,
        count_full: bool = True,
        meta: dict[str, str] | None = None,
    ) -> Span:
        self._counter += 1
        span = Span(
            span_id=f"s{self._counter:05d}",
            span_class=span_class,
            content=text,
            created_step=self.window.step,
            pinned=pinned,
            protected=protected,
            cache_head=cache_head,
            meta=dict(meta or {}),
        )
        self.window.spans.append(span)
        if count_full:
            self._ever_tokens += span.tokens
        return span

    def ingest(self, text: str, role: str = "user") -> Span:
        """Add a turn WITHOUT a model call (framework state sync)."""
        if role == "system":
            return self.system(text)
        cls = {"user": SPAN_CONVERSATION, "tool": SPAN_TOOL_RESULT, "assistant": SPAN_ASSISTANT}.get(
            role
        )
        if cls is None:
            raise ValueError(f"unknown role {role!r}; use user/tool/assistant/system")
        span = self._add(text, cls)
        if role == "user":
            # the newest question drives evidence re-admission
            self._pending_query = text
            self._pending_query_id = span.span_id
        return span

    add = ingest  # alias

    def system(self, text: str) -> Span:
        """System prompt: pinned, protected, part of the cache-stable head."""
        return self._add(text, SPAN_SYSTEM, pinned=True, protected=True, cache_head=True)

    def constraints(self, texts: Iterable[str]) -> list[Span]:
        """Governance constraints: protected by class (AG2)."""
        return [self._add(t, SPAN_CONSTRAINT, pinned=True, protected=True) for t in texts]

    def constraint(self, text: str) -> Span:
        return self.constraints([text])[0]

    def facts(self, texts: Iterable[str]) -> list[Span]:
        """Declarative facts the task depends on: protected by class (AG2).

        Optional belt-and-braces: the archive + re-admission path already
        recovers unmarked facts, but marking guarantees they never leave."""
        return [self._add(t, SPAN_FACT, pinned=True, protected=True) for t in texts]

    # -- features --------------------------------------------------------------
    def features(self) -> dict[str, Any]:
        recent_tool = [
            s.tokens for s in self.window.spans[-6:] if s.span_class == SPAN_TOOL_RESULT
        ]
        return {
            "budget_used_frac": round(self.window.used_frac(), 6),
            "redundancy_score": redundancy_score(self.window),
            "tool_output_tokens_recent": sum(recent_tool),
            "spans": len(self.window.spans),
            "prefix_hash": self.window.prefix_hash(),
        }

    # -- the decision loop -------------------------------------------------------
    def prepare(self) -> StepReport:
        """Run one full curation cycle and return the model-ready context.

        Order matters (spec 7.2): observe -> select -> execute + log (with the
        guardrail veto) -> summarize if still over budget (optional hook) ->
        re-admit evidence -> probe survival -> budget check -> report."""
        self.window.step = self._step + 1  # ops see the live step (sticky checks)
        full_history_tokens = self._ever_tokens
        feats = self.features()
        plan = self.selector.select(self.window)
        # the pending question is never a drop/elide victim, however bulky
        protect_ids = {self._pending_query_id} if self._pending_query_id else set()

        dropped_all: list[dict[str, Any]] = []
        elided_all: list[dict[str, Any]] = []
        vetoed_all: list[str] = []
        head_before = self.window.head_fingerprint()

        for op_name, params in plan:
            params = dict(params)
            if op_name in ("keep_recent", "elide"):
                params.setdefault("protect_ids", protect_ids)
            if op_name == "keep_recent":
                # oversized survivors are spared here and shrunk by elide next
                params.setdefault(
                    "spare_oversized", int(self.token_budget * self.selector.elide_above_frac)
                )
            diff = _OPS[op_name](self.window, **params)
            clean, vetoed = self.guardrail.veto(diff, self.window)
            vetoed_all.extend(vetoed)
            for d in clean.dropped_spans:
                span = self.window.find(d.span_id)
                if span is None:
                    continue
                self.archive.put(self.session_id, span, d.reason, self.window.step)
                self.window.spans = [s for s in self.window.spans if s.span_id != d.span_id]
                dropped_all.append(
                    {
                        "span_id": d.span_id,
                        "class": span.span_class,
                        "bytes": span.bytes,
                        "reason": d.reason,
                        "op": diff.op,
                    }
                )
            if diff.op == "dedupe":
                self.stats["dedupes"] += len(clean.dropped_spans)
            for span_id, elided_content in clean.replacements:
                span = self.window.find(span_id)
                if span is None:
                    continue
                self.archive.put(
                    self.session_id, span, "elided (full content archived)", self.window.step
                )
                new_span = replace(
                    span,
                    content=elided_content,
                    meta={**span.meta, "elided": "true"},
                )
                self.window.spans = [
                    new_span if s.span_id == span_id else s for s in self.window.spans
                ]
                elided_all.append(
                    {
                        "span_id": span_id,
                        "class": span.span_class,
                        "bytes_before": span.bytes,
                        "bytes_after": new_span.bytes,
                    }
                )

        # optional lossy summarization when lossless operators were not enough
        summarized_all = self._maybe_summarize()

        re_admitted = self._re_admit() if self.auto_readmit else []

        probes = {p.name: p.passed for p in self.probes.run(self.window.spans)}
        failed = [n for n, ok in probes.items() if not ok]
        self.stats["probes_failed"] += len(failed)
        for name in failed:
            self.ledger.record(
                {
                    "event": "probe_alert",
                    "session": self.session_id,
                    "step": self._step,
                    "probe": name,
                    "note": "protected content missing from post-curation window",
                }
            )

        # honest budget check: if the window STILL exceeds the budget after
        # every lossless operator, say so - never fail silently.
        window_tokens = self.window.total_tokens()
        over_budget = window_tokens > self.token_budget
        if over_budget:
            self.stats["over_budget_steps"] += 1
            self.ledger.record(
                {
                    "event": "budget_alert",
                    "session": self.session_id,
                    "step": self._step,
                    "window_tokens": window_tokens,
                    "token_budget": self.token_budget,
                    "note": "window exceeds budget after all curation (protected/pending "
                    "content too large, or budget unsatisfiable) - raise the budget or "
                    "trim protected content",
                }
            )

        self._step += 1
        head_after = self.window.head_fingerprint()
        cache_ok = head_before == head_after

        # honest cache metric: the previously-sent window must still be a
        # PREFIX of the current one for a provider prompt cache to hit.
        ids_now = [s.span_id for s in self.window.spans]
        if self._prev_span_ids is None:
            prefix_ok = True
        else:
            prefix_ok = ids_now[: len(self._prev_span_ids)] == self._prev_span_ids
        self._prev_span_ids = ids_now

        report = StepReport(
            step=self._step,
            features=feats,
            plan=[p[0] for p in plan],
            dropped=dropped_all,
            vetoed=vetoed_all,
            re_admitted=re_admitted,
            window_tokens=window_tokens,
            full_history_tokens=full_history_tokens,
            cache_head_unchanged=cache_ok,
            prefix_hash=self.window.prefix_hash(),
            probes=probes,
            elided=elided_all,
            summarized=summarized_all,
            over_budget=over_budget,
            cache_prefix_stable=prefix_ok,
        )

        # accounting
        self.stats["calls"] += 1
        self.stats["input_tokens"] += report.window_tokens
        self.stats["full_history_tokens"] += full_history_tokens
        self.stats["spans_dropped"] += len(dropped_all)
        self.stats["bytes_dropped"] += sum(d["bytes"] for d in dropped_all)
        self.stats["elisions"] += len(elided_all)
        self.stats["summarized_spans"] += len(summarized_all)
        self.stats["re_admissions"] += len(re_admitted)
        self.stats["vetoed_drops"] += len(vetoed_all)
        if prefix_ok:
            self.stats["cache_stable_steps"] += 1
        if self._last_head_fp is None:
            self._last_head_fp = head_after

        self.ledger.record(
            {
                "event": "decision",
                "session": self.session_id,
                "step": report.step,
                "features": feats,
                "plan": report.plan,
                "dropped": dropped_all,
                "elided": elided_all,
                "summarized": summarized_all,
                "vetoed": vetoed_all,
                "cache": {
                    "head_unchanged": cache_ok,
                    "prefix_stable": prefix_ok,
                    "prefix_hash": report.prefix_hash,
                },
                "probes": probes,
                "window_tokens": report.window_tokens,
                "full_history_tokens": full_history_tokens,
                "over_budget": over_budget,
            }
        )
        if re_admitted:
            self.ledger.record(
                {
                    "event": "re_admission",
                    "session": self.session_id,
                    "step": report.step,
                    "re_admitted": re_admitted,
                }
            )
        return report

    def _maybe_summarize(self) -> list[dict[str, Any]]:
        """Optional lossy summarization hook.

        Fires only when the window is still over budget after every
        lossless operator AND a `summarizer_fn` was supplied. The oldest
        droppable spans are batched into the summarizer; originals are
        archived first ("summarized"), so the summary is a cache decision,
        not data loss. Failures are logged and swallowed - curation must
        never crash the agent loop."""
        if self.summarizer_fn is None:
            return []
        if self.window.total_tokens() <= self.token_budget:
            return []
        droppable = _droppable(self.window, {self._pending_query_id} if self._pending_query_id else None)
        if not droppable:
            return []
        batch = droppable[: max(1, len(droppable) // 2)]
        combined = "\n\n".join(s.content for s in batch)
        try:
            summary_text = self.summarizer_fn(combined)
        except Exception as exc:  # noqa: BLE001 - fail open, log it
            self.ledger.record(
                {
                    "event": "summarize_error",
                    "session": self.session_id,
                    "step": self._step,
                    "error": str(exc)[:200],
                }
            )
            return []
        if not summary_text or not summary_text.strip():
            return []
        summarized: list[dict[str, Any]] = []
        batch_ids = {s.span_id for s in batch}
        for s in batch:
            self.archive.put(self.session_id, s, "summarized (full content archived)", self.window.step)
            summarized.append({"span_id": s.span_id, "class": s.span_class, "bytes": s.bytes})
        self.window.spans = [s for s in self.window.spans if s.span_id not in batch_ids]
        self._add(
            f"[summary of {len(batch)} earlier spans] {summary_text}",
            SPAN_SUMMARY,
            count_full=False,
            meta={"summarized": "true", "n_sources": str(len(batch))},
        )
        return summarized

    def _re_admit(self) -> list[dict[str, Any]]:
        """Search the archive for evidence the pending question references.

        Three triggers (any fires the search):
        1. a specific reference (number, date, amount, quoted id/value) of
           the newest user turn is absent from the window - the question
           span itself does not count; or
        2. the question carries specific references and curation has already
           dropped spans - then a strong lexical match (score >= 2.0) is
           re-admitted even if every reference happens to be present (a
           "[noise 1]" tag must not block recovering the real "[batch 1]"
           evidence); or
        3. rare-word anchor: a content word (or CJK bigram) of the question
           is absent from the window AND an archived span matches the
           question with idf score >= 3.0 - this recovers evidence for
           questions with no numeric anchor at all ("what did the tests
           say?", Chinese questions without digits). Set
           `readmit_anchor_score` very high to disable.

        Tool/fact evidence wins tie-breaks. Re-admitted spans are sticky for
        `sticky_steps` steps so follow-up turns do not drop-and-recall the
        same fact in a loop. This is what makes truncation safe when the
        model won't admit ignorance - the measured live failure mode."""
        query = self._pending_query
        if not query:
            return []
        refs = specific_references(query)
        missing = missing_evidence(query, self.window, exclude_span_id=self._pending_query_id)
        q_tokens = tokenize(query)
        missing_words: set[str] | None = None
        if not missing and not (refs and self.stats["spans_dropped"] > 0):
            # trigger 3 precheck: rare content words absent from the window
            window_words: set[str] = set()
            for s in self.window.spans:
                if s.span_id == self._pending_query_id:
                    continue
                window_words |= tokenize(s.content)
            missing_words = q_tokens - window_words
            if not missing_words:
                return []
        hits = self.archive.search_scored(
            self.session_id, query, top_k=max(8, self.readmit_top_k * 4)
        )
        candidates = []
        for score, h in hits:
            overlap = missing & specific_references(h.content)
            # Accept a hit that covers a meaningful (multi-digit) missing
            # reference; a single-digit overlap alone is too weak a signal
            # (the "0" inside "v2.14.0" matches half a transcript).
            strong_overlap = {r for r in overlap if len(r) >= 2}
            if missing_words is None:
                shared_missing = set()
            else:
                shared_missing = (q_tokens & tokenize(h.content)) & missing_words
            # anchor: the archive knows rare words the window lost. Two or
            # more shared missing tokens at the anchor bar, or one at 1.5x
            # (a single very rare token - a CJK bigram, a distinctive
            # identifier), so generic follow-ups do not drag noise back in.
            anchor = bool(shared_missing) and (
                len(shared_missing) >= 2
                and score >= self.readmit_anchor_score
                or len(shared_missing) == 1
                and score >= self.readmit_anchor_score * 1.5
            )
            # a hit is useful only if it CARRIES evidence the question is
            # about: a missing reference it covers, any reference of the
            # question it contains (the coincidental-reference case: the
            # ref survives in noise text while the span carrying it was
            # dropped), or shared missing words (the anchor case). A bare
            # lexical score is NOT enough - fact-dense sessions would
            # re-admit near-duplicate facts forever.
            carries_ref = bool(refs & specific_references(h.content))
            accepted = bool(strong_overlap) or (carries_ref and score >= _STRONG_MATCH) or anchor
            if not accepted:
                continue
            if any(s.content == h.content for s in self.window.spans):
                continue  # already re-admitted earlier
            evidence_first = 0 if h.span_class in (SPAN_TOOL_RESULT, SPAN_FACT) else 1
            candidates.append(
                (-len(strong_overlap), -score, evidence_first, h.span_id, h, strong_overlap)
            )
        candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
        ingested: list[dict[str, Any]] = []
        sticky_until = self.window.step + self.sticky_steps
        for _, _, _, _, h, overlap in candidates[: self.readmit_top_k]:
            cls = h.span_class if h.span_class != SPAN_SYSTEM else SPAN_TOOL_RESULT
            span = self._add(h.content, cls, count_full=False)  # already in the counterfactual
            span = replace(
                span,
                meta={
                    "re_admitted": "true",
                    "archived_reason": h.reason,
                    "sticky_until": str(sticky_until),
                },
            )
            self.window.spans[-1] = span
            ingested.append(
                {
                    "span_id": span.span_id,
                    "class": span.span_class,
                    "missing_reference": sorted(overlap)[0] if overlap else "(strong match)",
                    "archived_reason": h.reason,
                    "dropped_at_step": h.dropped_at_step,
                }
            )
        return ingested

    # -- model-facing views -------------------------------------------------------
    def context_messages(
        self, merge_system: bool = False, api_safe: bool = True
    ) -> list[dict[str, str]]:
        """OpenAI-style message list for the curated window.

        `api_safe=True` (default) guarantees the list is accepted by strict
        OpenAI-compatible endpoints: a `tool` message only appears when it
        follows the assistant `tool_calls` message it answers (pairing data
        comes from span.meta["msg_extra"], set by the message adapters);
        otherwise the content is emitted as a `user` message with a
        `[tool result]` provenance prefix. `merge_system=True` collapses
        every system-class message into one leading system message - the
        shape the Anthropic-native Messages API requires."""
        from aperture_lite.emit import spans_to_messages

        return spans_to_messages(
            self.window.spans, merge_system=merge_system, api_safe=api_safe
        )

    def context_text(self) -> str:
        """Plain-text view (one line per span) for completion-style APIs."""
        return "\n".join(f"[{s.span_class}] {s.content}" for s in self.window.spans)

    def curated(self) -> CuratedContext:
        msgs = self.context_messages()
        return CuratedContext(
            text=self.context_text(),
            messages=msgs,
            report=StepReport(
                step=self._step,
                features=self.features(),
                plan=[],
                dropped=[],
                vetoed=[],
                re_admitted=[],
                window_tokens=self.window.total_tokens(),
                full_history_tokens=self.stats["full_history_tokens"],
                cache_head_unchanged=True,
                prefix_hash=self.window.prefix_hash(),
                probes={},
            ),
        )

    # -- misc ---------------------------------------------------------------
    def register_probe(self, name: str, span_class: str, needle: str) -> None:
        self.probes.register(name=name, needle=needle, span_class=span_class)

    def session(self) -> "ChatSession":
        """The three-line chat API bound to this curator."""
        return ChatSession(self)

    def savings(self) -> dict[str, Any]:
        s = self.stats
        full = s["full_history_tokens"]
        frac = round(1.0 - s["input_tokens"] / full, 4) if full else 0.0
        frac = min(frac, 0.9999)  # never claim a literally-perfect 100%
        return {
            **s,
            "savings_frac": frac,
            "cache_stability": round(
                s["cache_stable_steps"] / max(1, s["calls"]), 4
            ),
        }


class ChatSession:
    """The three-line developer API (spec 7.4 DX surface).

        ap = Curator(token_budget=8192)
        with ap.session() as chat:
            chat.system("You are a careful support agent.")
            chat.constraints(["Refunds need manager approval."])
            reply = chat.turn(user_text, model_fn)
    """

    def __init__(self, curator: Curator) -> None:
        self.ap = curator

    def system(self, text: str) -> Span:
        return self.ap.system(text)

    def constraints(self, texts: Iterable[str]) -> list[Span]:
        return self.ap.constraints(texts)

    def facts(self, texts: Iterable[str]) -> list[Span]:
        return self.ap.facts(texts)

    def ingest(self, text: str, role: str = "tool") -> Span:
        """Framework state sync: tool outputs and mirrored turns, no call."""
        return self.ap.ingest(text, role=role)

    def turn(self, text: str, model_fn: Callable[[str], str]) -> str:
        """One user turn: curate -> call the model -> record the reply."""
        self.ap.ingest(text, role="user")
        self.ap.prepare()
        reply = model_fn(self.ap.context_text())
        self.ap.ingest(reply, role="assistant")
        return reply

    def stats(self) -> dict[str, Any]:
        return self.ap.savings()
