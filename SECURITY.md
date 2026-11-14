# Security Policy

## Scope

This policy covers the `aperture_lite` runtime, the `scripts/` evaluation
and audit tools, and the `tests/` shipped in this repository.

## Facts

- **Stdlib-only Python.** No pip installs, no third-party dependencies, no
  supply chain. Verify with `grep -r "^import\|^from" aperture_lite/`.
- **No network calls.** The runtime makes no outbound connections - no
  telemetry, no update checks, no analytics.
- **No environment harvesting.** The code reads no environment variables,
  no credentials, no shell state.
- **No secrets.** The repository contains no API keys, tokens, or client
  data.
- **No obfuscation.** Every line is readable, documented Python.
- **I/O surface.** The eval and audit scripts read local transcript files
  you point them at and write reports next to them. That is the entire
  I/O surface.
- **Untrusted content handling (v0.6).** Tool output and assistant text
  are never promoted to protected instructions and never re-labeled;
  constraint sniffing applies to user turns only, with a size cap on
  pinned text. Tool-call pairing is preserved or synthesized in both
  directions so curated message lists remain valid for strict endpoints.

## Known tradeoffs

- `estimate_tokens` is a deterministic character-based estimator, not a
  provider tokenizer. It is script-aware (CJK ~1 token/char, Arabic/Urdu/
  Devanagari/Cyrillic ~2 chars/token, other scripts ~4 chars/token) but
  approximate; budgets should include headroom.
- The optional `summarizer_fn` hook executes caller-supplied Python. Do
  not pass untrusted callables.

## Reporting a vulnerability

Email saqibmehdi234@gmail.com with details and a reproduction. Reports are
triaged within 72 hours; fixes ship in the next patch release and are
credited in the changelog (unless you prefer otherwise).
