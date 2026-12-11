# Security Policy

## Supported versions

Security fixes land on `main` and ship in the next release. Only the latest
minor version is supported.

## Reporting a vulnerability

**Please do not open a public issue for security problems.**

1. Preferred: [report it privately through GitHub](https://github.com/SaqibMehdi123/aperture-context-engineering/security/advisories/new)
   (Security tab -> "Report a vulnerability").
2. Fallback: email saqibmehdi234@gmail.com with details and a reproduction.

Reports are acknowledged within 72 hours. Fixes ship in the next patch release
and are credited in the changelog unless you prefer otherwise.

**In scope:** ways the runtime turns untrusted content (tool output, archived
spans, summaries) into something the model would treat as trusted. Examples:
an untainted re-admission, a span promoted into the protected set, an envelope
that is missing or can be forged. Also in scope: curated message lists that a
strict provider endpoint rejects, and crashes on untrusted input.

**Out of scope:** "the model followed an injected instruction". Taint marking
and spotlighting reduce that risk, but they are **not a prompt-injection
defense** (see [references/security-model.md](references/security-model.md)).
A *bypass of a documented guarantee* is in scope.

## Facts

- **Stdlib-only Python.** No third-party dependencies, so no supply chain.
  Verify with `grep -rh "^import\|^from" aperture_lite/ | sort -u`.
- **The runtime makes no network calls.** There is no telemetry, no update
  check and no analytics. Only the opt-in benchmark `bench/live_bench.py`
  talks to a model API. It refuses to send anything without `--yes`, and it
  reads only the API-key environment variable you name.
- **The runtime reads no environment variables or credentials.**
- **No obfuscation.** Every line is readable Python.
- **I/O surface.** The CLI and scripts read the transcript files you point
  them at. The eval and bench write reports under `results/`.
- **Untrusted content handling.** Tool output and assistant text are never
  promoted to protected instructions. Constraint sniffing applies only to
  user turns, and pinned text has a size cap. Re-admitted and summarized
  content is emitted inside a provenance envelope with its taint kept.
  Tool-call pairing is preserved, so curated lists stay valid for strict
  endpoints.

## Known tradeoffs

- `estimate_tokens` is a script-aware character estimator, not a provider
  tokenizer. Calibrate it with `calibrate_token_counter` or pass your own
  `token_counter`, and leave headroom.
- Signature-based injection taint misses paraphrases. Set
  `taint_all_tool_output=True` to spotlight every tool output.
- The optional `summarizer_fn` hook runs caller-supplied code. Do not pass
  untrusted callables.
