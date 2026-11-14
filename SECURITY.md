# Security Policy

Aperture Context Engineering is built to pass the strictest marketplace security scans.

## Design guarantees

- **Stdlib-only Python.** No pip installs, no third-party dependencies, no supply chain.
- **No network calls.** The runtime cannot phone home - there is no telemetry,
  no update check, no analytics.
- **No environment harvesting.** The code reads no environment variables, no
  credentials, no shell state.
- **No secrets.** The repository and the paid zip contain no API keys, tokens,
  or client data.
- **No obfuscation.** Every line is readable, documented Python. Read all of it.

## Reporting a vulnerability

Found something? Email saqibmehdi234@gmail.com with details and a reproduction. Reports
are triaged within 72 hours; fixes ship in the next patch release and are credited
in the changelog (unless you prefer otherwise).

## Scope notes for marketplace reviewers

The deterministic eval suite and audit scripts read local transcript files you point
them at and write reports next to them. That is the entire I/O surface.
