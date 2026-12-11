"""`aperture` command-line interface (v0.10).

    aperture audit session.jsonl [--budget 4000] [--json]
    aperture validate session.jsonl [--lenient] [--json]
    aperture version
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _validate(args: argparse.Namespace) -> int:
    from aperture_lite.audit import load_messages
    from aperture_lite.emit import validate_messages

    verdict = validate_messages(load_messages(args.path), strict=not args.lenient)
    if args.json:
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
    else:
        print(f"{args.path.name}: {verdict['n_messages']} messages, "
              f"{len(verdict['errors'])} errors, {len(verdict['warnings'])} warnings")
        for kind in ("errors", "warnings"):
            for f in verdict[kind]:
                print(f"  {kind[:-1]:7s} #{f['index']:<4} {f['code']}: {f['detail']}")
        print("OK" if verdict["ok"] else "INVALID")
    return 0 if verdict["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    from aperture_lite import __version__
    from aperture_lite import audit

    p = argparse.ArgumentParser(
        prog="aperture",
        description="Guardrailed context curation for LLM agents (aperture_lite).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="measure curation savings + context-health lint for a transcript")
    audit.add_arguments(a)

    v = sub.add_parser("validate", help="lint a transcript's message shapes and tool-call pairing")
    v.add_argument("path", type=Path, help="JSONL (or JSON array) transcript file")
    v.add_argument("--lenient", action="store_true",
                   help="treat unanswered tool calls as warnings (mid-stream transcripts)")
    v.add_argument("--json", action="store_true", help="machine-readable output")

    sub.add_parser("version", help="print the installed version")

    args = p.parse_args(argv)
    if args.command == "audit":
        audit.run(args)
        return 0
    if args.command == "validate":
        return _validate(args)
    print(__version__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
