"""audit_transcript.py -- advisory mode (kept for existing docs and scripts).

Equivalent to `aperture audit ...` once the package is installed:

    python scripts/audit_transcript.py examples/sample_transcript.jsonl
    python scripts/audit_transcript.py session.jsonl --budget 4000 --json
    python scripts/audit_transcript.py session.jsonl --protect-substring "SLA"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aperture_lite.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["audit", *sys.argv[1:]]))
