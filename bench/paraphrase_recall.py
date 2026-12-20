"""Does a question bring back a fact it shares no telling word with?

    python bench/paraphrase_recall.py                                  # keyword search only
    python bench/paraphrase_recall.py --model sentence-transformers/all-MiniLM-L6-v2

Every fact sits in an early tool output, inside log lines. A long session then
pushes it out of the window, and the question comes last. Reported per
`min_similarity`: how many paraphrased questions brought their fact back, and
how many unrelated questions brought anything back. No LLM is called; the
model only embeds text, locally (pip install sentence-transformers).

The paraphrases were written to avoid the facts' words, so keyword search is
expected to do badly here. This measures the gap, not typical questions.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aperture_lite import EmbeddingRetriever, curate_messages  # noqa: E402

PAIRS = (
    ("Maria approved the refund for the Henderson account.", "Who signed off on giving the money back?"),
    ("The nightly backup failed because the disk was full.", "Why did we not get a copy of the data last night?"),
    ("Deployments are frozen until the auditors leave.", "When can we ship to production again?"),
    ("The login page crashes on older iPhones.", "Which devices have trouble signing in?"),
    ("Priya is on parental leave until spring.", "Who is away with a new baby?"),
    ("The warehouse in Rotterdam was flooded.", "Which storage site has water damage?"),
    ("Customers complained that the checkout is too slow.", "What are shoppers unhappy about?"),
    ("The vendor doubled its prices for the mapping service.", "Why is geolocation costing us more?"),
    ("Tests pass only when they run one at a time.", "Is there a problem with parallel execution?"),
    ("The contract with the law firm expires in June.", "How long are our attorneys still engaged?"),
    ("The memory leak is in the image resizer.", "What component keeps eating RAM?"),
    ("Staff may work from home on Fridays.", "Which day is remote work allowed?"),
    ("The intern deleted the staging database by accident.", "How did we lose the test environment's records?"),
    ("The new logo will be green instead of blue.", "What colour change is planned for our brand?"),
    ("The board rejected the plan to open an office in Lisbon.", "Are we expanding to Portugal?"),
    ("Passwords must be changed every ninety days.", "How often do credentials need rotating?"),
    ("The elevator is out of service this week.", "Why is everybody taking the stairs?"),
    ("Our largest client switched to a competitor.", "Did we lose an important customer?"),
    ("The search index is rebuilt from scratch on Sundays.", "When does full reindexing happen?"),
    ("The cafeteria stopped serving meat.", "Is the food at lunch vegetarian now?"),
)
UNRELATED = (
    "What is the capital of Mongolia?", "Can you write a haiku about autumn?", "How do I sort a list in Python?",
    "What does the French word for bread sound like?", "Who won the chess championship?",
    "How far is the moon from here?", "Please suggest a name for my cat.", "What is the boiling point of ethanol?",
    "How do I tune a guitar?", "Which novel should I read next?",
)
_LOG = (
    "worker {n} finished job in {m} ms", "cache hit ratio {m} percent on node {n}", "GET /health returned 200 in {m} ms",
    "rotated log file segment {n}", "connection pool resized to {m}", "heartbeat from shard {n} ok",
    "scheduled task {n} completed", "retry {n} succeeded after {m} ms",
)


def logs(rng: random.Random, lines: int) -> list[str]:
    return [rng.choice(_LOG).format(n=rng.randint(1, 99), m=rng.randint(1, 999)) for _ in range(lines)]


def session() -> list[dict]:
    rng = random.Random(7)
    msgs = [{"role": "user", "content": "Go through the status files one by one."}]

    def tool(lines: list[str]) -> None:
        cid = f"c{len(msgs)}"
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": "\n".join(lines)})

    for fact, _ in PAIRS:
        tool([*logs(rng, 6), fact, *logs(rng, 6)])
    for _ in range(30):
        tool(logs(rng, 25))
    return msgs


def ask(question: str, retriever=None) -> tuple[str, int]:
    """(everything the model sees before the question, spans brought back)"""
    out, rep = curate_messages([*session(), {"role": "user", "content": question}],
                               token_budget=3000, fail_open=False, retriever=retriever)
    return "\n".join(str(m.get("content")) for m in out[:-1]), len(rep.re_admitted)


def measure(retriever=None) -> tuple[int, int]:
    recalled = sum(fact in ask(question, retriever)[0] for fact, question in PAIRS)
    return recalled, sum(ask(question, retriever)[1] > 0 for question in UNRELATED)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="a sentence-transformers model name")
    p.add_argument("--min-similarity", default="0.2,0.25,0.3,0.35,0.4,0.5")
    p.add_argument("--passage-chars", type=int, default=30)
    args = p.parse_args()
    print("| search | min_similarity | facts recalled | unrelated questions that recalled something |\n|---|---|---|---|")
    found, noise = measure()
    print(f"| keywords | - | {found}/{len(PAIRS)} | {noise}/{len(UNRELATED)} |")
    if args.model:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model)
        known: dict[str, list[float]] = {}  # each question is asked once per level

        def embed(texts: list[str]) -> list[list[float]]:
            new = [t for t in dict.fromkeys(texts) if t not in known]
            if new:
                known.update(zip(new, model.encode(new, show_progress_bar=False).tolist()))
            return [known[t] for t in texts]

        retriever = EmbeddingRetriever(embed, passage_chars=args.passage_chars)
        for level in (float(x) for x in args.min_similarity.split(",")):
            retriever.min_similarity = level
            found, noise = measure(retriever)
            print(f"| keywords + {args.model.split('/')[-1]} | {level} | {found}/{len(PAIRS)} | {noise}/{len(UNRELATED)} |")


if __name__ == "__main__":
    main()
