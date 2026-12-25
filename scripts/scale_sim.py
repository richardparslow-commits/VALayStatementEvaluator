"""Offline scale simulation: 2,000 synthetic pages through the review pipeline.

Uses the deterministic FakeLLM (no network) to verify orchestration overhead:
chunking, page dedup, parallel dispatch, hierarchical merge, targeted retrieval.

Run from project root: .venv/bin/python scripts/scale_sim.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# Hermetic session: strip .env, secrets, and ambient configuration before any
# app module imports. The scale sim is "offline" — no network, no API calls —
# so it must not see the operator's real credentials or model settings. In CI
# there is no .env, but locally the dotenv loader in app/config.py would fill
# os.environ with real keys, and a script that accidentally constructed a real
# LLM client instead of FakeLLM would spend real money. The same harness the
# test modules use (tests/hermetic.py) prevents that here.
import hermetic  # noqa: E402,F401  (hermetic session; see tests/hermetic.py)

from app.documents import DocumentPage, ExtractedDocument  # noqa: E402
from app.medical_review import review_medical_records  # noqa: E402
from test_core import FakeLLM  # noqa: E402


def main() -> None:
    pages: list[DocumentPage] = []
    for i in range(2000):
        body = f"EVT symptom assessment entry number {i} recorded during visit.\n\n"
        body += (
            "Clinical notes describe follow-up care, medication adjustment and "
            "provider observations relevant to the condition under review. "
        ) * 20
        if i % 10 == 7 and i >= 10:  # repeat an earlier page verbatim
            pages.append(pages[i - 10])
        else:
            pages.append(DocumentPage("big.pdf", i + 1, body))
    doc = ExtractedDocument(filename="big.pdf", pages=pages)

    llm = FakeLLM()
    start = time.time()
    digest = review_medical_records(llm, [doc])
    elapsed = time.time() - start

    print(f"pages_reviewed={digest.pages_reviewed:,}")
    print(f"duplicates_skipped={digest.duplicates_skipped:,}")
    print(f"chunks_reviewed={digest.chunks_reviewed:,}")
    print(f"digest_calls={llm.digest_calls:,} merge_calls={llm.merge_calls:,}")
    print(f"final_facts={len(digest.facts):,}")
    sample = digest.relevant_facts_text(
        "symptom assessment entry number 1500", max_facts=3
    )
    print("relevant-fact retrieval sample:")
    for line in sample.splitlines()[:4]:
        print("  " + line[:160])
    print(
        f"elapsed={elapsed:.2f}s with fake LLM; real runtime is API-latency-bound "
        "but fully parallelized across chunks."
    )
    if digest.duplicates_skipped != 199: raise AssertionError(digest.duplicates_skipped)
    expected = {
        line for page in pages for line in page.text.splitlines() if line.startswith("EVT ")
    }
    actual = {fact.description for fact in digest.facts}
    if actual != expected: raise AssertionError(f"lost {len(expected - actual)} distinct facts")
    if len(expected) != 1801: raise AssertionError(len(expected))
    tail = digest.relevant_facts_text("symptom assessment entry number 1999", max_facts=1)
    if "entry number 1999" not in tail: raise AssertionError("final record's evidence not retrieved")
    if "entry number 1500" not in sample: raise AssertionError("specific entry not retrieved")
    print("SCALE_SIM_OK")


if __name__ == "__main__":
    main()
