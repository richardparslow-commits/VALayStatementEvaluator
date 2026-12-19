"""Ingest quality: what the app can read out of uploaded files, and what it says.

Every defect covered here shares one shape — the pipeline produced a plausible
answer while having silently lost something: pages that never became text, facts
cited to a chunk instead of a page, a corrected re-upload served from a stale
cache. None of them raise, which is exactly why they need tests.
"""
from __future__ import annotations

import io
import os
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests import hermetic  # noqa: E402,F401  (hermetic test session; see tests/hermetic.py)

from app import config  # noqa: E402
from app.documents import (  # noqa: E402
    BLOCK,
    CHUNK_OVERLAP_CHARS,
    MIN_CHUNK_CHARS,
    PAGE,
    DocumentPage,
    ExtractionError,
    ExtractedDocument,
    archive_members,
    chunk_page_labelled_text,
    clean_text,
    document_from_text,
    extract_uploaded_documents,
    iter_page_labelled_chunks,
    normalize_tabular_rows,
    paragraph_index,
    records_from_local_path,
    strip_running_headers,
)
from app.evaluate import coverage_lines  # noqa: E402
from app.medical_review import (  # noqa: E402
    CircuitBreakerOpenError,
    MedicalDigest,
    MedicalFact,
    QueueFullError,
    _cross_source_corroborations,
    _dates_in_text,
    _dedupe_pages,
    _fact_from_raw,
    _llm_infer_undated,
    _merge_facts,
    _parse_citation,
    statement_element_for,
    verify_citations,
)
from app.va_gov_export import section_map  # noqa: E402


def _pdf_bytes(pages: list[str]) -> bytes:
    """A real PDF with the given text, one page per entry ("" = blank page).

    Each line is drawn as its own text object, the way a real document is laid
    out: drawing a multi-line string in one call makes the extractor report it as
    a single line, which would make these tests agree with a fiction rather than
    with the line structure the extraction code actually has to work on.
    """
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        y = 760
        for line in (text.split("\n") if text else []):
            pdf.drawString(72, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


class TestTextDecoding(unittest.TestCase):
    def test_ambiguous_legacy_encoding_requires_explicit_conversion(self) -> None:
        """Do not silently select a code page or emit replaced clinical text."""
        from app.documents import extract_document, ExtractionError

        # 0x92 is a right single quote in cp1252 and invalid UTF-8.
        raw = b"Patient\x92s knee pain began in service."
        with self.assertRaisesRegex(ExtractionError, "Save as UTF-8"):
            extract_document("notes.txt", raw)

    def test_utf8_still_wins(self) -> None:
        from app.documents import extract_document

        doc = extract_document("notes.md", "Dyspnée noted — accented.".encode("utf-8"))
        self.assertIn("Dyspnée", doc.full_text)


class TestParagraphGranularity(unittest.TestCase):
    def test_a_page_with_no_blank_lines_is_not_one_retrieval_unit(self) -> None:
        lines = "\n".join(f"line {i} about knee pain and limited walking" for i in range(200))
        doc = ExtractedDocument(
            filename="scan.pdf", pages=[DocumentPage("scan.pdf", 1, lines)]
        )
        paragraphs = paragraph_index(doc)
        self.assertGreater(len(paragraphs), 1)
        self.assertTrue(all(p.label == "scan.pdf p.1" for p in paragraphs))

    def test_short_blocks_are_left_whole(self) -> None:
        doc = ExtractedDocument(
            filename="note.pdf",
            pages=[DocumentPage("note.pdf", 1, "A single short clinical note about pain.")],
        )
        self.assertEqual(len(paragraph_index(doc)), 1)


class TestPdfExtraction(unittest.TestCase):
    def test_blank_pages_are_reported_not_dropped(self) -> None:
        from app.documents import _extract_pdf

        data = _pdf_bytes(["Patient reports knee pain since 2014.", "", "Pain 7/10 today."])
        doc = _extract_pdf("records.pdf", data)
        self.assertEqual(doc.total_pages, 3)
        self.assertEqual([p.page for p in doc.pages], [1, 3])
        self.assertEqual(doc.unreadable_pages, [2])
        self.assertEqual(doc.unreadable_count, 1)
        self.assertEqual(doc.source_page_count, 3)

    def test_a_password_protected_pdf_names_the_problem(self) -> None:
        """pypdf raises FileNotDecryptedError on page access; that must not escape."""
        from pypdf import PdfWriter

        from app.documents import _extract_pdf

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.encrypt("secret")
        buffer = io.BytesIO()
        writer.write(buffer)

        with self.assertRaises(ExtractionError) as raised:
            _extract_pdf("locked.pdf", buffer.getvalue())
        self.assertIn("password", str(raised.exception))

    def test_a_non_pdf_named_pdf_is_an_extraction_error(self) -> None:
        from app.documents import _extract_pdf

        with self.assertRaises(ExtractionError):
            _extract_pdf("fake.pdf", b"this is not a pdf at all")

    def test_repeated_source_lines_are_preserved(self) -> None:
        from app.documents import _extract_pdf

        page = "VA.gov | My HealtheVet — medical records\nKnee pain noted on exam {n}.\nPage {n} of 5"
        data = _pdf_bytes([page.format(n=i) for i in range(1, 6)])
        doc = _extract_pdf("va.pdf", data)
        self.assertIn("VA.gov | My HealtheVet", doc.full_text)
        for index in range(1, 6):
            self.assertIn(f"Knee pain noted on exam {index}.", doc.full_text)

    def test_stripping_needs_enough_pages_to_be_meaningful(self) -> None:
        pages = [
            DocumentPage("short.pdf", i, "Repeated line\nReal content here.") for i in (1, 2)
        ]
        stripped = strip_running_headers(pages)
        self.assertEqual([p.text for p in stripped], [p.text for p in pages])

    def test_a_date_line_is_never_stripped_as_boilerplate(self) -> None:
        # A date that repeats on every page (same-day encounter stamp) is content:
        # removing it would delete the encounter date from the record.
        pages = [
            DocumentPage("day.pdf", i, f"2020-03-14\nNote body {i}.")
            for i in range(1, 6)
        ]
        stripped = strip_running_headers(pages)
        self.assertTrue(all("2020-03-14" in p.text for p in stripped))


class TestBlockAddressedText(unittest.TestCase):
    def test_long_text_is_addressable(self) -> None:
        text = clean_text("\n\n".join(f"Paragraph {i} about chronic pain." for i in range(200)))
        doc = document_from_text("notes.docx", text)
        self.assertEqual(doc.pagination, BLOCK)
        self.assertGreater(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].kind, BLOCK)
        self.assertTrue(doc.pages[0].label.endswith("b.1"))
        self.assertIn("[notes.docx — block 1]", doc.page_labelled_text())

    def test_short_text_stays_a_single_page(self) -> None:
        doc = document_from_text("short.txt", "One clinical sentence about knee pain.")
        self.assertEqual(doc.pagination, PAGE)
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].label, "short.txt p.1")


class TestChunkCitations(unittest.TestCase):
    def _doc(self, filename: str, pages: int) -> ExtractedDocument:
        return ExtractedDocument(
            filename=filename,
            pages=[
                DocumentPage(filename, number, f"Page {number} body. " + ("pain noted " * 40))
                for number in range(1, pages + 1)
            ],
            total_pages=pages,
        )

    def test_chunk_knows_which_pages_it_covers(self) -> None:
        doc = self._doc("clinic.pdf", 4)
        chunks = chunk_page_labelled_text(doc.page_labelled_text(), max_chars=1_200)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.pages, f"{chunk.label} lost its page markers")
            self.assertTrue(chunk.source_hint.startswith("clinic.pdf p."))

    def test_a_span_is_compressed_into_a_range(self) -> None:
        doc = self._doc("labs.pdf", 6)
        chunks = chunk_page_labelled_text(doc.page_labelled_text(), max_chars=20_000)
        self.assertIn("labs.pdf p.1-p.6", chunks[0].source_hint)

    def test_a_chunk_spanning_two_files_names_both(self) -> None:
        first = self._doc("a.pdf", 2)
        second = self._doc("b.pdf", 2)
        text = first.page_labelled_text() + "\n\n" + second.page_labelled_text()
        chunks = chunk_page_labelled_text(text, max_chars=100_000)
        self.assertIn("a.pdf", chunks[0].source_hint)
        self.assertIn("b.pdf", chunks[0].source_hint)

    def test_text_without_markers_falls_back_to_the_chunk_label(self) -> None:
        chunks = chunk_page_labelled_text("plain text with no page markers at all")
        self.assertEqual(chunks[0].source_hint, "chunk 1/1")


class TestChunkBudgetIsBounded(unittest.TestCase):
    """A chunk budget too small to cut with must not become a chunk explosion.

    After a hard cut the next chunk starts at ``end - CHUNK_OVERLAP_CHARS``, so a
    budget at or below the overlap advances the cursor by one character per chunk:
    measured, ``max_chars=8`` produced exactly one chunk per character of input
    (1,048,5xx chunks per MB of record text). On a 5,000-page bundle that is ~12
    million chunks of up to ``max_chars`` characters each — gigabytes of ``Chunk``
    objects in the Streamlit worker — reached from a plausible typo for the default
    (``VA_LSE_DIGEST_CHUNK_CHARS=8`` for ``8000``). Both cutters floor the budget,
    and ``config`` floors the env knob into the same band, so the typo costs a
    slower run rather than a dead process.
    """

    @staticmethod
    def _doc(pages: int = 8) -> ExtractedDocument:
        return ExtractedDocument(
            filename="bundle.pdf",
            pages=[
                DocumentPage("bundle.pdf", number, f"Page {number} body. " + ("pain noted " * 200))
                for number in range(1, pages + 1)
            ],
            total_pages=pages,
        )

    def test_a_sub_overlap_budget_is_floored_not_honoured(self) -> None:
        text = "A" * 100_000
        for absurd in (-10, 0, 1, 8, CHUNK_OVERLAP_CHARS - 1, MIN_CHUNK_CHARS - 1):
            chunks = chunk_page_labelled_text(text, max_chars=absurd)
            self.assertLessEqual(
                len(chunks),
                len(text) // (MIN_CHUNK_CHARS - CHUNK_OVERLAP_CHARS) + 2,
                msg=f"max_chars={absurd} produced {len(chunks)} chunks",
            )
            self.assertLessEqual(max(len(chunk.text) for chunk in chunks), MIN_CHUNK_CHARS)

    def test_the_floor_leaves_a_usable_budget_alone(self) -> None:
        text = "A" * 60_000
        # A hard cut yields a chunk of exactly the budget (ISSUE-011), never
        # budget + 1 — the old off-by-one made the effective budget drift one
        # character per cut.
        self.assertEqual(
            max(len(c.text) for c in chunk_page_labelled_text(text, max_chars=MIN_CHUNK_CHARS)),
            MIN_CHUNK_CHARS,
        )
        self.assertEqual(
            max(len(c.text) for c in chunk_page_labelled_text(text, max_chars=4 * MIN_CHUNK_CHARS)),
            4 * MIN_CHUNK_CHARS,
        )

    def test_both_cutters_floor_identically(self) -> None:
        """The floor belongs to both cutters, so a sub-overlap budget cannot make
        them disagree — and neither can un-cleaned pages.

        ``_doc``'s pages deliberately end in a space (what PDF extraction emits, and
        exactly what the byte-equality property test in ``test_core`` sidesteps by
        feeding the cutters pre-cleaned pages). ``page_labelled_text`` strips each
        page so the parts' edges cannot interact with a seam; without that strip the
        joined path kept ``"…body \n\n[marker]"`` where the streamer produced
        ``"…body\n\n[marker]"``.
        """
        doc = self._doc()
        reference = []
        for budget in (8, MIN_CHUNK_CHARS, 4000):
            reference = [
                c.text for c in chunk_page_labelled_text(doc.page_labelled_text(), max_chars=budget)
            ]
            streamed = [c.text for c in iter_page_labelled_chunks(doc.pages, max_chars=budget)]
            self.assertEqual(reference, streamed, msg=f"max_chars={budget}")
        self.assertLess(len(reference), 60)

    def test_the_env_knob_is_clamped_into_the_same_band(self) -> None:
        self.assertEqual(config._MIN_DIGEST_CHUNK_CHARS, MIN_CHUNK_CHARS)
        self.assertGreaterEqual(config.DIGEST_CHUNK_CHARS, MIN_CHUNK_CHARS)
        self.assertLessEqual(config.DIGEST_CHUNK_CHARS, 100_000)
        cases = {"8": MIN_CHUNK_CHARS, "0": MIN_CHUNK_CHARS, "999999999": 100_000, "4000": 4000}
        for raw, expected in cases.items():
            with patch.dict(os.environ, {"VA_LSE_CHUNK_BAND_PROBE": raw}):
                self.assertEqual(
                    config._bounded_int_env(
                        "VA_LSE_CHUNK_BAND_PROBE", 8000, low=MIN_CHUNK_CHARS, high=100_000
                    ),
                    expected,
                    msg=f"env value {raw}",
                )


class TestDuplicatePages(unittest.TestCase):
    def _page(self, number: int, header: str) -> DocumentPage:
        body = " ".join(
            f"sentence {i} about chronic knee pain and limited walking distance"
            for i in range(30)
        )
        return DocumentPage("bundle.pdf", number, f"{header}\n{body}")

    def test_an_exact_reprint_is_skipped_and_named(self) -> None:
        doc = ExtractedDocument(
            filename="bundle.pdf",
            pages=[
                self._page(1, "VA record page 1"),
                DocumentPage("bundle.pdf", 2, "Entirely different note about tinnitus."),
                self._page(3, "VA record page 1"),
            ],
            total_pages=3,
            unreadable_pages=[9],
        )
        unique, duplicates = _dedupe_pages([doc])
        self.assertEqual([p.page for p in unique[0].pages], [1, 2])
        self.assertEqual(
            duplicates,
            [{"document": "bundle.pdf", "page": 3, "duplicate_of": "bundle.pdf p.1"}],
        )
        # Coverage metadata survives deduplication, or the report loses it.
        self.assertEqual(unique[0].total_pages, 3)
        self.assertEqual(unique[0].unreadable_pages, [9])
        self.assertEqual([p.page for p in doc.pages], [1, 2, 3])

    def test_different_headers_are_not_assumed_to_be_duplicates(self) -> None:
        doc = ExtractedDocument(
            filename="bundle.pdf",
            pages=[self._page(1, "VA record page 1"), self._page(3, "VA record page 3")],
        )
        unique, duplicates = _dedupe_pages([doc])
        self.assertEqual([p.page for p in unique[0].pages], [1, 3])
        self.assertEqual(duplicates, [])

    def test_distinct_pages_are_kept(self) -> None:
        doc = ExtractedDocument(
            filename="bundle.pdf",
            pages=[
                DocumentPage("bundle.pdf", 1, "Knee pain after lifting a pallet."),
                DocumentPage("bundle.pdf", 2, "Tinnitus diagnosed in service."),
            ],
            total_pages=2,
        )
        unique, duplicates = _dedupe_pages([doc])
        self.assertEqual(len(unique[0].pages), 2)
        self.assertEqual(duplicates, [])

    def test_numeric_and_punctuation_only_clinical_lines_are_preserved(self) -> None:
        for first, second in [("85", "45"), ("5.0", "50"), ("+", "-"), ("120/80", "120/90")]:
            with self.subTest(first=first, second=second):
                pages = [
                    DocumentPage("labs.pdf", 1, f"Pulmonary function test\nFEV1 percent predicted\n{first}\n"),
                    DocumentPage("labs.pdf", 2, f"Pulmonary function test\nFEV1 percent predicted\n{second}\n"),
                ]
                unique, duplicates = _dedupe_pages([ExtractedDocument("labs.pdf", pages)])
                self.assertEqual(unique[0].pages, pages)
                self.assertEqual(duplicates, [])

    def test_similar_templates_preserve_clinical_differences(self) -> None:
        changes = [
            ("Patient denies chest pain.", "Patient reports chest pain."),
            ("Visit date: 2020-01-01", "Visit date: 2025-01-01"),
            ("Dose: 5 mg daily.", "Dose: 50 mg daily."),
            ("Pain score: 1/10", "Pain score: 8/10"),
            ("Measurement: 1.5", "Measurement: 15"),
            ("Result: ms", "Result: MS"),
        ]
        for first, second in changes:
            with self.subTest(first=first, second=second):
                pages = [self._page(1, first), self._page(2, second)]
                unique, duplicates = _dedupe_pages([ExtractedDocument("bundle.pdf", pages)])
                self.assertEqual(unique[0].pages, pages)
                self.assertEqual(duplicates, [])

    def test_differences_after_the_old_4000_word_limit_survive(self) -> None:
        prefix = " ".join(f"template{i}" for i in range(4500))
        pages = [
            DocumentPage("bundle.pdf", 1, prefix + "\nNo oxygen required."),
            DocumentPage("bundle.pdf", 2, prefix + "\nContinuous oxygen required."),
        ]
        unique, duplicates = _dedupe_pages([ExtractedDocument("bundle.pdf", pages)])
        self.assertEqual(unique[0].pages, pages)
        self.assertEqual(duplicates, [])

    def test_whitespace_and_repetition_are_not_discarded(self) -> None:
        for first, second in [
            ("A  B\n1  2", "A B 1 2"),
            ("knee pain noted on exam " * 8, "knee pain noted on exam " * 9),
        ]:
            with self.subTest(first=first):
                pages = [DocumentPage("a.txt", 1, first), DocumentPage("a.txt", 2, second)]
                unique, duplicates = _dedupe_pages([ExtractedDocument("a.txt", pages)])
                self.assertEqual(unique[0].pages, pages)
                self.assertEqual(duplicates, [])

    def test_only_newline_encoding_is_normalized(self) -> None:
        text = "Pulmonary function test\nFEV1 percent predicted\n45\n"
        pages = [
            DocumentPage("a.txt", 1, text, kind=BLOCK),
            DocumentPage("a.txt", 2, text.replace("\n", "\r\n"), kind=BLOCK),
            DocumentPage("a.txt", 3, text.replace("\n", "\r"), kind=BLOCK),
        ]
        doc = ExtractedDocument("a.txt", pages, total_pages=3, pagination=BLOCK)
        unique, duplicates = _dedupe_pages([doc])
        self.assertEqual(unique[0].pages, pages[:1])
        self.assertEqual(unique[0].pagination, BLOCK)
        self.assertEqual(len(duplicates), 2)
        self.assertTrue(all(row["duplicate_of"] == "a.txt b.1" for row in duplicates))


class TestFactCitations(unittest.TestCase):
    def test_citation_parsing_handles_the_new_shapes(self) -> None:
        self.assertEqual(_parse_citation("clinic.pdf p.7"), ("clinic.pdf", 7))
        self.assertEqual(_parse_citation("clinic.pdf p.3-p.9"), ("clinic.pdf", 3))
        self.assertEqual(_parse_citation("notes.docx b.2"), ("notes.docx", 2))
        self.assertEqual(_parse_citation("[clinic.pdf — page 4]"), ("clinic.pdf", 4))
        # Unresolvable free text yields no page rather than a guessed one.
        self.assertEqual(_parse_citation("chunk 2/9"), ("", 0))
        self.assertEqual(_parse_citation("a.pdf p.3; b.pdf p.1"), ("", 0))

    def test_the_models_own_page_wins_over_the_chunk_span(self) -> None:
        fact = _fact_from_raw(
            {"description": "Knee pain.", "source": "clinic.pdf p.7"},
            "clinic.pdf p.3-p.9",
            document="clinic.pdf",
            page=3,
            section="Problem list",
        )
        assert fact is not None
        self.assertEqual((fact.document, fact.page), ("clinic.pdf", 7))

    def test_an_unresolved_source_falls_back_to_the_chunks_pages(self) -> None:
        fact = _fact_from_raw(
            {"description": "Knee pain.", "source": "chunk 2/9"},
            "clinic.pdf p.3-p.9",
            document="clinic.pdf",
            page=3,
            section="Problem list",
        )
        assert fact is not None
        self.assertEqual((fact.document, fact.page), ("clinic.pdf", 3))
        self.assertEqual(fact.section, "Problem list")

    def test_a_fact_without_a_description_is_dropped(self) -> None:
        self.assertIsNone(_fact_from_raw({"source": "a.pdf p.1"}, "a.pdf p.1"))


class TestCitationSelfCheck(unittest.TestCase):
    def _doc(self) -> ExtractedDocument:
        return ExtractedDocument(
            filename="clinic.pdf",
            pages=[
                DocumentPage(
                    "clinic.pdf",
                    1,
                    "Patient reports knee pain when walking upstairs since 2014.",
                ),
                DocumentPage("clinic.pdf", 2, "Tinnitus noted; audiology referral placed."),
            ],
            total_pages=2,
        )

    def _fact(self, page: int, quote: str) -> MedicalFact:
        return MedicalFact(
            "2020-01", "symptom", "Knee pain.", "clinic.pdf p.1", quote, document="clinic.pdf",
            page=page,
        )

    def test_a_quote_found_on_its_page_is_verified(self) -> None:
        report = verify_citations(
            [self._fact(1, "knee pain when walking upstairs")], [self._doc()]
        )
        self.assertEqual((report["checked"], report["missing"]), (1, 0))
        self.assertEqual(report["verified_ratio"], 1.0)

    def test_a_quote_not_on_its_page_is_flagged_with_an_example(self) -> None:
        report = verify_citations([self._fact(2, "knee pain when walking upstairs")], [self._doc()])
        self.assertEqual(report["checked"], 1)
        self.assertEqual(report["missing"], 1)
        self.assertEqual(report["examples"][0]["page"], 2)

    def test_uncheckable_facts_are_counted_as_skipped(self) -> None:
        facts = [
            self._fact(1, "knee"),  # too short to be meaningful
            MedicalFact("2020-01", "other", "No page.", "chunk 1/2", "walking upstairs since 2014"),
            MedicalFact(
                "2020-01", "other", "No quote.", "clinic.pdf p.1", "", document="clinic.pdf", page=1
            ),
        ]
        report = verify_citations(facts, [self._doc()])
        self.assertEqual(report["checked"], 0)
        self.assertEqual(report["skipped"], 3)


class TestCoverageReporting(unittest.TestCase):
    def test_coverage_ratio_counts_unreadable_pages(self) -> None:
        digest = MedicalDigest(pages_in_files=100, unreadable_pages=25)
        self.assertAlmostEqual(digest.coverage_ratio, 0.75)

    def test_coverage_ratio_is_total_when_page_counts_are_unknown(self) -> None:
        self.assertEqual(MedicalDigest().coverage_ratio, 1.0)

    def test_keyword_overlap_separates_wording_from_silence(self) -> None:
        digest = MedicalDigest(
            facts=[MedicalFact("2020-01", "symptom", "Left knee pain on stairs.", "a.pdf p.1")]
        )
        self.assertGreater(digest.keyword_overlap("knee pain on stairs"), 0.0)
        self.assertEqual(digest.keyword_overlap("torn rotator cuff"), 0.0)

    def test_element_coverage_maps_facts_onto_statement_elements(self) -> None:
        digest = MedicalDigest(
            facts=[
                MedicalFact("2020-01", "diagnosis", "Lumbar strain.", "a.pdf p.1"),
                MedicalFact("2020-01", "in_service_event", "Injury on active duty.", "a.pdf p.2"),
                MedicalFact("2020-01", "other", "Unclear.", "a.pdf p.3"),
            ]
        )
        coverage = digest.element_coverage()
        self.assertEqual(coverage["current_diagnosis"], 1)
        self.assertEqual(coverage["in_service_event"], 1)
        self.assertEqual(coverage["buddy_observable"], 0)
        self.assertEqual(set(coverage), set(digest.element_coverage()))


class TestStatementElements(unittest.TestCase):
    def test_a_medical_opinion_is_nexus_evidence_whatever_its_type(self) -> None:
        fact = MedicalFact(
            "2019-01",
            "diagnosis",
            "Lumbar strain.",
            "a.pdf p.1",
            "at least as likely as not caused by service",
        )
        self.assertEqual(statement_element_for(fact), "nexus")

    def test_types_map_to_their_element(self) -> None:
        cases = {
            "diagnosis": "current_diagnosis",
            "symptom": "severity_frequency",
            "medication": "treatment_history",
            "functional_limitation": "functional_impact",
            "observable_behavior": "buddy_observable",
            "in_service_event": "in_service_event",
        }
        for fact_type, element in cases.items():
            with self.subTest(fact_type=fact_type):
                self.assertEqual(
                    statement_element_for(
                        MedicalFact("2020-01", fact_type, "Description.", "a.pdf p.1")
                    ),
                    element,
                )

    def test_an_unknown_type_is_other(self) -> None:
        self.assertEqual(
            statement_element_for(MedicalFact("2020-01", "", "Description.", "a.pdf p.1")),
            "other",
        )


class TestVAGovSections(unittest.TestCase):
    def _doc(self, pages: list[str]) -> ExtractedDocument:
        return ExtractedDocument(
            filename="va_records.pdf",
            pages=[
                DocumentPage("va_records.pdf", index, text)
                for index, text in enumerate(pages, start=1)
            ],
            total_pages=len(pages),
        )

    def test_headings_are_mapped_and_carried_forward(self) -> None:
        doc = self._doc(
            [
                "Download your medical records\nPatient information\nName: Test",
                "Problem list\nChronic knee pain.",
                "Knee pain continues.",
                "Medications\nIbuprofen 400mg",
            ]
        )
        mapping = section_map(doc)
        self.assertEqual(mapping[1], "Patient information")
        self.assertEqual(mapping[2], "Problem list")
        self.assertEqual(mapping[3], "Problem list")  # carried forward
        self.assertEqual(mapping[4], "Medications")

    def test_a_page_mentioning_a_heading_mid_sentence_is_not_a_heading(self) -> None:
        doc = self._doc(["The provider discussed your medications and allergies today."])
        self.assertEqual(section_map(doc), {})

    def test_pages_before_any_heading_map_to_nothing(self) -> None:
        doc = self._doc(["Random administrative cover page.", "Vitals\nBP 120/80"])
        mapping = section_map(doc)
        self.assertNotIn(1, mapping)
        self.assertEqual(mapping[2], "Vitals")


class TestDateHygiene(unittest.TestCase):
    def test_page_dates_are_extracted_without_month_prefixes(self) -> None:
        found = _dates_in_text("Visit 2019-04-17. Labs 2020-05 and Jan 2021.")
        import json
        anchors = [json.loads(item) for item in found]
        self.assertEqual([item["normalized"] for item in anchors], ["2019-04-17", "2020-05", "2021-01"])
        self.assertEqual([item["precision"] for item in anchors], ["day", "month", "month"])

    def test_text_without_dates_yields_nothing(self) -> None:
        self.assertEqual(_dates_in_text("No dates on this page at all."), [])


class _StubLLM:
    """Minimal LLMClient surface used by ``_llm_infer_undated``."""

    fast_model = "fast-model"

    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []
        self._settings = type("_S", (), {"model_fast": "fast-model"})()

    def chat_json(self, system: str, user: str, **kwargs: object) -> object:
        self.calls.append({"user": user, **kwargs})
        if not self.responses:
            raise RuntimeError("no scripted response")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class TestUndatedInference(unittest.TestCase):
    def _facts(self, count: int) -> list[MedicalFact]:
        return [
            MedicalFact("unknown", "symptom", f"description {i}", "a.pdf p.1")
            for i in range(count)
        ]

    def test_batches_are_bounded(self) -> None:
        with patch("app.medical_review.config.UNDATED_FACT_BATCH_SIZE", 4):
            llm = _StubLLM(
                [
                    {"dates": [{"index": i, "date": "2019"} for i in range(4)]},
                    {"dates": [{"index": i, "date": "2020"} for i in range(4)]},
                ]
            )
            inferred = _llm_infer_undated(llm, self._facts(8))
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(inferred[0][0], "2019-01-01")
        self.assertEqual(inferred[7][0], "2020-01-01")

    def test_a_truncated_batch_does_not_lose_the_other_rows(self) -> None:
        with patch("app.medical_review.config.UNDATED_FACT_BATCH_SIZE", 4):
            llm = _StubLLM(
                [
                    {"dates": [{"index": 0, "date": "2019"}, {"index": "bad", "date": "2020"},
                               "not-a-row", {"index": 9, "date": "2021"}]},
                ]
            )
            inferred = _llm_infer_undated(llm, self._facts(4))
        self.assertEqual(inferred[0][0], "2019-01-01")
        self.assertNotIn(9, inferred)

    def test_a_failed_call_is_retried_once(self) -> None:
        with patch("app.medical_review.config.UNDATED_FACT_BATCH_SIZE", 4):
            llm = _StubLLM(
                [
                    RuntimeError("network down"),
                    {"dates": [{"index": 0, "date": "2018"}]},
                ]
            )
            inferred = _llm_infer_undated(llm, self._facts(4))
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(inferred[0][0], "2018-01-01")

    def test_a_permanently_failing_batch_is_dropped_not_raised(self) -> None:
        with patch("app.medical_review.config.UNDATED_FACT_BATCH_SIZE", 2):
            llm = _StubLLM([RuntimeError("down"), RuntimeError("down"), {"dates": []}])
            inferred = _llm_infer_undated(llm, self._facts(4))
        self.assertEqual(inferred, {})

    def test_no_facts_means_no_call(self) -> None:
        llm = _StubLLM([])
        self.assertEqual(_llm_infer_undated(llm, []), {})
        self.assertEqual(llm.calls, [])


class TestTabularRowNormalization(unittest.TestCase):
    """Lab/vitals rows arrive as padded columns; the model must not guess which
    value belongs to which label. Splitting on the column gaps keeps them adjacent."""

    def test_padded_columns_become_delimited_fields(self) -> None:
        row = "2020-05-14    A1c           7.2 %      H"
        self.assertEqual(normalize_tabular_rows(row), "2020-05-14 | A1c | 7.2 % | H")

    def test_prose_is_untouched(self) -> None:
        prose = "The veteran reports left knee pain that locks when walking."
        self.assertEqual(normalize_tabular_rows(prose), prose)

    def test_a_two_field_line_is_left_alone(self) -> None:
        line = "Medication                 Aspirin"
        self.assertEqual(normalize_tabular_rows(line), line)

    def test_a_padded_sentence_is_left_alone(self) -> None:
        line = "Hospitalized    in 2019.    Discharged 2020."
        self.assertEqual(normalize_tabular_rows(line), line)

    def test_line_structure_is_preserved(self) -> None:
        text = "Problem list\n2020-05-14    Knee strain     Active"
        self.assertEqual(
            normalize_tabular_rows(text),
            "Problem list\n2020-05-14 | Knee strain | Active",
        )


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


class _Uploaded:
    """Minimal UploadedFile stand-in (name + bytes)."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.size = len(data)
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestArchiveUploads(unittest.TestCase):
    """A folder of records handed back as a .zip is the natural upload; expansion
    is bounded at every step because the archive is untrusted input."""

    def test_a_zip_contributes_its_members_as_separate_documents(self) -> None:
        payload = _zip_bytes(
            {
                "bundle/notes.txt": b"Knee pain noted during the visit.",
                "bundle/labs.txt": b"A1c 7.2 percent in May 2020.",
            }
        )
        documents, skipped = extract_uploaded_documents([_Uploaded("records.zip", payload)])
        self.assertEqual(
            [d.filename for d in documents],
            ["records/bundle/notes.txt", "records/bundle/labs.txt"],
        )
        self.assertEqual(skipped, [])

    def test_a_member_is_cited_by_its_path_inside_the_archive(self) -> None:
        payload = _zip_bytes({"labs.txt": b"A1c 7.2 in May 2020."})
        documents, _ = extract_uploaded_documents([_Uploaded("records.zip", payload)])
        self.assertEqual(documents[0].filename, "records/labs.txt")
        self.assertTrue(documents[0].pages[0].label.startswith("records/labs.txt "))

    def test_unsupported_and_nested_members_are_named_not_expanded(self) -> None:
        payload = _zip_bytes(
            {
                "notes.txt": b"Knee pain.",
                "photo.jpg": b"\xff\xd8\xff",
                "later.zip": _zip_bytes({"inner.txt": b"inner"}),
            }
        )
        documents, skipped = extract_uploaded_documents([_Uploaded("records.zip", payload)])
        self.assertEqual([d.filename for d in documents], ["records/notes.txt"])
        self.assertEqual(len(skipped), 2)
        self.assertTrue(any("photo.jpg" in message for message in skipped))
        self.assertTrue(any("later.zip" in message and "nested" in message for message in skipped))

    def test_unreadable_bookkeeping_members_are_reported(self) -> None:
        payload = _zip_bytes(
            {
                "__MACOSX/._notes.txt": b"\x00\x05\x16\x07Synthetic binary sidecar",
                ".DS_Store": b"junk",
                "notes.txt": b"Knee pain.",
            }
        )
        documents, skipped = extract_uploaded_documents([_Uploaded("records.zip", payload)])
        self.assertEqual([d.filename for d in documents], ["records/notes.txt"])
        self.assertEqual(len(skipped), 2)
        self.assertTrue(any("__MACOSX/._notes.txt" in message for message in skipped))
        self.assertTrue(any(".DS_Store" in message for message in skipped))

    def test_a_zip_in_a_local_folder_is_expanded_the_same_way(self) -> None:
        with TemporaryDirectory() as tmp:
            Path(tmp, "records.zip").write_bytes(_zip_bytes({"notes.txt": b"Knee pain."}))
            documents, skipped = records_from_local_path(tmp)
        self.assertEqual([d.filename for d in documents], ["records/notes.txt"])
        self.assertEqual(skipped, [])

    def test_too_many_members_is_refused_with_the_limit_named(self) -> None:
        payload = _zip_bytes({f"f{i}.txt": b"x" for i in range(3)})
        with patch("app.documents.config.ZIP_MAX_MEMBERS", 2):
            with self.assertRaises(ExtractionError) as ctx:
                archive_members("records.zip", payload)
        self.assertIn("2", str(ctx.exception))

    def test_an_oversized_member_is_skipped_and_the_rest_are_kept(self) -> None:
        payload = _zip_bytes({"big.txt": b"a" * 5000, "small.txt": b"Knee pain."})
        with patch("app.documents.config.ZIP_MAX_MEMBER_BYTES", 1000):
            members, skipped = archive_members("records.zip", payload)
        self.assertEqual([label for label, _ in members], ["records/small.txt"])
        self.assertEqual(len(skipped), 1)
        self.assertIn("big.txt", skipped[0])

    def test_a_high_compression_member_is_not_a_plausible_records_file(self) -> None:
        payload = _zip_bytes({"bomb.txt": b"\x00" * 200_000})
        with patch("app.documents.config.ZIP_MAX_COMPRESSION_RATIO", 10.0):
            members, skipped = archive_members("records.zip", payload)
        self.assertEqual(members, [])
        self.assertEqual(len(skipped), 1)
        self.assertIn("compression ratio", skipped[0])

    def test_expanding_past_the_total_bound_aborts_the_whole_archive(self) -> None:
        payload = _zip_bytes({"a.txt": b"a" * 400, "b.txt": b"b" * 400})
        with patch("app.documents.config.ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES", 500):
            with self.assertRaises(ExtractionError) as ctx:
                archive_members("records.zip", payload)
        self.assertIn("smaller batches", str(ctx.exception))

    def test_a_file_that_is_not_an_archive_has_a_fixed_policy_refusal(self) -> None:
        with self.assertRaises(ExtractionError) as ctx:
            archive_members("records.zip", b"not a zip at all")
        self.assertIn("ZIP package header", str(ctx.exception))

    def test_an_archive_with_no_files_at_all_is_refused(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("empty/", b"")
        with self.assertRaises(ExtractionError) as ctx:
            archive_members("records.zip", buffer.getvalue())
        self.assertIn("no record files", str(ctx.exception))

    def test_an_archive_of_only_unsupported_files_reports_each_one(self) -> None:
        payload = _zip_bytes({"photo.jpg": b"\xff\xd8\xff"})
        documents, skipped = extract_uploaded_documents([_Uploaded("records.zip", payload)])
        self.assertEqual(documents, [])
        self.assertEqual(len(skipped), 1)


class TestCrossSourceCorroboration(unittest.TestCase):
    """A page reprinted inside one bundle is a duplicate; the same page arriving
    from two sources is corroboration, which a statement can lean harder on."""

    def _doc(self, name: str, texts: list[str]) -> ExtractedDocument:
        return ExtractedDocument(
            filename=name,
            pages=[
                DocumentPage(filename=name, page=index + 1, text=text)
                for index, text in enumerate(texts)
            ],
        )

    def test_a_page_repeated_inside_one_file_is_only_a_duplicate(self) -> None:
        doc = self._doc("bundle.pdf", ["Knee pain on exam.", "Knee pain on exam."])
        _, duplicates = _dedupe_pages([doc])
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(_cross_source_corroborations(duplicates), [])

    def test_the_same_page_from_two_files_counts_as_corroboration(self) -> None:
        page = "Knee pain on exam. Range of motion limited to 90 degrees."
        _, duplicates = _dedupe_pages([self._doc("clinic.pdf", [page]), self._doc("va.gov.pdf", [page])])
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(
            _cross_source_corroborations(duplicates),
            [{"document": "va.gov.pdf", "page": 1, "also_in": "clinic.pdf"}],
        )

    def test_a_block_addressed_origin_has_its_suffix_stripped(self) -> None:
        same_file = [{"document": "notes.docx", "page": 3, "duplicate_of": "notes.docx b.3"}]
        self.assertEqual(_cross_source_corroborations(same_file), [])
        other_file = [{"document": "va.gov.pdf", "page": 3, "duplicate_of": "notes.docx b.3"}]
        self.assertEqual(
            _cross_source_corroborations(other_file),
            [{"document": "va.gov.pdf", "page": 3, "also_in": "notes.docx"}],
        )


class TestCoverageReportAdditions(unittest.TestCase):
    def test_corroborated_pages_are_named(self) -> None:
        digest = MedicalDigest(
            corroborated_pages=[{"document": "va.gov.pdf", "page": 4, "also_in": "clinic.pdf"}]
        )
        text = " ".join(coverage_lines(digest))
        self.assertIn("va.gov.pdf p.4", text)
        self.assertIn("corroborated", text)

    def test_a_capped_digest_declares_what_it_could_not_keep(self) -> None:
        digest = MedicalDigest(facts_dropped_by_cap=37)
        text = " ".join(coverage_lines(digest))
        self.assertIn("37", text)
        self.assertIn("VA_LSE_MAX_DIGEST_FACTS", text)

    def test_a_complete_run_declares_neither(self) -> None:
        digest = MedicalDigest(
            facts=[MedicalFact("2020-01-01", "symptom", "Knee pain", "a.pdf p.1")]
        )
        text = " ".join(coverage_lines(digest))
        self.assertNotIn("corroborated", text)
        self.assertNotIn("Digest capped", text)


class TestMergeToleratesFastFailRejections(unittest.TestCase):
    """A merge worker rejected fast (breaker OPEN / queue full) is a "pause",
    not a verdict on the merge: the raw facts ride through, like an ordinary
    merge failure. 2026-09-23: during a provider degradation the tail of a 429
    storm opened the breaker and one worker's CircuitBreakerOpenError — not an
    LLMError — escaped this pool and killed the whole final phase with 5,972
    raw facts in hand.
    """

    def _facts(self, count: int) -> list[MedicalFact]:
        return [
            MedicalFact(
                "2020-01-01", "symptom", f"fast-fail fact {index}", "a.pdf p.1",
                document="a.pdf", page=1,
            )
            for index in range(count)
        ]

    def test_a_breaker_open_rejection_keeps_the_raw_facts_instead_of_aborting(self) -> None:
        facts = self._facts(4)
        llm = _StubLLM([CircuitBreakerOpenError("circuit breaker 'llm' is OPEN")])
        self.assertEqual(_merge_facts(llm, MedicalDigest(facts=facts)), facts)

    def test_a_queue_full_rejection_keeps_the_raw_facts_instead_of_aborting(self) -> None:
        facts = self._facts(4)
        llm = _StubLLM([QueueFullError("concurrency queue at capacity")])
        self.assertEqual(_merge_facts(llm, MedicalDigest(facts=facts)), facts)


class TestDigestCapAccounting(unittest.TestCase):
    def _facts(self, count: int) -> list[MedicalFact]:
        return [
            MedicalFact(
                "2020-01-01", "symptom", f"distinct fact {index}", "a.pdf p.1",
                document="a.pdf", page=1,
            )
            for index in range(count)
        ]

    def test_prompt_cap_does_not_drop_facts_from_a_small_merge(self) -> None:
        facts = self._facts(3)
        digest = MedicalDigest(facts=facts)
        llm = _StubLLM([{"facts": [vars(fact) for fact in facts]}])
        with patch("app.medical_review.config.MAX_DIGEST_FACTS", 2):
            kept = _merge_facts(llm, digest)
        self.assertEqual(kept, facts)
        self.assertEqual(digest.facts_dropped_by_cap, 0)

    def test_a_digest_within_the_cap_reports_nothing_dropped(self) -> None:
        facts = self._facts(2)
        digest = MedicalDigest(facts=facts)
        llm = _StubLLM([{"facts": [vars(fact) for fact in facts]}])
        with patch("app.medical_review.config.MAX_DIGEST_FACTS", 1500):
            _merge_facts(llm, digest)
        self.assertEqual(digest.facts_dropped_by_cap, 0)


if __name__ == "__main__":
    unittest.main()
