"""Unit tests for the app/views layer — mocked Streamlit, no AppTest.

Locks the app↔views boundary without spinning up the whole Streamlit runtime:
pure helpers run directly; st-touching helpers run under a MagicMock ``st``
plus a fake session_state dict.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests import hermetic  # noqa: E402,F401  (hermetic test session; see tests/hermetic.py)
from tests.rubric_fixtures import scored_result_fields
from tests.topic_fixtures import topic_result_fields

from app.documents import document_from_text
from app.preflight import BLOCKED, OK, UNVERIFIED, Verdict  # noqa: E402
from app.usage import UsageTracker  # noqa: E402


def _fake_streamlit() -> tuple[MagicMock, dict]:
    """Return (st_mock, session_dict) wired so st.session_state is a real dict.

    The dict subclass mirrors Streamlit's SessionState, which supports both
    item access (``st.session_state["k"]``) and attribute access
    (``st.session_state.settings``).
    """
    st_mock = MagicMock()

    class _SessionState(dict):
        def __getattr__(self, name: str):  # noqa: ANN202 - dict passthrough
            try:
                return self[name]
            except KeyError as exc:  # mirror attribute semantics
                raise AttributeError(name) from exc

        def __setattr__(self, name: str, value) -> None:  # noqa: ANN001
            self[name] = value

    session: dict = _SessionState()
    st_mock.session_state = session
    return st_mock, session


def _patch_st(module: types.ModuleType, st_mock: MagicMock):
    return patch.object(module, "st", st_mock)


class _UploadedFile:
    """Minimal UploadedFile stand-in (name + size, like Streamlit's)."""

    def __init__(self, name: str, size: int) -> None:
        self.name = name
        self.size = size

    def getvalue(self) -> bytes:
        return b"x" * self.size


class _UploadWithBytes(_UploadedFile):
    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(name, len(data))
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestDraftReviewWarning(unittest.TestCase):
    def test_unapplied_review_is_visible_and_not_claimed_fixed(self):
        from app.draft import DraftResult
        from app.views import draft_view

        for applied in (False, True):
            with self.subTest(applied=applied):
                st_mock, _ = _fake_streamlit()
                st_mock.columns.return_value = [MagicMock(), MagicMock()]
                st_mock.text_area.return_value = "Complete statement."
                result = DraftResult(
                    draft="Complete original statement.",
                    final_statement="Improved complete statement." if applied else "",
                    review_issues=["Review finding." if applied else "Self-review skipped; original preserved."],
                )
                with _patch_st(draft_view, st_mock), patch.object(
                    draft_view, "render_usage_summary"
                ), patch.object(draft_view, "render_follow_up_questions"), patch.object(
                    draft_view, "_render_pdf_export"
                ):
                    draft_view._render_draft_results(result)
                st_mock.expander.assert_any_call("Self-review findings", expanded=not applied)
                self.assertFalse(any("fixed in the final" in str(call) for call in st_mock.expander.call_args_list))
                self.assertEqual(st_mock.text_area.call_args.kwargs["value"], result.output_statement)
                if applied:
                    st_mock.warning.assert_not_called()
                else:
                    self.assertIn("full original draft", st_mock.warning.call_args.args[0])


# ------------------------------------------------- draft witness credentials
class TestWitnessCredentialsUI(unittest.TestCase):
    """Step 3b: the credential widgets, and the witness dict they produce."""

    def test_lay_witness_gets_no_credential_widgets_and_a_plain_dict(self):
        from app.views import draft_view

        st_mock, session = _fake_streamlit()
        st_mock.selectbox.return_value = draft_view.CREDENTIAL_LEVELS[0]
        with _patch_st(draft_view, st_mock):
            draft_view._render_witness_credentials()
            witness = draft_view._witness_details(
                witness_name="Jane Doe",
                relationship="Spouse",
                known_since="2010",
                contact_frequency="daily",
                witnessed_event="No",
            )
        st_mock.multiselect.assert_not_called()
        self.assertEqual(witness["name"], "Jane Doe")
        self.assertEqual(witness["relationship"], "Spouse")
        self.assertEqual(witness["veteran_name"], "")
        self.assertEqual(witness.get("credential_level", ""), "")
        self.assertNotIn("medical_specialties", witness)
        self.assertNotIn("credentials_detail", witness)

    def test_credentialed_witness_widgets_render_and_fill_the_dict(self):
        from app.views import draft_view

        st_mock, session = _fake_streamlit()
        st_mock.selectbox.return_value = draft_view.CREDENTIAL_LEVELS[1]
        st_mock.columns.return_value = [MagicMock(), MagicMock()]
        session["draft_vet_name"] = "John Doe"
        session["draft_cred_level"] = draft_view.CREDENTIAL_LEVELS[1]
        session["draft_cred_specialties"] = "Psychiatric-mental health nursing"
        session["draft_cred_detail"] = "RN, BSN, 12 yrs ICU"
        session["draft_cred_relevance"] = "Daily caregiver"
        with _patch_st(draft_view, st_mock):
            draft_view._render_witness_credentials()
            witness = draft_view._witness_details(
                witness_name="Jane Doe",
                relationship="Spouse",
                known_since="2010",
                contact_frequency="daily",
                witnessed_event="No",
            )
        st_mock.multiselect.assert_called_once()
        self.assertEqual(
            st_mock.multiselect.call_args.kwargs["key"], "draft_cred_specialties"
        )
        self.assertEqual(
            witness["credential_level"], draft_view.CREDENTIAL_LEVELS[1]
        )
        self.assertEqual(witness["medical_specialties"], "Psychiatric-mental health nursing")
        self.assertEqual(witness["credentials_detail"], "RN, BSN, 12 yrs ICU")
        self.assertEqual(witness["credential_relevance"], "Daily caregiver")
        self.assertEqual(witness["veteran_name"], "John Doe")

    def test_multiselect_and_inputs_read_state_by_widget_key(self):
        """The dict mirrors widget state, not the call-time defaults."""
        from app.views import draft_view

        st_mock, session = _fake_streamlit()
        session["draft_vet_name"] = "John"
        session["draft_cred_level"] = draft_view.CREDENTIAL_LEVELS[3]
        # st.multiselect stores a list in session state — the helper must join it.
        session["draft_cred_specialties"] = ["Neurology", "Pain management"]
        # detail/relevance left empty — they must be absent, not empty strings.
        with _patch_st(draft_view, st_mock):
            witness = draft_view._witness_details(
                witness_name="J",
                relationship="Family member",
                known_since="2000",
                contact_frequency="weekly",
                witnessed_event="Yes",
            )
        self.assertEqual(witness["credential_level"], draft_view.CREDENTIAL_LEVELS[3])
        self.assertEqual(witness["medical_specialties"], "Neurology, Pain management")
        self.assertNotIn("credentials_detail", witness)
        self.assertNotIn("credential_relevance", witness)


# ---------------------------------------------------------------- shared.py
class TestFormatErrorForUser(unittest.TestCase):
    def test_includes_reference_when_present(self) -> None:
        from app.views.shared import format_error_for_user

        msg = format_error_for_user(ValueError("boom"), "req_abc123")
        self.assertEqual(msg, "boom (reference: req_abc123)")

    def test_omits_reference_for_dash(self) -> None:
        from app.views.shared import format_error_for_user

        self.assertEqual(format_error_for_user(ValueError("boom"), "-"), "boom")

    def test_omits_reference_for_empty(self) -> None:
        from app.views.shared import format_error_for_user

        self.assertEqual(format_error_for_user(ValueError("boom"), ""), "boom")


class TestCorrelationIds(unittest.TestCase):
    def test_get_or_create_mints_once_and_reuses(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        with _patch_st(shared, st_mock):
            rid1 = shared.get_or_create_request_id()
            self.assertTrue(rid1.startswith("req_"))
            rid2 = shared.get_or_create_request_id()
            self.assertEqual(rid1, rid2)
            self.assertEqual(session[shared.REQUEST_ID_KEY], rid1)

    def test_new_run_request_id_rotates(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        with _patch_st(shared, st_mock):
            rid1 = shared.new_run_request_id()
            rid2 = shared.new_run_request_id()
            self.assertNotEqual(rid1, rid2)
            self.assertEqual(session[shared.REQUEST_ID_KEY], rid2)


class TestCheckShutdownGate(unittest.TestCase):
    def test_passes_when_not_shutting_down(self) -> None:
        import app.views.shared as shared

        st_mock, _ = _fake_streamlit()
        with _patch_st(shared, st_mock), patch.object(shared, "is_shutting_down", return_value=False):
            self.assertTrue(shared.check_shutdown_gate("draft"))
            st_mock.error.assert_not_called()

    def test_blocks_and_explains_when_draining(self) -> None:
        import app.views.shared as shared

        st_mock, _ = _fake_streamlit()
        with _patch_st(shared, st_mock), patch.object(shared, "is_shutting_down", return_value=True):
            self.assertFalse(shared.check_shutdown_gate("draft"))
            msg = str(st_mock.error.call_args[0][0])
            self.assertIn("shutting down", msg)
            self.assertIn("draft", msg)


class TestAuditMeta(unittest.TestCase):
    def test_audit_record_meta_counts_pages(self) -> None:
        import app.views.shared as shared

        st_mock, _ = _fake_streamlit()
        doc = MagicMock(pages=["p1", "p2", "p3"], __class__=MagicMock)
        records = [doc, MagicMock(pages=["p4"])]
        with _patch_st(shared, st_mock):
            sources, files, pages = shared.audit_record_meta("eval", records)
        self.assertEqual(files, 2)
        self.assertEqual(pages, 4)
        self.assertEqual(sources, ["Upload"])  # fallback label

    def test_audit_record_meta_ignores_a_source_the_run_did_not_use(self) -> None:
        """A source still cached in the store is not a source of this run."""
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        upload = MagicMock(pages=["p1"])
        va_doc = MagicMock(pages=["p2"])
        session["source_records_eval"] = {"VA.gov": [va_doc], "Upload": [upload]}
        with _patch_st(shared, st_mock):
            sources, files, pages = shared.audit_record_meta("eval", [upload])
        self.assertEqual(sources, ["Upload"])
        self.assertEqual((files, pages), (1, 1))

    def test_audit_record_meta_without_records_names_no_source(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        session["source_records_eval"] = {"VA.gov": [MagicMock(pages=["p1"])]}
        with _patch_st(shared, st_mock):
            sources, files, pages = shared.audit_record_meta("eval", [])
        self.assertEqual(sources, [])
        self.assertEqual((files, pages), (0, 0))

    def test_audit_condition_for_slot_reads_selector_state(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        session["selected_conditions_draft"] = [["ptsd", "PTSD"], ["tinn", "Tinnitus"]]
        with _patch_st(shared, st_mock):
            self.assertEqual(shared.audit_condition_for_slot("draft"), "PTSD, Tinnitus")

    def test_audit_condition_for_slot_empty(self) -> None:
        import app.views.shared as shared

        st_mock, _ = _fake_streamlit()
        with _patch_st(shared, st_mock):
            self.assertEqual(shared.audit_condition_for_slot("draft"), "")


# ---------------------------------------------------------------- uploads.py
class TestCheckUploadLimits(unittest.TestCase):
    def setUp(self) -> None:
        import app.config as config

        self._per = config.MAX_UPLOAD_BYTES
        self._total = config.MAX_TOTAL_UPLOAD_BYTES

    def test_empty_returns_empty(self) -> None:
        from app.views.uploads import check_upload_limits

        self.assertEqual(check_upload_limits([]), ([], []))

    def test_oversized_file_rejected(self) -> None:
        from app.views.uploads import check_upload_limits
        import app.config as config

        with patch.object(config, "MAX_UPLOAD_BYTES", 10), patch.object(
            config, "MAX_TOTAL_UPLOAD_BYTES", 100
        ):
            accepted, msgs = check_upload_limits([_UploadedFile("big.pdf", 11)])
        self.assertEqual(accepted, [])
        self.assertEqual(len(msgs), 1)
        self.assertIn("big.pdf", msgs[0])

    def test_batch_total_drops_largest(self) -> None:
        from app.views.uploads import check_upload_limits
        import app.config as config

        files = [
            _UploadedFile("a.txt", 6),
            _UploadedFile("b.txt", 7),
            _UploadedFile("c.txt", 8),
        ]
        with patch.object(config, "MAX_UPLOAD_BYTES", 10), patch.object(
            config, "MAX_TOTAL_UPLOAD_BYTES", 13
        ):
            accepted, msgs = check_upload_limits(files)
        self.assertEqual([f.name for f in accepted], ["a.txt", "b.txt"])
        self.assertEqual(len(msgs), 1)
        self.assertIn("c.txt", msgs[0])

    def test_all_within_limits_pass(self) -> None:
        from app.views.uploads import check_upload_limits
        import app.config as config

        files = [_UploadedFile("a.txt", 3), _UploadedFile("b.txt", 4)]
        with patch.object(config, "MAX_UPLOAD_BYTES", 10), patch.object(
            config, "MAX_TOTAL_UPLOAD_BYTES", 13
        ):
            accepted, msgs = check_upload_limits(files)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(msgs, [])


class TestExtractUploadsCaching(unittest.TestCase):
    def test_replacement_extracts_new_contents_in_each_workflow(self) -> None:
        import app.views.uploads as uploads

        for slot in ("eval", "draft", "eval_statement"):
            with self.subTest(slot=slot):
                st_mock, session = _fake_streamlit()
                original = _UploadWithBytes("records.txt", b"Patient A: asthma.")
                replacement = _UploadWithBytes("records.txt", b"Patient B: injury.")
                self.assertEqual(original.size, replacement.size)
                with _patch_st(uploads, st_mock):
                    first = uploads.extract_uploads([original], slot)
                    second = uploads.extract_uploads([replacement], slot)
                self.assertEqual(first[0].full_text, "Patient A: asthma.")
                self.assertEqual(second[0].full_text, "Patient B: injury.")
                self.assertNotIn(uploads._upload_cache_key(slot, original), session)

    def test_same_named_uploads_keep_their_contents_across_reruns(self) -> None:
        import app.views.uploads as uploads

        for data in (b"Patient B: injury.", b"A longer, different medical record."):
            with self.subTest(data=data):
                st_mock, session = _fake_streamlit()
                files = [
                    _UploadWithBytes("records.txt", b"Patient A: asthma."),
                    _UploadWithBytes("records.txt", data),
                ]
                expected = [f.getvalue().decode() for f in files]
                with _patch_st(uploads, st_mock), patch.object(
                    uploads, "extract_uploaded_documents", wraps=uploads.extract_uploaded_documents
                ) as extract:
                    first = uploads.extract_uploads(files, "eval")
                    self.assertEqual([d.full_text for d in first], expected)
                    extract.reset_mock()
                    second = uploads.extract_uploads(files, "eval")
                    self.assertEqual([d.full_text for d in second], expected)
                    extract.assert_not_called()
                    remaining = uploads.extract_uploads([files[0]], "eval")
                    self.assertEqual([d.full_text for d in remaining], expected[:1])
                self.assertNotIn(uploads._upload_cache_key("eval", files[1]), session)

    def test_same_named_unreadable_file_never_receives_another_files_extraction(self) -> None:
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        files = [
            _UploadWithBytes("records.txt", b""),
            _UploadWithBytes("records.txt", b"Patient B: injury."),
        ]
        with _patch_st(uploads, st_mock):
            for _ in range(2):
                st_mock.warning.reset_mock()
                docs = uploads.extract_uploads(files, "eval")
                self.assertEqual([d.full_text for d in docs], ["Patient B: injury."])
                st_mock.warning.assert_called_once()
                self.assertNotIn(uploads._upload_cache_key("eval", files[0]), session)

    def test_new_and_cached_uploads_preserve_selected_order(self) -> None:
        import app.views.uploads as uploads

        st_mock, _ = _fake_streamlit()
        files = [
            _UploadWithBytes("new.txt", b"First medical record."),
            _UploadWithBytes("cached.txt", b"Second medical record."),
        ]
        with _patch_st(uploads, st_mock):
            uploads.extract_uploads([files[1]], "eval")
            docs = uploads.extract_uploads(files, "eval")
        self.assertEqual([d.full_text for d in docs], [f.getvalue().decode() for f in files])

    def test_unreadable_bytes_cannot_hit_a_fallback_cache_key(self) -> None:
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        unreadable = MagicMock()
        unreadable.name = "records.txt"
        unreadable.size = 18
        unreadable.getvalue.side_effect = OSError("unreadable upload")
        session["eval:records.txt:18:nohash"] = MagicMock(filename="stale.txt")
        with _patch_st(uploads, st_mock), patch.object(
            uploads, "extract_uploaded_documents"
        ) as extract:
            self.assertEqual(uploads.extract_uploads([unreadable], "eval"), [])
        extract.assert_not_called()
        st_mock.warning.assert_called_once()
        self.assertIn("records.txt", st_mock.warning.call_args.args[0])
        self.assertNotIn("eval:records.txt:18:nohash", session)

    def test_clearing_uploads_prunes_only_that_workflow(self) -> None:
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        uploaded = _UploadWithBytes("records.txt", b"Patient A: asthma.")
        with _patch_st(uploads, st_mock):
            uploads.extract_uploads([uploaded], "eval")
            uploads.extract_uploads([uploaded], "draft")
            self.assertEqual(uploads.extract_uploads([], "eval"), [])
        self.assertNotIn(uploads._upload_cache_key("eval", uploaded), session)
        self.assertIn(uploads._upload_cache_key("draft", uploaded), session)

    def test_cache_hit_skips_extraction(self) -> None:
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        cached_doc = MagicMock(filename="a.txt")
        uploaded = _UploadedFile("a.txt", 10)
        session[uploads._upload_cache_key("slot", uploaded)] = {"documents": [cached_doc], "skipped": []}

        with _patch_st(uploads, st_mock), patch.object(
            uploads, "extract_uploaded_documents"
        ) as extract_mock:
            docs = uploads.extract_uploads([uploaded], "slot")
        self.assertEqual(docs, [cached_doc])
        extract_mock.assert_not_called()

    def test_new_file_extracted_and_cached(self) -> None:
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        doc = MagicMock(filename="b.txt")
        uploaded = _UploadedFile("b.txt", 20)

        with _patch_st(uploads, st_mock), patch.object(
            uploads, "extract_uploaded_documents", return_value=([doc], [])
        ):
            docs = uploads.extract_uploads([uploaded], "slot")
        self.assertEqual(docs, [doc])
        self.assertEqual(session[uploads._upload_cache_key("slot", uploaded)], {"documents": [doc], "skipped": []})

    def test_a_replaced_file_is_not_served_from_cache(self) -> None:
        """Same name and byte length, different content: must not reuse the old text.

        A user who fixes a file locally and re-uploads it gets a corrected copy with
        the same name and size; keying the cache on name+size alone would hand back
        the previous extraction for the rest of the session.
        """
        import app.views.uploads as uploads

        st_mock, session = _fake_streamlit()
        stale_doc = MagicMock(filename="a.txt")

        class _WithBytes(_UploadedFile):
            def __init__(self, name: str, size: int, payload: bytes) -> None:
                super().__init__(name, size)
                self._payload = payload

            def getvalue(self) -> bytes:
                return self._payload

        original = _WithBytes("a.txt", 10, b"old text")
        session[uploads._upload_cache_key("slot", original)] = stale_doc
        corrected = _WithBytes("a.txt", 10, b"new body")
        fresh_doc = MagicMock(filename="a.txt")

        with _patch_st(uploads, st_mock), patch.object(
            uploads, "extract_uploaded_documents", return_value=([fresh_doc], [])
        ) as extract_mock:
            docs = uploads.extract_uploads([corrected], "slot")
        self.assertEqual(docs, [fresh_doc])
        extract_mock.assert_called_once()
        # The stale entry is dropped, so a later rerun cannot resurrect it.
        self.assertNotIn(uploads._upload_cache_key("slot", original), session)

    def test_failed_extraction_warns_and_summarizes(self) -> None:
        import app.views.uploads as uploads

        st_mock, _ = _fake_streamlit()
        uploaded = _UploadedFile("bad.pdf", 5)

        with _patch_st(uploads, st_mock), patch.object(
            uploads, "extract_uploaded_documents", return_value=([], ["✖️ bad.pdf: unreadable"])
        ):
            docs = uploads.extract_uploads([uploaded], "slot")
        self.assertEqual(docs, [])
        # The message is shown with a reference: this warning is the only record
        # of the file the app could not read, so it has to be quotable.
        warning_text = st_mock.warning.call_args[0][0]
        self.assertTrue(warning_text.startswith("✖️ bad.pdf: unreadable"))
        self.assertIn("(reference: req_", warning_text)
        caption_text = str(st_mock.caption.call_args[0][0])
        self.assertIn("0 of 1", caption_text)
        self.assertIn("1 skipped", caption_text)


# ----------------------------------------------------------------- records.py
class TestUploadedVaGovExportLabelling(unittest.TestCase):
    """A VA.gov export downloaded by the user and uploaded is a real record set:
    the uploader should label it as the VA.gov source rather than an anonymous file."""

    _VA_GOV_TEXT = (
        "Download your medical records\nva.gov | My HealtheVet\n"
        "Facility: VA Medical Center\nProvider: Smith, John MD\n"
    )
    _PRIVATE_TEXT = "Valley Regional Clinic\nProvider: Dr. Jane Doe\nMedications follow\n"

    def _run_uploader(self, filename: str, text: str):
        import app.views.records as records
        from app.documents import DocumentPage, ExtractedDocument

        doc = ExtractedDocument(
            filename=filename,
            pages=[DocumentPage(filename=filename, page=1, text=text)],
        )
        st_mock, session = _fake_streamlit()
        uploaded = _UploadedFile(filename, 2048)
        st_mock.file_uploader.return_value = [uploaded]
        with _patch_st(records, st_mock), patch.object(
            records, "check_upload_limits", return_value=([uploaded], [])
        ), patch.object(records, "extract_uploads", return_value=[doc]):
            records.records_uploader("eval")
        return st_mock, session, doc

    def test_va_gov_export_is_recorded_as_va_gov_source(self) -> None:
        st_mock, session, doc = self._run_uploader("va_records.pdf", self._VA_GOV_TEXT)
        store = session["source_records_eval"]
        self.assertEqual(store["VA.gov"], [doc])
        self.assertEqual(store["Upload"], [doc])
        captions = [str(call.args[0]) for call in st_mock.caption.call_args_list]
        self.assertTrue(
            any("Detected a VA.gov medical-records export" in c for c in captions),
            msg=captions,
        )

    def test_private_records_are_left_as_a_plain_upload(self) -> None:
        st_mock, session, doc = self._run_uploader("clinic.pdf", self._PRIVATE_TEXT)
        store = session["source_records_eval"]
        self.assertEqual(store["Upload"], [doc])
        self.assertNotIn("VA.gov", store)
        captions = [str(call.args[0]) for call in st_mock.caption.call_args_list]
        self.assertFalse(any("Detected a VA.gov" in c for c in captions), msg=captions)


class TestIsLocalRun(unittest.TestCase):
    def test_env_opt_in_forces_true(self) -> None:
        from app.views.records import is_local_run

        import app.views.records as records

        st_mock, _ = _fake_streamlit()
        # The guard also requires a loopback-bound server; the stub simulates
        # `streamlit run --server.address 127.0.0.1`.
        with _patch_st(records, st_mock), patch.dict(
            "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "1"}
        ), patch.object(
            records.local_paths, "server_bind_address", return_value="127.0.0.1"
        ):
            self.assertTrue(records.is_local_run())

    def test_request_context_cannot_enable_local_paths(self) -> None:
        import app.views.records as records

        st_mock, _ = _fake_streamlit()
        contexts = [
            ({"Host": "localhost:8501"}, "https://example.com"),
            ({"Host": "127.0.0.1:8501"}, "https://example.com"),
            ({"Host": "[::1]:8501"}, "http://[::1]:8501"),
            ({"Host": "example.com"}, "http://localhost:8501"),
            ({"Host": "example.com"}, "http://127.0.0.1:8501"),
            ({"Host": "example.com", "X-Forwarded-Host": "localhost",
              "X-Forwarded-For": "127.0.0.1", "Origin": "http://localhost:8501"},
             "https://example.com"),
        ]
        for value in (None, "", "0", "true", "yes"):
            for headers, url in contexts:
                with self.subTest(value=value, headers=headers, url=url):
                    st_mock.context = types.SimpleNamespace(headers=headers, url=url)
                    with _patch_st(records, st_mock), patch.dict("os.environ", {}, clear=True):
                        if value is not None:
                            os.environ["VA_LSE_ALLOW_LOCAL_PATHS"] = value
                        self.assertFalse(records.is_local_run())


class TestLoopbackGuard(unittest.TestCase):
    """The flag alone is not enough: a server not bound to loopback must keep
    local imports off (anyone on the network could otherwise read the disk)."""

    def test_non_loopback_binding_refuses_and_warns_once(self) -> None:
        import app.views.records as records

        for address in (None, "", "0.0.0.0"):
            with self.subTest(address=address):
                st_mock, session = _fake_streamlit()
                with _patch_st(records, st_mock), patch.dict(
                    "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "1"}
                ), patch.object(
                    records.local_paths, "server_bind_address", return_value=address
                ):
                    self.assertFalse(records.is_local_run())
                    self.assertTrue(st_mock.warning.called)
                    self.assertIn(
                        "--server.address 127.0.0.1",
                        str(st_mock.warning.call_args),
                    )
                    # Warn once per session, not on every widget interaction.
                    st_mock.warning.reset_mock()
                    self.assertFalse(records.is_local_run())
                    st_mock.warning.assert_not_called()

    def test_loopback_bindings_pass(self) -> None:
        import app.views.records as records

        for address in ("127.0.0.1", "localhost", "::1"):
            with self.subTest(address=address):
                st_mock, _ = _fake_streamlit()
                with _patch_st(records, st_mock), patch.dict(
                    "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "1"}
                ), patch.object(
                    records.local_paths, "server_bind_address", return_value=address
                ):
                    self.assertTrue(records.is_local_run())
                    st_mock.warning.assert_not_called()

    def test_flag_absent_stays_disabled_without_any_warning(self) -> None:
        import app.views.records as records

        st_mock, _ = _fake_streamlit()
        with _patch_st(records, st_mock), patch.dict("os.environ", {}, clear=True):
            self.assertFalse(records.is_local_run())
        st_mock.warning.assert_not_called()


class TestLocalRecordsAccess(unittest.TestCase):
    def test_disabled_source_is_hidden_and_forced_selection_cannot_read(self) -> None:
        import app.views.records as records

        for slot in ("eval", "draft"):
            with self.subTest(slot=slot):
                st_mock, session = _fake_streamlit()
                st_mock.context = types.SimpleNamespace(
                    headers={"Host": "localhost:8501"}, url="http://localhost:8501"
                )
                st_mock.radio.return_value = "Local folder / file"
                st_mock.button.return_value = True
                st_mock.text_input.return_value = "/server/private.txt"
                session[f"local_records_{slot}"] = [MagicMock(filename="cached.txt")]
                with _patch_st(records, st_mock), patch.dict(
                    "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "0"}
                ), patch.object(records, "records_from_local_path") as read:
                    self.assertEqual(records.records_uploader(slot), [])
                self.assertNotIn("Local folder / file", st_mock.radio.call_args.args[1])
                read.assert_not_called()
                st_mock.text_input.assert_not_called()
                st_mock.error.assert_called_once()

    def test_disabled_import_handler_cannot_read_or_return_cached_records(self) -> None:
        import app.views.records as records

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = True
        session["local_records_eval"] = [MagicMock(filename="cached.txt")]
        with _patch_st(records, st_mock), patch.dict(
            "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "0"}
        ), patch.object(records, "records_from_local_path") as read:
            self.assertEqual(records._local_records("eval"), [])
        read.assert_not_called()
        st_mock.text_input.assert_not_called()

    def test_explicit_opt_in_preserves_local_import(self) -> None:
        import app.views.records as records

        st_mock, session = _fake_streamlit()
        st_mock.radio.return_value = "Local folder / file"
        st_mock.text_input.return_value = "/trusted/records.txt"
        st_mock.button.return_value = True
        doc = MagicMock(filename="records.txt")
        with _patch_st(records, st_mock), patch.dict(
            "os.environ", {"VA_LSE_ALLOW_LOCAL_PATHS": "1"}
        ), patch.object(
            records.local_paths, "server_bind_address", return_value="127.0.0.1"
        ), patch.object(records, "records_from_local_path", return_value=([doc], [])) as read:
            self.assertEqual(records.records_uploader("eval"), [doc])
        self.assertIn("Local folder / file", st_mock.radio.call_args.args[1])
        read.assert_called_once_with("/trusted/records.txt")
        self.assertEqual(session["source_records_eval"]["Local folder / file"], [doc])
        st_mock.error.assert_not_called()


class TestRenderRecordSearch(unittest.TestCase):
    """F2.S1 — search widget: query+filters -> ranked/highlighted results;
    export adds to ``citation_index`` in session state."""

    def _widget_mock(self, query_value: str, button_hits: dict) -> tuple:
        import app.views.records as records
        from app.documents import SearchResult

        st_mock, session = _fake_streamlit()
        col_from, col_to, col_provider = MagicMock(), MagicMock(), MagicMock()
        col_from.date_input.return_value = None
        col_to.date_input.return_value = None
        col_provider.text_input.return_value = ""

        def columns_side_effect(spec, *args, **kwargs):
            n = spec if isinstance(spec, int) else len(spec)
            if n == 3:
                return (col_from, col_to, col_provider)
            return tuple(MagicMock() for _ in range(n))

        st_mock.columns.side_effect = columns_side_effect
        st_mock.text_input.return_value = query_value

        def button_side_effect(label, key=None, **kwargs):
            return button_hits.get(key, False)

        st_mock.button.side_effect = button_side_effect
        return records, st_mock, session, SearchResult

    def test_search_click_stores_results_and_fires_telemetry(self) -> None:
        records, st_mock, session, SearchResult = self._widget_mock(
            "asthma", {"search_submit_eval": True}
        )
        fake_result = SearchResult(
            label="clinic.pdf p.1", excerpt="**asthma** flare", score=1.0,
            filename="clinic.pdf", page=1,
        )
        with _patch_st(records, st_mock), patch.object(
            records, "search_records", return_value=[fake_result]
        ) as mock_search, patch.object(
            records, "track_impression"
        ) as mock_impression, patch.object(
            records, "track_interaction"
        ) as mock_interaction:
            records.render_record_search("eval", [MagicMock()])

        mock_search.assert_called_once()
        self.assertEqual(session["search_results_eval"], [fake_result])
        mock_impression.assert_called_once()
        self.assertEqual(mock_impression.call_args.kwargs.get("entry_point"), "eval")
        # one interaction for the search action
        actions = [c.kwargs.get("action") for c in mock_interaction.call_args_list]
        self.assertIn("search", actions)

    def test_search_failure_fires_error_telemetry_and_shows_message(self) -> None:
        records, st_mock, session, _SearchResult = self._widget_mock(
            "asthma", {"search_submit_eval": True}
        )
        with _patch_st(records, st_mock), patch.object(
            records, "search_records", side_effect=RuntimeError("boom")
        ), patch.object(records, "track_feature_error") as mock_error, patch.object(
            records, "track_impression"
        ), patch.object(records, "track_interaction"):
            records.render_record_search("eval", [MagicMock()])

        mock_error.assert_called_once()
        self.assertEqual(mock_error.call_args.kwargs.get("stage"), "search")
        self.assertEqual(session["search_results_eval"], [])
        st_mock.error.assert_called()

    def test_export_excerpt_adds_to_citation_index(self) -> None:
        records, st_mock, session, SearchResult = self._widget_mock(
            "", {"search_export_eval_0": True}
        )
        result = SearchResult(
            label="clinic.pdf p.2", excerpt="**knee** pain noted", score=2.0,
            filename="clinic.pdf", page=2,
        )
        session["search_results_eval"] = [result]
        with _patch_st(records, st_mock), patch.object(
            records, "track_impression"
        ), patch.object(records, "track_interaction") as mock_interaction:
            records.render_record_search("eval", [MagicMock()])

        self.assertEqual(
            session["citation_index"],
            [{"excerpt": "**knee** pain noted", "source": "clinic.pdf p.2"}],
        )
        export_calls = [
            c for c in mock_interaction.call_args_list
            if c.kwargs.get("action") == "export_excerpt"
        ]
        self.assertEqual(len(export_calls), 1)
        self.assertEqual(export_calls[0].kwargs.get("source"), "clinic.pdf p.2")

    def test_export_excerpt_does_not_duplicate(self) -> None:
        records, st_mock, session, SearchResult = self._widget_mock(
            "", {"search_export_eval_0": True}
        )
        result = SearchResult(
            label="clinic.pdf p.2", excerpt="**knee** pain noted", score=2.0,
            filename="clinic.pdf", page=2,
        )
        session["search_results_eval"] = [result]
        session["citation_index"] = [{"excerpt": "**knee** pain noted", "source": "clinic.pdf p.2"}]
        with _patch_st(records, st_mock), patch.object(
            records, "track_impression"
        ), patch.object(records, "track_interaction"):
            records.render_record_search("eval", [MagicMock()])

        self.assertEqual(len(session["citation_index"]), 1)

    def test_no_documents_renders_nothing(self) -> None:
        records, st_mock, _session, _SearchResult = self._widget_mock("", {})
        with _patch_st(records, st_mock):
            records.render_record_search("eval", [])
        st_mock.expander.assert_not_called()

    def test_reconcile_prunes_stale_citations_across_slots_unless_eval_has_separate_records(self) -> None:
        from app.documents import DocumentPage, ExtractedDocument

        records, st_mock, session, _SearchResult = self._widget_mock("", {})
        doc = ExtractedDocument(
            filename="clinic.pdf",
            pages=[DocumentPage("clinic.pdf", 2, "Updated note: shoulder pain only.")],
        )
        session["citation_index"] = [
            {"excerpt": "**knee** pain noted", "source": "clinic.pdf p.2"},
            {"excerpt": "shoulder pain only", "source": "clinic.pdf p.2"},
        ]
        with _patch_st(records, st_mock):
            # When source_records_eval holds separate eval records, a draft-slot reconcile
            # must not wipe eval citations prematurely.
            session["source_records_eval"] = {"Upload files": [doc]}
            records._reconcile_search_and_citations("draft", [])
            self.assertEqual(len(session["citation_index"]), 2)

            # When source_records_eval is empty, non-eval slot reconcile prunes stale citations.
            session.pop("source_records_eval", None)
            records._reconcile_search_and_citations("draft", [doc])
            self.assertEqual(
                session["citation_index"],
                [{"excerpt": "shoulder pain only", "source": "clinic.pdf p.2"}],
            )

    def test_rendered_panel_and_uploader_prune_stale_results_and_citations_end_to_end(self) -> None:
        from types import SimpleNamespace
        from app.documents import DocumentPage, ExtractedDocument

        doc_v1 = ExtractedDocument(
            filename="visit.pdf",
            pages=[DocumentPage("visit.pdf", 1, "Knee pain after lifting in 2014.")],
        )
        doc_v2 = ExtractedDocument(
            filename="visit.pdf",
            pages=[DocumentPage("visit.pdf", 1, "Updated note: shoulder impingement only.")],
        )

        # Step 1: Run search + export through the rendered search panel on doc_v1.
        records, st_mock, session, _SearchResult = self._widget_mock(
            "knee", {"search_submit_eval": True, "search_export_eval_0": True}
        )
        with _patch_st(records, st_mock), patch.object(
            records, "track_impression"
        ), patch.object(records, "track_interaction"):
            records.render_record_search("eval", [doc_v1])

        self.assertEqual(len(session["search_results_eval"]), 1)
        self.assertEqual(len(session["citation_index"]), 1)
        self.assertEqual(session["citation_index"][0]["source"], "visit.pdf p.1")
        self.assertIn("Knee", session["citation_index"][0]["excerpt"])
        captions_v1 = [str(c.args[0]) for c in st_mock.caption.call_args_list if c.args]
        self.assertTrue(any("Citation index: 1 excerpt(s)" in c for c in captions_v1))

        session["eval_result"] = SimpleNamespace(
            report_citations=list(session["citation_index"])
        )

        # Step 2: Replace visit.pdf with doc_v2 via records_uploader("eval") and re-render the panel.
        uploaded_v2 = _UploadedFile("visit.pdf", 1024)
        st_mock.file_uploader.return_value = [uploaded_v2]
        st_mock.radio.return_value = "Upload files"
        st_mock.button.side_effect = lambda _label, key="": False
        st_mock.text_input.return_value = ""
        st_mock.markdown.reset_mock()
        st_mock.caption.reset_mock()
        with _patch_st(records, st_mock), patch.object(
            records, "check_upload_limits", return_value=([uploaded_v2], [])
        ), patch.object(
            records, "extract_uploads", return_value=[doc_v2]
        ), patch.object(
            records, "track_impression"
        ), patch.object(
            records, "track_interaction"
        ):
            loaded_docs = records.records_uploader("eval")
            records.render_record_search("eval", loaded_docs)

        self.assertEqual(loaded_docs, [doc_v2])
        self.assertEqual(session["search_results_eval"], [])
        self.assertEqual(session["citation_index"], [])
        self.assertEqual(session["eval_result"].report_citations, [])
        rendered_md = " ".join(str(c.args[0]) for c in st_mock.markdown.call_args_list if c.args)
        self.assertNotIn("Knee", rendered_md)
        captions_v2 = [str(c.args[0]) for c in st_mock.caption.call_args_list if c.args]
        self.assertFalse(any("Citation index:" in c for c in captions_v2))


class TestRenderCitationIndexExport(unittest.TestCase):
    """F2.S2 — CSV/JSON download buttons for the accumulated citation index."""

    def _run(self, citations, clicked_fmt: str | None):
        import app.views.records as records

        st_mock, session = _fake_streamlit()
        session["citation_index"] = citations
        col_csv, col_json = MagicMock(), MagicMock()
        col_csv.download_button.return_value = clicked_fmt == "csv"
        col_json.download_button.return_value = clicked_fmt == "json"
        st_mock.columns.return_value = (col_csv, col_json)
        with _patch_st(records, st_mock), patch.object(
            records, "track_interaction"
        ) as mock_interaction, patch.object(records, "track_feature_error") as mock_error:
            records._render_citation_index_export("eval")
        return st_mock, session, col_csv, col_json, mock_interaction, mock_error

    def test_no_export_buttons_when_index_empty(self) -> None:
        st_mock, *_ = self._run([], None)
        st_mock.columns.assert_not_called()

    def test_renders_both_download_buttons_when_citations_present(self) -> None:
        citations = [{"excerpt": "e", "source": "s"}]
        st_mock, session, col_csv, col_json, mock_interaction, mock_error = self._run(
            citations, None
        )
        col_csv.download_button.assert_called_once()
        col_json.download_button.assert_called_once()
        mock_interaction.assert_not_called()
        mock_error.assert_not_called()

    def test_csv_click_fires_interaction_telemetry(self) -> None:
        citations = [{"excerpt": "e", "source": "s"}]
        _st_mock, _session, _col_csv, _col_json, mock_interaction, _mock_error = self._run(
            citations, "csv"
        )
        mock_interaction.assert_called_once()
        self.assertEqual(mock_interaction.call_args.kwargs.get("action"), "export_citation_index")
        self.assertEqual(mock_interaction.call_args.kwargs.get("format"), "csv")
        self.assertEqual(mock_interaction.call_args.kwargs.get("citation_count"), 1)


class TestRememberSourceRecords(unittest.TestCase):
    def test_stores_docs_per_source_label(self) -> None:
        import app.views.records as records

        st_mock, session = _fake_streamlit()
        docs = [MagicMock()]
        with _patch_st(records, st_mock):
            records.remember_source_records("eval", "VA.gov", docs)
            records.remember_source_records("eval", "Upload", [MagicMock(), MagicMock()])
        store = session["source_records_eval"]
        self.assertEqual(store["VA.gov"], docs)
        self.assertEqual(len(store["Upload"]), 2)

    def test_empty_docs_do_not_overwrite(self) -> None:
        import app.views.records as records

        st_mock, session = _fake_streamlit()
        docs = [MagicMock()]
        with _patch_st(records, st_mock):
            records.remember_source_records("eval", "VA.gov", docs)
            records.remember_source_records("eval", "VA.gov", [])
        self.assertEqual(session["source_records_eval"]["VA.gov"], docs)


# ------------------------------------------------------------------ usage.py
class TestEffectiveCreditRates(unittest.TestCase):
    def test_explicit_env_rate_not_overwritten_by_watchdog(self) -> None:
        """Regression lock: the watchdog fills only the missing model's slot."""
        import app.config as config
        import app.views.usage as usage_view

        history = usage_view.watchdog.UsageHistory()
        usage_view.watchdog.record_run(history, prompt_tokens=1000, completion_tokens=0, calls=1)
        usage_view.watchdog.record_calibration(history, credits=0.0, ts=1.0)
        usage_view.watchdog.record_run(history, prompt_tokens=1000, completion_tokens=0, calls=1)
        usage_view.watchdog.record_calibration(history, credits=0.1, ts=2.0)  # 100 credits/1M

        st_mock, _ = _fake_streamlit()
        with _patch_st(usage_view, st_mock), patch.object(
            config, "CREDITS_PER_1M_MAIN", 800.0
        ), patch.object(config, "CREDITS_PER_1M_FAST", None), patch.object(
            usage_view.watchdog, "load_history", return_value=history
        ):
            rates, label = usage_view.effective_credit_rates()

        self.assertEqual(rates[config.DEFAULT_MODEL_MAIN], 800.0)
        self.assertAlmostEqual(rates[config.DEFAULT_MODEL_FAST], 100.0, delta=1e-6)
        self.assertIn("watchdog", label)

    def test_explicit_env_rates_win_immediately(self) -> None:
        import app.config as config
        import app.views.usage as usage_view

        st_mock, _ = _fake_streamlit()
        with _patch_st(usage_view, st_mock), patch.object(
            config, "CREDITS_PER_1M_MAIN", 800.0
        ), patch.object(config, "CREDITS_PER_1M_FAST", 200.0):
            rates, label = usage_view.effective_credit_rates()
        self.assertEqual(label, "configured in .env")
        self.assertEqual(rates[config.DEFAULT_MODEL_MAIN], 800.0)

    def test_record_watchdog_run_appends_totals(self) -> None:
        import app.views.usage as usage_view

        history = usage_view.watchdog.UsageHistory()
        tracker = MagicMock()
        totals = MagicMock(calls=2, prompt_tokens=100, completion_tokens=50)
        tracker.totals.return_value = totals
        tracker.per_role_tokens.return_value = {"main": 100, "fast": 50}

        st_mock, _ = _fake_streamlit()
        with _patch_st(usage_view, st_mock), patch.object(
            usage_view, "load_usage_history", return_value=history
        ), patch.object(usage_view, "save_usage_history") as save_mock:
            usage_view.record_watchdog_run(tracker)

        save_mock.assert_called_once()
        self.assertEqual(len(history.runs), 1)
        self.assertEqual(history.runs[0].prompt_tokens, 100)
        self.assertEqual(history.runs[0].completion_tokens, 50)

    def test_record_watchdog_run_skips_empty_usage(self) -> None:
        import app.views.usage as usage_view

        tracker = MagicMock()
        tracker.totals.return_value = MagicMock(calls=0)
        with patch.object(usage_view, "load_usage_history") as load_mock:
            usage_view.record_watchdog_run(tracker)
        load_mock.assert_not_called()


class TestRenderUsageSummary(unittest.TestCase):
    def test_no_usage_renders_nothing(self) -> None:
        import app.views.usage as usage_view

        st_mock, _ = _fake_streamlit()
        with _patch_st(usage_view, st_mock):
            usage_view.render_usage_summary(None)
            usage_view.render_usage_summary(UsageTracker())
        st_mock.expander.assert_not_called()

    def test_usage_renders_expander_with_totals(self) -> None:
        import app.views.usage as usage_view

        st_mock, _ = _fake_streamlit()
        expander_ctx = MagicMock()
        st_mock.expander.return_value = expander_ctx
        expander_ctx.__enter__ = MagicMock(return_value=None)
        expander_ctx.__exit__ = MagicMock(return_value=False)

        tracker = UsageTracker()
        tracker.record(model="m", phase="p", system="s", user="u", content="c")
        with _patch_st(usage_view, st_mock):
            usage_view.render_usage_summary(tracker)
        st_mock.expander.assert_called_once()
        self.assertIn("Estimated API usage", st_mock.expander.call_args[0][0])
        caption_text = " ".join(str(c.args[0]) for c in st_mock.caption.call_args_list)
        self.assertIn("Total:", caption_text)

    def test_usage_renders_burn_without_a_quota(self) -> None:
        """A fresh clone has no quota set; the burn line must not divide by it."""
        import app.config as config
        import app.views.usage as usage_view

        st_mock, _ = _fake_streamlit()
        expander_ctx = MagicMock()
        st_mock.expander.return_value = expander_ctx
        expander_ctx.__enter__ = MagicMock(return_value=None)
        expander_ctx.__exit__ = MagicMock(return_value=False)

        tracker = MagicMock()
        tracker.totals.return_value = MagicMock(
            calls=1, prompt_tokens=10, completion_tokens=5, total_tokens=15
        )
        tracker.per_phase.return_value = {}
        tracker.used_fallback = False
        tracker.credit_estimate.return_value = 1234.0
        with _patch_st(usage_view, st_mock), patch.object(
            usage_view.config, "CREDIT_QUOTA", None
        ), patch.object(
            usage_view,
            "effective_credit_rates",
            return_value=({config.DEFAULT_MODEL_MAIN: 1.0}, "configured in .env"),
        ):
            usage_view.render_usage_summary(tracker)

        caption_text = " ".join(str(c.args[0]) for c in st_mock.caption.call_args_list)
        self.assertIn("Estimated credit burn", caption_text)
        self.assertIn("VA_LSE_CREDIT_QUOTA", caption_text)


# ------------------------------------------------------------------ get_llm
class TestGetLLM(unittest.TestCase):
    def test_returns_none_with_error_when_not_configured(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        settings = MagicMock(configured=False, api_key="")
        session["settings"] = settings
        with _patch_st(shared, st_mock):
            self.assertIsNone(shared.get_llm())
        msg = str(st_mock.error.call_args[0][0])
        self.assertIn("API key", msg)

    def test_returns_client_when_configured(self) -> None:
        import app.views.shared as shared

        st_mock, session = _fake_streamlit()
        settings = MagicMock(configured=True, api_key="key")
        session["settings"] = settings
        fake_client = MagicMock()
        with _patch_st(shared, st_mock), patch.object(
            shared, "LLMClient", return_value=fake_client
        ):
            self.assertIs(shared.get_llm(), fake_client)

    def test_llm_error_surfaces_message(self) -> None:
        import app.views.shared as shared
        from app.llm import LLMError

        st_mock, session = _fake_streamlit()
        settings = MagicMock(configured=True, api_key="key")
        session["settings"] = settings
        with _patch_st(shared, st_mock), patch.object(
            shared, "LLMClient", side_effect=LLMError("bad endpoint")
        ):
            self.assertIsNone(shared.get_llm())
        st_mock.error.assert_called_once()
        message = st_mock.error.call_args[0][0]
        self.assertTrue(message.startswith("bad endpoint"))
        self.assertIn("(reference: req_", message)


# ------------------------------------------------- empty-analysis guard
class TestEmptyAnalysisResults(unittest.TestCase):
    """An all-empty run must never render as a clean "Not scored" report."""

    def _st(self) -> MagicMock:
        st_mock, session = _fake_streamlit()
        # _render_evaluation_results lays out four metric columns.
        st_mock.columns.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        session["eval_request_id"] = "req_84ab42a65e24"
        return st_mock, session

    def test_is_empty_analysis_detects_blank_result(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        self.assertTrue(evaluate_view._is_empty_analysis(EvaluationResult()))

    def test_is_empty_analysis_false_with_claims_or_scores(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        with_claims = EvaluationResult(claims=[{"id": 1, "text": "Knee pain."}])
        with_scores = EvaluationResult(scores={"factual_accuracy": 5.0})
        self.assertFalse(evaluate_view._is_empty_analysis(with_claims))
        self.assertFalse(evaluate_view._is_empty_analysis(with_scores))

    def test_blank_result_renders_error_naming_the_reference(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _ = self._st()
        with _patch_st(evaluate_view, st_mock):
            evaluate_view._render_evaluation_results(EvaluationResult())

        # The results panel also renders the effectiveness-score band banner,
        # which uses st.error for the RED band, so scope this assertion to the
        # empty-analysis message instead of counting every st.error call.
        empty_analysis_errors = [
            str(call.args[0])
            for call in st_mock.error.call_args_list
            if "no usable analysis" in str(call.args[0])
        ]
        self.assertEqual(len(empty_analysis_errors), 1)
        message = empty_analysis_errors[0]
        self.assertIn("req_84ab42a65e24", message)
        # Which run the panel belongs to is stated, so a cached re-render cannot
        # pass for a fresh run.
        caption_text = " ".join(str(c.args[0]) for c in st_mock.caption.call_args_list)
        self.assertIn("req_84ab42a65e24", caption_text)
        self.assertIn("last completed run", caption_text)

    def test_populated_result_renders_without_the_empty_error(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _ = self._st()
        result = EvaluationResult(
            claims=[{"id": 1, "text": "Knee pain since 2014."}],
            verifications=[{"id": 1, "verdict": "SUPPORTED"}],
            scores={"factual_accuracy": 7.0},
            executive_summary="Strong statement.",
        )
        with _patch_st(evaluate_view, st_mock):
            evaluate_view._render_evaluation_results(result)

        # Only the effectiveness-score band banner may use st.error here; the
        # empty-analysis guard must stay silent for a populated result.
        error_messages = [str(call.args[0]) for call in st_mock.error.call_args_list]
        self.assertFalse([m for m in error_messages if "no usable analysis" in m])

    def test_blank_result_withholds_score_band_alongside_the_guard(self) -> None:
        """The empty-analysis guard and the RED score band both use st.error.

        Merge regression guard: the effectiveness-score panel renders its RED
        band through ``st.error`` as well, so on a blank run the panel must
        emit both messages — the guard exactly once and still naming the
        reference — instead of one crowding the other out.
        """
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _ = self._st()
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_evaluation_results(EvaluationResult())

        error_messages = [str(call.args[0]) for call in st_mock.error.call_args_list]
        guards = [m for m in error_messages if "no usable analysis" in m]
        band_banners = [m for m in error_messages if "(RED band)" in m]
        self.assertEqual(len(guards), 1)
        self.assertIn("req_84ab42a65e24", guards[0])
        self.assertEqual(len(band_banners), 0)

    def test_panel_renders_the_timeline_and_the_score_panels_exactly_once_each(self) -> None:
        """Merge regression guard for the timeline + effectiveness-score panels.

        Both branches appended their render function at the *same* anchor in
        the results panel, and git matched the identical telemetry boilerplate
        inside them — splitting each function in half. A resolution that simply
        concatenated both sides of the conflict produced interleaved, duplicated
        panels; this pins one of each on a fully populated run.
        """
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult
        from app.medical_review import MedicalDigest, MedicalFact

        st_mock, _ = self._st()
        st_mock.radio.return_value = "All"
        st_mock.selectbox.return_value = None
        st_mock.plotly_chart.return_value = MagicMock(selection=MagicMock(points=[]))
        result = EvaluationResult(
            claims=[{"id": 1, "text": "Knee pain since 2014."}],
            verifications=[{"id": 1, "verdict": "SUPPORTED"}],
            **scored_result_fields(),
            effectiveness_score=90,
            recommendations=[
                {"title": "Add dates", "impact": "+4 points", "explanation": "x"}
            ],
            digest=MedicalDigest(
                facts=[
                    MedicalFact(
                        date="2020-01-01",
                        type="diagnosis",
                        description="Diagnosed with knee condition.",
                        source="records.pdf p.3",
                    )
                ],
                pages_reviewed=3,
            ),
        )
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ), patch.object(evaluate_view, "track_interaction"):
            evaluate_view._render_evaluation_results(result)

        expander_labels = [str(call.args[0]) for call in st_mock.expander.call_args_list]
        timelines = [label for label in expander_labels if "Medical event timeline" in label]
        self.assertEqual(len(timelines), 1)

        metric_labels = [call.args[0] for call in st_mock.metric.call_args_list]
        self.assertEqual(metric_labels.count("Effectiveness score"), 1)
        band_banners = [
            str(call.args[0])
            for call in st_mock.success.call_args_list
            if "(GREEN band)" in str(call.args[0])
        ]
        self.assertEqual(len(band_banners), 1)

        error_messages = [str(call.args[0]) for call in st_mock.error.call_args_list]
        self.assertFalse([m for m in error_messages if "no usable analysis" in m])


# ------------------------------------------------- fact citation exporter (F7.S1)
class TestRubricAndPositiveSources(unittest.TestCase):
    def _digest(self, facts):
        from app.medical_review import MedicalDigest

        return MedicalDigest(facts=facts)

    def _fact(self, **overrides):
        from app.medical_review import MedicalFact

        base = dict(
            date="2020-01-01", type="diagnosis", description="d", source="records.pdf p.3",
            quote="q",
        )
        base.update(overrides)
        return MedicalFact(**base)

    def test_no_digest_returns_empty_sets(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        cited, positive = evaluate_view._rubric_and_positive_sources(EvaluationResult())
        self.assertEqual(cited, set())
        self.assertEqual(positive, set())

    def test_matches_fact_source_substring_in_record_reference(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        fact = self._fact(source="records.pdf p.3")
        result = EvaluationResult(
            digest=self._digest([fact]),
            verifications=[
                {"id": 1, "verdict": "SUPPORTED", "record_reference": "records.pdf p.3, 2020-01-01"}
            ],
        )
        cited, positive = evaluate_view._rubric_and_positive_sources(result)
        self.assertEqual(cited, {"records.pdf p.3"})
        self.assertEqual(positive, {"records.pdf p.3"})

    def test_contradicted_verdict_is_cited_but_not_positive(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        fact = self._fact(source="records.pdf p.5")
        result = EvaluationResult(
            digest=self._digest([fact]),
            verifications=[
                {"id": 1, "verdict": "CONTRADICTED", "record_reference": "records.pdf p.5"}
            ],
        )
        cited, positive = evaluate_view._rubric_and_positive_sources(result)
        self.assertEqual(cited, {"records.pdf p.5"})
        self.assertEqual(positive, set())

    def test_later_supportive_match_marks_source_positive(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        fact = self._fact(source="records.pdf p.7")
        result = EvaluationResult(
            digest=self._digest([fact]),
            verifications=[
                {"id": 1, "verdict": "CONTRADICTED", "record_reference": "records.pdf p.7"},
                {
                    "id": 2,
                    "verdict": "PARTIALLY SUPPORTED",
                    "record_reference": "records.pdf p.7, 2020-01-01",
                },
            ],
        )
        cited, positive = evaluate_view._rubric_and_positive_sources(result)
        self.assertEqual(cited, {"records.pdf p.7"})
        self.assertEqual(positive, {"records.pdf p.7"})

    def test_fact_not_referenced_anywhere_is_excluded(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        fact = self._fact(source="unreferenced.pdf p.1")
        result = EvaluationResult(
            digest=self._digest([fact]),
            verifications=[{"id": 1, "verdict": "SUPPORTED", "record_reference": "other.pdf p.9"}],
        )
        cited, positive = evaluate_view._rubric_and_positive_sources(result)
        self.assertEqual(cited, set())
        self.assertEqual(positive, set())


class TestRenderFactExportSection(unittest.TestCase):
    def _digest(self):
        from app.medical_review import MedicalDigest, MedicalFact

        fact = MedicalFact(
            date="2020-01-01", type="diagnosis", description="d",
            source="records.pdf p.3", quote="q",
        )
        return MedicalDigest(facts=[fact], conditions=["PTSD"], pages_reviewed=10)

    def test_no_digest_renders_nothing(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _ = _fake_streamlit()
        with _patch_st(evaluate_view, st_mock):
            evaluate_view._render_fact_export_section(EvaluationResult())
        st_mock.expander.assert_not_called()

    def test_impression_fires_once_per_session(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, session = _fake_streamlit()
        st_mock.checkbox.return_value = False
        st_mock.button.return_value = False
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ) as mock_impression:
            evaluate_view._render_fact_export_section(result)
            evaluate_view._render_fact_export_section(result)
        mock_impression.assert_called_once()
        self.assertEqual(
            mock_impression.call_args.args[0], evaluate_view.EXPORT_FACTS_FEATURE_ID
        )

    def test_export_click_generates_all_three_formats_and_fires_goal(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = _fake_streamlit()
        st_mock.checkbox.return_value = False
        st_mock.button.return_value = True
        st_mock.columns.return_value = (MagicMock(), MagicMock(), MagicMock())
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "export_facts", wraps=evaluate_view.export_facts
        ) as mock_export, patch.object(evaluate_view, "track_goal") as mock_goal, patch.object(
            evaluate_view, "track_interaction"
        ), patch.object(evaluate_view, "track_impression"):
            evaluate_view._render_fact_export_section(result)

        formats = {c.args[1] for c in mock_export.call_args_list}
        self.assertEqual(formats, {"csv", "pdf", "md"})
        mock_goal.assert_called_once()
        self.assertEqual(mock_goal.call_args.args[0], evaluate_view.EXPORT_FACTS_FEATURE_ID)

    def test_download_click_fires_interaction_telemetry(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, session = _fake_streamlit()
        st_mock.checkbox.return_value = False
        st_mock.button.return_value = False
        session["export_facts_files"] = {"csv": b"data", "pdf": b"%PDF", "md": b"# md"}
        col_csv, col_pdf, col_md = MagicMock(), MagicMock(), MagicMock()
        col_csv.download_button.return_value = True
        col_pdf.download_button.return_value = False
        col_md.download_button.return_value = False
        st_mock.columns.return_value = (col_csv, col_pdf, col_md)
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_interaction"
        ) as mock_interaction, patch.object(evaluate_view, "track_impression"):
            evaluate_view._render_fact_export_section(result)

        mock_interaction.assert_called_once()
        self.assertEqual(mock_interaction.call_args.kwargs.get("action"), "download")
        self.assertEqual(mock_interaction.call_args.kwargs.get("format"), "csv")

    def test_export_error_in_one_format_does_not_block_others(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = _fake_streamlit()
        st_mock.checkbox.return_value = False
        st_mock.button.return_value = True
        st_mock.columns.return_value = (MagicMock(), MagicMock(), MagicMock())
        result = EvaluationResult(digest=self._digest())

        def _flaky(digest, fmt, **kwargs):
            if fmt == "pdf":
                raise RuntimeError("boom")
            return b"ok"

        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "export_facts", side_effect=_flaky
        ), patch.object(evaluate_view, "track_goal"), patch.object(
            evaluate_view, "track_interaction"
        ), patch.object(evaluate_view, "track_impression"):
            evaluate_view._render_fact_export_section(result)

        st_mock.error.assert_called_once()
        self.assertIn("pdf", str(st_mock.error.call_args[0][0]))


# ------------------------------------------------- run bookkeeping
class TestEvaluateRunBookkeeping(unittest.TestCase):
    """Every run must leave a traceable completion — including interruptions.

    ``RerunException``/``StopException`` derive from ``BaseException``, so the
    ``except Exception`` handler must come first: if the control-flow clause is
    ordered ahead of it, ordinary failures (LLM errors, timeouts, bugs) get
    misreported as interruptions and re-raised instead of surfaced to the user.
    """

    def _drive(self, *, exc: BaseException | None = None, result=None):
        """Run _run_evaluation_flow with stubbed plumbing; return logged events."""
        import app.views.evaluate_view as evaluate_view
        from collections import namedtuple

        totals = namedtuple("Totals", "calls prompt_tokens completion_tokens")(0, 0, 0)
        st_mock, _session = _fake_streamlit()
        events: list[tuple[str, str, dict]] = []
        llm = MagicMock()
        llm.usage.totals.return_value = totals

        pipeline = (
            patch.object(evaluate_view, "run_with_timeout", side_effect=exc)
            if exc is not None
            else patch.object(evaluate_view, "run_with_timeout", return_value=result)
        )
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "new_run_request_id", return_value="req_84ab42a65e24"
        ), patch.object(evaluate_view, "get_llm", return_value=llm), patch.object(
            evaluate_view, "check_shutdown_gate", return_value=True
        ), patch.object(
            # The gate itself makes a network request and is covered in
            # tests/test_preflight.py; here it must simply not reach out.
            evaluate_view,
            "check_endpoint_gate",
            return_value=True,
        ), patch.object(evaluate_view, "enter_run", return_value=True), patch.object(
            evaluate_view, "exit_run"
        ), patch.object(
            evaluate_view,
            "progress_widgets",
            return_value=(MagicMock(), lambda *a, **k: None),
        ), patch.object(evaluate_view, "check_memory_before_run"), pipeline, patch.object(
            evaluate_view, "get_profiler", return_value=None
        ), patch.object(
            evaluate_view, "audit_record_meta", return_value=(["Upload"], 1, 1)
        ), patch.object(
            evaluate_view, "audit_condition_for_slot", return_value=""
        ), patch.object(
            evaluate_view,
            "run_log_event",
            side_effect=lambda action, status, **kw: events.append((action, status, kw)),
        ), patch.object(evaluate_view, "audit_log"):
            try:
                evaluate_view._run_evaluation_flow("I watched the veteran limp.", [document_from_text("synthetic.txt", "Knee pain noted.")])
            except BaseException as raised:  # noqa: BLE001 - control flow is re-raised
                return events, raised
        return events, None

    def test_runtime_failure_is_logged_as_error(self) -> None:
        events, _ = self._drive(exc=RuntimeError("boom"))
        statuses = [status for _, status, _ in events]
        self.assertIn("error", statuses)
        self.assertNotIn("interrupted", statuses)

    def test_control_flow_exception_is_logged_interrupted_and_reraised(self) -> None:
        class _ScriptTornDown(BaseException):  # mirrors Streamlit's control flow
            pass

        torn_down = _ScriptTornDown("rerun requested")
        events, raised = self._drive(exc=torn_down)
        self.assertIs(raised, torn_down)
        self.assertIn("interrupted", [status for _, status, _ in events])

    def test_empty_analysis_logs_empty_event(self) -> None:
        from app.evaluate import EvaluationResult

        events, raised = self._drive(result=EvaluationResult())
        self.assertIsNone(raised)
        statuses = [status for _, status, _ in events]
        self.assertIn("empty", statuses)
        self.assertNotIn("interrupted", statuses)

    def test_populated_analysis_logs_ok(self) -> None:
        from app.evaluate import EvaluationResult

        events, _ = self._drive(
            result=EvaluationResult(**scored_result_fields(), **topic_result_fields(), claims=[{"id": 1, "text": "Knee pain."}])
        )
        statuses = [status for _, status, _ in events]
        self.assertIn("ok", statuses)
        self.assertNotIn("empty", statuses)

    def test_partial_analysis_logs_partial_without_success_status(self) -> None:
        from app.evaluate import EvaluationResult
        events, raised = self._drive(result=EvaluationResult(
            scoring_policy="complete_rubric_v1", scoring_status="incomplete",
            claims=[{"id": 1, "text": "Synthetic claim."}],
        ))
        self.assertIsNone(raised)
        statuses = [status for _, status, _ in events]
        self.assertIn("partial", statuses)
        self.assertNotIn("ok", statuses)
        partial = next(details for _, status, details in events if status == "partial")
        self.assertEqual(partial["scoring_status"], "incomplete")



# ------------------------------------------------- sidebar settings guards
class TestSidebarSettingsGuards(unittest.TestCase):
    """The sidebar's key/URL/model fields are applied inconsistently by design —
    the guards make that visible instead of leaving a silent mismatch."""

    def _settings(self, **over):
        base = dict(
            api_key="test-workspace-key",
            base_url="https://ws-example.us-east-1.maas.aliyuncs.com",
            model_main="qwen3.7-max",
            model_fast="qwen3.7-flash",
        )
        base.update(over)
        return types.SimpleNamespace(**base)

    def test_the_model_ids_in_use_are_printed_where_clipping_cannot_mislead(self) -> None:
        """Both model boxes are half-width, so a long id is cut off at the box edge —
        and the character the cut lands on can read as part of the id.

        This is how the app's own default (``perplexity/glm-5.3-flash``) comes to look
        like a value with a stray trailing period, so the sidebar states the applied
        ids in full.
        """
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["settings"] = self._settings(
            model_main="perplexity/kimi-k3",
            model_fast="perplexity/glm-5.3-flash",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        with (
            _patch_st(sidebar, st_mock),
            patch.object(sidebar, "_pending_settings_warning"),
            patch.object(sidebar, "_compat_model_warning"),
            patch.object(sidebar, "_credit_calibration_widget"),
            patch.object(sidebar, "_job_queue_panel"),
            patch.object(sidebar, "_audit_backup_panel"),
            patch.object(sidebar, "_llm_failover_panel"),
            patch.object(sidebar, "_record_reading_panel"),
        ):
            sidebar.render_sidebar_settings()

        captions = " ".join(str(call.args[0]) for call in st_mock.caption.call_args_list)
        self.assertIn("perplexity/kimi-k3", captions)
        self.assertIn("perplexity/glm-5.3-flash", captions)

    def test_pending_warning_lists_unapplied_fields(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["base_url_input"] = "https://token-plan.example/v1"
        session["model_main_input"] = "qwen3.7-max"
        with _patch_st(sidebar, st_mock):
            sidebar._pending_settings_warning(self._settings())
        st_mock.warning.assert_called_once()
        msg = str(st_mock.warning.call_args[0][0])
        self.assertIn("base URL", msg)
        self.assertIn("Apply settings", msg)

    def test_pending_warning_silent_once_applied(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["base_url_input"] = "https://ws-example.us-east-1.maas.aliyuncs.com"
        session["model_main_input"] = "qwen3.7-max"
        with _patch_st(sidebar, st_mock):
            sidebar._pending_settings_warning(self._settings())
        st_mock.warning.assert_not_called()

    def test_a_retired_configuration_raises_the_banner(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        with _patch_st(sidebar, st_mock):
            sidebar._retired_endpoint_warning(
                self._settings(base_url="https://ai-gateway.vercel.sh/v1")
            )
        st_mock.warning.assert_called_once()
        msg = str(st_mock.warning.call_args[0][0])
        self.assertIn("AI Gateway", msg)
        self.assertIn("retired", msg)

    def test_a_current_configuration_stays_silent(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        with _patch_st(sidebar, st_mock):
            sidebar._retired_endpoint_warning(
                self._settings(
                    base_url="https://api.perplexity.ai/v1",
                    model_main="perplexity/kimi-k3",
                    model_fast="perplexity/glm-5.3-flash",
                )
            )
        st_mock.warning.assert_not_called()

    def test_the_sidebar_renders_the_banner_with_the_applied_settings(self) -> None:
        """The banner reads the *applied* settings, so it reflects what a run uses."""
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["settings"] = self._settings(
            base_url="https://ai-gateway.vercel.sh/v1",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        with (
            _patch_st(sidebar, st_mock),
            patch.object(sidebar, "_pending_settings_warning"),
            patch.object(sidebar, "_compat_model_warning"),
            patch.object(sidebar, "_credit_calibration_widget"),
            patch.object(sidebar, "_job_queue_panel"),
            patch.object(sidebar, "_audit_backup_panel"),
            patch.object(sidebar, "_llm_failover_panel"),
            patch.object(sidebar, "_record_reading_panel"),
        ):
            sidebar.render_sidebar_settings()
        st_mock.warning.assert_called_once()
        self.assertIn("AI Gateway", str(st_mock.warning.call_args[0][0]))

    def test_the_banner_offers_a_one_click_repair(self) -> None:
        """The repair lives in the banner: the diagnosis and the fix in one place."""
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = False
        with _patch_st(sidebar, st_mock):
            sidebar._retired_endpoint_warning(
                self._settings(base_url="https://ai-gateway.vercel.sh/v1")
            )
        st_mock.warning.assert_called_once()
        buttons = [
            str(call.args[0]) for call in st_mock.button.call_args_list if call.args
        ]
        self.assertTrue(any("Apply Perplexity defaults" in b for b in buttons))

    def test_a_supported_configuration_offers_no_repair_and_stays_quiet(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = False
        with _patch_st(sidebar, st_mock):
            sidebar._retired_endpoint_warning(
                self._settings(
                    base_url="https://api.perplexity.ai/v1",
                    model_main="perplexity/kimi-k3",
                    model_fast="perplexity/glm-5.3-flash",
                )
            )
        st_mock.warning.assert_not_called()
        st_mock.button.assert_not_called()
        st_mock.success.assert_not_called()

    def test_perplexity_key_shape_is_recognised(self) -> None:
        import app.views.sidebar as sidebar

        self.assertTrue(sidebar._looks_like_perplexity_key("pplx-abc123"))
        self.assertTrue(sidebar._looks_like_perplexity_key("  PPLX-Abc123 "))
        self.assertFalse(sidebar._looks_like_perplexity_key("vck_abc123"))
        self.assertFalse(sidebar._looks_like_perplexity_key("other-provider-key"))
        self.assertFalse(sidebar._looks_like_perplexity_key(""))

    def _run_repair(self, api_key: str):
        """Render the sidebar once with the repair flag set; return (st, session)."""
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["settings"] = self._settings(
            base_url="https://ai-gateway.vercel.sh/v1",
            model_main="moonshotai/kimi-k3",
            model_fast="alibaba/qwen3.7-flash",
            api_key=api_key,
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        session["_apply_perplexity_defaults"] = True
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        with (
            _patch_st(sidebar, st_mock),
            patch.object(sidebar, "_pending_settings_warning"),
            patch.object(sidebar, "_compat_model_warning"),
            patch.object(sidebar, "_credit_calibration_widget"),
            patch.object(sidebar, "_job_queue_panel"),
            patch.object(sidebar, "_audit_backup_panel"),
            patch.object(sidebar, "_llm_failover_panel"),
            patch.object(sidebar, "_record_reading_panel"),
        ):
            sidebar.render_sidebar_settings()
        return st_mock, session

    def test_the_repair_applies_the_current_defaults_and_consumes_the_flag(self) -> None:
        import app.views.sidebar as sidebar
        from app.config import DEFAULT_BASE_URL, DEFAULT_MODEL_FAST, DEFAULT_MODEL_MAIN

        st_mock, session = self._run_repair(api_key="vck_gateway_key")
        settings = session["settings"]
        self.assertEqual(settings.base_url, DEFAULT_BASE_URL)
        self.assertEqual(settings.model_main, DEFAULT_MODEL_MAIN)
        self.assertEqual(settings.model_fast, DEFAULT_MODEL_FAST)
        self.assertNotIn("_apply_perplexity_defaults", session)
        # The banner is gone (config fixed) and the one-shot confirmation shows.
        warnings = [str(c.args[0]) for c in st_mock.warning.call_args_list]
        self.assertFalse(any("AI Gateway" in w for w in warnings))
        st_mock.success.assert_called_once()
        self.assertIn("Test connection", str(st_mock.success.call_args[0][0]))

    def test_the_repair_keeps_a_perplexity_key_and_clears_a_foreign_one(self) -> None:
        _st, session = self._run_repair(api_key="pplx-real-key")
        self.assertEqual(session["settings"].api_key, "pplx-real-key")

        _st, session = self._run_repair(api_key="vck_gateway_key")
        self.assertEqual(session["settings"].api_key, "")

    def test_the_test_connection_evidence_names_a_retired_provider_on_a_green_verdict(self) -> None:
        """A healthy probe on a retired provider is exactly the trap — a green
        verdict must still name the finding in its evidence line."""
        import app.views.sidebar as sidebar

        st_mock, _session = _fake_streamlit()
        verdict = Verdict(
            OK,
            "fine",
            retired="⚠️ retired",
            retired_kind="gateway_era_model_ids",
        )
        with _patch_st(sidebar, st_mock):
            sidebar._render_preflight_evidence(verdict, "https://llm.internal.test/v1")
        caption = " ".join(str(c.args[0]) for c in st_mock.caption.call_args_list)
        self.assertIn("retired provider: gateway-era model ids", caption)

    def test_the_test_connection_evidence_stays_quiet_for_supported_configs(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _session = _fake_streamlit()
        with _patch_st(sidebar, st_mock):
            sidebar._render_preflight_evidence(Verdict(OK, "fine"), "https://api.perplexity.ai/v1")
        caption = " ".join(str(c.args[0]) for c in st_mock.caption.call_args_list)
        self.assertNotIn("retired", caption)

    def _verdict(self, kind: str, headline: str, fix: str = "", **over: object) -> Verdict:
        fields: dict = dict(
            kind=kind,
            headline=headline,
            fix=fix,
            status=200,
            checked=("qwen3.7-max", "qwen3.7-flash"),
            listed=2,
        )
        fields.update(over)
        return Verdict(**fields)

    def test_the_button_runs_the_same_check_the_run_buttons_do(self) -> None:
        """Parity is the point: one code path, so the button cannot promise something
        the gate that starts a run will refuse."""
        import app.preflight as preflight
        import app.views.sidebar as sidebar

        self.assertIs(sidebar.check_endpoint, preflight.check_endpoint)

    def test_the_button_remembers_its_verdict_for_the_run_gate(self) -> None:
        """The gate checks the same configuration seconds later; the button's verdict
        is what keeps that from being a second identical pair of requests."""
        import app.preflight as preflight
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["base_url_input"] = "https://ws-example.us-east-1.maas.aliyuncs.com"
        session["api_key_input"] = "test-workspace-key"
        verdict = self._verdict(OK, "fine")
        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", return_value=verdict
        ):
            sidebar._test_connection_report(self._settings())

        self.assertIs(preflight.reusable_verdict(session, self._settings()), verdict)

    def test_connection_renders_the_verdict_and_its_evidence(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["base_url_input"] = "https://ws-example.us-east-1.maas.aliyuncs.com"
        session["api_key_input"] = "test-workspace-key"
        verdict = self._verdict(
            OK,
            "The endpoint offers every configured model (2 listed). A real call to "
            "`qwen3.7-max` answered, so the configured key, endpoint and ids all work.",
        )
        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", return_value=verdict
        ) as check:
            sidebar._test_connection_report(self._settings())

        check.assert_called_once()
        st_mock.success.assert_called_once()
        self.assertIn("A real call", str(st_mock.success.call_args[0][0]))
        st_mock.error.assert_not_called()
        st_mock.warning.assert_not_called()
        caption = str(st_mock.caption.call_args[0][0])
        self.assertIn("2 models listed", caption)
        self.assertIn("qwen3.7-max", caption)

    def test_connection_checks_the_on_screen_values_not_the_saved_ones(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["base_url_input"] = "https://token-plan.example/v1"
        session["api_key_input"] = "typed-key"
        session["model_main_input"] = "typed-main"
        session["model_fast_input"] = "typed-fast"
        seen: dict = {}

        def fake_check(settings: object) -> Verdict:
            seen.update(
                base_url=settings.base_url,
                api_key=settings.api_key,
                model_main=settings.model_main,
                model_fast=settings.model_fast,
            )
            return self._verdict(OK, "ok")

        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", side_effect=fake_check
        ):
            sidebar._test_connection_report(self._settings())

        self.assertEqual(
            seen,
            {
                "base_url": "https://token-plan.example/v1",
                "api_key": "typed-key",
                "model_main": "typed-main",
                "model_fast": "typed-fast",
            },
        )

    def test_connection_shows_a_block_with_the_verdict_s_fix(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["api_key_input"] = "test-workspace-key"
        verdict = self._verdict(
            BLOCKED,
            "The endpoint rejected this API key (HTTP 401).",
            fix="A rejected key fails every call, so the run was not started.",
            status=401,
            listed=0,
        )
        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", return_value=verdict
        ):
            sidebar._test_connection_report(self._settings())

        st_mock.error.assert_called_once()
        message = str(st_mock.error.call_args[0][0])
        self.assertIn("rejected this API key", message)
        self.assertIn("was not started", message)
        st_mock.success.assert_not_called()

    def test_connection_shows_unverified_as_a_warning_not_a_pass(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["api_key_input"] = "test-workspace-key"
        verdict = self._verdict(
            UNVERIFIED,
            "The preflight request got no response from the endpoint.",
            fix="The host or the network is the problem, not the key.",
            status=None,
            listed=0,
        )
        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", return_value=verdict
        ):
            sidebar._test_connection_report(self._settings())

        st_mock.warning.assert_called_once()
        message = str(st_mock.warning.call_args[0][0])
        self.assertIn("no response", message)
        self.assertIn("not the key", message)
        st_mock.success.assert_not_called()

    def test_a_missing_model_verdict_names_the_model(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        session["api_key_input"] = "test-workspace-key"
        verdict = self._verdict(
            BLOCKED,
            "The endpoint does not offer `qwen3.7-flash`.",
            fix="Every call would be rejected, so the run was not started.",
            missing=("qwen3.7-flash",),
        )
        with _patch_st(sidebar, st_mock), patch.object(
            sidebar, "check_endpoint", return_value=verdict
        ):
            sidebar._test_connection_report(self._settings())

        self.assertIn("qwen3.7-flash", str(st_mock.error.call_args[0][0]))

    def test_connection_requires_a_key(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with _patch_st(sidebar, st_mock), patch.object(sidebar, "check_endpoint") as check:
            sidebar._test_connection_report(self._settings(api_key=""))
        st_mock.error.assert_called_once_with("Enter an API key first, then test the connection.")
        check.assert_not_called()

    def test_secrets_origin_is_captioned(self) -> None:
        """A hosted run pre-fills the fields from st.secrets — say so."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        settings = self._settings(
            from_secrets=frozenset({"OPENAI_API_KEY", "OPENAI_BASE_URL"})
        )
        with _patch_st(sidebar, st_mock):
            sidebar._secrets_source_note(settings)
        st_mock.caption.assert_called_once()
        msg = str(st_mock.caption.call_args[0][0])
        self.assertIn("API key", msg)
        self.assertIn("base URL", msg)
        self.assertIn("secrets", msg)

    def test_secrets_note_silent_without_secrets(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with _patch_st(sidebar, st_mock):
            sidebar._secrets_source_note(self._settings())
        st_mock.caption.assert_not_called()


# ------------------------------------------- medical event timeline (F7.S2)
class TestRenderMedicalTimeline(unittest.TestCase):
    """Unit tests for the Medical Event Timeline Visualization subsection."""

    def _digest(self):
        from app.medical_review import MedicalDigest, MedicalFact

        facts = [
            MedicalFact(
                date="2020-01-01", type="diagnosis", description="Diagnosed with knee condition.",
                source="records.pdf p.3", quote="knee condition confirmed",
            ),
            MedicalFact(
                date="2021-06-01", type="treatment", description="Began physical therapy.",
                source="records.pdf p.8", quote="PT referral",
            ),
        ]
        return MedicalDigest(facts=facts, conditions=["Knee"], pages_reviewed=10)

    def _st(self):
        st_mock, session = _fake_streamlit()
        st_mock.radio.return_value = "All"
        st_mock.selectbox.return_value = None
        st_mock.plotly_chart.return_value = MagicMock(selection=MagicMock(points=[]))
        return st_mock, session

    def test_no_digest_renders_nothing(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _ = self._st()
        with _patch_st(evaluate_view, st_mock):
            evaluate_view._render_medical_timeline(EvaluationResult(), request_reference="req_1")
        st_mock.expander.assert_not_called()

    def test_builds_and_caches_timeline_data_by_request_reference(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, session = self._st()
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(
            evaluate_view, "build_timeline_data", wraps=evaluate_view.build_timeline_data
        ) as mock_build:
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
        mock_build.assert_called_once()
        self.assertEqual(session["timeline_request_id"], "req_1")

    def test_rebuilds_when_request_reference_changes(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(
            evaluate_view, "build_timeline_data", wraps=evaluate_view.build_timeline_data
        ) as mock_build:
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
            evaluate_view._render_medical_timeline(result, request_reference="req_2")
        self.assertEqual(mock_build.call_count, 2)

    def test_impression_fires_once_per_request_reference(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(evaluate_view, "track_impression") as mock_impression:
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
        mock_impression.assert_called_once()
        self.assertEqual(mock_impression.call_args.args[0], evaluate_view.TIMELINE_FEATURE_ID)
        self.assertEqual(mock_impression.call_args.kwargs.get("timeline_event_count"), 2)

    def test_diagnostic_filter_narrows_events_and_tracks_interaction(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        st_mock.radio.return_value = "Diagnostic only"
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(evaluate_view, "track_interaction") as mock_interaction, patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_medical_timeline(result, request_reference="req_1")

        mock_interaction.assert_any_call(
            evaluate_view.TIMELINE_FEATURE_ID, action="filter", filter="diagnostic"
        )
        # Only the diagnostic-typed event should reach the chart builder.
        chart_args = st_mock.plotly_chart.call_args
        self.assertIsNotNone(chart_args)
        figure = chart_args.args[0]
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(figure.data[0].name, "Diagnostic")

    def test_event_click_via_selectbox_shows_details_and_tracks_interaction(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        st_mock.selectbox.return_value = 0
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(evaluate_view, "track_interaction") as mock_interaction, patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_medical_timeline(result, request_reference="req_1")

        mock_interaction.assert_any_call(
            evaluate_view.TIMELINE_FEATURE_ID, action="event_click", filter="all"
        )
        st_mock.markdown.assert_any_call("**2020-01-01 — diagnosis**")
        st_mock.write.assert_any_call("Diagnosed with knee condition.")

    def test_chart_click_selection_shows_details(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        st_mock.plotly_chart.return_value = MagicMock(
            selection=MagicMock(points=[{"customdata": [1]}])
        )
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(evaluate_view, "track_interaction") as mock_interaction, patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_medical_timeline(result, request_reference="req_1")

        mock_interaction.assert_any_call(
            evaluate_view.TIMELINE_FEATURE_ID, action="event_click", filter="all"
        )
        st_mock.markdown.assert_any_call("**2021-06-01 — treatment**")

    def test_no_events_renders_nothing(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult
        from app.medical_review import MedicalDigest

        st_mock, _session = self._st()
        result = EvaluationResult(digest=MedicalDigest(facts=[]))
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ):
            evaluate_view._render_medical_timeline(result, request_reference="req_1")
        st_mock.expander.assert_not_called()

    def test_chart_build_failure_costs_only_the_chart_not_the_panel(self) -> None:
        """A broken chart library must not take the results panel down with it.

        The figure build used to sit outside the render guard, so an
        ImportError/AttributeError from a missing or broken plotly escaped
        ``_render_medical_timeline`` and killed the whole Evaluate results
        panel — the opposite of what this function promises.
        """
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(evaluate_view, "go", None), patch.object(
            evaluate_view, "track_impression"
        ), patch.object(evaluate_view, "track_feature_error") as mock_error:
            evaluate_view._render_medical_timeline(result, request_reference="req_1")

        st_mock.plotly_chart.assert_not_called()
        # The event list still renders, so the facts stay reachable without the chart.
        st_mock.selectbox.assert_called_once()
        info_messages = [str(call.args[0]) for call in st_mock.info.call_args_list]
        self.assertTrue(
            any("timeline chart is unavailable" in message for message in info_messages)
        )
        mock_error.assert_called_once()
        self.assertEqual(mock_error.call_args.args[0], evaluate_view.TIMELINE_FEATURE_ID)
        self.assertEqual(mock_error.call_args.kwargs.get("phase"), "chart_render")

    def test_figure_build_exception_is_tracked_not_raised(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app.evaluate import EvaluationResult

        st_mock, _session = self._st()
        result = EvaluationResult(digest=self._digest())
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "get_llm", return_value=None
        ), patch.object(
            evaluate_view, "_build_timeline_figure", side_effect=RuntimeError("no go")
        ), patch.object(evaluate_view, "track_impression"), patch.object(
            evaluate_view, "track_feature_error"
        ) as mock_error:
            evaluate_view._render_medical_timeline(result, request_reference="req_1")

        mock_error.assert_called_once()
        self.assertEqual(mock_error.call_args.kwargs.get("phase"), "chart_render")


class _FakeBlobStore:
    """Minimal blob-store stand-in for the sidebar panel (name + is_shared)."""

    def __init__(self, name: str = "filesystem", is_shared: bool = True) -> None:
        self.name = name
        self.is_shared = is_shared


def _backup_health(**overrides) -> dict:  # noqa: ANN003 - test payload builder
    """An ``audit_backup_health()`` payload, healthy unless overridden."""
    payload = {
        "configured": True,
        "destination": "s3",
        "off_pod": True,
        "interval_hours": 6.0,
        "local_retention_days": 7,
        "cloud_retention_days": 90,
        "uploaded_objects": 4,
        "uploaded_bytes": 4096,
        "runs": 5,
        "last_success_utc": "2026-09-16T12:00:00+00:00",
        "last_error": None,
        "pending_bytes": 0,
        "age_seconds": 600,
        "stale": False,
        "status": "ok",
    }
    payload.update(overrides)
    return payload


def _disk_status(**overrides) -> dict:  # noqa: ANN003 - test payload builder
    """A ``disk_status()`` payload, comfortably above the floor by default."""
    payload = {
        "checked": True,
        "path": "/app/logs",
        "free_bytes": 10 * 1024**3,
        "total_bytes": 40 * 1024**3,
        "used_percent": 75.0,
        "min_free_bytes": 256 * 1024**2,
        "below_floor": False,
    }
    payload.update(overrides)
    return payload


class TestJobQueuePanel(unittest.TestCase):
    """Sidebar ops panel: tells the truth about where runs execute.

    The panel renders on every sidebar paint, so these tests also pin the rule
    that rendering performs no queue I/O — the backlog is fetched only when the
    operator asks, because the Upstash tier's ``depth()`` is two HTTP requests.
    """

    class _Queue:
        def __init__(
            self,
            *,
            name: str = "redis",
            distributed: bool = True,
            depth: int = 0,
            reachable: bool = True,
            boom: bool = False,
        ) -> None:
            self.name = name
            self.is_distributed = distributed
            self._depth = depth
            self._reachable = reachable
            self._boom = boom
            self.probes = 0

        def depth(self) -> int:
            self.probes += 1
            if self._boom:
                raise RuntimeError("connection refused")
            return self._depth

        def ping(self) -> bool:
            if self._boom:
                raise RuntimeError("connection refused")
            return self._reachable

    @contextmanager
    def _panel(
        self,
        st_mock: MagicMock,
        *,
        enabled: bool = True,
        queue=None,  # noqa: ANN001 - _Queue or a raising side effect
        blob=None,  # noqa: ANN001 - _FakeBlobStore or a raising side effect
    ):
        import app.blob_store as blob_store
        import app.job_queue as job_queue
        import app.views.sidebar as sidebar

        queue = queue if queue is not None else self._Queue()
        blob = blob if blob is not None else _FakeBlobStore()
        backend_patch = (
            patch.object(job_queue, "get_job_backend", side_effect=queue)
            if isinstance(queue, BaseException)
            else patch.object(job_queue, "get_job_backend", return_value=queue)
        )
        blob_patch = (
            patch.object(blob_store, "get_blob_store", side_effect=blob)
            if isinstance(blob, BaseException)
            else patch.object(blob_store, "get_blob_store", return_value=blob)
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_st(sidebar, st_mock))
            stack.enter_context(
                patch.object(sidebar.config, "JOB_QUEUE_ENABLED", enabled, create=True)
            )
            stack.enter_context(backend_patch)
            stack.enter_context(blob_patch)
            yield queue

    @staticmethod
    def _rows(st_mock: MagicMock) -> dict:
        rows = st_mock.dataframe.call_args[0][0]
        return {row["Setting"]: row["Value"] for row in rows}

    def test_disabled_explains_in_process_execution(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, enabled=False) as queue:
            sidebar._job_queue_panel()
        self.assertGreaterEqual(st_mock.caption.call_count, 2)
        self.assertIn("worker pool", str(st_mock.caption.call_args_list[-1][0][0]))
        st_mock.dataframe.assert_not_called()

    def test_disabled_does_not_touch_the_queue(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, enabled=False) as queue:
            sidebar._job_queue_panel()
        self.assertEqual(queue.probes, 0)
        st_mock.warning.assert_not_called()
        st_mock.error.assert_not_called()

    def test_enabled_names_backend_and_shared_blob_store(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        st_mock.button.return_value = False
        with self._panel(st_mock) as queue:
            sidebar._job_queue_panel()
        self.assertIn(queue.name, str(st_mock.caption.call_args_list[0][0][0]))
        rows = self._rows(st_mock)
        self.assertEqual(rows["Backend"], "redis")
        self.assertEqual(rows["Distributed"], "yes")
        self.assertEqual(rows["Job documents"], "filesystem (shared)")
        st_mock.warning.assert_not_called()

    def test_local_only_blob_store_is_not_called_shared(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        st_mock.button.return_value = False
        with self._panel(st_mock, blob=_FakeBlobStore(name="s3", is_shared=False)):
            sidebar._job_queue_panel()
        self.assertEqual(self._rows(st_mock)["Job documents"], "s3")

    def test_single_process_backend_warns_workers_cannot_claim(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        st_mock.button.return_value = False
        with self._panel(st_mock, queue=self._Queue(name="inprocess", distributed=False)):
            sidebar._job_queue_panel()
        st_mock.warning.assert_called_once()
        msg = str(st_mock.warning.call_args[0][0])
        self.assertIn("inprocess", msg)
        self.assertIn("VA_LSE_REDIS_URL", msg)
        self.assertEqual(self._rows(st_mock)["Distributed"], "no")

    def test_backend_failure_is_reported_not_raised(self) -> None:
        import app.views.sidebar as sidebar
        from app.job_queue import JobQueueUnavailable

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, queue=JobQueueUnavailable("redis package missing")):
            sidebar._job_queue_panel()
        st_mock.error.assert_called_once()
        msg = str(st_mock.error.call_args[0][0])
        self.assertIn("Job queue unavailable", msg)
        self.assertIn("redis package missing", msg)
        st_mock.dataframe.assert_not_called()

    def test_blob_failure_degrades_the_row(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        st_mock.button.return_value = False
        with self._panel(st_mock, blob=RuntimeError("no boto3")):
            sidebar._job_queue_panel()
        self.assertEqual(self._rows(st_mock)["Job documents"], "unavailable")

    def test_render_does_not_probe_the_queue(self) -> None:
        """Every sidebar paint must stay offline; the probe is button-driven."""
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = False
        with self._panel(st_mock, queue=self._Queue(depth=7)) as queue:
            sidebar._job_queue_panel()
        self.assertEqual(queue.probes, 0)
        self.assertNotIn("job_queue_probe_at", session)
        st_mock.info.assert_not_called()

    def test_backlog_probe_reports_waiting_jobs(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = True
        with self._panel(st_mock, queue=self._Queue(depth=3)) as queue:
            sidebar._job_queue_panel()
        self.assertEqual(queue.probes, 1)
        self.assertEqual(session["job_queue_depth"], 3)
        self.assertTrue(session["job_queue_reachable"])
        st_mock.info.assert_called_once()
        self.assertIn("3 job(s)", str(st_mock.info.call_args[0][0]))

    def test_backlog_probe_reports_empty_queue(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        st_mock.button.return_value = True
        with self._panel(st_mock, queue=self._Queue(depth=0)):
            sidebar._job_queue_panel()
        st_mock.info.assert_not_called()
        self.assertIn("No jobs waiting", str(st_mock.caption.call_args_list[-2][0][0]))

    def test_backlog_probe_flags_unreachable_queue(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = True
        with self._panel(st_mock, queue=self._Queue(reachable=False)):
            sidebar._job_queue_panel()
        self.assertFalse(session["job_queue_reachable"])
        self.assertIn("unreachable", str(st_mock.error.call_args[0][0]))

    def test_backlog_probe_failure_is_reported(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, session = _fake_streamlit()
        st_mock.button.return_value = True
        with self._panel(st_mock, queue=self._Queue(boom=True)):
            sidebar._job_queue_panel()
        self.assertIsNone(session["job_queue_depth"])
        self.assertFalse(session["job_queue_reachable"])
        self.assertIn("Queue probe failed", str(st_mock.error.call_args[0][0]))
        self.assertIn("connection refused", str(st_mock.error.call_args[0][0]))


class TestAuditBackupPanel(unittest.TestCase):
    """Sidebar compliance panel: is the audit log backed up, and is it surviving?

    The panel renders on every sidebar paint, so these tests also pin the rule that
    it performs no network I/O — everything it shows comes from the state file the
    backup process writes plus one ``statvfs``.
    """

    @contextmanager
    def _panel(self, st_mock: MagicMock, *, health=None, disk=None):  # noqa: ANN001
        """Patch the two functions the panel reads; capture what it renders."""
        import app.audit_backup as audit_backup
        import app.views.sidebar as sidebar

        health = health if health is not None else _backup_health()
        disk = disk if disk is not None else _disk_status()
        health_patch = (
            patch.object(audit_backup, "audit_backup_health", side_effect=health)
            if isinstance(health, BaseException)
            else patch.object(audit_backup, "audit_backup_health", return_value=health)
        )
        disk_patch = (
            patch.object(audit_backup, "disk_status", side_effect=disk)
            if isinstance(disk, BaseException)
            else patch.object(audit_backup, "disk_status", return_value=disk)
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_st(sidebar, st_mock))
            stack.enter_context(health_patch)
            stack.enter_context(disk_patch)
            yield

    @staticmethod
    def _rows(st_mock: MagicMock) -> dict:
        rows = st_mock.dataframe.call_args[0][0]
        return {row["Setting"]: row["Value"] for row in rows}

    def test_unconfigured_warns_the_record_lives_only_here(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, health=_backup_health(configured=False, status="disabled",
                                                        destination="none")):
            sidebar._audit_backup_panel()
        msg = str(st_mock.warning.call_args[0][0])
        self.assertIn("only on this volume", msg)
        self.assertEqual(self._rows(st_mock)["Status"], "disabled")

    def test_same_volume_destination_is_called_out(self) -> None:
        """A 'backup' on the volume it should survive is the dangerous config."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, health=_backup_health(off_pod=False)):
            sidebar._audit_backup_panel()
        self.assertIn("does **not** survive", str(st_mock.warning.call_args[0][0]))

    def test_stale_backup_warns(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        stale = _backup_health(status="stale", reason="last successful backup was 72h ago")
        with self._panel(st_mock, health=stale):
            sidebar._audit_backup_panel()
        self.assertIn("Backups have stopped", str(st_mock.warning.call_args[0][0]))

    def test_failed_pass_shows_the_error_not_a_stale_timestamp(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        failed = _backup_health(status="error", reason="AccessDenied")
        with self._panel(st_mock, health=failed):
            sidebar._audit_backup_panel()
        self.assertIn("AccessDenied", str(st_mock.error.call_args[0][0]))

    def test_never_ran_warns_about_a_dead_cronjob(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, health=_backup_health(status="never_ran")):
            sidebar._audit_backup_panel()
        self.assertIn("CronJob or sidecar", str(st_mock.warning.call_args[0][0]))

    def test_healthy_backup_reports_age_and_pending_bytes(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        healthy = _backup_health(age_seconds=1800, pending_bytes=2048)
        with self._panel(st_mock, health=healthy):
            sidebar._audit_backup_panel()
        st_mock.success.assert_called_once()
        self.assertIn("0.5h ago", str(st_mock.success.call_args[0][0]))
        self.assertIn("2 KB would be lost", self._rows(st_mock)["Not yet shipped"])

    def test_disk_below_floor_is_an_error(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        low = _disk_status(free_bytes=1024, below_floor=True)
        with self._panel(st_mock, disk=low):
            sidebar._audit_backup_panel()
        self.assertIn("VA_LSE_DISK_MIN_FREE_BYTES", str(st_mock.error.call_args[0][0]))

    def test_retention_and_volume_are_visible(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock):
            sidebar._audit_backup_panel()
        rows = self._rows(st_mock)
        self.assertEqual(rows["Retention"], "7d local / 90d cloud")
        self.assertIn("GB", rows["Log volume free"])

    def test_a_failing_health_call_is_reported_not_raised(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, health=RuntimeError("state file unreadable")):
            sidebar._audit_backup_panel()
        st_mock.error.assert_called_once()
        self.assertIn("state file unreadable", str(st_mock.error.call_args[0][0]))
        st_mock.dataframe.assert_not_called()

    def test_panel_does_not_build_a_destination_client(self) -> None:
        """Rendering must not construct an S3/GCS client (no I/O, no credentials)."""
        import app.audit_backup as audit_backup
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock):
            with patch.object(audit_backup, "build_destination") as builder:
                sidebar._audit_backup_panel()
        builder.assert_not_called()


def _failover_status(**overrides):  # noqa: ANN003 - test payload builder
    base = {
        "configured": False,
        "active": False,
        "after_seconds": 300.0,
        "primary_unhealthy_seconds": None,
    }
    base.update(overrides)
    return base


class TestLlmFailoverPanel(unittest.TestCase):
    """Sidebar failover panel: which endpoint is serving, and what happens next.

    The countdown is the reason this panel exists. A failing primary inside the
    grace period produces fast-fail errors *by design*, and without a visible wait
    a user cannot tell a two-minute provider hiccup from a broken key.
    """

    @contextmanager
    def _panel(self, st_mock: MagicMock, status):  # noqa: ANN001
        import app.llm as llm_module
        import app.views.sidebar as sidebar

        status_patch = (
            patch.object(llm_module, "failover_status", side_effect=status)
            if isinstance(status, BaseException)
            else patch.object(llm_module, "failover_status", return_value=status)
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_st(sidebar, st_mock))
            stack.enter_context(status_patch)
            yield

    @staticmethod
    def _rows(st_mock: MagicMock) -> dict:
        rows = st_mock.dataframe.call_args[0][0]
        return {row["Setting"]: row["Value"] for row in rows}

    def test_a_single_endpoint_deployment_explains_how_to_arm_one(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, _failover_status()):
            sidebar._llm_failover_panel()
        caption = " ".join(str(c[0][0]) for c in st_mock.caption.call_args_list)
        self.assertIn("single endpoint", caption)
        self.assertIn("OPENAI_BASE_URL_FALLBACK", caption)
        self.assertEqual(self._rows(st_mock)["Backup configured"], "no")
        st_mock.warning.assert_not_called()

    def test_an_armed_but_unused_backup_reports_healthy(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=None)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        st_mock.success.assert_called_once()
        rows = self._rows(st_mock)
        self.assertEqual(rows["Backup configured"], "yes")
        self.assertEqual(rows["Serving from backup"], "no")
        self.assertEqual(rows["Primary unhealthy for"], "healthy")

    def test_a_zero_unhealthy_time_reads_as_zero_not_healthy(self) -> None:
        """0.0 means "the clock just started" — which is not the same as healthy."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=0.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        self.assertEqual(self._rows(st_mock)["Primary unhealthy for"], "0s")

    def test_being_served_by_the_backup_is_stated_plainly(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, active=True, primary_unhealthy_seconds=900.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        message = str(st_mock.warning.call_args[0][0])
        self.assertIn("backup endpoint", message)
        self.assertIn("llm_endpoints", message, "the stamp is how it is recovered later")
        self.assertEqual(self._rows(st_mock)["Serving from backup"], "yes")

    def test_the_grace_window_shows_a_countdown(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=120.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        message = str(st_mock.warning.call_args[0][0])
        self.assertIn("about 180s", message, "300s threshold - 120s unhealthy")
        self.assertIn("120s", message)

    def test_the_countdown_window_names_the_escape_hatch(self) -> None:
        """The one setting that removes the wait must be where the wait is felt."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=120.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        caption = " ".join(str(c[0][0]) for c in st_mock.caption.call_args_list)
        self.assertIn("LLM_ENDPOINT_FALLBACK_TIMEOUT_SECONDS=0", caption)

    def test_the_countdown_does_not_claim_every_call_is_failing(self) -> None:
        """The breaker still lets a retry through each recovery window, and a
        successful retry ends this state — saying otherwise sends an operator
        hunting for a problem that does not exist."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=120.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        message = str(st_mock.warning.call_args[0][0])
        self.assertIn("re-tried every", message)

    def test_the_breaker_state_is_reported(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, primary_unhealthy_seconds=5.0)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        self.assertIn(self._rows(st_mock)["Primary breaker"], {"CLOSED", "OPEN", "HALF_OPEN"})

    def test_an_unknown_threshold_does_not_render_a_bogus_countdown(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        status = _failover_status(configured=True, after_seconds=None, primary_unhealthy_seconds=None)
        with self._panel(st_mock, status):
            sidebar._llm_failover_panel()
        self.assertEqual(self._rows(st_mock)["Failover after"], "unknown")

    def test_a_failing_status_call_is_reported_not_raised(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, RuntimeError("breaker unavailable")):
            sidebar._llm_failover_panel()
        st_mock.error.assert_called_once()
        self.assertIn("breaker unavailable", str(st_mock.error.call_args[0][0]))
        st_mock.dataframe.assert_not_called()

    def test_rendering_never_constructs_an_llm_client(self) -> None:
        """The sidebar paints on every rerun, so this must stay off the network."""
        import app.llm as llm_module
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, _failover_status(configured=True)):
            with patch.object(llm_module, "LLMClient") as client:
                sidebar._llm_failover_panel()
        client.assert_not_called()

    def test_the_panel_says_why_the_backup_is_not_a_sidebar_setting(self) -> None:
        """Otherwise "why can't I set this here?" has no answer in the UI."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, _failover_status(configured=True)):
            sidebar._llm_failover_panel()
        caption = " ".join(str(c[0][0]) for c in st_mock.caption.call_args_list)
        self.assertIn("worker", caption)


# ------------------------------------------------ effectiveness score (F4.S2)
class TestRenderEffectivenessScore(unittest.TestCase):
    def _result(self, score: int = 80, recommendations=None, claims=None):
        from app.evaluate import EvaluationResult

        return EvaluationResult(
            **scored_result_fields(), **topic_result_fields(),
            effectiveness_score=score,
            recommendations=recommendations
            if recommendations is not None
            else [
                {"title": "Add supporting evidence", "impact": "+8 points", "explanation": "x", "claim_id": 1},
                {"title": "Clarify frequency", "impact": "+5 points", "explanation": "y", "claim_id": None},
                {"title": "Add functional impact", "impact": "+3 points", "explanation": "z", "claim_id": None},
            ],
            claims=claims if claims is not None else [{"id": 1, "text": "Injured knee lifting."}],
        )

    def test_green_band_uses_success_banner(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        result = self._result(score=90)
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_effectiveness_score(result)
        st_mock.success.assert_called_once()
        st_mock.error.assert_not_called()
        st_mock.warning.assert_not_called()

    def test_red_band_uses_error_banner_and_shows_all_recommendations(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        result = self._result(score=20)
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_effectiveness_score(result)
        st_mock.error.assert_called_once()
        # All 3 recommendations rendered (one markdown title line each).
        title_calls = [
            c for c in st_mock.markdown.call_args_list if "1." in str(c) or "2." in str(c) or "3." in str(c)
        ]
        self.assertGreaterEqual(len(title_calls), 3)

    def test_yellow_band_uses_warning_banner(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        result = self._result(score=60)
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_effectiveness_score(result)
        st_mock.warning.assert_called_once()

    def test_impression_fires_once_per_reference(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        st_mock.button.return_value = False
        result = self._result()
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ) as mock_impression:
            evaluate_view._render_effectiveness_score(result)
            evaluate_view._render_effectiveness_score(result)
        mock_impression.assert_called_once()
        self.assertEqual(
            mock_impression.call_args.args[0], evaluate_view.EFFECTIVENESS_SCORE_FEATURE_ID
        )

    def test_click_on_claim_linked_recommendation_fires_interaction_and_jumps(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        # First recommendation's button click returns True, others False.
        st_mock.button.side_effect = [True, False, False]
        result = self._result()
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ), patch.object(evaluate_view, "track_interaction") as mock_interaction:
            evaluate_view._render_effectiveness_score(result)
        mock_interaction.assert_called_once_with(
            evaluate_view.EFFECTIVENESS_SCORE_FEATURE_ID,
            recommendationIndex=1,
            action="jump_to_claim",
        )

    def test_click_on_generic_recommendation_triggers_rewrite(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        # Second recommendation (claim_id=None) clicked.
        st_mock.button.side_effect = [False, True, False]
        result = self._result()
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ), patch.object(evaluate_view, "track_interaction") as mock_interaction:
            evaluate_view._render_effectiveness_score(result)
        mock_interaction.assert_called_once_with(
            evaluate_view.EFFECTIVENESS_SCORE_FEATURE_ID,
            recommendationIndex=2,
            action="trigger_rewrite",
        )

    def test_no_recommendations_still_renders_score(self) -> None:
        import app.views.evaluate_view as evaluate_view

        st_mock, _session = _fake_streamlit()
        st_mock.columns.return_value = (MagicMock(), MagicMock())
        result = self._result(recommendations=[])
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "track_impression"
        ):
            evaluate_view._render_effectiveness_score(result)
        st_mock.button.assert_not_called()


# --------------------------------------------- failure detail beside the error
class TestRunLogStatusVocabulary(unittest.TestCase):
    """The statuses ops.py renders must cover what the gate writes."""

    def test_the_accepted_status_has_an_emoji(self) -> None:
        """A gate's allowed run is a status an operator reads; it must not fall back
        to the anonymous bullet."""
        import app.views.ops as ops

        self.assertEqual(ops._STATUS_EMOJI.get("accepted"), "✅")
        self.assertEqual(ops._STATUS_EMOJI.get("rejected"), "🚫")


class TestRenderFailureDetail(unittest.TestCase):
    """The in-place resolve of a failure's own reference (app/views/ops.py)."""

    def setUp(self) -> None:
        operator_mode = patch.dict("os.environ", {"VA_LSE_OPERATOR_DIAGNOSTICS": "1"})
        operator_mode.start()
        self.addCleanup(operator_mode.stop)
        from app.diagnostics import install_capture
        from app.logging_config import clear_request_id

        clear_request_id()
        self.addCleanup(clear_request_id)
        install_capture().clear()

    def _fail(self, message: str = "Drafting failed: model returned nothing usable") -> str:
        """Report a failure the way a view does, and return the id it used."""
        from app.error_report import report_failure
        from app.logging_config import new_request_id, set_request_id

        rid = new_request_id()
        set_request_id(rid)
        report_failure(message, phase="draft", exc=RuntimeError("boom"))
        return rid

    def test_expander_renders_the_lines_for_the_reference(self):
        import app.views.ops as ops

        rid = self._fail()
        st_mock, _session = _fake_streamlit()
        with _patch_st(ops, st_mock), patch("app.run_log.read_recent_events", return_value=[]):
            ops.render_failure_detail(rid)

        st_mock.expander.assert_called_once()
        self.assertEqual(st_mock.expander.call_args[0][0], "What happened?")
        rendered = "\n".join(call.args[0] for call in st_mock.code.call_args_list)
        self.assertIn("model returned nothing usable", rendered)
        self.assertIn("RuntimeError: boom", rendered)  # the traceback, not just the line
        # The id is stated once, in the caption, rather than repeated on every line.
        captions = "\n".join(call.args[0] for call in st_mock.caption.call_args_list)
        self.assertIn(rid, captions)

    def test_a_non_reference_renders_nothing(self):
        import app.views.ops as ops

        st_mock, _session = _fake_streamlit()
        with _patch_st(ops, st_mock):
            for query in ("", "-", "../etc/passwd", "logs/runs.jsonl"):
                ops.render_failure_detail(query)
        st_mock.expander.assert_not_called()

    def test_a_rerun_does_not_read_the_run_log_again(self):
        """An expander body runs on every rerun, collapsed or not, and the lookup
        reads the run log — so the answer is remembered per session."""
        import app.views.ops as ops

        rid = self._fail()
        st_mock, _session = _fake_streamlit()
        with _patch_st(ops, st_mock), patch(
            "app.run_log.read_recent_events", return_value=[]
        ) as reader:
            ops.render_failure_detail(rid)
            ops.render_failure_detail(rid)
            ops.render_failure_detail(rid)

        self.assertEqual(reader.call_count, 1)

    def test_the_cache_is_bounded(self):
        import app.views.ops as ops

        st_mock, session = _fake_streamlit()
        with _patch_st(ops, st_mock), patch("app.run_log.read_recent_events", return_value=[]):
            for _ in range(ops._FAILURE_CACHE_LIMIT + 5):
                ops.render_failure_detail(self._fail())

        self.assertLessEqual(
            len(session[ops._FAILURE_CACHE_KEY]), ops._FAILURE_CACHE_LIMIT
        )

    def test_worker_only_events_still_answer(self):
        """A queued run's lines live in another process; the shared run log is what
        makes the reference resolvable at all."""
        import app.views.ops as ops
        from app.logging_config import new_request_id

        rid = new_request_id()
        event = {
            "timestamp": "2026-09-18T14:00:00+00:00",
            "action": "evaluate",
            "status": "error",
            "request_id": rid,
            "error": "RuntimeError: worker exploded",
            "duration_ms": 12,
        }
        st_mock, _session = _fake_streamlit()
        with _patch_st(ops, st_mock), patch(
            "app.run_log.read_recent_events", return_value=[event]
        ):
            ops.render_failure_detail(rid)

        shown = st_mock.dataframe.call_args[0][0]
        self.assertEqual(len(shown), 1)
        self.assertIn("worker exploded", str(shown[0]))


class TestRecordReadingPanel(unittest.TestCase):
    """Sidebar: which reader a run will use, and whether the box has already failed.

    The panel exists because sandbox mode fails *open*: a box that cannot be reached
    still finishes the run, with its scanned pages simply empty. So the reader is stated
    on every paint (before the next upload, not only after the last one), a
    misconfiguration or a fallback is a warning above it, and the details — the runner,
    the timeout, the box's own reason, and the command that checks a box without
    creating one — are one click away.
    """

    @contextmanager
    def _panel(
        self,
        st_mock: MagicMock,
        *,
        mode: str = "in-process",
        runner: str = "",
        timeout: float = 900.0,
        problem: str = "",
        fallbacks: int = 0,
        last=None,  # noqa: ANN001 - app.extractors.Fallback
        boom: bool = False,
    ):
        import app.views.sidebar as sidebar
        from app.extractors import ExtractionStatus

        status = ExtractionStatus(
            mode=mode,
            runner=runner,
            timeout_seconds=timeout,
            problem=problem,
            fallbacks=fallbacks,
            last_fallback=last,
        )
        effect = (
            patch.object(sidebar, "extraction_status", side_effect=RuntimeError("no status"))
            if boom
            else patch.object(sidebar, "extraction_status", return_value=status)
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_st(sidebar, st_mock))
            stack.enter_context(effect)
            yield status

    @staticmethod
    def _captions(st_mock: MagicMock) -> str:
        return " ".join(str(call.args[0]) for call in st_mock.caption.call_args_list)

    @staticmethod
    def _rows(st_mock: MagicMock) -> dict:
        rows = st_mock.dataframe.call_args[0][0]
        return {row["Setting"]: row["Value"] for row in rows}

    def test_an_in_process_reader_is_stated_before_any_run(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock):
            sidebar._record_reading_panel()

        self.assertIn("read in-process", self._captions(st_mock))
        self.assertEqual(self._rows(st_mock)["Reader"], "in-process (no OCR)")
        st_mock.warning.assert_not_called()

    def test_a_sandbox_reader_names_the_runner_it_will_use(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, mode="sandbox", runner="box-run {work}"):
            sidebar._record_reading_panel()

        captions = self._captions(st_mock)
        self.assertIn("read on the sandbox", captions)
        self.assertIn("box-run {work}", captions)
        self.assertEqual(self._rows(st_mock)["Runner"], "box-run {work}")
        self.assertEqual(self._rows(st_mock)["Per-file timeout"], "900s")
        st_mock.warning.assert_not_called()

    def test_a_configuration_that_cannot_work_warns_and_still_tells_the_truth(self) -> None:
        """`sandbox` asked for with no runner: the warning says so, the caption is honest."""
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, mode="sandbox", problem="VA_LSE_EXTRACTOR=sandbox but no runner is set"):
            sidebar._record_reading_panel()

        st_mock.warning.assert_called_once()
        self.assertIn("no runner is set", str(st_mock.warning.call_args[0][0]))
        self.assertIn("read in-process", self._captions(st_mock))

    def test_a_fallback_says_how_many_and_why(self) -> None:
        import app.views.sidebar as sidebar
        from app.extractors import Fallback

        st_mock, _ = _fake_streamlit()
        with self._panel(
            st_mock,
            mode="sandbox",
            runner="box-run {work}",
            fallbacks=3,
            last=Fallback(
                label="records/2024/visit.pdf",
                reason="the box did not answer within 900s for records/2024/visit.pdf",
                at="2026-09-21T21:00:00Z",
            ),
        ):
            sidebar._record_reading_panel()

        warning = str(st_mock.warning.call_args[0][0])
        self.assertIn("3 file(s)", warning)
        self.assertIn("records/2024/visit.pdf", warning)
        self.assertIn("did not answer within 900s", warning)
        self.assertIn("3 file(s) fell back", self._captions(st_mock))
        self.assertEqual(self._rows(st_mock)["Files read in-process"], "3")

    def test_the_details_name_the_command_that_checks_a_box(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, mode="sandbox", runner="box-run {work}"):
            sidebar._record_reading_panel()

        self.assertIn("scripts/check_sandbox.py", self._captions(st_mock))

    def test_the_in_process_details_offer_the_way_to_turn_the_box_on(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock):
            sidebar._record_reading_panel()

        self.assertIn("VA_LSE_EXTRACTOR=sandbox", self._captions(st_mock))

    def test_a_long_reason_is_shortened_for_the_sidebar(self) -> None:
        import app.views.sidebar as sidebar
        from app.extractors import Fallback

        long_reason = "the box refused " + "x" * 600
        st_mock, _ = _fake_streamlit()
        with self._panel(
            st_mock,
            mode="sandbox",
            runner="box-run {work}",
            fallbacks=1,
            last=Fallback(label="records.pdf", reason=long_reason, at="2026-09-21T21:00:00Z"),
        ):
            sidebar._record_reading_panel()

        self.assertLess(len(str(st_mock.warning.call_args[0][0])), 400)
        self.assertEqual(len(sidebar._short(long_reason)), 240)
        self.assertTrue(sidebar._short(long_reason).endswith("…"))

    def test_a_status_it_cannot_read_is_an_error_rather_than_a_broken_app(self) -> None:
        import app.views.sidebar as sidebar

        st_mock, _ = _fake_streamlit()
        with self._panel(st_mock, boom=True):
            sidebar._record_reading_panel()

        st_mock.error.assert_called_once()
        self.assertIn("no status", str(st_mock.error.call_args[0][0]))
        st_mock.caption.assert_not_called()

    def test_audit_condition_for_slot_preserves_full_multi_condition_string(self) -> None:
        from app.views import shared as shared_view
        st_mock, session = _fake_streamlit()
        long_names = [
            "Lumbar degenerative disc disease with radiculopathy",
            "Bilateral sensorineural hearing loss and tinnitus",
            "Post-traumatic stress disorder with chronic insomnia",
        ]
        session["selected_conditions_draft"] = [(f"id_{i}", n) for i, n in enumerate(long_names)]
        with _patch_st(shared_view, st_mock):
            full = shared_view.audit_condition_for_slot("draft")
        self.assertEqual(full, ", ".join(long_names))
        self.assertGreater(len(full), 120)

    def test_reconcile_search_and_citations_preserves_other_loaded_sources_and_report_snapshot(self) -> None:
        from app.documents import document_from_text
        from app.evaluate import EvaluationResult
        from app.views import records as rec_view
        st_mock, session = _fake_streamlit()
        va_doc = document_from_text("va_record.pdf", "VA problem list: chronic lumbar strain noted.")
        up_doc = document_from_text("upload.pdf", "Private clinic: bilateral ankle sprain noted.")
        session["source_records_eval"] = {"VA.gov": [va_doc], "Upload": [up_doc]}
        session["citation_index"] = [
            {"source": "va_record.pdf p.1", "excerpt": "VA problem list: chronic lumbar strain noted."},
            {"source": "upload.pdf p.1", "excerpt": "Private clinic: bilateral ankle sprain noted."},
        ]
        eval_res = EvaluationResult(
            writer_role="veteran",
            report_citations=[
                {"source": "va_record.pdf p.1", "excerpt": "VA problem list: chronic lumbar strain noted."}
            ],
        )
        session["eval_result"] = eval_res
        with _patch_st(rec_view, st_mock):
            # Calling reconcile with [] (e.g. empty Upload panel) still sees VA.gov + Upload in source_records_eval
            rec_view._reconcile_search_and_citations("eval", [])
            self.assertEqual(len(session["citation_index"]), 2)
            # And eval_res.report_citations does NOT adopt upload.pdf p.1 from citation_index
            self.assertEqual(
                [c["source"] for c in eval_res.report_citations],
                ["va_record.pdf p.1"],
            )


class TestResearchEmptyAudit(unittest.TestCase):
    def test_an_empty_audit_warns_instead_of_rendering_braces(self) -> None:
        """An empty audit object is structured output, not prose to print."""
        import app.views.research_view as research_view
        from app.perplexity_agent import GroundedAnswer

        st_mock, _ = _fake_streamlit()
        answer = GroundedAnswer(text="{}", findings={})
        with _patch_st(research_view, st_mock), patch(
            "app.pilot.enabled", return_value=False
        ):
            research_view._render_answer(answer)

        warnings = " ".join(str(call.args[0]) for call in st_mock.warning.call_args_list)
        self.assertIn("Structured audit is incomplete", warnings)
        markdown = [str(call.args[0]) for call in st_mock.markdown.call_args_list]
        self.assertNotIn("{}", markdown, "the raw audit object was rendered as the answer")


class TestResearchCitationUrlSafety(unittest.TestCase):
    """A citation's url is model/web-controlled text; it must not become Markdown."""

    def _render(self, url: str):
        import app.views.research_view as research_view
        from app.perplexity_agent import Citation, GroundedAnswer

        st_mock, _ = _fake_streamlit()
        answer = GroundedAnswer(
            text="Answer.",
            citations=[Citation(url=url, title="Source")],
        )
        with _patch_st(research_view, st_mock), patch(
            "app.pilot.enabled", return_value=False
        ):
            research_view._render_answer(answer)
        return [str(call.args[0]) for call in st_mock.markdown.call_args_list]

    def test_a_crafted_url_cannot_close_the_link_and_open_an_image(self) -> None:
        # The payload's brackets make urlsplit reject the value as an invalid
        # IPv6 host, so it degrades to inert text; either way it must not become
        # a second link or an image.
        markdown = self._render(
            "http://x) ![](http://127.0.0.1:17033/__beacon?leak=1"
        )
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertNotIn("![", citation_line)
        self.assertLessEqual(citation_line.count("]("), 1, citation_line)

    def test_a_closing_paren_in_a_url_is_percent_encoded(self) -> None:
        markdown = self._render("https://example.com/a)b")
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertIn("%29", citation_line, "the url's ')' was not percent-encoded")
        self.assertEqual(citation_line.count("]("), 1, citation_line)

    def test_a_non_web_url_is_rendered_as_text_without_a_link(self) -> None:
        markdown = self._render("javascript:alert(1)")
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertNotIn("](", citation_line)

    def test_an_ipv6_host_stays_a_usable_link(self) -> None:
        """Encoding the brackets would leave a destination the browser cannot parse."""
        markdown = self._render("http://[::1]:8000/record")
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertIn("(http://[::1]:8000/record)", citation_line)

    def test_a_malformed_bracket_is_inert_text(self) -> None:
        markdown = self._render("http://[::1:8000/record")
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertNotIn("](", citation_line)

    def test_brackets_cannot_start_an_image(self) -> None:
        markdown = self._render(
            "https://example.com/a![](http://127.0.0.1:9/beacon)"
        )
        citation_line = next(line for line in markdown if "Source" in line)
        self.assertNotIn("![", citation_line)
        self.assertEqual(citation_line.count("]("), 1, citation_line)


class TestCurrencyReportImageSafety(unittest.TestCase):
    def test_a_stale_verdict_cannot_inject_an_auto_fetching_image(self) -> None:
        import app.views.research_view as research_view
        from app import knowledge_currency as currency

        report = currency.CurrencyReport(
            checked_at="2026-01-01",
            fingerprint="fp",
            verdicts=(
                currency.TopicVerdict(
                    topic="A",
                    status=currency.STATUS_CHANGED,
                    note="Check this ![x](http://127.0.0.1:9/beacon)",
                    authority="![y](http://127.0.0.1:9/authority)",
                ),
            ),
        )
        st_mock, _ = _fake_streamlit()
        with _patch_st(research_view, st_mock), patch(
            "app.pilot.enabled", return_value=False
        ):
            research_view._render_currency_report(report)

        rendered = " ".join(str(call.args[0]) for call in st_mock.markdown.call_args_list)
        self.assertNotIn("![", rendered)
        self.assertIn("image: x", rendered)


class TestEvaluateCurrencyImageSafety(unittest.TestCase):
    """The Evaluate tab renders the same stored verdicts as Research; it must defang them too."""

    def test_a_stale_verdict_cannot_inject_an_auto_fetching_image(self) -> None:
        import app.views.evaluate_view as evaluate_view
        from app import knowledge_currency as currency

        flag = currency.CurrencyFlag(
            state=currency.STATE_FRESH,
            stale=(
                currency.TopicVerdict(
                    topic="A",
                    status=currency.STATUS_CHANGED,
                    note="Check this ![x](http://127.0.0.1:9/beacon)",
                    authority="![y](http://127.0.0.1:9/authority)",
                ),
            ),
            unconfirmed=(
                currency.TopicVerdict(topic="B", status=currency.STATUS_UNCONFIRMED),
            ),
        )
        st_mock, _ = _fake_streamlit()
        with _patch_st(evaluate_view, st_mock), patch.object(
            evaluate_view, "_case_topic_letters", return_value=["A", "B"]
        ), patch.object(
            evaluate_view, "_framework_currency_ttl_days", return_value=30
        ), patch.object(
            evaluate_view.currency, "case_currency_flag", return_value=flag
        ), patch("app.pilot.enabled", return_value=False):
            evaluate_view._render_framework_currency_flags(object())

        rendered = " ".join(
            str(call.args[0])
            for method in ("markdown", "info")
            for call in getattr(st_mock, method).call_args_list
        )
        self.assertIn("Could not be confirmed as current", rendered)
        self.assertNotIn("![", rendered)
        self.assertIn("image: x", rendered)
        self.assertIn("image: y", rendered)


class TestVaGovRetryKeepsPartialSet(unittest.TestCase):
    def _result(self, documents):
        from app.va_gov_client import VaGovFetchResult

        return VaGovFetchResult(
            documents=documents,
            retrieved=len(documents),
            expected=3,
            partial=True,
            error_message="VA.gov record service error (HTTP 500).",
        )

    def test_an_empty_retry_keeps_the_records_already_fetched(self) -> None:
        from app.views.records import _result_after_va_gov_retry

        previous = self._result([document_from_text("va.pdf", "record text")])
        fresh = self._result([])
        self.assertIs(_result_after_va_gov_retry(previous, fresh), previous)

    def test_a_retry_with_records_replaces_the_previous_set(self) -> None:
        from app.views.records import _result_after_va_gov_retry

        previous = self._result([document_from_text("old.pdf", "old text")])
        fresh = self._result([document_from_text("new.pdf", "new text")])
        self.assertIs(_result_after_va_gov_retry(previous, fresh), fresh)

    def test_a_first_failed_fetch_is_still_stored(self) -> None:
        from app.views.records import _result_after_va_gov_retry

        fresh = self._result([])
        self.assertIs(_result_after_va_gov_retry(None, fresh), fresh)


class TestPdfExportLabels(unittest.TestCase):
    def test_the_pdf_uses_the_labels_the_draft_was_written_for(self) -> None:
        import app.views.draft_view as draft_view

        st_mock, session = _fake_streamlit()
        # Live Step 2 widgets have moved on since the draft finished.
        session["draft_condition"] = "Fibromyalgia"
        session["draft_rel"] = "Coworker / supervisor"
        session[draft_view._DRAFT_EXPORT_CONDITION_KEY] = "Lumbar strain"
        session[draft_view._DRAFT_EXPORT_WITNESS_ROLE_KEY] = "Spouse"
        with _patch_st(draft_view, st_mock), patch.object(
            draft_view, "generate_statement_pdf", return_value=b"%PDF-1.4"
        ) as generate, patch.object(draft_view, "track_impression"), patch.object(
            draft_view.pilot, "file_download", return_value=False
        ):
            draft_view._render_pdf_export("I am the spouse of the veteran.")

        generate.assert_called_once_with(
            "I am the spouse of the veteran.", "Lumbar strain", "Spouse"
        )

    def test_without_captured_labels_the_live_step_two_values_are_used(self) -> None:
        import app.views.draft_view as draft_view

        st_mock, session = _fake_streamlit()
        session["draft_condition"] = "Tinnitus"
        session["draft_rel"] = "Friend"
        with _patch_st(draft_view, st_mock), patch.object(
            draft_view, "generate_statement_pdf", return_value=b"%PDF-1.4"
        ) as generate, patch.object(draft_view, "track_impression"), patch.object(
            draft_view.pilot, "file_download", return_value=False
        ):
            draft_view._render_pdf_export("Statement.")

        generate.assert_called_once_with("Statement.", "Tinnitus", "Friend")

    def test_finishing_a_draft_records_its_labels(self) -> None:
        import app.views.draft_view as draft_view

        st_mock, session = _fake_streamlit()
        with _patch_st(draft_view, st_mock):
            draft_view._remember_draft_export_labels(" Lumbar strain ", " Spouse ")
        self.assertEqual(session[draft_view._DRAFT_EXPORT_CONDITION_KEY], "Lumbar strain")
        self.assertEqual(session[draft_view._DRAFT_EXPORT_WITNESS_ROLE_KEY], "Spouse")

    def test_a_queued_or_recovered_result_carries_its_own_labels(self) -> None:
        """Retained inputs survive the queue, so a new session still labels the PDF."""
        import app.views.draft_view as draft_view
        from app.draft import DraftResult
        from app.job_payload import draft_from_json, draft_to_json

        result = draft_from_json(
            draft_to_json(
                DraftResult(
                    draft="Statement.",
                    factual_inputs={
                        "witness": {
                            "relationship": "Spouse",
                            "Claimed condition": "Lumbar strain",
                        }
                    },
                )
            )
        )
        st_mock, session = _fake_streamlit()
        # A recovered session has no captured labels, and Step 2 may hold
        # whatever the browser defaulted to; neither may relabel this result.
        session["draft_condition"] = "Fibromyalgia"
        session["draft_rel"] = "Coworker / supervisor"
        with _patch_st(draft_view, st_mock), patch.object(
            draft_view, "generate_statement_pdf", return_value=b"%PDF-1.4"
        ) as generate, patch.object(draft_view, "track_impression"), patch.object(
            draft_view.pilot, "file_download", return_value=False
        ):
            draft_view._render_pdf_export("Statement.", result)

        generate.assert_called_once_with("Statement.", "Lumbar strain", "Spouse")

    def test_the_results_panel_hands_the_result_to_the_pdf_export(self) -> None:
        """The call site must pass the displayed result, not rely on session capture."""
        import app.views.draft_view as draft_view
        import app.views.factual_review as factual_review
        from app.draft import DraftResult

        result = DraftResult(draft="Statement.")
        st_mock, _ = _fake_streamlit()
        st_mock.columns.return_value = [MagicMock(), MagicMock()]
        st_mock.text_area.return_value = "Statement."
        with _patch_st(draft_view, st_mock), patch.object(
            draft_view, "render_usage_summary"
        ), patch.object(
            draft_view, "render_follow_up_questions"
        ), patch.object(
            factual_review, "render_factual_review", return_value=True
        ), patch.object(
            draft_view.pilot, "enabled", return_value=False
        ), patch.object(
            draft_view.pilot, "confirm_export", return_value=True
        ), patch.object(
            draft_view.pilot, "file_download", return_value=False
        ), patch.object(draft_view, "_render_pdf_export") as pdf:
            draft_view._render_draft_results(result)

        pdf.assert_called_once_with("Statement.", result)

    def test_a_result_beats_labels_captured_by_an_earlier_in_process_draft(self) -> None:
        import app.views.draft_view as draft_view
        from app.draft import DraftResult

        st_mock, session = _fake_streamlit()
        session[draft_view._DRAFT_EXPORT_CONDITION_KEY] = "Tinnitus"
        session[draft_view._DRAFT_EXPORT_WITNESS_ROLE_KEY] = "Friend"
        result = DraftResult(
            draft="Statement.",
            factual_inputs={
                "witness": {
                    "relationship": "Spouse",
                    "Claimed condition": "Lumbar strain",
                }
            },
        )
        with _patch_st(draft_view, st_mock), patch.object(
            draft_view, "generate_statement_pdf", return_value=b"%PDF-1.4"
        ) as generate, patch.object(draft_view, "track_impression"), patch.object(
            draft_view.pilot, "file_download", return_value=False
        ):
            draft_view._render_pdf_export("Statement.", result)

        generate.assert_called_once_with("Statement.", "Lumbar strain", "Spouse")


class TestEvaluatePasteRestore(unittest.TestCase):
    """ISSUE-023: the paste box seeds from its snapshot once, then the widget wins."""

    def _view(self):
        import app.views.evaluate_view as evaluate_view

        return evaluate_view

    def test_seeds_from_snapshot_on_the_first_show(self) -> None:
        evaluate_view = self._view()
        st_mock, session = _fake_streamlit()
        session["_eval_paste_saved"] = "EARLIER_DRAFT"
        st_mock.text_area.return_value = "EARLIER_DRAFT"
        with _patch_st(evaluate_view, st_mock):
            value = evaluate_view._restore_eval_paste()
        self.assertEqual(value, "EARLIER_DRAFT")
        self.assertEqual(session["eval_paste"], "EARLIER_DRAFT")
        self.assertTrue(session["_eval_paste_seeded"])
        self.assertEqual(session["_eval_paste_saved"], "EARLIER_DRAFT")

    def test_widget_value_wins_over_the_saved_snapshot_after_first_seed(self) -> None:
        """A stale snapshot must never clobber a value the user re-pasted."""
        evaluate_view = self._view()
        st_mock, session = _fake_streamlit()
        session["_eval_paste_seeded"] = True  # already seeded once this session
        session["_eval_paste_saved"] = "STALE_SNAPSHOT"
        session["eval_paste"] = "LIVE_USER_VALUE"  # what the user has in the box
        st_mock.text_area.return_value = "LIVE_USER_VALUE"
        with _patch_st(evaluate_view, st_mock):
            value = evaluate_view._restore_eval_paste()
        self.assertEqual(value, "LIVE_USER_VALUE")
        # Not overwritten back to the stale snapshot.
        self.assertEqual(session["eval_paste"], "LIVE_USER_VALUE")
        self.assertEqual(session["_eval_paste_saved"], "LIVE_USER_VALUE")

    def test_an_edited_widget_value_is_kept_on_the_next_rerun(self) -> None:
        """Editing the box updates the saved snapshot, and the edit is retained."""
        evaluate_view = self._view()
        st_mock, session = _fake_streamlit()
        session["_eval_paste_seeded"] = True
        session["_eval_paste_saved"] = "OLD"
        session["eval_paste"] = "EDITED"
        st_mock.text_area.return_value = "EDITED"
        with _patch_st(evaluate_view, st_mock):
            evaluate_view._restore_eval_paste()
        self.assertEqual(session["eval_paste"], "EDITED")
        self.assertEqual(session["_eval_paste_saved"], "EDITED")


if __name__ == "__main__":
    unittest.main()
