"""Offline unit tests for Fetch Sandbox integration."""
import base64
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests import hermetic  # noqa: E402,F401  (hermetic test session; see tests/hermetic.py)

from app.config import Settings  # noqa: E402
from app.documents import _PAGE_MARKER_RE, page_marker  # noqa: E402
from app.fetch_client import FetchClient, FetchSandboxError  # noqa: E402


class TestFetchClient(unittest.TestCase):
    def _settings(
        self,
        *,
        fetch_base_url: str = "https://demo.fetchsandbox.com",
        fetch_records_path: str = "/medical_records/{patient_id}",
        fetch_max_response_bytes: int = 100 * 1024 * 1024,
    ) -> Settings:
        return Settings(
            api_key="",
            base_url="https://llm.example",
            model_main="main-model",
            model_fast="fast-model",
            fetch_api_key="sandbox-token",
            fetch_base_url=fetch_base_url,
            fetch_records_path=fetch_records_path,
            fetch_max_response_bytes=fetch_max_response_bytes,
        )

    class _FakeResponse:
        def __init__(
            self,
            *,
            status: int = 200,
            reason: str = "OK",
            headers: dict[str, Any] | None = None,
            chunks: list[bytes] | None = None,
        ) -> None:
            self.status = status
            self.reason = reason
            self._headers = headers or {}
            self._chunks = list(chunks or [])
            self.read_calls = 0

        def getheaders(self) -> list[tuple[str, Any]]:
            return list(self._headers.items())

        def getheader(self, key: str, default: Any = None) -> Any:
            return self._headers.get(key, default)

        def read(self, _: int = -1) -> bytes:
            self.read_calls += 1
            if not self._chunks:
                return b""
            return self._chunks.pop(0)

    class _FakeConnection:
        def __init__(self, response: "TestFetchClient._FakeResponse") -> None:
            self._response = response
            self.closed = False
            self.request_calls: list[tuple[str, str, dict[str, str]]] = []

        def request(self, method: str, path: str, headers: dict[str, str]) -> None:
            self.request_calls.append((method, path, headers))

        def getresponse(self) -> "TestFetchClient._FakeResponse":
            return self._response

        def close(self) -> None:
            self.closed = True

    def test_requires_fetch_configuration(self):
        with self.assertRaises(FetchSandboxError):
            FetchClient(self._settings(fetch_base_url="", fetch_records_path=""))

    def test_builds_records_url_from_template(self):
        client = FetchClient(self._settings())
        self.assertEqual(
            client._build_records_url("patient 123"),
            "https://demo.fetchsandbox.com/medical_records/patient%20123",
        )

    def test_appends_query_param_when_path_has_no_placeholder(self):
        client = FetchClient(self._settings(fetch_records_path="/medical_records"))
        self.assertEqual(
            client._build_records_url("abc123"),
            "https://demo.fetchsandbox.com/medical_records?patient_id=abc123",
        )

    def test_rejects_blank_patient_id(self):
        client = FetchClient(self._settings())
        with self.assertRaises(FetchSandboxError):
            client.fetch_documents("   ")

    def test_rejects_non_fetchsandbox_base_url(self):
        client = FetchClient(self._settings(fetch_base_url="https://sandbox.example"))
        with self.assertRaises(FetchSandboxError):
            client._validated_url("/medical_records/test")

    def test_rejects_cross_host_download_urls(self):
        client = FetchClient(self._settings())
        with self.assertRaises(FetchSandboxError):
            client._validated_url("https://other.example/record.pdf")

    def test_normalizes_text_documents(self):
        client = FetchClient(self._settings())
        documents = client._normalize_payload(
            {"documents": [{"name": "visit-note", "text": "Veteran reports daily migraines."}]},
            "pt-1",
        )
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].filename, "visit-note.txt")
        self.assertIn("daily migraines", documents[0].full_text)

    def test_normalizes_base64_documents(self):
        client = FetchClient(self._settings())
        encoded = base64.b64encode(b"Medication changed to sertraline.").decode("ascii")
        documents = client._normalize_payload(
            {
                "documents": [
                    {
                        "name": "medication-update",
                        "content_type": "text/plain",
                        "base64": encoded,
                    }
                ]
            },
            "pt-2",
        )
        self.assertEqual(documents[0].filename, "medication-update.txt")
        self.assertIn("sertraline", documents[0].full_text)

    def test_normalizes_downloaded_documents(self):
        client = FetchClient(self._settings())
        with patch.object(
            client,
            "_download_document",
            return_value=(b"Low back pain worsened after lifting.", "text/plain", "record.txt"),
        ):
            documents = client._normalize_payload(
                {"documents": [{"download_url": "https://files.example/record.txt"}]},
                "pt-3",
            )
        self.assertEqual(documents[0].filename, "record.txt")
        self.assertIn("Low back pain", documents[0].full_text)

    def test_structured_payload_falls_back_to_json_document(self):
        client = FetchClient(self._settings())
        documents = client._normalize_payload(
            {
                "resourceType": "Bundle",
                "entry": [{"resource": {"resourceType": "Observation", "code": {"text": "PTSD"}}}],
            },
            "pt-4",
        )
        self.assertEqual(documents[0].filename, "pt-4_records.json")
        self.assertIn("Observation", documents[0].full_text)
        self.assertIn("PTSD", documents[0].full_text)

    def test_fetch_documents_rejects_empty_results(self):
        client = FetchClient(self._settings())
        with patch.object(client, "_request_json", return_value={"documents": []}):
            with self.assertRaises(FetchSandboxError):
                client.fetch_documents("pt-5")

    def test_http_get_rejects_oversized_content_length_before_read(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Length": "11"},
            chunks=[b"should-not-be-read"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            with self.assertRaises(FetchSandboxError):
                client._http_get("https://demo.fetchsandbox.com/records")
        self.assertEqual(response.read_calls, 0)
        self.assertTrue(connection.closed)

    def test_http_get_rejects_negative_content_length_before_read(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Length": "-1"},
            chunks=[b"should-not-be-read"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            with self.assertRaises(FetchSandboxError):
                client._http_get("https://demo.fetchsandbox.com/records")
        self.assertEqual(response.read_calls, 0)
        self.assertTrue(connection.closed)

    def test_http_get_rejects_non_integer_content_length_before_read(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Length": "abc"},
            chunks=[b"should-not-be-read"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            with self.assertRaises(FetchSandboxError):
                client._http_get("https://demo.fetchsandbox.com/records")
        self.assertEqual(response.read_calls, 0)
        self.assertTrue(connection.closed)

    def test_http_get_rejects_non_string_content_length_before_read(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Length": ["invalid"]},
            chunks=[b"should-not-be-read"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            with self.assertRaises(FetchSandboxError):
                client._http_get("https://demo.fetchsandbox.com/records")
        self.assertEqual(response.read_calls, 0)
        self.assertTrue(connection.closed)

    def test_http_get_rejects_oversized_body_during_chunked_read(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Length": "4"},
            chunks=[b"123456", b"78901"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            with self.assertRaises(FetchSandboxError):
                client._http_get("https://demo.fetchsandbox.com/records")
        self.assertTrue(connection.closed)

    def test_http_get_returns_normal_sized_response(self):
        client = FetchClient(self._settings(fetch_max_response_bytes=10))
        response = self._FakeResponse(
            headers={"Content-Type": "application/json"},
            chunks=[b"{", b"}"],
        )
        connection = self._FakeConnection(response)
        with patch("app.fetch_client.HTTPSConnection", return_value=connection):
            data, headers, reason = client._http_get("https://demo.fetchsandbox.com/records")
        self.assertEqual(data, b"{}")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(reason, "OK")
        self.assertTrue(connection.closed)


class TestFetchLabelValidation(unittest.TestCase):
    """Every Fetch-constructed citation label goes through the ingest policy.

    The upload path validates a file's name before it can become a
    ``DocumentPage``, because ``[filename — page N]`` is how a fact is traced back
    to a page and ``documents._PAGE_MARKER_RE``'s file part is ``[^\\[\\]]+?``: a
    bracket inside the name does not look slightly wrong, it makes the marker
    unparseable and strips source attribution from the whole run (ISSUE-001).
    Fetch invented its names from provider JSON and ``Content-Disposition``
    headers and handed them straight to ``document_from_text``, so the rule is
    applied here now — at every construction point, before a document exists.
    """

    def _settings(self) -> Settings:
        return Settings(
            api_key="",
            base_url="https://llm.example",
            model_main="main-model",
            model_fast="fast-model",
            fetch_api_key="sandbox-token",
            fetch_base_url="https://demo.fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
            fetch_max_response_bytes=100 * 1024 * 1024,
        )

    def test_a_bracketed_name_breaks_the_marker_the_app_cites_with(self):
        """The failure mode being prevented, shown on the citation parser itself."""
        broken = page_marker("..[evil]", "page", 1)
        self.assertIsNone(_PAGE_MARKER_RE.search(broken))
        self.assertIsNotNone(_PAGE_MARKER_RE.search(page_marker("visit-note", "page", 1)))

    def test_text_and_structured_keys_reject_hostile_names(self):
        client = FetchClient(self._settings())
        hostile_names = (
            "..[evil]", "visit[1].pdf", "clinic:note", "..\\escape",
            "../../etc/passwd", "./relative-note.txt", "a\nb", "clinic /note",
            "x" * 1100,
        )
        bodies: dict[str, Any] = {
            "text": "Veteran reports daily knee pain.",
            "content": "Veteran reports daily knee pain.",
            "markdown": "Veteran reports daily knee pain.",
            "json": {"observed": "knee pain"},
            "data": {"observed": "knee pain"},
        }
        for name in hostile_names:
            for key, value in bodies.items():
                with self.subTest(name=name, key=key):
                    with self.assertRaises(FetchSandboxError) as caught:
                        client._normalize_payload(
                            {"documents": [{key: value, "filename": name}]}, "pt-6"
                        )
                    message = str(caught.exception)
                    self.assertIn("unsafe or ambiguous document name", message)
                    self.assertNotIn(" — page ", message)  # never a marker in its own right

    def test_base64_and_downloaded_names_are_validated_too(self):
        client = FetchClient(self._settings())
        encoded = base64.b64encode(b"Medication changed to sertraline.").decode("ascii")
        with self.assertRaises(FetchSandboxError):
            client._normalize_payload(
                {"documents": [{"filename": "med:[update]", "base64": encoded}]}, "pt-7"
            )
        with patch.object(
            client,
            "_download_document",
            return_value=(b"Low back pain worsened.", "text/plain", "evil[name].txt"),
        ):
            with self.assertRaises(FetchSandboxError):
                client._normalize_payload(
                    {"documents": [{"download_url": "https://files.example/record.txt"}]},
                    "pt-8",
                )

    def test_content_disposition_names_are_validated(self):
        client = FetchClient(self._settings())
        for disposition in (
            'attachment; filename="..[evil].txt"',
            'attachment; filename="../../etc/passwd"',
            'attachment; filename="C:\\Users\\veteran\\record.txt"',
            'attachment; filename="clinic:note.pdf"',
        ):
            with self.subTest(disposition=disposition):
                with self.assertRaises(FetchSandboxError):
                    client._filename_from_headers(disposition)
        # A well-formed name is untouched, and a header with no name is still
        # "no name": the item's own label is used, as it always was.
        self.assertEqual(
            client._filename_from_headers('attachment; filename="claim note.pdf"'),
            "claim note.pdf",
        )
        self.assertEqual(client._filename_from_headers(""), "")
        self.assertEqual(client._filename_from_headers('attachment; filename=""'), "")

    def test_structured_fallback_name_from_the_patient_id_is_validated(self):
        """The patient id is user-supplied text used to build a label."""
        client = FetchClient(self._settings())
        with self.assertRaises(FetchSandboxError):
            client._normalize_payload(
                {"resourceType": "Bundle", "entry": [{"resource": {}}]}, "patient:[id]"
            )

    def test_untouched_names_still_produce_parsable_page_markers(self):
        """Nothing about a correctly-named record changes."""
        client = FetchClient(self._settings())
        documents = client._normalize_payload(
            {
                "documents": [
                    {"name": "clinic note", "text": "Veteran reports daily knee pain."},
                    {"name": "labs.pdf", "content": "Lumbar MRI report."},
                ]
            },
            "pt-9",
        )
        self.assertEqual([d.filename for d in documents], ["clinic note.txt", "labs.pdf.txt"])
        for document in documents:
            first_line = document.page_labelled_text().splitlines()[0]
            match = _PAGE_MARKER_RE.fullmatch(first_line)
            self.assertIsNotNone(match, f"unparseable page marker: {first_line!r}")
            self.assertEqual(match.group("file"), document.filename)


if __name__ == "__main__":
    unittest.main()
