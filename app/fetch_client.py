"""Fetch Sandbox medical-record ingestion."""
from __future__ import annotations

import base64
import json
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection
from typing import Any, Protocol
from urllib.parse import ParseResult, quote, urlencode, urljoin, urlparse

# JSON value type — narrow enough to replace bare Any at boundaries
JsonValue = dict[str, Any] | list[Any] | str | int | float | bool | None
FetchPayload = JsonValue
FetchItem = JsonValue


class HttpResponseLike(Protocol):  # minimal surface used by _read_limited_response
    def getheader(self, name: str, default: str | None = None) -> str | None: ...
    def getheaders(self) -> list[tuple[str, str]]: ...
    def read(self, amt: int = -1) -> bytes: ...
    status: int
    reason: str

from . import config
from . import ingestion_policy as policy
from .config import Settings
from .documents import (
    ExtractionError,
    ExtractedDocument,
    document_from_text,
    extract_document,
)

DOCUMENT_COLLECTION_KEYS = ("documents", "records", "files", "items")
TEXT_KEYS = ("text", "content", "body", "markdown")
STRUCTURED_KEYS = ("json", "data", "payload", "resource")
URL_KEYS = ("download_url", "url", "file_url", "href")
BASE64_KEYS = ("base64", "data_base64", "file_base64", "content_base64")
NAME_KEYS = ("filename", "name", "title", "id")
TYPE_KEYS = ("content_type", "mime_type", "media_type", "type")
REQUEST_TIMEOUT_SECONDS = 60.0
ALLOWED_FETCH_HOSTS = ("fetchsandbox.com",)
DEFAULT_MAX_RESPONSE_BYTES = 100 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024


class FetchSandboxError(RuntimeError):
    """Raised when Fetch Sandbox data cannot be imported."""


def _unsafe_name_error(label: str) -> FetchSandboxError:
    """Refusal for a name that cannot be used as a citation label.

    The preview is what a *label* is allowed to look like — ``repr`` bounds it to
    120 characters and escapes whatever made it unsafe — so the operator can find
    the record to fix upstream without the malformed string reaching a page
    marker, a log line, or a ``[filename — page N]`` citation.
    """
    return FetchSandboxError(
        "Fetch Sandbox returned an unsafe or ambiguous document name "
        f"{label[:120]!r}; it cannot be used as a citation label."
    )


def _validated_label(label: str) -> str:
    """Route a Fetch-constructed label through the ingest policy (ISSUE-001).

    Every name invented here becomes a ``DocumentPage`` filename, and a
    ``DocumentPage`` filename is what ``documents.page_marker()`` puts inside the
    text as ``[filename — page N]``. That marker is parsed back out by
    ``documents._PAGE_MARKER_RE`` to decide which page a fact came from, and its
    file part is ``[^\\[\\]]+?`` — so a name carrying a ``[``, a ``]``, a ``:``, a
    backslash or a ``..`` segment does not merely look wrong, it silently stops
    every citation in the run from resolving.

    The upload path gets this for free (``documents.extract_document`` validates
    before anything is built). The Fetch path used to invent names from provider
    JSON and ``Content-Disposition`` headers and pass them straight through, so
    the same rules are applied here instead: a name the ingest policy would refuse
    is refused now, at the moment it is constructed, rather than corrupting the
    citation layer later.
    """
    try:
        policy.validate_label(label)
    except policy.IngestionRefused as exc:
        raise _unsafe_name_error(label) from exc
    return label


class FetchClient:
    """Fetch records from a sandbox endpoint and normalize them for the app."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        if not settings.fetch_configured:
            raise FetchSandboxError(
                "Enter the Fetch Sandbox base URL and records path in the sidebar first."
            )

    def fetch_documents(self, patient_id: str) -> list[ExtractedDocument]:
        """Fetch and normalize medical-record documents for one patient or record id."""
        patient_id = patient_id.strip()
        if not patient_id:
            raise FetchSandboxError("Enter a patient or record ID before importing.")
        payload = self._request_json(self._build_records_url(patient_id))
        documents = self._normalize_payload(payload, patient_id)
        if not documents:
            raise FetchSandboxError("Fetch Sandbox returned no usable medical records.")
        return documents

    def _build_records_url(self, patient_id: str) -> str:
        template = self._settings.fetch_records_path.strip()
        encoded_id = quote(patient_id, safe="")
        if "{patient_id}" in template:
            path = template.replace("{patient_id}", encoded_id)
            return self._validated_url(path)
        base = urljoin(
            self._settings.fetch_base_url.rstrip("/") + "/", template.lstrip("/")
        )
        separator = "&" if "?" in base else "?"
        return self._validated_url(f"{base}{separator}{urlencode({'patient_id': patient_id})}")

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        api_key = self._settings.fetch_api_key.strip()
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
            headers["X-API-Key"] = api_key
        return headers

    def _request_json(self, url: str) -> FetchPayload:
        body, _, _ = self._http_get(url)
        text = body.decode("utf-8", errors="replace")

        try:
            parsed: FetchPayload = json.loads(text)
            return parsed
        except json.JSONDecodeError as exc:
            raise FetchSandboxError(
                "Fetch Sandbox returned non-JSON data for the records endpoint."
            ) from exc

    def _download_document(self, url: str) -> tuple[bytes, str, str]:
        data, headers, _ = self._http_get(url)
        content_type = self._content_type(headers.get("Content-Type", ""))
        filename = self._filename_from_headers(headers.get("Content-Disposition", ""))
        return data, content_type, filename

    def _normalize_payload(
        self, payload: FetchPayload, patient_id: str
    ) -> list[ExtractedDocument]:
        items = self._extract_items(payload)
        if not items:
            return []
        if len(items) == 1 and items[0] is payload and isinstance(payload, dict):
            return [self._structured_payload_document(payload, patient_id)]
        documents: list[ExtractedDocument] = []
        for index, item in enumerate(items, start=1):
            documents.append(self._normalize_item(item, patient_id, index))
        return documents

    def _extract_items(self, payload: FetchPayload) -> list[FetchItem]:
        if isinstance(payload, list):
            return payload
        if not isinstance(payload, dict):
            raise FetchSandboxError("Fetch Sandbox records response must be a JSON object or array.")
        for key in DOCUMENT_COLLECTION_KEYS:
            items = payload.get(key)
            if isinstance(items, list):
                return items
        nested = payload.get("data")
        if isinstance(nested, dict):
            for key in DOCUMENT_COLLECTION_KEYS:
                items = nested.get(key)
                if isinstance(items, list):
                    return items
        return [payload]

    def _normalize_item(
        self, item: FetchItem, patient_id: str, index: int
    ) -> ExtractedDocument:
        if isinstance(item, str):
            if self._looks_like_url(item):
                data, content_type, filename = self._download_document(item)
                return self._document_from_bytes(
                    filename or f"fetch_record_{index}", data, content_type
                )
            return document_from_text(f"fetch_record_{index}.txt", item)

        if not isinstance(item, dict):
            raise FetchSandboxError(
                f"Fetch Sandbox document #{index} must be a JSON object, string URL, or text payload."
            )

        # Checked the moment it exists: this name is reused in the refusal
        # messages below and becomes the citation label for every page the item
        # produces.
        name = _validated_label(self._first_string(item, NAME_KEYS) or f"fetch_record_{index}")
        content_type = (self._first_string(item, TYPE_KEYS) or "").lower()

        for key in BASE64_KEYS:
            encoded = item.get(key)
            if isinstance(encoded, str) and encoded.strip():
                try:
                    data = base64.b64decode(encoded)
                except ValueError as exc:
                    raise FetchSandboxError(
                        f"{name}: invalid base64 document payload from Fetch Sandbox."
                    ) from exc
                return self._document_from_bytes(name, data, content_type)

        for key in URL_KEYS:
            maybe_url = item.get(key)
            if isinstance(maybe_url, str) and maybe_url.strip():
                data, downloaded_type, downloaded_name = self._download_document(maybe_url)
                return self._document_from_bytes(
                    downloaded_name or name,
                    data,
                    downloaded_type or content_type,
                )

        for key in TEXT_KEYS:
            text = item.get(key)
            if isinstance(text, str) and text.strip():
                filename = self._text_filename(name, content_type)
                return document_from_text(filename, text)

        for key in STRUCTURED_KEYS:
            structured = item.get(key)
            if structured not in (None, ""):
                return document_from_text(
                    self._json_filename(name),
                    self._json_text(structured),
                )

        return document_from_text(self._json_filename(name), self._json_text(item))

    def _document_from_bytes(
        self, filename: str, data: bytes, content_type: str = ""
    ) -> ExtractedDocument:
        # The one name this method hands to an extractor, checked once here so no
        # branch below can bypass it. ``extract_document`` validates too; the
        # ``.json`` and fallback branches did not, which is what ISSUE-001 was.
        resolved_name = _validated_label(self._resolved_filename(filename, content_type, data))
        lower = resolved_name.lower()
        if lower.endswith(".json"):
            try:
                parsed = json.loads(data.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed = data.decode("utf-8", errors="replace")
            return document_from_text(resolved_name, self._json_text(parsed))
        if lower.endswith((".txt", ".md", ".pdf", ".docx")):
            try:
                return extract_document(resolved_name, data)
            except ExtractionError as exc:
                raise FetchSandboxError(str(exc)) from exc
        try:
            return document_from_text(resolved_name, data.decode("utf-8", errors="replace"))
        except ExtractionError as exc:
            raise FetchSandboxError(
                f"{resolved_name}: unsupported Fetch Sandbox document format."
            ) from exc

    def _structured_payload_document(
        self, payload: dict[str, JsonValue], patient_id: str
    ) -> ExtractedDocument:
        return document_from_text(
            self._json_filename(f"{patient_id}_records"),
            self._json_text(payload),
        )

    def _resolved_filename(self, filename: str, content_type: str, data: bytes) -> str:
        """Give a downloaded document the name it will be cited under.

        Every return here is checked: the magic-byte and content-type branches
        *append* to a provider-supplied name, so an unsafe prefix survives the
        append and would otherwise reach a page marker as ``[..[evil].pdf — page 1]``.
        """
        lower = filename.lower()
        if lower.endswith((".txt", ".md", ".pdf", ".docx", ".json")):
            return _validated_label(filename)
        if data.startswith(b"%PDF"):
            return _validated_label(f"{filename}.pdf")
        if "wordprocessingml.document" in content_type:
            return _validated_label(f"{filename}.docx")
        if "markdown" in content_type:
            return _validated_label(f"{filename}.md")
        if "json" in content_type:
            return self._json_filename(filename)
        return _validated_label(f"{filename}.txt")

    def _text_filename(self, name: str, content_type: str) -> str:
        lower = name.lower()
        if lower.endswith((".txt", ".md")):
            return _validated_label(name)
        if "markdown" in content_type:
            return _validated_label(f"{name}.md")
        return _validated_label(f"{name}.txt")

    @staticmethod
    def _json_filename(name: str) -> str:
        return _validated_label(name if name.lower().endswith(".json") else f"{name}.json")

    @staticmethod
    def _json_text(value: JsonValue | Any) -> str:  # structured slots may carry arbitrary JSON
        if isinstance(value, str):
            return value
        return json.dumps(value, indent=2, sort_keys=True)

    @staticmethod
    def _first_string(item: dict[str, Any], keys: tuple[str, ...]) -> str:
        for key in keys:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _looks_like_url(value: str) -> bool:
        parsed = urlparse(value)
        return bool(parsed.scheme and parsed.netloc)

    @staticmethod
    def _filename_from_headers(disposition: str) -> str:
        """Read the filename a download claims, or "" when it claims none.

        A header is provider-controlled in exactly the way the JSON body is, and
        this was the route by which a path-traversal or marker-bearing name entered
        the citation layer. An empty ``filename=`` still means "no name" — the
        caller falls back to the item's own — but a claimed name is held to the
        ingest policy before it is used.
        """
        for token in disposition.split(";"):
            token = token.strip()
            if token.startswith("filename="):
                declared = token.split("=", 1)[1].strip().strip('"')
                if not declared:
                    continue
                return _validated_label(declared)
        return ""

    def _validated_url(self, url: str) -> str:
        base = self._parsed_base_url()
        resolved = urljoin(self._settings.fetch_base_url.rstrip("/") + "/", url)
        parsed = urlparse(resolved)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise FetchSandboxError("Fetch Sandbox URLs must be absolute HTTP(S) endpoints.")
        if (parsed.scheme, parsed.netloc) != (base.scheme, base.netloc):
            raise FetchSandboxError(
                "Fetch Sandbox document URLs must stay on the configured Fetch Sandbox host."
            )
        return resolved

    def _parsed_base_url(self) -> ParseResult:
        parsed = urlparse(self._settings.fetch_base_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise FetchSandboxError(
                "Fetch Sandbox base URL must be an absolute HTTP(S) URL."
            )
        hostname = (parsed.hostname or "").lower()
        if not any(
            hostname == allowed or hostname.endswith(f".{allowed}")
            for allowed in ALLOWED_FETCH_HOSTS
        ):
            raise FetchSandboxError(
                "Fetch Sandbox base URL must point to fetchsandbox.com or one of its subdomains."
            )
        return parsed

    def _http_get(self, url: str) -> tuple[bytes, dict[str, str], str]:
        parsed = urlparse(self._validated_url(url))
        if parsed.hostname is None:
            raise AssertionError
        connection_cls = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        connection = connection_cls(
            parsed.hostname,
            parsed.port,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        response = None
        try:
            connection.request("GET", path, headers=self._headers())
            response = connection.getresponse()
            data = self._read_limited_response(
                response,  # type: ignore[arg-type]  # HTTPResponse overloads getheader; Protocol captures needed surface
                self._settings.fetch_max_response_bytes,
            )
            headers = {key: value for key, value in response.getheaders()}
        except OSError as exc:
            raise FetchSandboxError(f"Could not reach Fetch Sandbox: {exc}") from exc
        finally:
            connection.close()

        if response is None:
            raise FetchSandboxError("Fetch Sandbox request failed before a response was received.")
        if response.status == 401:
            raise FetchSandboxError(
                "Fetch Sandbox rejected the request (401). Check the API key or sandbox auth mode."
            )
        if response.status >= 400:
            raise FetchSandboxError(
                f"Fetch Sandbox request failed with HTTP {response.status}: {response.reason}"
            )
        return data, headers, response.reason

    @staticmethod
    def _read_limited_response(response: HttpResponseLike, max_bytes: int) -> bytes:
        content_length = response.getheader("Content-Length")
        if content_length is not None:
            invalid_length_message = (
                "Fetch Sandbox response has invalid Content-Length "
                f"({content_length})."
            )
            try:
                declared_size = int(content_length)
            except (TypeError, ValueError):
                raise FetchSandboxError(invalid_length_message)
            if declared_size < 0:
                raise FetchSandboxError(invalid_length_message)
            if declared_size > max_bytes:
                raise FetchSandboxError(
                    "Fetch Sandbox response too large "
                    f"(Content-Length {content_length} bytes, limit {max_bytes} bytes)."
                )

        total = 0
        data = bytearray()
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise FetchSandboxError(
                    "Fetch Sandbox response exceeded maximum size "
                    f"({total} bytes, limit {max_bytes} bytes)."
                )
            data.extend(chunk)
        return bytes(data)

    @staticmethod
    def _content_type(header: str) -> str:
        return header.split(";", 1)[0].strip().lower()
