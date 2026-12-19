"""Offline tests for app/health.py sidecar — no network, no Streamlit.

Covers:
  GET /health (liveness, always 200), GET /ready (readiness, 200 vs 503),
  HEAD, 404, cached readiness, and pure helper contracts (payloads, port, probe).
"""
import json
import os
import sys
import time
import unittest
import urllib.error
import urllib.request
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests import hermetic  # noqa: E402,F401  (hermetic test session; see tests/hermetic.py)
from tests.health_fixtures import free_port  # noqa: E402

from app import extractors, health  # noqa: E402
from app.config import Settings  # noqa: E402


# ------------------------------------------------------------------ helpers
def _free_port_server(probe_return=None):
    """Start a health server on an ephemeral port; caller must stop it.

    If probe_return is not None, patch health._probe_llm_readiness to return it.
    Returns (server, port, patcher_or_None).

    The port is asked for here rather than passed as 0: to this sidecar 0 is not
    "any port", it is "no sidecar" (ISSUE-005) — see TestHealthPortDisabled.
    """
    health.stop_health_server()
    patcher = None
    if probe_return is not None:
        patcher = patch.object(health, "_probe_llm_readiness", return_value=probe_return)
        patcher.start()
    server = health.start_health_server(port=free_port(), host="127.0.0.1")
    assert server is not None, "health server failed to bind on ephemeral port"
    # Give the daemon thread a moment to start listening.
    time.sleep(0.15)
    port = server.server_address[1]
    return server, port, patcher


def _cleanup(patcher):
    if patcher is not None:
        patcher.stop()
    health.stop_health_server()
    # Allow socket to close; avoid Address already in use on next test.
    time.sleep(0.05)


def _get_json(url, timeout=2):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body), dict(resp.headers)


def _head_request(host, port, path, timeout=2):
    conn = HTTPConnection(host, port, timeout=timeout)
    conn.request("HEAD", path)
    resp = conn.getresponse()
    status = resp.status
    headers = dict(resp.getheaders())
    body = resp.read()  # HEAD should be empty
    conn.close()
    return status, headers, body


# ------------------------------------------------------------------ pure helpers
class TestHealthPure(unittest.TestCase):
    def test_health_payload_shape(self):
        payload = health._health_payload()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "va-lay-statement-evaluator")
        self.assertIsInstance(payload["uptime_s"], int)
        self.assertGreaterEqual(payload["uptime_s"], 0)
        self.assertIn("T", payload["timestamp"])
        self.assertTrue(payload["timestamp"].endswith("Z"))

    def test_health_payload_does_not_probe_cache(self):
        fake_cache = Mock()
        fake_cache.health.return_value = {"backend": "local_lru"}
        with patch("app.shared_cache.get_cache", return_value=fake_cache):
            payload = health._health_payload()
        self.assertEqual(payload["cache"]["backend"], "local_lru")
        fake_cache.health.assert_called_once_with(probe=False)

    def test_ready_payload_ready_true(self):
        payload = health._ready_payload(True, "ready")
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["detail"], "ready")

    def test_ready_payload_not_ready(self):
        payload = health._ready_payload(False, "missing OPENAI_API_KEY")
        self.assertFalse(payload["ready"])
        self.assertEqual(payload["status"], "not_ready")
        # still carries uptime/service
        self.assertIn("uptime_s", payload)
        self.assertIn("service", payload)

    def test_health_port_env_overrides_config(self):
        with patch.dict("os.environ", {"VA_LSE_HEALTH_PORT": "9009"}, clear=False):
            self.assertEqual(health._health_port(), 9009)

    def test_health_port_ignores_invalid_env_and_falls_back(self):
        # invalid values fall back to config/default 8001. 0 is deliberately not
        # on this list: it is a valid answer ("disabled"), not a rejected typo.
        for bad in ("", "-1", "999999", "not-a-number"):
            with patch.dict("os.environ", {"VA_LSE_HEALTH_PORT": bad}, clear=False):
                port = health._health_port()
                self.assertIsInstance(port, int)
                self.assertGreaterEqual(port, 1)
                self.assertLessEqual(port, 65535)

    def test_health_port_zero_is_the_documented_disable_value(self):
        """``VA_LSE_HEALTH_PORT=0`` is honoured, not silently replaced by 8001."""
        with patch.dict("os.environ", {"VA_LSE_HEALTH_PORT": "0"}, clear=False):
            self.assertEqual(health._health_port(), health.DISABLED_PORT)
        # config.HEALTH_PORT reads the same knob and agrees, which is the point:
        # the two spellings of "disabled" cannot disagree.
        with patch("app.config.HEALTH_PORT", 0):
            with patch.dict("os.environ", {}, clear=False):
                os.environ.pop("VA_LSE_HEALTH_PORT", None)
                self.assertEqual(health._health_port(), health.DISABLED_PORT)

    def test_health_host_env_is_honoured(self):
        for value in ("127.0.0.1", "0.0.0.0", "::1", "localhost"):
            with self.subTest(value=value):
                with patch.dict("os.environ", {"VA_LSE_HEALTH_HOST": value}, clear=False):
                    self.assertEqual(health._health_host(), value)

    def test_health_host_defaults_to_every_interface(self):
        """The container default: a kubelet probe arrives from outside the pod."""
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("VA_LSE_HEALTH_HOST", None)
            self.assertEqual(health.DEFAULT_HEALTH_HOST, "0.0.0.0")
            self.assertEqual(health._health_host(), "0.0.0.0")

    def test_health_host_ignores_unusable_values(self):
        # None of these is an interface. Falling back beats refusing to start the
        # app over a malformed bind address.
        for bad in ("", "   ", "0.0.0.0/24", "http://127.0.0.1", "127.0.0.1 8001", "a;b"):
            with self.subTest(value=bad):
                with patch.dict("os.environ", {"VA_LSE_HEALTH_HOST": bad}, clear=False):
                    self.assertEqual(health._health_host(), "0.0.0.0")

    def test_start_health_server_honours_the_host_env(self):
        """The bind address a sandbox relies on, end to end."""
        health.stop_health_server()
        try:
            with patch.dict("os.environ", {"VA_LSE_HEALTH_HOST": "127.0.0.1"}, clear=False):
                server = health.start_health_server(port=free_port())
            self.assertIsNotNone(server, "health server failed to bind on loopback")
            assert server is not None
            self.assertEqual(server.server_address[0], "127.0.0.1")
        finally:
            health.stop_health_server()

    def test_an_explicit_host_beats_the_environment(self):
        """So a test (or an embedder) cannot be moved by an exported variable.

        203.0.113.0/24 is reserved for documentation, so nothing on this machine
        can bind it: a server that came up proves the argument won.
        """
        health.stop_health_server()
        try:
            with patch.dict("os.environ", {"VA_LSE_HEALTH_HOST": "203.0.113.1"}, clear=False):
                server = health.start_health_server(port=free_port(), host="127.0.0.1")
            self.assertIsNotNone(server, "explicit host did not win over the environment")
            assert server is not None
            self.assertEqual(server.server_address[0], "127.0.0.1")
        finally:
            health.stop_health_server()

    def test_an_unbindable_host_is_never_fatal(self):
        """Health is best-effort: the app starts even when the probe cannot."""
        health.stop_health_server()
        self.assertIsNone(health.start_health_server(port=free_port(), host="203.0.113.1"))
        health.stop_health_server()

    def test_probe_missing_api_key_not_ready(self):
        fake = Settings(
            api_key="",
            base_url="https://example.com/v1",
            model_main="m",
            model_fast="f",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        with patch("app.config.load_settings", return_value=fake):
            ready, detail = health._probe_llm_readiness()
            self.assertFalse(ready)
            self.assertIn("missing OPENAI_API_KEY", detail)

    def test_probe_missing_base_url_not_ready(self):
        fake = Settings(
            api_key="sk-test",
            base_url="",
            model_main="m",
            model_fast="f",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        with patch("app.config.load_settings", return_value=fake):
            ready, detail = health._probe_llm_readiness()
            self.assertFalse(ready)
            self.assertIn("missing base_url", detail)

    def test_probe_success_both_models_listed(self):
        fake = Settings(
            api_key="sk-test",
            base_url="https://example.com/v1",
            model_main="qwen3.7-max",
            model_fast="qwen3.7-flash",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        payload = json.dumps({"data": [{"id": "qwen3.7-max"}, {"id": "qwen3.7-flash"}, {"id": "other"}]}).encode()
        fake_resp = MagicMock()
        fake_resp.read.return_value = payload
        fake_resp.__enter__ = lambda _: fake_resp
        fake_resp.__exit__ = lambda *_: False
        with patch("app.config.load_settings", return_value=fake):
            with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
                ready, detail = health._probe_llm_readiness()
                self.assertTrue(ready)
                self.assertEqual(detail, "ready")
                req = mock_open.call_args[0][0]
                self.assertTrue(req.full_url.endswith("/models"))
                self.assertIn("Bearer sk-test", req.headers.get("Authorization", ""))

    def test_probe_missing_model_not_ready(self):
        fake = Settings(
            api_key="sk-test",
            base_url="https://example.com/v1",
            model_main="qwen3.7-max",
            model_fast="qwen3.7-flash",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        payload = json.dumps({"data": [{"id": "qwen3.7-max"}]}).encode()
        fake_resp = MagicMock()
        fake_resp.read.return_value = payload
        fake_resp.__enter__ = lambda _: fake_resp
        fake_resp.__exit__ = lambda *_: False
        with patch("app.config.load_settings", return_value=fake):
            with patch("urllib.request.urlopen", return_value=fake_resp):
                ready, detail = health._probe_llm_readiness()
                self.assertFalse(ready)
                self.assertIn("Fast model", detail)
                self.assertIn("qwen3.7-flash", detail)

    def test_probe_network_error_not_ready(self):
        fake = Settings(
            api_key="sk-test",
            base_url="https://example.com/v1",
            model_main="m",
            model_fast="f",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        with patch("app.config.load_settings", return_value=fake):
            with patch("urllib.request.urlopen", side_effect=Exception("network down")):
                ready, detail = health._probe_llm_readiness()
                self.assertFalse(ready)
                self.assertIn("llm probe failed", detail)

    def test_probe_malformed_json_not_ready(self):
        fake = Settings(
            api_key="sk-test",
            base_url="https://example.com/v1",
            model_main="m",
            model_fast="f",
            fetch_api_key="",
            fetch_base_url="https://fetchsandbox.com",
            fetch_records_path="/medical_records/{patient_id}",
        )
        fake_resp = MagicMock()
        fake_resp.read.return_value = b"not json at all"
        fake_resp.__enter__ = lambda _: fake_resp
        fake_resp.__exit__ = lambda *_: False
        with patch("app.config.load_settings", return_value=fake):
            with patch("urllib.request.urlopen", return_value=fake_resp):
                ready, detail = health._probe_llm_readiness()
                self.assertFalse(ready)

    def test_cached_readiness_uses_ttl(self):
        health.stop_health_server()
        call_count = 0

        def fake_probe():
            nonlocal call_count
            call_count += 1
            return True, "ready"

        with patch.object(health, "_probe_llm_readiness", side_effect=fake_probe):
            first_ready, _ = health._cached_readiness(force=True)
            self.assertTrue(first_ready)
            self.assertEqual(call_count, 1)
            # second call within TTL returns cached without calling probe again
            second_ready, _ = health._cached_readiness()
            self.assertTrue(second_ready)
            self.assertEqual(call_count, 1)
            # force bypasses cache
            third_ready, _ = health._cached_readiness(force=True)
            self.assertTrue(third_ready)
            self.assertEqual(call_count, 2)
        health.stop_health_server()


# ------------------------------------------------------------------ server integration (loopback, no external network)
class TestHealthExtractorBlock(unittest.TestCase):
    """`/health` says which reader is in use, and whether it has already fallen back.

    The fallback is the failure that mimics success: sandbox mode fails open per file,
    so a box that cannot be reached finishes the run with its scanned pages simply
    empty. "Is it reading files on a box, or pretending to?" therefore has to be
    answerable from the endpoint operators already poll.
    """

    def setUp(self):
        extractors.reset_extraction_status()
        self.addCleanup(extractors.reset_extraction_status)

    def test_the_payload_says_which_reader_is_configured(self):
        payload = health._health_payload()

        self.assertEqual(payload["extractor"]["mode"], "in-process")
        self.assertEqual(payload["extractor"]["fallbacks"], 0)
        self.assertIsNone(payload["extractor"]["last_fallback"])

    def test_a_configured_sandbox_is_reported_with_its_runner(self):
        extractors.record_configuration(
            mode="sandbox", runner="python scripts/vercel_sandbox_runner.py {work}", timeout_seconds=900
        )

        block = health._health_payload()["extractor"]

        self.assertEqual(block["mode"], "sandbox")
        self.assertIn("vercel_sandbox_runner.py", block["runner"])
        self.assertEqual(block["timeout_seconds"], 900)

    def test_a_fallback_is_visible_with_its_reason(self):
        extractors.record_fallback("the box did not answer within 900s for records.pdf", "records.pdf")

        block = health._health_payload()["extractor"]

        self.assertEqual(block["fallbacks"], 1)
        self.assertEqual(block["last_fallback"]["label"], "records.pdf")
        self.assertIn("did not answer within", block["last_fallback"]["reason"])
        self.assertTrue(block["last_fallback"]["at"].endswith("Z"))

    def test_a_fallback_never_makes_the_app_look_unhealthy(self):
        """Records were still read — just not on the box. The pod is fine."""
        extractors.record_configuration(mode="sandbox", problem="no runner is set")
        extractors.record_fallback("no runner command configured", "records.pdf")

        payload = health._health_payload()

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["extractor"]["problem"], "no runner is set")
        self.assertTrue(health._ready_payload(True, "ready")["status"], "ready")

    def test_reading_the_block_does_not_probe_anything(self):
        """/health is polled by the kubelet: configuration only, no network, no process."""
        extractors.record_configuration(mode="sandbox", runner="box-run {work}")

        with patch("subprocess.run", side_effect=AssertionError("probed on the liveness path")):
            payload = health._health_payload()

        self.assertEqual(payload["extractor"]["mode"], "sandbox")


class TestHealthServer(unittest.TestCase):
    def test_liveness_get_returns_200_json(self):
        server, port, patcher = _free_port_server(probe_return=(True, "ready"))
        try:
            status, payload, headers = _get_json(f"http://127.0.0.1:{port}/health")
            self.assertEqual(status, 200)
            self.assertEqual(payload["status"], "ok")
            self.assertIn("uptime_s", payload)
            self.assertEqual(payload["service"], "va-lay-statement-evaluator")
            self.assertEqual(headers.get("Content-Type"), "application/json; charset=utf-8")
            self.assertEqual(headers.get("Cache-Control"), "no-store")
        finally:
            _cleanup(patcher)

    def test_liveness_head_returns_200_no_body(self):
        server, port, patcher = _free_port_server()
        try:
            status, headers, body = _head_request("127.0.0.1", port, "/health")
            self.assertEqual(status, 200)
            self.assertEqual(body, b"")
            self.assertEqual(headers.get("Content-Type"), "application/json; charset=utf-8")
        finally:
            _cleanup(patcher)

    def test_readiness_when_ready_returns_200(self):
        server, port, patcher = _free_port_server(probe_return=(True, "ready"))
        try:
            status, payload, _ = _get_json(f"http://127.0.0.1:{port}/ready")
            self.assertEqual(status, 200)
            self.assertTrue(payload["ready"])
            self.assertEqual(payload["status"], "ready")
        finally:
            _cleanup(patcher)

    def test_readiness_when_not_ready_returns_503(self):
        server, port, patcher = _free_port_server(probe_return=(False, "missing OPENAI_API_KEY"))
        try:
            # readiness is cached per handler; force a fresh probe for this port
            health._cached_readiness(force=True)
            url = f"http://127.0.0.1:{port}/ready"
            req = urllib.request.Request(url)
            try:
                with urllib.request.urlopen(req, timeout=2) as resp:  # noqa: S310
                    self.fail(f"expected HTTPError 503, got {resp.status}")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 503)
                body = json.loads(exc.read().decode("utf-8"))
                self.assertFalse(body["ready"])
                self.assertEqual(body["status"], "not_ready")
                self.assertIn("OPENAI_API_KEY", body["detail"])
        finally:
            _cleanup(patcher)

    def test_readiness_cached_between_requests(self):
        # Within TTL, the second GET must not re-probe.
        call_count = 0

        def counting_probe():
            nonlocal call_count
            call_count += 1
            return True, "ready"

        health.stop_health_server()
        patcher = patch.object(health, "_probe_llm_readiness", side_effect=counting_probe)
        patcher.start()
        server = health.start_health_server(port=free_port(), host="127.0.0.1")
        assert server is not None
        time.sleep(0.15)
        port = server.server_address[1]
        try:
            _get_json(f"http://127.0.0.1:{port}/ready")
            self.assertEqual(call_count, 1)
            _get_json(f"http://127.0.0.1:{port}/ready")
            # still 1 because of TTL cache
            self.assertEqual(call_count, 1)
        finally:
            _cleanup(patcher)

    def test_readiness_head_when_not_ready_returns_503_no_body(self):
        server, port, patcher = _free_port_server(probe_return=(False, "llm probe failed: TimeoutError: "))
        try:
            health._cached_readiness(force=True)
            status, headers, body = _head_request("127.0.0.1", port, "/ready")
            self.assertEqual(status, 503)
            self.assertEqual(body, b"")
            # HEAD still sends Content-Type/Length as GET would
            self.assertEqual(headers.get("Content-Type"), "application/json; charset=utf-8")
        finally:
            _cleanup(patcher)

    def test_unknown_path_returns_404(self):
        server, port, patcher = _free_port_server()
        try:
            url = f"http://127.0.0.1:{port}/unknown"
            req = urllib.request.Request(url)
            try:
                with urllib.request.urlopen(req, timeout=2) as resp:  # noqa: S310
                    self.fail(f"expected 404, got {resp.status}")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 404)
                body = json.loads(exc.read().decode("utf-8"))
                self.assertEqual(body["status"], "not_found")
        finally:
            _cleanup(patcher)

    def test_start_health_server_idempotent(self):
        health.stop_health_server()
        patcher = None
        try:
            s1 = health.start_health_server(port=free_port(), host="127.0.0.1")
            assert s1 is not None
            time.sleep(0.05)
            s2 = health.start_health_server(port=free_port(), host="127.0.0.1")
            self.assertIs(s1, s2)
        finally:
            _cleanup(patcher)

    def test_liveness_never_touches_llm_probe(self):
        # GET /health must not call _probe_llm_readiness at all.
        health.stop_health_server()
        patcher = patch.object(health, "_probe_llm_readiness", side_effect=AssertionError("probe must not be called for liveness"))
        patcher.start()
        server = health.start_health_server(port=free_port(), host="127.0.0.1")
        assert server is not None
        time.sleep(0.15)
        port = server.server_address[1]
        try:
            status, _, _ = _get_json(f"http://127.0.0.1:{port}/health")
            self.assertEqual(status, 200)
        finally:
            _cleanup(patcher)

    def test_liveness_does_not_probe_shared_cache(self):
        health.stop_health_server()
        fake_cache = Mock()
        fake_cache.health.return_value = {"backend": "upstash_redis", "reachable": None}
        cache_patcher = patch("app.shared_cache.get_cache", return_value=fake_cache)
        cache_patcher.start()
        server = health.start_health_server(port=free_port(), host="127.0.0.1")
        assert server is not None
        time.sleep(0.15)
        port = server.server_address[1]
        try:
            status, payload, _ = _get_json(f"http://127.0.0.1:{port}/health")
            self.assertEqual(status, 200)
            self.assertEqual(payload["cache"]["backend"], "upstash_redis")
            fake_cache.health.assert_called_with(probe=False)
        finally:
            _cleanup(cache_patcher)


# ------------------------------------------------------------------ disabled sidecar
class TestHealthPortDisabled(unittest.TestCase):
    """``0`` is the documented "no sidecar" value, for every caller (ISSUE-005).

    ``app/config.py`` says ``VA_LSE_HEALTH_PORT=0`` disables the sidecar, and the
    worker's own knob says the same, but only ``run_app.py`` checked. An
    operator who set 0 to keep three unauthenticated routes off a machine still
    got 8001 listening the moment anything else called ``start_health_server()``.
    The rule now lives with the function that binds the socket, so it cannot be
    forgotten by the next entry point.
    """

    def setUp(self) -> None:
        health.stop_health_server()
        self.addCleanup(health.stop_health_server)

    def test_an_explicit_zero_returns_none_without_constructing_a_server(self):
        with patch.object(health, "ThreadingHTTPServer") as constructor:
            self.assertIsNone(health.start_health_server(0))
            self.assertIsNone(health.start_health_server(0, host="127.0.0.1"))
            self.assertIsNone(health.start_health_server(port=0))
        constructor.assert_not_called()
        self.assertIsNone(health._server)

    def test_health_port_zero_in_the_environment_disables_it(self):
        """No argument passed, ``VA_LSE_HEALTH_PORT=0``: nothing binds."""
        with patch.dict("os.environ", {"VA_LSE_HEALTH_PORT": "0"}, clear=False), \
                patch.object(health, "ThreadingHTTPServer") as constructor:
            self.assertIsNone(health.start_health_server())
            self.assertIsNone(health.start_health_server(host="127.0.0.1"))
        constructor.assert_not_called()
        self.assertIsNone(health._server)

    def test_the_worker_honours_va_lse_worker_health_port_zero(self):
        """The path ISSUE-022(c) flagged: worker sidecar, port 0, no socket."""
        from app import config, worker

        with patch.dict("os.environ", {"VA_LSE_MODE": "synthetic"}, clear=False), \
                patch.object(config, "JOB_QUEUE_WORKER_HEALTH_PORT", 0), \
                patch.object(health, "ThreadingHTTPServer") as constructor:
            worker._start_health_server()
            # And the central rule, independent of the worker's own shortcut.
            self.assertIsNone(
                health.start_health_server(config.JOB_QUEUE_WORKER_HEALTH_PORT)
            )
        constructor.assert_not_called()
        self.assertIsNone(health._server)

    def test_disabling_once_does_not_disable_the_process_afterwards(self):
        """The idempotent fast path must not record "disabled" as a server."""
        with patch.dict("os.environ", {"VA_LSE_HEALTH_PORT": "0"}, clear=False):
            self.assertIsNone(health.start_health_server())
        server = health.start_health_server(port=free_port(), host="127.0.0.1")
        self.assertIsNotNone(server)
        assert server is not None
        status, payload, _ = _get_json(f"http://127.0.0.1:{server.server_address[1]}/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")


# ------------------------------------------------- broken optional subsystems
class TestHealthImportFailureResilience(unittest.TestCase):
    """A broken optional import never turns a probe route into a 500.

    ``_health_payload`` used to import ``queue_policy`` and ``pilot`` outside any
    guard. The process was serving, the payload assembly raised, the handler's
    last-resort clause answered 500, and a 500 on a liveness route means "remove
    this pod from the pool and restart it" — for the crime of one failed import
    (ISSUE-004, ISSUE-016). Setting a module to ``None`` in ``sys.modules`` is
    how CPython spells "importing this raises", so these tests break the import
    itself rather than only the call that follows it.
    """

    def test_payload_survives_a_broken_queue_policy_import(self):
        with patch.dict(sys.modules, {"app.queue_policy": None}):
            payload = health._health_payload()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "va-lay-statement-evaluator")
        self.assertEqual(payload["job_queue"]["backend"], "unavailable")

    def test_payload_survives_a_broken_pilot_block(self):
        """Both imports in the pilot block are inside the guard (ISSUE-016).

        The two are broken differently on purpose. ``from .log_retention import
        retention_health`` names a module, so ``None`` in ``sys.modules`` makes
        the import itself raise ImportError. ``from . import pilot`` binds
        through the package's own attribute, so that one is sabotaged at the
        attribute — either way the block degrades and liveness does not.
        """
        expected = {"active": False, "reason": "unavailable"}
        with patch.dict("os.environ", {"VA_LSE_MODE": "controlled-pilot"}, clear=False):
            with patch.dict(sys.modules, {"app.log_retention": None}):
                payload = health._health_payload()
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["pilot_log_retention"], expected)
            with patch.object(sys.modules["app"], "pilot", None):
                payload = health._health_payload()
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["pilot_log_retention"], expected)

    def test_every_optional_subsystem_can_be_unimportable_at_once(self):
        """The base payload is not optional, and it does not depend on them."""
        broken = {
            name: None
            for name in (
                "app.queue_policy", "app.job_queue", "app.log_retention",
                "app.tracing", "app.audit", "app.audit_backup", "app.audit_restore",
                "app.llm", "app.extractors", "app.shared_cache", "app.metrics",
            )
        }
        with patch.dict(sys.modules, broken):
            payload = health._health_payload()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "va-lay-statement-evaluator")
        self.assertIsInstance(payload["uptime_s"], int)
        json.dumps(payload)  # the handler serialises this; it must stay JSON-safe

    def test_liveness_and_scrape_still_answer_over_http(self):
        """200 from the socket, with what a probe and a scrape actually read."""
        server, port, patcher = _free_port_server(probe_return=(True, "ready"))
        try:
            with patch.dict(
                sys.modules,
                {"app.queue_policy": None, "app.pilot": None, "app.metrics": None},
            ):
                status, payload, _ = _get_json(f"http://127.0.0.1:{port}/health")
                self.assertEqual(status, 200)
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["job_queue"]["backend"], "unavailable")

                request = urllib.request.Request(f"http://127.0.0.1:{port}/metrics")
                with urllib.request.urlopen(request, timeout=2) as response:  # noqa: S310
                    body = response.read().decode("utf-8")
                    self.assertEqual(response.status, 200)
                    self.assertEqual(
                        dict(response.headers).get("Content-Type"),
                        health.FALLBACK_METRICS_CONTENT_TYPE,
                    )
                    self.assertIn("va_lse_up 1", body)
        finally:
            _cleanup(patcher)

    def test_liveness_stays_200_while_draining_with_broken_imports(self):
        """The draining pod must still answer liveness (PILOT.md), imports or not."""
        from app import shutdown

        shutdown.reset_for_tests()
        self.addCleanup(shutdown.reset_for_tests)
        server, port, patcher = _free_port_server(probe_return=(True, "ready"))
        try:
            shutdown._shutdown_requested.set()
            with patch.dict(
                sys.modules,
                {"app.queue_policy": None, "app.pilot": None, "app.shutdown": None},
            ):
                status, payload, _ = _get_json(f"http://127.0.0.1:{port}/health")
            self.assertEqual(status, 200)
            self.assertEqual(payload["status"], "ok")
        finally:
            _cleanup(patcher)

    def test_readiness_says_not_ready_instead_of_500(self):
        """A readiness probe that cannot answer says no. It does not 500."""
        health.stop_health_server()
        patcher = patch.object(
            health, "_probe_llm_readiness", side_effect=ImportError("app.config unavailable")
        )
        patcher.start()
        server = health.start_health_server(port=free_port(), host="127.0.0.1")
        assert server is not None
        time.sleep(0.15)
        port = server.server_address[1]
        try:
            request = urllib.request.Request(f"http://127.0.0.1:{port}/ready")
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=2)  # noqa: S310
            self.assertEqual(caught.exception.code, 503)
            body = json.loads(caught.exception.read().decode("utf-8"))
            self.assertEqual(body["status"], "not_ready")
            self.assertFalse(body["ready"])
            self.assertIn("readiness unavailable", body["detail"])
        finally:
            _cleanup(patcher)


if __name__ == "__main__":
    unittest.main()
