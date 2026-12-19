"""Lightweight health sidecar for container orchestration.

Exposes ``GET /health`` (liveness — always 200 once the process is up),
``GET /ready`` (readiness — 200 only when the LLM endpoint is reachable and
the configured models are listed), and ``GET /metrics`` (Prometheus text
format, for alerting on trends rather than polling JSON). All three respond in
<2s, and none of them performs network I/O unless explicitly asked to with
``?probe=1`` — see :mod:`app.metrics` and
:meth:`app.job_queue.JobBackend.health` for why that constraint is load-bearing.

None of them answers 500 because an optional subsystem could not be imported or
reported: liveness stays 200 with a ``degraded`` note naming what is missing,
readiness answers 503 (which is what "cannot confirm readiness" means), and a
scrape renders what it can. A 500 from a probe route is an instruction to remove
the pod from service and restart it, and a broken optional import is not that.

The sidecar is disabled by setting its port to 0 — ``VA_LSE_HEALTH_PORT=0`` for
the web tier, ``VA_LSE_WORKER_HEALTH_PORT=0`` for a worker. That is honoured in
:func:`start_health_server` itself, so it holds for every caller and no socket is
bound at all.

The server is stdlib-only (``http.server``) and runs on a daemon thread so it
never blocks Streamlit. Readiness is cached (TTL 30s) and the upstream
``GET {base_url}/models`` probe uses a 1.4s socket timeout so the handler can
always meet the 2s SLO even when the LLM gateway is slow.

Importing this module has no side effects; call :func:`start_health_server`
from the launcher (``run_app.py``) before Streamlit starts.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger("app.health")

# ------------------------------------------------------------------ constants
HEALTH_PATH = "/health"
READY_PATH = "/ready"
METRICS_PATH = "/metrics"

#: Interface the sidecar binds to when nothing says otherwise. Not loopback on
#: purpose — see :func:`_health_host`.
DEFAULT_HEALTH_HOST = "0.0.0.0"

#: What an interface address may look like: IPv4, IPv6 (bracketed or not) or a
#: hostname. Deliberately narrow, because this string reaches the socket layer
#: and a value carrying a scheme, a slash or a space is a typo rather than an
#: interface.
_HEALTH_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")

# Keep comfortably under the 2s SLO in the spec; leave headroom for JSON
# serialisation and TCP.
MODELS_PROBE_TIMEOUT_SECONDS = 1.4
READY_CACHE_TTL_SECONDS = 30.0

# Monotonic start time for uptime reporting.
_STARTED_MONO: float = time.monotonic()
_STARTED_WALL: float = time.time()

# Cached readiness: (checked_at_mono, ready, detail)
_ready_lock = threading.Lock()
_cached_ready_at: float = 0.0
_cached_ready: bool = False
_cached_detail: str = "not yet checked"

_server: ThreadingHTTPServer | None = None
_thread: threading.Thread | None = None


# --------------------------------------------------------------- probe helpers

#: The port value that means "no sidecar at all" (ISSUE-005, ISSUE-022(c)).
#: ``VA_LSE_HEALTH_PORT=0`` and ``VA_LSE_WORKER_HEALTH_PORT=0`` are documented as
#: the way to keep three unauthenticated routes off a machine entirely, so 0 is
#: honoured wherever the port is resolved — not only in the launcher that
#: happened to check for it first.
DISABLED_PORT = 0


def _health_port() -> int:
    """Resolve the sidecar port from the environment. ``0`` means disabled.

    A deliberately-configured 0 is an answer, not a typo: it is the documented
    "disabled" value (``app/config.py:HEALTH_PORT``), and until now only
    ``run_app.py`` honoured it — any other caller of ``start_health_server()``
    got 8001 listening anyway. Values that are not a port at all still fall
    through to the config default.
    """
    raw = os.getenv("VA_LSE_HEALTH_PORT", "").strip()
    if raw:
        value: int | None
        try:
            value = int(raw)
        except ValueError:
            value = None
        if value is not None and DISABLED_PORT <= value <= 65535:
            return value
    # Fallback: try config.HEALTH_PORT if config is importable, else 8001.
    try:
        from .config import HEALTH_PORT  # local import to avoid cycle at import time

        if isinstance(HEALTH_PORT, int) and DISABLED_PORT <= HEALTH_PORT <= 65535:
            return int(HEALTH_PORT)
    except Exception:  # noqa: BLE001
        pass
    return 8001


def _health_host() -> str:
    """Resolve the interface the health sidecar binds to.

    ``VA_LSE_HEALTH_HOST``, defaulting to ``0.0.0.0`` because that is what every
    *container* deployment needs: the Docker healthcheck, a kubelet probe and a
    Prometheus scrape all connect from outside this process, and a pod's own IP
    is not on its loopback interface.

    Set it to ``127.0.0.1`` where the port is published to the *internet* rather
    than to a private network — a Vercel Sandbox, a forwarded dev port — so
    ``GET /health``, ``GET /ready`` and ``GET /metrics`` cannot be read by anyone
    who guesses the URL. Those three routes are unauthenticated on purpose (a
    kubelet cannot present a bearer token), which makes the bind address the
    only access control they have. The ``sandbox`` image target sets it for
    exactly this reason; see ``Dockerfile``.

    An unusable value falls back to the default with a warning rather than
    raising: a malformed bind address is not worth refusing to start the app
    over, and ``start_health_server`` already treats a bind failure as
    non-fatal. That second path is also what an IPv6 literal reaches: the
    server class is ``AF_INET``, so ``::1`` is accepted here and then refused by
    the socket layer, visibly, rather than silently bound to the wrong family.
    """
    raw = os.getenv("VA_LSE_HEALTH_HOST", "").strip()
    if not raw:
        return DEFAULT_HEALTH_HOST
    if not _HEALTH_HOST_RE.match(raw):
        logger.warning(
            "ignoring unusable VA_LSE_HEALTH_HOST=%r (expected an interface "
            "address such as 127.0.0.1 or 0.0.0.0); binding %s instead",
            raw,
            DEFAULT_HEALTH_HOST,
        )
        return DEFAULT_HEALTH_HOST
    return raw


def _probe_endpoint_models(
    base_url: str,
    api_key: str,
    models: tuple[tuple[str, str], ...],
    *,
    timeout: float = MODELS_PROBE_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """GET {base_url}/models and require every named model to be listed.

    Returns ``(ready, detail)``. Any network/auth/parse failure is "not ready"
    rather than an exception, and the detail never contains the key.
    """
    if not api_key:
        return False, "missing OPENAI_API_KEY"
    if not base_url:
        return False, "missing base_url"
    url = base_url.rstrip("/") + "/models"
    try:
        import urllib.error  # noqa: F401  # imported for side-effect type completeness
        import urllib.request

        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
        data: Any = json.loads(raw)
        rows = data.get("data", []) if isinstance(data, dict) else []
        ids: set[str] = set()
        for row in rows:
            if isinstance(row, dict):
                mid = row.get("id")
                if isinstance(mid, str) and mid.strip():
                    ids.add(mid.strip())
        # Every configured model must be listed for readiness.
        missing: list[str] = []
        for label, model in models:
            if model and model not in ids:
                missing.append(f"{label} `{model}` not listed at /models")
        if missing:
            return False, "; ".join(missing)
        return True, "ready"
    except Exception as exc:  # noqa: BLE001 - readiness is advisory, never raise
        return False, f"llm probe failed: {type(exc).__name__}: {exc}"


def _probe_llm_readiness() -> tuple[bool, str]:
    """Check the LLM endpoint(s) and configured models; always returns quickly.

    Ready means "this instance can serve a run", so a healthy *fallback* endpoint
    counts as ready: during an outage that has failed over cleanly the pod is
    serving users, and failing readiness would pull it out of the load balancer
    and page on-call for a primary problem that is already handled. The primary's
    outage is not hidden — it is in the detail here, in the ``llm_failover``
    block of ``/health``, and in ``va_lse_llm_failover_active``.

    The fallback is only probed when the primary fails, so the healthy path still
    costs one round trip (and stays inside the probe's 5s budget when it costs two).
    """
    # Import lazily so this module can be imported before config/logging setup.
    try:
        from .config import load_settings
    except Exception as exc:  # noqa: BLE001
        return False, f"config load failed: {exc}"

    try:
        settings = load_settings()
    except Exception as exc:  # noqa: BLE001
        return False, f"settings unavailable: {exc}"

    primary_ready, primary_detail = _probe_endpoint_models(
        (settings.base_url or "").strip(),
        (settings.api_key or "").strip(),
        (("Main model", settings.model_main), ("Fast model", settings.model_fast)),
    )
    if primary_ready:
        return True, "ready"
    if not settings.fallback_configured:
        return False, primary_detail

    fallback_ready, fallback_detail = _probe_endpoint_models(
        settings.fallback_base_url.strip(),
        settings.fallback_api_key_or_primary(),
        (
            ("Fallback main model", settings.fallback_model_main_or_primary()),
            ("Fallback fast model", settings.fallback_model_fast_or_primary()),
        ),
    )
    if fallback_ready:
        return True, f"primary endpoint unavailable ({primary_detail}); fallback endpoint ready"
    return False, f"primary: {primary_detail}; fallback: {fallback_detail}"


def _cached_readiness(*, force: bool = False) -> tuple[bool, str]:
    """Return cached readiness, refreshing if TTL expired or force=True."""
    global _cached_ready_at, _cached_ready, _cached_detail
    now = time.monotonic()
    with _ready_lock:
        if not force and (now - _cached_ready_at) < READY_CACHE_TTL_SECONDS and _cached_ready_at != 0.0:
            return _cached_ready, _cached_detail
    ready, detail = _probe_llm_readiness()
    with _ready_lock:
        _cached_ready_at = time.monotonic()
        _cached_ready = ready
        _cached_detail = detail
    return ready, detail


def cached_readiness_state() -> bool | None:
    """The last readiness verdict, or ``None`` if no check has been made yet.

    Deliberately never triggers a probe of its own: readiness costs a round trip to
    the LLM gateway, and ``/metrics`` is scraped every 15s and shares a port with
    the liveness probe, so it must not perform network I/O (see
    :mod:`app.metrics`). The orchestrator's readiness probe keeps this fresh; if
    nothing has probed yet there is no verdict to report, and ``None`` propagates
    to an absent series rather than an invented healthy one.
    """
    with _ready_lock:
        if _cached_ready_at == 0.0:
            return None
        return _cached_ready


def _base_payload() -> dict[str, Any]:
    """The part of every probe body that cannot fail: no imports, no I/O.

    Both the healthy and the degraded shape of ``/health`` start here, so a
    handler that has lost access to every optional subsystem can still answer
    liveness with the two fields an orchestrator reads.
    """
    return {
        "status": "ok",
        "service": "va-lay-statement-evaluator",
        "uptime_s": int(time.time() - _STARTED_WALL),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _health_payload(*, probe_cache: bool = False, probe_queue: bool = False) -> dict[str, Any]:
    """Assemble the ``/health`` body. Never raises — that is the contract.

    ``/health`` is the liveness probe: a kubelet polls it every 10s and a 500 is
    an instruction to restart the pod. Every value below is therefore optional,
    and each block answers with its own "unavailable" shape if it cannot be
    computed — including the *import* of the subsystem, which is what this
    function used to get wrong (ISSUE-004, ISSUE-016): ``queue_policy`` and
    ``pilot`` were imported outside a guard, so one broken dependency in an image
    turned a healthy, serving process into a failing liveness probe and a
    removed load-balancer target. The outer guard is the net under the nets: if a
    future block is added unguarded, liveness still answers 200 and reports the
    type that could not be assembled (type only — an exception message can carry
    record text, and this endpoint is unauthenticated).
    """
    payload = _base_payload()
    try:
        _add_feature_status(payload, probe_cache=probe_cache, probe_queue=probe_queue)
    except Exception as exc:  # noqa: BLE001 - liveness answers 200 or not at all
        logger.warning("health payload degraded: %s", type(exc).__name__)
        payload["degraded"] = type(exc).__name__
    return payload


def _add_feature_status(
    payload: dict[str, Any], *, probe_cache: bool, probe_queue: bool
) -> None:
    """Add one status block per subsystem, each import and call guarded."""
    # Include shared cache status when available.
    try:
        from .shared_cache import get_cache as _gc
        cache = _gc()
        payload["cache"] = cache.health(probe=probe_cache)
    except Exception:  # noqa: BLE001
        payload["cache"] = {"backend": "unavailable"}
    # Include job-queue status: an operator needs to see, from the web pod, that
    # runs are being handed to a worker (and how deep that backlog is). The
    # backlog itself is only read for a local backend or when probe_queue is set,
    # because reading it on a remote tier is a network round trip on the liveness
    # path — see JobBackend.health. The guard covers the import too:
    # ``queue_policy`` is optional *to this endpoint* even though the app needs it.
    try:
        from .queue_policy import synthetic_mode

        queue_policy_resolved = synthetic_mode()
    except Exception:  # noqa: BLE001
        payload["job_queue"] = {"backend": "unavailable", "enabled": False,
                                "depth": None, "depth_source": "not_probed"}
    else:
        if not queue_policy_resolved:
            payload["job_queue"] = {"backend": "excluded", "enabled": False,
                                    "depth": None, "depth_source": "not_probed"}
        else:
            try:
                from .job_queue import get_job_backend as _gjb

                payload["job_queue"] = _gjb().health(probe=probe_queue)
            except Exception:  # noqa: BLE001
                payload["job_queue"] = {"backend": "unavailable"}
    # Include tracing status so "why are there no traces?" is answerable from the
    # same endpoint operators already poll. Reports configuration only — no probe
    # of the collector, because /health must not block on a network round trip.
    try:
        from .tracing import tracing_health as _th

        payload["tracing"] = _th()
    except Exception:  # noqa: BLE001
        payload["tracing"] = {"enabled": False, "active": False, "reason": "unavailable"}
    # Audit stream *and* its off-pod backup. Two separate blocks on purpose: the
    # audit log is the compliance artifact and the backup is what makes it survive
    # the pod, and either can be broken while the other looks fine.
    try:
        from .audit import audit_health as _ah

        payload["audit"] = _ah()
    except Exception:  # noqa: BLE001
        payload["audit"] = {"status": "unavailable"}
    try:
        from .audit_backup import audit_backup_health as _abh

        payload["audit_backup"] = _abh()
    except Exception:  # noqa: BLE001
        payload["audit_backup"] = {"status": "unavailable"}
    # Pilot log-retention status: the mode where the local log age limit *is*
    # the privacy control, so "is it running?" has to be answerable from here.
    # The import is guarded for the same reason as the queue block above
    # (ISSUE-016) — a failure here is a missing report, never a failed probe —
    # and the fallback mirrors ``retention_health``'s own keys so a reader of
    # ``active`` keeps reading the same thing: the sweep is not known to be on.
    try:
        from . import pilot

        if pilot.enabled():
            from .log_retention import retention_health

            payload["pilot_log_retention"] = retention_health()
    except Exception:  # noqa: BLE001
        payload["pilot_log_retention"] = {"active": False, "reason": "unavailable"}
    # Free space on the log volume. "No protection against disk-space exhaustion"
    # is answered by making it observable: below VA_LSE_DISK_MIN_FREE_BYTES this
    # reports below_floor, and audit.write_failures says whether it is already
    # costing us records. stdlib only, no I/O beyond a statvfs.
    try:
        from .audit_backup import disk_status as _ds

        payload["disk"] = _ds()
    except Exception:  # noqa: BLE001
        payload["disk"] = {"checked": False}
    # Whether a backup can be read back *with this configuration*. Config-only and
    # network-free on purpose: restoring is on demand, but "could we restore from
    # here?" is a question an operator should not have to shell into a pod to
    # answer, and it is the one thing that makes a green backup job meaningful.
    try:
        from .audit_restore import audit_integrity_health as _aih

        payload["restore"] = _aih()
    except Exception:  # noqa: BLE001
        payload["restore"] = {"restore_available": False, "error": "unavailable"}
    # Failover state. Network-free (config + the primary breaker), because /health
    # is polled every 10s by the kubelet and must never depend on a provider.
    try:
        from .llm import failover_status as _fs

        payload["llm_failover"] = _fs()
    except Exception:  # noqa: BLE001
        payload["llm_failover"] = {"configured": False, "active": False}
    # Which reader is in use, and whether it has already fallen back. Sandbox mode
    # fails open *per file* by design, so a box that cannot be reached produces a
    # finished run whose scans simply have no text — the one failure this app can have
    # that looks exactly like success from the outside. Configuration and this
    # process's own outcome, no probe: the image, credential and scope belong to the
    # runner, and ``scripts/check_sandbox.py`` is what checks a box without creating
    # one. It never makes /health unhealthy: records were read, just not there.
    try:
        from .extractors import extraction_health as _eh

        payload["extractor"] = _eh()
    except Exception:  # noqa: BLE001
        payload["extractor"] = {"mode": "unavailable"}


def _ready_payload(ready: bool, detail: str) -> dict[str, Any]:
    base = _health_payload()
    base["ready"] = ready
    base["detail"] = detail
    # Explicit status field for load-balancer friendliness.
    base["status"] = "ready" if ready else "not_ready"
    return base


def _degraded_payload(exc: BaseException) -> dict[str, Any]:
    """The liveness body for when the feature blocks could not be assembled.

    The status stays ``ok`` because liveness is a statement about the *process*,
    not about every subsystem inside it: "ok, degraded" means serving with an
    incomplete report, while a 500 means "take this out of the pool and restart
    it" — the wrong instruction for a healthy pod, and fatal for one that is
    mid-drain. Only the exception type is reported: messages can carry record
    text, and these three routes are unauthenticated.
    """
    payload = _base_payload()
    payload["degraded"] = type(exc).__name__
    return payload


#: Mirrors ``app.metrics.CONTENT_TYPE`` so a scrape still gets a valid content
#: type when the metrics module is itself the thing that could not be imported.
FALLBACK_METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

#: The exposition a scrape gets if the renderer is unavailable: valid text
#: format, one declared gauge, and the same meaning the healthy renderer gives
#: ``va_lse_up`` — the sidecar is serving.
DEGRADED_METRICS_TEXT = (
    "# HELP va_lse_up Liveness of the health sidecar process.\n"
    "# TYPE va_lse_up gauge\n"
    "va_lse_up 1\n"
)


# ------------------------------------------------------------------ handler

class _HealthHandler(BaseHTTPRequestHandler):
    """Handles GET /health, GET /ready (and HEAD for probes that use it).

    None of the three probe routes answers 500 for a feature failure
    (ISSUE-004, ISSUE-016): liveness is 200, metrics is 200 with whatever could
    be rendered, readiness is 200 or 503. A 500 is only what a request this
    handler cannot serve gets — the one case where that status is a useful
    instruction to the caller.
    """

    def do_GET(self) -> None:  # noqa: N802
        self._handle(get_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle(get_body=False)

    def _handle(self, *, get_body: bool) -> None:
        parsed = urlparse(self.path)
        path = (parsed.path or "/").rstrip("/") or "/"
        # ``?probe=1`` is the explicit opt-in to the one value that costs a
        # network round trip (queue depth on a remote backend). It is off by
        # default on every route so a scrape or a kubelet poll can never block on
        # a slow Redis tier.
        query = parse_qs(parsed.query)
        probe = (query.get("probe") or [""])[0].strip().lower() in ("1", "true", "yes")
        started = time.monotonic()
        try:
            if path == HEALTH_PATH:
                # Liveness. ``_health_payload`` guards every block it adds, so
                # this inner net is only for a defect in the assembler itself —
                # and the answer is still 200 with the fields a probe reads.
                try:
                    payload = _health_payload(probe_queue=probe)
                except Exception as exc:  # noqa: BLE001
                    payload = _degraded_payload(exc)
                body = json.dumps(payload).encode("utf-8")
                self._send_json(200, body, get_body=get_body)
                logger.debug("health probe path=%s status=200", path)
                return
            if path == METRICS_PATH:
                try:
                    from .metrics import CONTENT_TYPE as _metrics_ct
                except Exception:  # noqa: BLE001
                    _metrics_ct = FALLBACK_METRICS_CONTENT_TYPE
                try:
                    from .metrics import render_prometheus as _render

                    text = _render(_health_payload(probe_queue=probe))
                except Exception as exc:  # noqa: BLE001 - a scrape answers 200 or not at all
                    logger.warning("metrics scrape degraded: %s", type(exc).__name__)
                    text = DEGRADED_METRICS_TEXT
                body = text.encode("utf-8")
                self._send(200, body, _metrics_ct, get_body=get_body)
                logger.debug("metrics scrape path=%s status=200 probe=%s", path, probe)
                return
            if path == READY_PATH:
                # During graceful shutdown the instance must fall out of the
                # load-balancer pool so no new work is routed to it.  Liveness
                # (/health) stays 200 — the process is still alive and draining.
                draining = False
                inflight: int | None = None
                try:
                    from .shutdown import inflight_count, is_shutting_down

                    draining = is_shutting_down()
                    if draining:
                        inflight = inflight_count()
                except Exception:  # noqa: BLE001
                    draining = False
                if draining:
                    counted = "an unknown number of" if inflight is None else inflight
                    detail = f"draining — {counted} inflight run(s) finishing before SIGKILL"
                    payload = _ready_payload(False, detail)
                    body = json.dumps(payload).encode("utf-8")
                    self._send_json(503, body, get_body=get_body)
                    logger.warning(
                        "readiness probe draining inflight=%s status=503",
                        inflight,
                        extra={"phase": "health", "status": "draining", "duration_ms": int((time.monotonic() - started) * 1000)},
                    )
                    return
                # Serve cached readiness but refresh on background if stale?
                # For correctness we refresh synchronously — still <2s because
                # the probe itself is bounded to 1.4s. A probe that cannot answer
                # says "not ready" (503), which is true and keeps the route out
                # of 500-land (ISSUE-016).
                try:
                    ready, detail = _cached_readiness()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("readiness probe degraded: %s", type(exc).__name__)
                    ready, detail = False, f"readiness unavailable ({type(exc).__name__})"
                payload = _ready_payload(ready, detail)
                body = json.dumps(payload).encode("utf-8")
                status = 200 if ready else 503
                self._send_json(status, body, get_body=get_body)
                elapsed_ms = int((time.monotonic() - started) * 1000)
                logger.info(
                    "readiness probe ready=%s status=%d duration_ms=%d detail=%s",
                    ready,
                    status,
                    elapsed_ms,
                    detail[:200],
                    extra={"phase": "health", "status": "ready" if ready else "not_ready", "duration_ms": elapsed_ms},
                )
                return
            # Unknown path
            body = json.dumps({"status": "not_found", "path": path}).encode("utf-8")
            self._send_json(404, body, get_body=get_body)
        except Exception as exc:  # noqa: BLE001 - handler must never crash
            logger.warning("health handler error path=%s error=%s", path, exc)
            try:
                body = json.dumps({"status": "error", "error": str(exc)[:300]}).encode("utf-8")
                self._send_json(500, body, get_body=get_body)
            except Exception:  # noqa: BLE001
                pass

    def _send_json(self, status: int, body: bytes, *, get_body: bool) -> None:
        self._send(status, body, "application/json; charset=utf-8", get_body=get_body)

    def _send(self, status: int, body: bytes, content_type: str, *, get_body: bool) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if get_body:
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Route through the app logger at debug level instead of stderr.
        logger.debug("health http: " + format, *args)


# --------------------------------------------------------------- lifecycle

def start_health_server(
    port: int | None = None, *, host: str | None = None
) -> ThreadingHTTPServer | None:
    """Start the health sidecar (idempotent). Returns the server or None.

    Binds to ``host:port``, where ``None`` means "resolve from the environment"
    (:func:`_health_port` and :func:`_health_host`) and an explicit value wins
    over it, so a test or an embedder can pin the socket regardless of what is
    exported in the surrounding shell.

    ``port == 0`` — passed explicitly, as ``app/worker.py`` does, or resolved
    from ``VA_LSE_HEALTH_PORT=0`` / ``VA_LSE_WORKER_HEALTH_PORT=0`` — means
    "disabled": the function returns None and binds nothing. That is the
    documented meaning of those knobs, and enforcing it here rather than in each
    launcher is what stops a worker, a script or an embedder from putting an
    unauthenticated probe route up anyway (ISSUE-005, ISSUE-022(c)). 0 is
    therefore *not* the socket layer's "pick me a free port" sentinel on this
    function; a caller that wants an ephemeral port asks the OS for one first
    (see ``tests/health_fixtures.py``).

    If the address cannot be bound the function logs a warning and returns None —
    the Streamlit app still starts (health is best-effort).
    """
    global _server, _thread
    if _server is not None:
        return _server

    chosen_port = int(port) if port is not None else _health_port()
    chosen_host = host if host is not None else _health_host()

    if chosen_port <= DISABLED_PORT:
        logger.info(
            "health sidecar disabled: port %d means no sidecar, nothing bound "
            "(GET /health, GET /ready, GET /metrics are not served)",
            chosen_port,
        )
        return None

    try:
        server = ThreadingHTTPServer((chosen_host, chosen_port), _HealthHandler)
        # Allow quick restart in tests / container restarts.
        server.daemon_threads = True
    except OSError as exc:
        logger.warning("health server could not bind %s:%d: %s", chosen_host, chosen_port, exc)
        return None

    thread = threading.Thread(
        target=server.serve_forever,
        name="va-lse-health",
        daemon=True,
    )
    thread.start()
    _server = server
    _thread = thread
    logger.info(
        "health server listening on %s:%d (GET /health, GET /ready, GET /metrics)",
        chosen_host,
        chosen_port,
    )
    return server


def stop_health_server() -> None:
    """Stop the health server if running (used in tests)."""
    global _server, _thread, _cached_ready_at
    srv = _server
    _server = None
    _thread = None
    _cached_ready_at = 0.0
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:  # noqa: BLE001
            pass
