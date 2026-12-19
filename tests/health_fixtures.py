"""Shared helpers for the tests that drive the health sidecar over a socket.

``app.health.start_health_server(port=0)`` means "disabled" — the documented
meaning of ``VA_LSE_HEALTH_PORT=0`` (ISSUE-005, ISSUE-022(c)) — so it is no
longer the socket layer's "pick a free port" shortcut. A test that wants a live
sidecar asks the OS for a free port first and hands that number over, which is
what this helper does.

Deliberately stdlib-only and app-free: it is imported by test modules *after*
``tests.hermetic``, and importing the app here would make the fixture's import
order matter to the harness rule (``python -m tests.harness_imports``).
"""
from __future__ import annotations

import socket


def free_port(host: str = "127.0.0.1") -> int:
    """An unused ephemeral port, released back to the OS before it is used.

    The handover is not atomic — nothing that binds a test port is — but the
    window is microseconds and the callers retry nothing: if the bind fails,
    ``start_health_server`` returns None and the test's own assert says so.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])