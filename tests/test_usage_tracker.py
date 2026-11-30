"""Unit tests for UsageTracker's read/write consistency contract.

``UsageTracker`` promises every reader "a consistent point-in-time view" (see
its class docstring): workers ``record()`` concurrently while the UI and the
job serialiser read totals. These tests pin the two structural guarantees:

* ``summary()`` aggregates from a SINGLE snapshot, so one report can never mix
  point-in-time views (a ``fallback_calls``/``endpoints`` that disagrees with
  ``calls``);
* ``add_entries()`` — the deserialisation path — is the only other writer, and
  both of them assert the same closed, PHI-free shape (ISSUE-024): ``record()``
  is handed the full system prompt, user prompt and response text of every call,
  and none of it may reach an entry, a report, or a queued payload.
"""
import dataclasses
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests import hermetic  # noqa: E402,F401  (hermetic test session; see tests/hermetic.py)

from app.config import FALLBACK_ENDPOINT, PRIMARY_ENDPOINT  # noqa: E402
from app.job_payload import usage_from_json, usage_to_json  # noqa: E402
from app.usage import PHI_FREE_FIELDS, UsageEntry, UsageTracker  # noqa: E402

#: Stand-in for what a real call carries: record-derived prompt text.
PHI_CANARY = (
    "Veteran's lumbar MRI — SYNTHETIC_PHI_CANARY_90271: Modic type 1 change at L4-L5, "
    "reported disabling knee pain since 2019."
)


def _record(tracker: UsageTracker, endpoint: str = PRIMARY_ENDPOINT) -> None:
    tracker.record(
        model="m", phase="grounding", system="s", user="u", content="c",
        prompt_tokens=10, completion_tokens=5, endpoint=endpoint,
    )


class TestSummarySingleSnapshot(unittest.TestCase):
    def test_summary_takes_exactly_one_snapshot(self) -> None:
        tracker = UsageTracker()
        _record(tracker)
        real = UsageTracker._snapshot
        with patch.object(
            UsageTracker, "_snapshot", autospec=True, side_effect=real
        ) as snap:
            report = tracker.summary()
        self.assertEqual(snap.call_count, 1, "one report == one point-in-time view")
        self.assertEqual(report["calls"], 1)
        self.assertEqual(report["prompt_tokens"], 10)
        self.assertEqual(report["completion_tokens"], 5)
        self.assertEqual(report["total_tokens"], 15)
        self.assertEqual(report["endpoints"], [PRIMARY_ENDPOINT])
        self.assertEqual(report["fallback_calls"], 0)

    def test_a_worker_recording_mid_report_cannot_split_it(self) -> None:
        """A record() landing after the report's snapshot must not leak into it.

        Regression: summary() used to take three separate snapshots (totals(),
        endpoints_used(), and an inline one for fallback_calls); a concurrent
        writer between them produced reports like calls=1 while endpoints
        named two — internally impossible for any single point in time.
        """
        tracker = UsageTracker()
        _record(tracker)
        real = UsageTracker._snapshot
        state = {"raced": False}

        def racing_snapshot(self):
            entries = real(self)
            if not state["raced"]:
                state["raced"] = True
                _record(tracker, endpoint=FALLBACK_ENDPOINT)
            return entries

        with patch.object(
            UsageTracker, "_snapshot", autospec=True, side_effect=racing_snapshot
        ):
            report = tracker.summary()
        self.assertTrue(state["raced"], "the racing writer never fired")
        # The fallback call landed after the single snapshot: no field sees it.
        self.assertEqual(report["calls"], 1)
        self.assertEqual(report["fallback_calls"], 0)
        self.assertEqual(report["endpoints"], [PRIMARY_ENDPOINT])
        # ...and the tracker itself does contain it for the *next* report.
        self.assertEqual(tracker.summary()["fallback_calls"], 1)
        self.assertEqual(tracker.summary()["calls"], 2)


class TestLockedBulkLoad(unittest.TestCase):
    def test_usage_from_json_writes_through_the_locked_bulk_path(self) -> None:
        tracker = UsageTracker()
        _record(tracker)
        _record(tracker, endpoint=FALLBACK_ENDPOINT)
        payload = usage_to_json(tracker)
        seen: dict[str, int] = {}
        real_add = UsageTracker.add_entries

        def spy(self, entries):
            seen["count"] = len(entries)
            return real_add(self, entries)

        with patch.object(UsageTracker, "add_entries", spy):
            restored = usage_from_json(payload)
        self.assertEqual(
            seen.get("count"), 2, "usage_from_json must bulk-load via add_entries"
        )
        self.assertEqual(len(restored.entries_snapshot()), 2)
        self.assertTrue(restored.used_fallback)

    def test_add_entries_extends_under_the_lock(self) -> None:
        tracker = UsageTracker()
        entries = [UsageEntry(model="m", phase="p", prompt_tokens=1, completion_tokens=2)]
        with patch.object(tracker, "_lock") as lock_mock:
            tracker.add_entries(entries)
        lock_mock.__enter__.assert_called_once()
        self.assertEqual(len(tracker.entries), 1)
        self.assertEqual(tracker.totals().total_tokens, 3)


class TestPhiFreeContract(unittest.TestCase):
    """``record()`` sees the whole conversation and stores none of it.

    ISSUE-024 is the invariant behind that: the LLM client calls this writer with
    the system prompt, the record-derived user prompt and the model's answer, and
    the entries it produces are read by the UI, queued to a worker, and written
    into run records. If free text ever got in, it would be the copy that outlives
    the run. These tests fail on the *surfaces* — every way an entry can be read
    or serialised — rather than on one field, because a leak usually appears in
    whatever was added last.
    """

    def test_free_text_appears_in_no_read_or_write_surface(self) -> None:
        tracker = UsageTracker()
        tracker.record(
            model="qwen3.7-max",
            phase="grounding",
            system=f"System prompt containing {PHI_CANARY}",
            user=f"Record chunk containing {PHI_CANARY}",
            content=f"Model answer containing {PHI_CANARY}",
        )
        tracker.record(
            model="qwen3.7-flash",
            phase="records:digest",
            system="",
            user=PHI_CANARY,
            content=PHI_CANARY,
            endpoint=FALLBACK_ENDPOINT,
        )
        surfaces = {
            "entries": repr(tracker.entries),
            "entries_snapshot": repr(tracker.entries_snapshot()),
            "summary": repr(tracker.summary()),
            "per_phase": repr(tracker.per_phase()),
            "per_role_tokens": repr(tracker.per_role_tokens()),
            "totals": repr(tracker.totals()),
            "live_line": tracker.live_line(),
            "endpoints_used": repr(tracker.endpoints_used()),
            "queue_payload": json.dumps(usage_to_json(tracker)),
            "queue_round_trip": repr(usage_from_json(usage_to_json(tracker)).entries),
        }
        for name, text in surfaces.items():
            with self.subTest(surface=name):
                self.assertNotIn(PHI_CANARY, text)
        # The counts did arrive, which is the only thing that was ever meant to.
        self.assertEqual(tracker.summary()["calls"], 2)
        self.assertGreater(tracker.summary()["prompt_tokens"], 0)

    def test_the_entry_shape_is_closed(self) -> None:
        """No field can be added to a usage entry without failing the write."""
        self.assertEqual(
            {field.name for field in dataclasses.fields(UsageEntry)},
            set(PHI_FREE_FIELDS),
        )
        tracker = UsageTracker()
        tracker.record(model="m", phase="p", system=PHI_CANARY, user=PHI_CANARY, content=PHI_CANARY)
        self.assertEqual(set(vars(tracker.entries[0])), set(PHI_FREE_FIELDS))

        smuggled = UsageEntry(model="m", phase="p", prompt_tokens=1, completion_tokens=2)
        smuggled.transcript = PHI_CANARY  # the shape a future feature would grow
        other = UsageTracker()
        with self.assertRaises(ValueError):
            other.add_entries([smuggled])
        self.assertEqual(other.entries, [])

    def test_precomputed_lengths_need_no_text_at_the_boundary(self) -> None:
        """``system_chars``/``user_chars``/``content_chars`` estimate identically."""
        by_length = UsageTracker()
        by_length.record(model="m", phase="p", system_chars=40, user_chars=40, content_chars=40)
        by_text = UsageTracker()
        by_text.record(model="m", phase="p", system="s" * 40, user="u" * 40, content="c" * 40)
        self.assertEqual(by_length.totals().prompt_tokens, 20)
        self.assertEqual(by_length.totals().completion_tokens, 10)
        self.assertEqual(
            by_length.totals().total_tokens, by_text.totals().total_tokens
        )
        # An empty prompt still means zero, not one.
        empty = UsageTracker()
        empty.record(model="m", phase="p", system_chars=0, user_chars=0, content_chars=0)
        self.assertEqual(empty.totals().total_tokens, 0)

    def test_free_text_in_a_stored_label_is_refused(self) -> None:
        """Model, phase and endpoint are stored, so they are checked as labels."""
        tracker = UsageTracker()
        for name in ("model", "phase", "endpoint"):
            with self.subTest(field=name):
                with self.assertRaises(ValueError) as caught:
                    tracker.record(
                        **{
                            "model": PHI_CANARY if name == "model" else "m",
                            "phase": PHI_CANARY if name == "phase" else "p",
                            "endpoint": PHI_CANARY if name == "endpoint" else PRIMARY_ENDPOINT,
                            "system_chars": 4,
                            "user_chars": 4,
                            "content_chars": 4,
                        }
                    )
                self.assertIn(f"usage metadata {name!r}", str(caught.exception))
        self.assertEqual(tracker.entries, [])

    def test_negative_token_counts_are_refused(self) -> None:
        tracker = UsageTracker()
        with self.assertRaises(ValueError):
            tracker.record(model="m", phase="p", prompt_tokens=-1, completion_tokens=1)
        with self.assertRaises(ValueError):
            tracker.record(model="m", phase="p", prompt_tokens=1, completion_tokens=-5)
        self.assertEqual(tracker.entries, [])

    def test_a_queued_payload_with_free_text_in_a_label_is_refused_on_the_way_in(
        self,
    ) -> None:
        """The rebuild path cannot smuggle text back in.

        ``usage_from_json`` reads a payload written by another pod — possibly by
        different code — and rebuilds entries through ``add_entries()``. The same
        closed shape is asserted there, so a payload that grew a paragraph-sized
        label never becomes a run record.
        """
        smuggled = {
            "entries": [
                {
                    "model": PHI_CANARY,
                    "phase": "p",
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "endpoint": PRIMARY_ENDPOINT,
                }
            ]
        }
        with self.assertRaises(ValueError):
            usage_from_json(smuggled)
        self.assertEqual(UsageTracker().entries, [])
