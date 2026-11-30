"""Estimated LLM API usage tracking.

Each LLM call is recorded with the model it used and the pipeline phase that
made it. Token counts are *estimates*: when the provider reports usage metadata
we trust those figures, otherwise we fall back to a characters/4 heuristic.
Credit burn (plan units such as QwenCloud Token Plan credits) is converted only
when a per-model rate is configured — providers do not publish fixed rates, so
we never guess one by default.

What this module may store — and what it never may
--------------------------------------------------
``record()`` is called with the full text of every LLM call: the system prompt,
the user prompt (which is record-derived on the digest and verify passes), and
the model's response. None of that text is ever stored. A ``UsageEntry`` holds
five fields — model, phase, endpoint, and two token counts — and those five are
also the only fields the queue serialiser writes (``job_payload.usage_to_json``).

That is a privacy invariant, not a style preference. This is the busiest writer
in a run, its output travels to a worker through the job queue and is written
into run records, and in the controlled pilot the counting-only rule (PILOT.md)
is one of the protections a participant is given. ``PHI_FREE_FIELDS``,
``_metadata`` and ``_assert_phi_free`` below are the enforcement: a future field
that could hold free text fails the write rather than quietly extending the
surface (ISSUE-024).
"""
from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .config import FALLBACK_ENDPOINT, PRIMARY_ENDPOINT

# Phases that always run on the cheap (fast) model: the bulk record digest and
# the mechanical fact dedup/merge. Every other phase runs on the main model.
FAST_MODEL_PHASES = frozenset({"records:digest", "records:merge"})


#: The complete set of fields a ``UsageEntry`` may carry, and the complete set
#: the queue serialiser writes (ISSUE-024). Two numbers and three labels: a
#: structure this small is a structure a reviewer can prove holds no record text.
PHI_FREE_FIELDS: frozenset[str] = frozenset(
    {"model", "phase", "prompt_tokens", "completion_tokens", "endpoint"}
)

#: Bound on those three labels. Model ids, phase names and endpoint names are
#: short single-line values; anything longer, or carrying a line break, is not a
#: label — it is somebody's prompt, and prompts do not go in here.
MAX_METADATA_CHARS = 120


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars/token, never zero for non-empty input."""
    if not text:
        return 0
    return estimate_tokens_from_length(len(text))


def estimate_tokens_from_length(character_count: int) -> int:
    """The same estimate, from a length instead of from the text (ISSUE-024).

    ``record()`` only ever needs the number. A caller that measures its own
    prompt and hands over the count gets an identical estimate, with no text
    crossing into the usage layer at all — which is how ``app/llm.py`` calls it.
    """
    if character_count <= 0:
        return 0
    return max(1, (character_count + 3) // 4)


@dataclass
class UsageEntry:
    """One completed LLM call, as counts and labels. Never as text.

    Every field is either a number or a short name from a fixed vocabulary, and
    the set is closed: ``PHI_FREE_FIELDS`` is asserted on write by both
    :meth:`UsageTracker.record` and :meth:`UsageTracker.add_entries`. System
    prompts, user prompts, record chunks and model output are measured by
    ``record()`` and dropped — they are PHI in the pilot, and this entry is
    queued, logged, and kept.
    """

    model: str
    phase: str
    prompt_tokens: int
    completion_tokens: int
    # Which endpoint served this call. Defaulted rather than required so a queued
    # job submitted by an older pod (whose payload has no such field) still
    # deserializes, and so a single-endpoint deployment reads as "primary".
    endpoint: str = PRIMARY_ENDPOINT


def _metadata(name: str, value: str) -> str:
    """Accept a usage label, refuse anything shaped like free text.

    Refused rather than truncated: a truncated model name would quietly misprice
    a cost report, and a truncated prompt is exactly the text this structure must
    never hold. The caller then fixes the label it passed, instead of a wrong
    number reaching a run record.
    """
    if not isinstance(value, str):
        raise TypeError(f"usage metadata {name!r} must be a string")
    if len(value) > MAX_METADATA_CHARS or "\n" in value or "\r" in value:
        raise ValueError(
            f"usage metadata {name!r} must be a short single-line label, not free text"
        )
    return value


def _assert_phi_free(entry: UsageEntry) -> None:
    """The closed-shape check behind every write, including deserialisation.

    ``add_entries`` exists so the queue's rebuild path goes through the same
    guarded write as ``record()``; this is the invariant both of them assert. A
    payload that grew a sixth field — or a label field holding a paragraph —
    fails here rather than becoming a usage entry that outlives the run.
    """
    stored = vars(entry)
    if set(stored) != PHI_FREE_FIELDS:
        raise ValueError(
            "UsageEntry may only carry the PHI-free fields "
            f"{sorted(PHI_FREE_FIELDS)}; found {sorted(stored)}"
        )
    if not isinstance(entry.prompt_tokens, int) or not isinstance(entry.completion_tokens, int):
        raise ValueError("usage token counts must be integers")
    for label in ("model", "phase", "endpoint"):
        value = stored[label]
        if not isinstance(value, str):
            raise ValueError(f"usage metadata {label!r} must be a string")
        if len(value) > MAX_METADATA_CHARS or "\n" in value or "\r" in value:
            raise ValueError(
                f"usage metadata {label!r} must be a short single-line label, not free text"
            )


@dataclass
class PhaseStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    models: Counter = field(default_factory=Counter)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class UsageTracker:
    """Collect per-call usage across a single pipeline run.

    Thread-safe: multiple LLM worker threads may call ``record()`` concurrently
    (one per pipeline chunk), and the UI / job serialiser may read totals at the
    same time.  A single ``threading.Lock`` guards both writes and the snapshot
    taken by every aggregation method, so a reader always sees a consistent
    point-in-time view of the entries list.
    """

    def __init__(self) -> None:
        self.entries: list[UsageEntry] = []
        self._lock = threading.Lock()

    def _snapshot(self) -> list[UsageEntry]:
        """Return a consistent copy of entries taken under the lock.

        Holding the lock only for the list copy (not the aggregation loop)
        keeps contention minimal — writers block for microseconds while the
        reference is swapped, and readers do their arithmetic on a private list.
        """
        with self._lock:
            return list(self.entries)

    def entries_snapshot(self) -> list[UsageEntry]:
        """Public read-only snapshot for external consumers (serialisers, views).

        Returns a new list so callers cannot mutate the tracker's internal state.
        """
        return self._snapshot()

    def record(
        self,
        *,
        model: str,
        phase: str,
        system: str = "",
        user: str = "",
        content: str = "",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        system_chars: int | None = None,
        user_chars: int | None = None,
        content_chars: int | None = None,
        endpoint: str = PRIMARY_ENDPOINT,
    ) -> None:
        """Record one completed call. Prefer real metadata when available.

        PHI contract (ISSUE-024): ``system``, ``user`` and ``content`` are read
        for their length and dropped. Nothing that enters this call survives it —
        not in the entry, not in the snapshot, not in ``summary()``, and not in
        the queue payload built from those entries. A caller that has already
        measured its own prompt should pass ``system_chars`` / ``user_chars`` /
        ``content_chars`` and keep the text out of this layer entirely, which is
        what ``app/llm.py`` does; the text arguments remain accepted for older
        callers and for the character-estimate fallback.

        ``model``, ``phase`` and ``endpoint`` *are* stored, so they are checked
        as labels rather than trusted as strings. A value shaped like free text is
        a caller bug, and refusing it is what keeps the closed shape honest.
        """
        if prompt_tokens is not None:
            prompt_estimate = prompt_tokens
        elif system_chars is not None or user_chars is not None:
            prompt_estimate = estimate_tokens_from_length(system_chars or 0) + estimate_tokens_from_length(
                user_chars or 0
            )
        else:
            prompt_estimate = estimate_tokens(system) + estimate_tokens(user)
        if completion_tokens is not None:
            completion_estimate = completion_tokens
        elif content_chars is not None:
            completion_estimate = estimate_tokens_from_length(content_chars)
        else:
            completion_estimate = estimate_tokens(content)
        if prompt_estimate < 0 or completion_estimate < 0:
            raise ValueError("usage token estimates cannot be negative")

        entry = UsageEntry(
            model=_metadata("model", model),
            phase=_metadata("phase", phase),
            endpoint=_metadata("endpoint", endpoint or PRIMARY_ENDPOINT),
            prompt_tokens=prompt_estimate,
            completion_tokens=completion_estimate,
        )
        _assert_phi_free(entry)
        with self._lock:
            self.entries.append(entry)

    def add_entries(self, entries: list[UsageEntry]) -> None:
        """Bulk-load pre-built entries under the lock (deserialisation path).

        ``job_payload.usage_from_json`` rebuilds a tracker from a queued job's
        payload; the tracker is thread-confined until returned, so this is
        contention-free today — but routing the write through the same lock as
        ``record()`` keeps a single guarded write path, so a future invariant
        added to ``record()`` cannot be silently bypassed by the deserialiser.
        The PHI-free shape is asserted here for the same reason: a payload from a
        pod running different code still cannot carry a field this app does not
        recognise.
        """
        new = list(entries)
        for entry in new:
            _assert_phi_free(entry)
        with self._lock:
            self.entries.extend(new)

    # ------------------------------------------------------------ aggregation
    def per_phase(self) -> OrderedDict[str, PhaseStats]:
        stats: OrderedDict[str, PhaseStats] = OrderedDict()
        for entry in self._snapshot():
            s = stats.setdefault(entry.phase, PhaseStats())
            s.calls += 1
            s.prompt_tokens += entry.prompt_tokens
            s.completion_tokens += entry.completion_tokens
            s.models[entry.model] += 1
        return stats

    def per_role_tokens(self) -> dict[str, int]:
        """Total tokens consumed split into 'main' vs 'fast' model roles.

        Roles are inferred from each entry's phase (the digest/merge passes
        always run the fast model), because the model *name* is configurable in
        the sidebar while the phase role is fixed by the pipeline.
        """
        roles: dict[str, int] = {"main": 0, "fast": 0}
        for entry in self._snapshot():
            role = "fast" if entry.phase in FAST_MODEL_PHASES else "main"
            roles[role] += entry.prompt_tokens + entry.completion_tokens
        return roles

    # ------------------------------------------------------------ endpoints
    def endpoints_used(self) -> list[str]:
        """Endpoints that actually served a call in this run, in a stable order.

        A run served entirely by the primary returns ``["primary"]``, not an empty
        list, so a stored run record always answers "which endpoint produced this?"
        rather than leaving it silent.
        """
        seen = {entry.endpoint for entry in self._snapshot() if entry.endpoint}
        return [name for name in (PRIMARY_ENDPOINT, FALLBACK_ENDPOINT) if name in seen]

    @property
    def used_fallback(self) -> bool:
        """Whether any call in this run was served by the backup endpoint."""
        return any(entry.endpoint == FALLBACK_ENDPOINT for entry in self._snapshot())

    def totals(self) -> PhaseStats:
        total = PhaseStats()
        for entry in self._snapshot():
            total.calls += 1
            total.prompt_tokens += entry.prompt_tokens
            total.completion_tokens += entry.completion_tokens
            total.models[entry.model] += 1
        return total

    # ---------------------------------------------------------- credit gauge
    def credit_estimate(self, credits_per_1m: dict[str, float | None]) -> float | None:
        """Estimate credit burn given per-model credits-per-1M-token rates.

        Only the two configured models map to a rate by default; any phase run
        on another model (or with no rate configured) yields ``None`` so we
        don't report a false guarantee.
        """
        known = {m: r for m, r in credits_per_1m.items() if r is not None}
        if not known:
            return None
        tokens_by_model: Counter[str] = Counter()
        for entry in self._snapshot():
            tokens_by_model[entry.model] += entry.prompt_tokens + entry.completion_tokens
        credits = 0.0
        for model, tokens in tokens_by_model.items():
            rate = known.get(model)
            if rate is None:
                return None  # unrated model => whole estimate unknown
            credits += tokens / 1_000_000.0 * rate
        return credits

    # ------------------------------------------------------------- reporting
    def live_line(self) -> str:
        """Short single-line status shown in the progress caption."""
        total = self.totals()
        if not total.calls:
            return ""
        return (
            f" · est {total.prompt_tokens:,} in / {total.completion_tokens:,} out "
            f"tokens ({total.calls} call{'s' if total.calls != 1 else ''})"
        )

    def summary(self) -> dict[str, Any]:
        """Structured totals for post-run display, including the endpoints used.

        Aggregates from ONE snapshot: taking separate snapshots per field would
        let a concurrent ``record()`` land between them and make
        ``fallback_calls`` / ``endpoints`` disagree with ``calls`` inside the
        same report. The class docstring promises readers a consistent
        point-in-time view, so the whole report comes from a single one.
        """
        entries = self._snapshot()
        total = PhaseStats()
        seen: set[str] = set()
        fallback_calls = 0
        for entry in entries:
            total.calls += 1
            total.prompt_tokens += entry.prompt_tokens
            total.completion_tokens += entry.completion_tokens
            total.models[entry.model] += 1
            if entry.endpoint:
                seen.add(entry.endpoint)
            if entry.endpoint == FALLBACK_ENDPOINT:
                fallback_calls += 1
        return {
            "calls": total.calls,
            "prompt_tokens": total.prompt_tokens,
            "completion_tokens": total.completion_tokens,
            "total_tokens": total.total_tokens,
            "endpoints": [
                name for name in (PRIMARY_ENDPOINT, FALLBACK_ENDPOINT) if name in seen
            ],
            "fallback_calls": fallback_calls,
        }
