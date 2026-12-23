"""Supervise a checked worker and optionally reopen its committed parent."""
from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import asdict
from http.client import HTTPException
from urllib.error import HTTPError, URLError

from . import champion_store, generations, profile_watch, trial_worker, wave_watch
from . import generation_history as journal


def _monitor(url, state, initial, memory, base):
    """Return only worker failures. Control errors must leave the champion intact."""
    identity = wave_watch._identity({k: v for k, v in initial.items()
                                     if k not in ("column_canary", "prefix_canary")})
    # G1 and the origin share the trial base but must never acquire candidate
    # markers. Bind every live reading to the locally checked startup plan.
    runtime = base.get("runtime", {})
    profile = runtime if "profile_mmq" in runtime and initial.get("strategy") else None
    regroup = profile is not None and profile_watch._regroup_enabled(dict(base, strategy=initial["strategy"]))
    counters = profile_watch._reading(initial, profile, regroup=regroup)
    previous = initial
    while True:
        time.sleep(10)
        if champion_store.load(memory, base) != state:
            raise ValueError("champion changed during service")
        try:
            snap = trial_worker.snapshot(url)
        except URLError as exc:
            if not isinstance(exc, HTTPError) and not isinstance(exc.reason, (ConnectionError, TimeoutError)):
                raise
            return exc
        except (HTTPException, ConnectionError, TimeoutError, RuntimeError, ValueError) as exc:
            return exc
        # A live poll can see in-flight work and client cancellations. Compare
        # fixed fields to the qualified startup snapshot, not to an idle wave.
        requests = snap.get("requests")
        if (type(requests) is not dict or type(requests.get("failed")) is not int or requests["failed"]
                or type(requests.get("completed")) is not int or requests["completed"] < previous["requests"]["completed"]
                or type(snap.get("compact")) is not int or snap["compact"] < previous["compact"]
                or snap["fallback"] or snap["argmax_on_device"] is not bool(state.active)
                or wave_watch._identity(snap) != identity
                or type(snap.get("prefill")) is not dict or wave_watch._fixed(snap) != wave_watch._fixed(initial)):
            return RuntimeError("unhealthy champion worker")
        try:
            current = profile_watch._reading(snap, profile, regroup=regroup)
            if "mixed_decode" in runtime:
                from . import profile_scalar

                profile_scalar.delta(previous, snap, initial.get("strategy"))
        except (KeyError, ValueError, TypeError) as exc:
            return exc
        if counters is not None and any(new < old for old, new in zip(counters, current, strict=True)):
            return RuntimeError("decreasing MMQ profile counter")
        counters = current
        previous = snap


def _parent(memory, base, failed):
    history = journal.load(memory, base)
    state = history.state
    change = history.decisions.get(state.event, {})
    if (state.revision != failed.revision + 1 or state.generation != failed.generation - 1
            or change.get("status") != "withdrawn" or change.get("reason") != "managed_session"
            or change.get("parent") != failed.active or change.get("previous") != failed.event
            or state.active != history.decisions[failed.active]["parent"]):
        raise ValueError("unconfirmed managed withdrawal")
    return state


def run(args, memory, base):
    """Publish a new loopback URL only after a fresh startup canary. Never replay requests."""
    expected = None
    while True:
        failure = None
        retry = {} if expected is None else {"expected": expected}
        try:
            with ExitStack() as stack:
                url, state, snapshot = stack.enter_context(generations.serving(args, memory, base, **retry))
                try:
                    print(json.dumps({"url": url, **asdict(state)}), flush=True)
                    failure = _monitor(url, state, snapshot, memory, base)
                except Exception:
                    # A control or stdout error should close the worker normally.
                    # Only the health failure below requests a managed withdrawal.
                    stack.close()
                    raise
                raise failure
        except Exception as exc:
            # A failed seal, commit, or worker teardown replaces the exception.
            if exc is not failure or not state.active or not getattr(args, "resume_parent", False):
                raise
        expected = _parent(memory, base, state)
