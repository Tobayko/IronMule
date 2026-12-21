"""Regrade compatible historical branches to suggest inputs for a fresh local experiment."""
from __future__ import annotations

import json
import subprocess

from ironmule import layout_policy, reduction_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import champion_store, paired_watch, reduction_session
from . import generation_history as journal

# Bound the number of independent CPU replays per nomination. An unavailable
# hint leaves the normal local planner in charge.
_MAX_SOURCES = 4
_MAX_EVENTS = 24
_MATCHES = ("same_device", "same_gpu", "other_device")
_UNUSABLE = (ValueError, LookupError, TypeError, AttributeError, OSError, RuntimeError, StopIteration,
             ArithmeticError, subprocess.SubprocessError)


def _hardware(scope, layout):
    hw = scope["hardware"]
    gpu, cc, identity = hw["gpu"], hw.get("cc"), hw.get("device_sha256")
    if (type(gpu) is not str or not gpu.strip()
            or cc is not None and (type(cc) is not str or not cc.strip())
            or identity is not None and (type(identity) is not str or not DIGEST.fullmatch(identity))
            or layout and (cc != "8.6" or not identity)):
        raise ValueError("invalid device identity")
    return (gpu, cc), identity


def _affinity(source, target, layout):
    sku, identity = _hardware(source, layout)
    current, device = _hardware(target, layout)
    same_gpu = all(sku) and sku == current
    if identity and identity == device:
        if not same_gpu:
            raise ValueError("conflicting device identity")
        return 0
    return 1 if same_gpu else 2


def _tip(memory, rows, scope, imported):
    decisions = {k: row for k, row in rows.items() if row["kind"] == champion_store.DECISION}
    if not decisions:
        return None
    if not imported:
        # Only the authenticated local pointer can choose between an append
        # and a committed event. Never infer a local tip from insertion order.
        return champion_store.load(memory, scope)
    if len(decisions) > _MAX_EVENTS:
        return None
    # Portable observations have no pointer. Reject competing histories from
    # one source, even when the last record happens to have a passing verdict.
    key, = decisions.keys() - {row["payload"]["previous"] for row in decisions.values()}
    outcome = decisions[key]["payload"]
    active = key if outcome["status"] == "passed" else outcome["active"]
    return champion_store.State(outcome["generation"], key, active, len(decisions))


def _branch(rows, state):
    """Check all predecessor and withdrawal links before considering a source."""
    previous, active, depth = None, None, 0
    for row in journal._branch(rows, state):
        result = row["payload"]
        status = result["status"]
        if (result["previous"] != previous or result["parent"] != active
                or active is not None and active not in row["dependencies"]):
            raise ValueError("incorrect source parent")
        previous = row["id"]
        if status == "passed":
            depth += 1
            active = row["id"]
        elif status == "withdrawn":
            depth -= 1
            active = rows[active]["payload"]["parent"]
            if active is not None and active not in row["dependencies"]:
                raise ValueError("missing withdrawal dependency")
        elif status not in ("veto", "error"):
            raise ValueError("unknown source transition")
        if (type(result["generation"]) is not int or result["generation"] != depth
                or result["passed"] is not (status == "passed")
                or (status != "passed" and result["active"] != active)):
            raise ValueError("incorrect source transition")
    if active != state.active or depth != state.generation:
        raise ValueError("source winner does not match history")


def _sources(memory, target, predictions, layout):
    required = ("model", "gguf_sha256", "workloads")
    if any(k not in target for k in required):
        return []
    wanted = {k: encode(target[k]) for k in required}
    current = encode(target)
    groups = {}
    for row in memory.entries():
        if row["kind"] not in (champion_store.DECISION, journal.CALIBRATION, journal.PROPOSAL):
            continue
        scope = row["scope"]
        if any(k not in scope or encode(scope[k]) != value for k, value in wanted.items()):
            continue
        identity = encode(scope)
        if not row["imported"] and identity == current:
            continue
        groups.setdefault((row["origin"], row["imported"], identity), {})[row["id"]] = row
    candidates = []
    for (_, imported, _), rows in groups.items():
        try:
            scope = next(iter(rows.values()))["scope"]
            match = _affinity(scope, target, layout)
            if scope["runtime"]["group_equal_prompts"] is not True:
                continue
            state = _tip(memory, rows, scope, imported)
            if not state or not state.active or state.revision > _MAX_EVENTS:
                continue
            if reduction_session.withdrawn(memory, scope, state.active):
                continue
            active = rows[state.active]["payload"]
            shape = active["shape"]
            if (type(shape) is not list or any(type(n) is not int for n in shape)
                    or tuple(shape) not in reduction_policy.ARMS):
                continue
            key = state.active
            if layout and "layout" not in active.get("strategy", {}):
                # A measured veto against the still-active parent can contain
                # useful route labels. Neither its timings nor its plan travel.
                tip = rows[state.event]["payload"]
                if (tip["status"] != "veto" or tip["parent"] != state.active
                        or "layout" not in tip.get("strategy", {})):
                    continue
                key = state.event
            score = predictions[reduction_policy._arm(shape)] if predictions is not None else 0.
            rank = (match, score, imported, key)
            candidates.append((rank, rows, scope, state))
        except _UNUSABLE:
            continue
    return sorted(candidates, key=lambda candidate: candidate[0])[:_MAX_SOURCES]


def _unchanged(memory, rows, scope, state):
    """Catch a rollback or archive merge during the independent replay."""
    winner = rows[state.active]
    if not winner["imported"]:
        return champion_store.load(memory, scope) == state
    before = {key for key, row in rows.items() if row["kind"] == champion_store.DECISION}
    after = {row["id"] for row in memory.entries(kind=champion_store.DECISION, scope=scope)
             if row["imported"] and row["origin"] == winner["origin"]}
    return before == after and not reduction_session.withdrawn(memory, scope, state.active)


def _hint(memory, target, *, predictions=None, parent=None):
    remaining = _MAX_EVENTS
    for (match, _, imported, key), rows, scope, state in _sources(memory, target, predictions, parent is not None):
        if state.revision > remaining:
            continue
        remaining -= state.revision
        try:
            _branch(rows, state)
            # Replay includes the actual generated code, oracle, isolated
            # layout artifacts, both HTTP orders, watcher and startup check.
            source = journal._replay_records(memory, scope, state, rows)
            for timings in source.grids.values():
                reduction_policy._grid(timings)
            raw = memory.read_artifact(key, "trial.json")
            data = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
            if raw != encode(data):
                continue
            if parent is not None:
                if any(len({encode(paired_watch._answers(arm["result"])) for arm in order["arms"]}) != 1
                       for order in data["rounds"]):
                    continue
                routes = data["screen"]["routes"]
                selected = layout_policy.select(routes, parent)
                if selected["routing"] != data["scope"]["strategy"]["layout"]["routing"]:
                    continue
            if not _unchanged(memory, rows, scope, state):
                continue
            if parent is None:
                return {"shape": source.champion["shape"], "archive_sha256": sha(raw), "decision": key,
                        "imported": imported, "device_match": _MATCHES[match]}
            print("routing advice", _MATCHES[match], key, selected["routing"], flush=True)
            return routes
        except _UNUSABLE:
            # A damaged or incompatible source cannot force a change of search.
            continue
    return None


def winner(memory, target, predictions=None):
    """Tie-break compatible winners using only the new local calibration."""
    return _hint(memory, target, predictions=predictions)


def routes(memory, target, history):
    """Carry only the physical routing labels into the first local layout screen."""
    state = history.state
    if (state.generation != 1 or state.event != state.active or not state.active
            or any("strategy" in trial for trial in history.trials)
            or champion_store.load(memory, target) != state):
        return None
    return _hint(memory, target, parent=state.active)
