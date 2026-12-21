"""Replay local CUDA generation trials and report baseline-specific records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule import reduce_codegen
from ironmule._experience_store import check, encode, key_bytes, scan, session, sha
from ironmule.experience import Memory, directory
from ironmule.hw import STORE

from . import (
    champion_store,
    generation_history,
    paired_35b,
    paired_watch,
    reduction_session,
)

DECISION = "cuda.generation.decision"
_ORACLE = {"matched": 40, "fallback_batches": 3}
_MEASURED = {"passed", "veto"}
_STATUSES = _MEASURED | {"invalid", "error", "withdrawn"}


def _replay(memory, row, parent_scope):
    """Match the observed worker images, proposal and independently replayed verdict."""
    from .generation_history import verify_layout

    key, payload = row["id"], row["payload"]
    archive = json.loads(memory.read_artifact(key, "trial.json"))
    verify_layout(memory, key, payload, row["scope"], archive)
    verdict = paired_watch.judge(archive)
    status = payload["status"]
    if (verdict["status"] != status or verdict["passed"] is not (status == "passed")
            or payload["passed"] is not verdict["passed"] or payload["oracle"] != _ORACLE
            or sha(encode(verdict)) != payload["verdict_sha256"]
            or verdict["champion"] != parent_scope):
        raise ValueError("unverified generation verdict")
    scope = verdict["scope"]
    if (scope["shape"] != payload["shape"]
            or ("strategy" in scope) != ("strategy" in payload)
            or encode(scope.get("strategy")) != encode(payload.get("strategy"))
            or {k: v for k, v in scope.items() if k not in {"shape", "binary", "generated_sha256", "strategy"}}
            != row["scope"]):
        raise ValueError("generation trial scope mismatch")
    source = memory.read_artifact(key, "reduction.cu")
    if (sha(source) != scope["generated_sha256"]
            or source != reduce_codegen.for_trial(scope, scope["shape"])):
        raise ValueError("generation source mismatch")
    return verdict


def _record(groups, base, parent, key, verdict):
    status = verdict["status"]
    origin = verdict.get("origin_binary") if parent is None else None
    identity = (base, parent, None if origin is None else sha(encode(origin)))
    group = groups.setdefault(identity, {"scope_sha256": base, "parent": parent,
                                         "origin_binary_sha256": identity[2], "records": {}})
    for period in verdict["rounds"]:
        seed = str(period["seed"])
        loads = group["records"].setdefault(seed, {})
        for load, metrics in period["performance"].items():
            records = loads.setdefault(load, {})
            for metric, values in metrics.items():
                peaks = records.setdefault(metric, {}).setdefault(status, {})
                item = {"id": key, **values}
                if (not peaks or (item["candidate"] > peaks["best_value"]["candidate"]
                                  if metric in paired_35b.HIGHER
                                  else item["candidate"] < peaks["best_value"]["candidate"])):
                    peaks["best_value"] = item
                if "best_gain" not in peaks or item["relative_gain"] > peaks["best_gain"]["relative_gain"]:
                    peaks["best_gain"] = item


def _committed(memory):
    """Take one snapshot under the journal lock, including revoked history for diagnostics."""
    with session(memory.root) as (db, origin):
        check(db, origin)
        rows = {r["id"]: r for r in scan(db, origin)}
        scopes = {encode(r["scope"]): r["scope"] for r in rows.values()
                  if r["kind"] == DECISION and not r["imported"]}
        committed = set()
        for scope in scopes.values():
            path = champion_store._location(memory, scope)
            state = champion_store._load(db, rows, path, scope, key_bytes(memory.root))
            branch = {k: r for k, r in rows.items() if champion_store._local(r, scope)}
            committed.update(r["id"] for r in generation_history._branch(branch, state))
        return [r for k, r in rows.items() if k in committed]


def report(memory):
    """Read verified local evidence. This report grants no serving permission."""
    chain, replayed, blocked, groups, events = [], {}, set(), {}, {}
    for row in _committed(memory):
        key = row["id"]
        payload = row["payload"]
        base = sha(encode(row["scope"]))
        generation, parent, shape, status = (payload[k] for k in ("generation", "parent", "shape", "status"))
        entry = {"id": key, "generation": generation, "parent": parent,
                 "shape": shape, "status": status, "scope_sha256": base, "at_ns": payload["at_ns"]}
        if "strategy" in payload:
            entry["strategy"] = payload["strategy"]
        chain.append(entry)
        if status not in _STATUSES or type(generation) is not int or generation < 0:
            raise ValueError("invalid generation decision")
        previous = payload.get("previous")
        if previous is not None and (events.get(previous) != base or previous not in row["dependencies"]):
            raise ValueError("generation event link mismatch")
        events[key] = base
        if parent is not None and (parent not in replayed or replayed[parent][0] != base
                                   or not replayed[parent][2]["passed"] or parent not in row["dependencies"]):
            raise ValueError("generation parent is unverified")
        if status == "withdrawn":
            if parent is None or payload.get("active") != replayed[parent][1]:
                raise ValueError("generation withdrawal target is unverified")
            blocked.add(parent)
            continue
        if status not in _MEASURED:
            continue
        if parent is None:
            parent_scope = None
        else:
            parent_scope = replayed[parent][2]["scope"]
        verdict = _replay(memory, row, parent_scope)
        replayed[key] = (base, parent, verdict)
        entry["output_gain"] = [
            {"seed": period["seed"], "relative_gain": period["performance"]["aggregate"]["output_tps"]["relative_gain"]}
            for period in verdict["rounds"]
        ]
        if reduction_session.withdrawn(memory, row["scope"], key):
            blocked.add(key)
    for entry in chain:
        key = entry["id"]
        if key not in replayed:
            continue
        base, parent, verdict = replayed[key]
        if key in blocked or parent in blocked:
            blocked.add(key)
            entry["withdrawal_blocked"] = True
        else:
            _record(groups, base, parent, key, verdict)
    return {"chain": chain, "records": list(groups.values())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=directory(STORE))
    args = parser.parse_args(argv)
    try:
        result = report(Memory(args.directory))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
