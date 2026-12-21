"""Verify an exported sequence of completed CUDA trials on CPU, without authorizing a worker."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from ironmule import experience, ttft_feedback
from ironmule._experience_store import encode, sha

from . import champion_store, paired_35b, paired_watch, watcher_learning
from . import generation_history as journal


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=paired_watch._unique_pairs)


def _check_progress(replay, final):
    from .generations import _status

    # The fresh process may start after any one of the vetoes has aged
    # out of the window. Only accept an attainable complete status.
    last = replay.watch[-1]["at_ns"]
    times = {last, last + watcher_learning.COOLDOWN_NS}
    times.update(row["at_ns"] + watcher_learning.RECENT_NS + 1 for row in replay.watch
                 if row["status"] == "veto" and last - row["at_ns"] <= watcher_learning.RECENT_NS)
    _check(any(encode(final) == encode(_status(replay, at_ns=stamp)) for stamp in times),
           "unexpected fresh-process metadata")


def _strategy_proof(folder, archive, model, outcome, trials):
    from ironmule import evolution

    strategy = encode(archive["scope"]["strategy"])
    _check(encode(outcome["strategy"]) == strategy == encode(model["strategy"]),
           "strategy does not match proposal")
    screen, confirmation = archive["screen"], archive["confirmation"]
    _check(encode(screen) == encode(model["screen"]) == encode(_read(folder / "screen.json"))
           and encode(screen["tried"]) == encode(evolution.tried(trials)),
           "screen does not match proposal or prior trials")
    _check(encode(confirmation) == encode(_read(folder / "confirmation.json"))
           and confirmation["digest"] == screen["rows"][0]["sample"]["digest"], "confirmation does not match screen")


def _explain(verdict, model):
    """Describe only the verified comparisons, with positive gains meaning better."""
    scope = verdict["scope"]
    latency = "triple" in scope.get("strategy", {})
    orders = []
    repeated = None
    for row in verdict["rounds"]:
        gains = row["performance"]
        quality = row["quality"]
        losses = {(load, key): -metric["relative_gain"] for load, values in gains.items()
                  for key, metric in values.items() if metric["relative_gain"] < 0}
        for key, value in quality["B"].items():
            higher = key in paired_35b.HIGHER
            control = (max if higher else min)(quality[arm][key] for arm in ("A", "AA"))
            loss = (control - value if higher else value - control) / control
            if loss > 0:
                losses["quality", key] = loss
        # Report the smaller of the two losses at exactly the same load.
        repeated = losses if repeated is None else {
            key: min(losses[key], repeated[key]) for key in losses.keys() & repeated.keys()}
        aggregate = gains["aggregate"]
        orders.append({"order": row["order"], "regressions": len(losses),
                       **{k: aggregate[k] for k in ("output_tps", "ttft_p50_ms", "ttft_p95_ms")}})
    repeated = [{"load": load, "metric": key, "loss_at_least": value}
                for (load, key), value in sorted(repeated.items(), key=lambda item: (-item[1], item[0]))]
    return {"gpu": scope["hardware"].get("gpu"), "training_rows": model["training_rows"],
            "used_advice": "advice" in model, "unseeded_shape": model.get("unseeded_shape"),
            "strict_gain_floors": {"output_tps": max(.02 if latency else .01, verdict["learning"]["minimum_gain"]),
                                    **({"ttft_p50_ms": .01} if latency else {})},
            "orders": orders, "repeated_losses": repeated, "reasons": verdict["reasons"]}


def _verify(root, memory, folders, *, records=False, explain=False):
    from . import generation_recovery

    groups = {}
    events = {r["id"]: r for r in memory.entries()}
    active = last = winner = original = base = None
    depth, observations, results, trials = 0, [], [], []
    previous, grids = {}, {}
    for revision, folder in enumerate(folders, 1):
        before, after = (_read(folder / name) for name in ("before.json", "after.json"))
        for key in ("active", "generation", "revision", "event", "origin_binary", "champion_shape", "learning"):
            if revision > 1:
                _check(encode(before[key]) == encode(previous[key]), "state changed between trials")
        _check(encode(before.get("champion_strategy")) == encode((winner or {}).get("strategy")), "wrong strategy before trial")
        _check(type(before["generation"]) is type(before["revision"]) is int
               and before["active"] == active and before["generation"] == depth
               and before["revision"] == revision - 1 and before["event"] == last, "unverified initial state")
        decision = events[after["event"]]
        outcome = decision["payload"]
        key = decision["id"]
        _check(decision["kind"] == champion_store.DECISION and decision["imported"]
               and outcome["parent"] == active and outcome["previous"] == last,
               "unbound decision or parent mismatch")
        if base is None:
            base = decision["scope"]
        _check(encode(decision["scope"]) == encode(base), "different generation base")
        model = _read(folder / "model.json")
        proposal = events[outcome["proposal"]]
        grid = events[model["calibration"]]
        required = {i for i in [last, active, proposal["id"]] if i is not None}
        _check(required <= set(decision["dependencies"]) and proposal["kind"] == journal.PROPOSAL
               and grid["id"] in proposal["dependencies"] and grid["kind"] == journal.CALIBRATION
               and encode(base) == encode(proposal["scope"]) == encode(grid["scope"])
               and encode(model) == encode(proposal["payload"])
               and model["parent"] == active and encode(model["shape"]) == encode(outcome["shape"])
               and type(model["training_rows"]) is int and model["training_rows"] == 90 * revision,
               "unverified proposal or training history")
        calibration = {k: grid["payload"][k] for k in ("timings", "oracle")}
        checks = _read(folder / "verification.json")
        _check(encode(_read(folder / "calibration.json")) == encode(calibration)
               and encode(checks["oracle"]) == encode(journal.ORACLE), "incorrect verification")
        journal.check_probe(base, checks, outcome["shape"])
        journal.check_training(base, proposal, grid, grids, trials, winner, observations)
        grids[grid["id"]] = calibration["timings"]
        original = original or grid["payload"]["binary"]
        archive = _read(folder / "archive.json")
        _check(encode(archive) == memory.read_artifact(key, "trial.json")
               and (folder / "generated.cu").read_bytes() == memory.read_artifact(key, "reduction.cu")
               and encode(archive["scope"]) == encode(_read(folder / "scope.json")), "local artifacts disagree with export")
        if generation_recovery.enabled(base):
            proof = generation_recovery.capture(folder, archive["scope"], outcome["passed"])
            _check(encode(proof) == encode(outcome.get("files")), "raw trial file mismatch")
        has_strategy = "strategy" in archive["scope"]
        _check(has_strategy == ("strategy" in model) == ("strategy" in outcome), "unbound strategy")
        if has_strategy:
            _strategy_proof(folder, archive, model, outcome, trials)
            if "layout" in outcome["strategy"]:
                _check(encode(archive["layout_test"]) == encode(_read(folder / "layout-test.json")),
                       "isolated device test differs from export")
                _check(memory.read_artifact(key, "layout.cuh") == (folder / "layout.cuh").read_bytes(),
                       "layout header differs from export")
        scope = journal._verify(memory, key, outcome, base, winner, original, observations)
        verdict = _read(folder / "verdict.json")
        _check(sha(encode(verdict)) == outcome["verdict_sha256"]
               and encode(before["learning"]) == encode(model["watcher"]) == encode(verdict["learning"]),
               "watcher mismatch")
        observation = {"shape": outcome["shape"], "champion": active or "origin", "at_ns": outcome["at_ns"],
                       "status": outcome["status"], **outcome["observation"]}
        if has_strategy:
            observation["strategy"] = sha(encode(outcome["strategy"]))
        trials.append(outcome)
        if verdict["passed"]:
            _check(encode(_read(folder / "canary.json")) == encode(outcome["canary"]), "missing startup evidence")
            active, winner, depth = key, scope, depth + 1
        else:
            _check(outcome["active"] == active, "veto changed the winner")
        if ttft_feedback.enabled(base):
            observation["active"] = active
        observations.append(observation)
        _check(type(after["revision"]) is type(after["generation"]) is type(outcome["generation"]) is int
               and after["active"] == active and after["revision"] == revision
               and after["generation"] == outcome["generation"] == depth
               and encode(after["champion_shape"]) == encode(winner["shape"] if winner else None)
               and encode(after.get("champion_strategy")) == encode((winner or {}).get("strategy"))
               and after["origin_binary"] == original and encode(after["learning"]) == encode(watcher_learning.train(observations)),
               "invalid winner, watcher or revision after decision")
        if generation_recovery.enabled(base):
            from .generations import _status

            state = champion_store.State(depth, key, active, revision)
            replay = journal.History(state, winner, original, observations, trials, {}, {})
            _check(encode(after) == encode(_status(replay, at_ns=outcome["at_ns"])),
                   "incorrect committed status")
        count = 0
        for index, period in enumerate(archive["rounds"]):
            for arm in period["arms"]:
                _check(encode(arm) == encode(_read(folder / f"{index}-{arm['name']}.json")), "arm archive mismatch")
                count += sum(len(w["requests"]) for k in ("copy_waves", "quality_waves") for w in arm["result"][k])
        _check(count == 636, "expected 636 independently regraded responses")
        if records:
            # Only independently verified outcomes from this contiguous history.
            # External records.json and the receiver's live memory have no say.
            from .generation_records import _record

            _record(groups, sha(encode(base)), outcome["parent"], key, verdict)
        results.append({"event": key, "generation": depth, "parent": outcome["parent"], "active": active,
                        "status": outcome["status"], "shape": outcome["shape"], "answers": count,
                        **({"diagnosis": _explain(verdict, model)} if explain else {}),
                        **({"strategy": outcome["strategy"]} if has_strategy else {}),
                        "minimum_gain": model["watcher"]["minimum_gain"], "output": [
                            r["performance"]["aggregate"]["output_tps"] for r in verdict["rounds"]]})
        last, previous = key, after
    final = _read(root / "status.json")
    _check(all(encode(final[k]) == encode(previous[k]) for k in previous if k != "progress"), "fresh-process status mismatch")
    if generation_recovery.enabled(base):
        _check_progress(replay, final)
    _check(not champion_store.load(memory, base).active, "transfer authorized a worker")
    return {"trials": results, "promotions": depth, "answers": sum(r["answers"] for r in results),
            "reported_winner": active, "import_authorized": False,
            **({"historical_records": list(groups.values())} if records else {})}


def verify(root, *, records=False, explain=False):
    """Check a complete measured sequence from generation zero, without live rollback events."""
    _check(not any(root.glob("pending-*")), "unresolved pending trial")
    folders = sorted((p for p in root.iterdir() if p.name.isdigit() and p.is_dir()), key=lambda p: int(p.name))
    _check(folders, "no trial folders")
    with tempfile.TemporaryDirectory() as work:
        memory = experience.Memory(Path(work) / "portable")
        count = memory.import_file(folders[-1] / "experience.zip")
        _check(count > 0 and memory.verify()["entries"] == count, "empty or damaged portable export")
        return _verify(root, memory, folders, records=records, explain=explain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--records", action="store_true", help="include historical records grouped by comparator")
    parser.add_argument("--explain", action="store_true",
                        help="include control metrics, strict thresholds and losses repeated at the same load")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, records=args.records, explain=args.explain), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
