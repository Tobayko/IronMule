"""Preserve a failed native comparison. Diagnose the first divergent projections."""

import json
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_route_repack as changed
from . import dream_route_trial as trial
from .dream_match import need

p, c, experiment = trial.p, trial.c, trial.experiment
PINS = {
    "slot.json": "4990522d562143b2f215419bd0422f8c2c8881fa838d79fb54826b947bd38a87",
    "score.json": "354ad7d577f39d720418a0300dd0a27ffadf16c2e4310ca4af47ea9ede93ca12",
    "timings.json": "c57757911350219eb4dad775209453f22f32f68cd1bc132ed0952f9d11a394fa",
    "native84.json": trial.BUILD,
    "native.md": experiment.PROTOCOL,
    "layout.log": "53ffce0a2b49b400470a72df730e3ddeaef312ca05ba168a70a15605b8d2a32a",
}
REBUILD = "d0354ce253c4c0b2b25c909d707ffbb3e6b68f5ae51e6d0c5241773372cbe8c1"
WORKER = "0e2080ed2aac1942ff3aa1e2d1df27aa55899b000959e484cf00d9ec7a70fd19"


def select(result, layout):
    if result["eligible"]:
        return None
    first = {idx for idx, key in result["mismatches"] if key in ("gate", "up")}
    expected = [
        f"repack tensor blk.{i}.ffn_{k}_exps.weight with q4_K_8x8"
        for i in range(4)
        for k in ("gate", "up")
    ]
    if not first or layout.splitlines() != 3 * expected:
        return None
    return {
        "target": "replay_q4_with_native_storage",
        "frames": sorted(first),
        "unchanged": ["inputs", "gate_weights", "up_weights", "down", "ids", "threads"],
        "worker": WORKER,
        "manifest": REBUILD,
        "contract": changed.RULE,
        "timing_eligible": False,
        "max_workers": 1,
        **p.plan.DENY,
    }


def reject(db, folder, restore=False):
    last, fixed, rows = trial.plan(db)
    need(restore or p.plan.record(db, "slot_claim"), "no native claim")
    files = {k: c.host.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
    need(encode(fixed) + b"\n" == files["slot.json"], "different native plan")
    result = experiment.score(json.loads(files["timings.json"]), rows)
    need(encode(result) + b"\n" == files["score.json"], "changed timing decision")
    proposal = select(result, files["layout.log"].decode())
    claim = p.plan.save(db, "slot_claim", fixed["scope"], fixed, [last])
    code = p.scope("route_diagnosis", "route_counter", "route_repack")
    verdict = {
        "evidence": PINS,
        "mismatches": result["mismatches"],
        "proposal": proposal,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    failed = p.plan.save(db, "slot_veto", code, verdict, [claim], files)
    need(proposal and len(proposal["frames"]) == 40, "unexplained failure")
    return failed, code, proposal, rows


def run(store, folder, model, worker, libs):
    c.data.validate(model)
    need(
        not model.stat().st_mode & 0o222
        and libs.is_absolute()
        and all(c.data.digest(libs / k) == v for k, v in trial.native.LIBS.items()),
        "changed native runtime",
    )
    exe = c.host.old.prior.artifact(worker, WORKER)
    c.host.old.prior.artifact(folder / "repair.md", changed.RULE)
    c.host.old.prior.artifact(folder / "repack.json", REBUILD)
    with p.locked(store) as db:
        failed, code, proposal, rows = reject(db, folder)
        payload = trial.memory.packets(store, rows)
        need(
            sha(payload) == trial.plan(db)[1]["input"]
            and not p.plan.record(db, "repack_claim"),
            "consumed or altered",
        )
        target = store / "repack"
        target.mkdir(mode=0o700)
        p.claim(db, "repack_claim", code, proposal, [failed])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            c.save(path / "repack", exe)
            (path / "repack").chmod(0o500)
            out = c.host.bridge.run(
                ["./repack", str(model)],
                path,
                payload=payload,
                libraries=libs,
                timeout=120,
            )
            c.save(target / "outputs.bin", out)
        results = experiment.review(out, rows)
        c.save(target / "repacked.json", encode(results) + b"\n")
    return results
