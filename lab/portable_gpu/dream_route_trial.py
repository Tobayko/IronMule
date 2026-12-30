"""One private CPU follow-up, triggered only by the registered direction test."""

import json
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_route_counter as experiment
from . import dream_route_memory as memory
from . import dream_route_native as native
from .dream_match import need

p, c = memory.p, memory.c
BUILD = "bebaeb1163f062c94f24128eb0d5cb234bed49f544d91db23bc7e34a93b2908c"
PARENT = "43aa6d6bc5bba9a287a54436ecf2769e2e2e2e6e59821db840d4bfc16aae4d49"
BINARY = "f3615b99080cc3d701de1bdced299540c51e78e208f44d21edad6810957cc2ca"


def plan(db):
    last = p.plan.record(db, "route_lesson")
    need(
        last
        and len(last["dependencies"]) == 2
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["directional_support"] is True
        and last["payload"]["recommended_followup"]
        == "vary_shared_count_at_fixed_rank_alignment_and_weight_contents",
        "unexpected proposal",
    )
    evidence = p.plan.record(db, "route_evidence")
    need(evidence["id"] == last["dependencies"][0], "foreign route proof")
    raw = db.read_artifact(evidence["id"], "observe.json")
    need(sha(raw) == memory.PINS["observe.json"], "different CPU records")
    fixed = {
        "scope": {
            **p.scope("route_counter", "route_memory", "route_trial", "route_native"),
            "cpp": sha(c.host.old.read("dream_route_native.cpp", native.WORKER)),
        },
        "parent": PARENT,
        "input": evidence["payload"]["receipt"]["input"],
        "orders": list(experiment.ORDERS),
        "worker": BINARY,
        "build": BUILD,
        "protocol": experiment.PROTOCOL,
        "threads": 1,
        "warm": "ORC",
        "max_workers": 1,
        "cycles": 40,
        "device": False,
        **p.plan.DENY,
    }
    return last["id"], fixed, json.loads(raw)


def collect(store, model, worker, libs):
    c.data.validate(model)
    need(
        not model.stat().st_mode & 0o222
        and libs.is_absolute()
        and all(c.data.digest(libs / k) == v for k, v in native.LIBS.items()),
        "changed native runtime",
    )
    exe = c.host.old.prior.artifact(worker, BINARY)
    with p.locked(store) as db:
        last, fixed, rows = plan(db)
        payload = memory.packets(store, rows)
        need(
            sha(payload) == fixed["input"] and not p.plan.record(db, "slot_claim"),
            "consumed or altered",
        )
        target = store / "slot"
        target.mkdir(mode=0o700)
        c.save(target / "slot.json", encode(fixed) + b"\n")
        p.claim(db, "slot_claim", fixed["scope"], fixed, [last])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            c.save(path / "native", exe)
            (path / "native").chmod(0o500)
            out = c.host.bridge.run(
                ["./native", str(model)],
                path,
                payload=payload,
                libraries=libs,
                timeout=120,
            )
            c.save(target / "outputs.bin", out)
        results = experiment.review(out, rows)
        c.save(target / "timings.json", encode(results) + b"\n")
        r = experiment.score(results, rows)
        c.save(target / "score.json", encode(r) + b"\n")
    return r
