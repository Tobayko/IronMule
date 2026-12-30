"""Reconstruct the archived contrasts, CPU control outcomes and follow-up."""

import json

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_route_collect as c
from . import dream_route_hypothesis as hypothesis
from . import dream_route_oracle as oracle
from .dream_match import need

p = c.p
PINS = {
    "clean.json": "c1bfd98680ffca499f15fe796d70de657c74cb31a4843b14a86f6f765d9b9ed4",
    "observe.json": "9d485aa53f95e3abd66579e20505b9ba5656d8a0c2f811c976199530a4f4ac90",
    "swap.json": "dcdaebf71ed7a7bcd11a9edf94f48c627a40237f1f39c49c67fed9da49bc285a",
    "controls.json": "7dac95aa30aee60611d89a9aa9fc1a59939800cbea449355bda8d1ed78ac1f54",
    "plan.json": "532448bc7955543ad4b5ed5af671d24f006da9b463ec3c0b0a33342e135d5804",
    "receipt.json": "d8ee8c7bc860719e7edf9a4b3a651bbda31e0767f13ced66fc6a61d9d86bfc75",
    "contrasts.json": "c234de5747a6431e7d0226c99de625363ac2b9b5c99bbb73b8a0c90bc6d58122",
    "ranges.json": "75bc47bcd430bdd212ab2fa3d4f80f0212900f7b12e8a0f640772f3df0fdb7b8",
    "oracle.json": "5a2fe6480a20348f39473853baa75a1091e77766588321159a66cc4c6faa023f",
    "host84.json": c.BUILD,
    "contract.md": c.data.CONTRACT,
    "forecast.md": c.data.FORECAST,
}


def packets(store, samples):
    src = store / "routes" / "observe"
    payload = bytearray()
    for (s, k, i), row in zip(c.keys("observe"), samples, strict=True):
        payload.extend(
            c.host.old.prior.artifact(src / f"{s}-{k}-{i}.bin", row["frame"])
        )
    need(len(payload) == 40 * 16512, "packet size")
    return bytes(payload)


def ranges(doc):
    cursor = c.data.OFFSET
    need(
        doc["excerpt"] == c.data.EXCERPT
        and doc["expected_full"] == c.data.FULL
        and len(doc["ranges"]) == 186
        and not doc["full_file_downloaded"],
        "missing range record",
    )
    for start, stop, digest in doc["ranges"]:
        need(
            start == cursor
            and 0 < stop - start <= 1 << 24
            and len(bytes.fromhex(digest)) == 32,
            "gap in excerpt",
        )
        cursor = stop
    need(cursor - c.data.OFFSET + c.data.BASE == c.data.SIZE, "incomplete excerpt")


def analyze(folder, profile):
    files = {k: c.host.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
    plan = c.plan()
    need(encode(plan) + b"\n" == files["plan.json"], "different CPU read plan")
    ranges(json.loads(files["ranges.json"]))
    captures = {m: json.loads(files[m + ".json"]) for m in c.trace.MODES}
    control = c.validate_native(captures)
    need(control == json.loads(files["controls.json"]), "different instrumentation")
    rows = captures["observe"]
    tests = hypothesis.evaluate(profile, rows)
    need(encode(tests) + b"\n" == files["contrasts.json"], "changed contrasts")
    host = json.loads(files["oracle.json"])
    totals = {
        k: {"layers": 0, "matches": 0, "aligned": 0, "zero": 0} for k in c.data.STEPS
    }
    for j, item in enumerate(host):
        row = rows[j // 4]
        ids = np.array(row["layers"][j % 4]["ids"], dtype=np.int32)
        expected = b"".join(
            oracle.reference.visits(mode, ids).tobytes() for mode in range(4)
        )
        need(sha(expected) == item["visits"], "unobserved sharing")
        m = len(set(ids[0]) & set(ids[1]))
        t = totals[row["wave"]]
        t["layers"] += 1
        t["matches"] += m
        t["aligned"] += int((ids[0] == ids[1]).sum())
        t["zero"] += int(m == 0)
    need(len(host) == 40, "missing Q5 reference")
    evidence = {
        "programs": PINS,
        "controls": control,
        "summary": totals,
        "receipt": json.loads(files["receipt.json"]),
        "cpu_only": True,
        "executed_cuda": False,
        "gpu_ids": False,
        "full_model_generated": False,
        "q5_reference_values": len(host) * 32768,
        "q8_reference_blocks": len(host) * 384,
        **p.plan.DENY,
    }
    lesson = {
        "parent": sha(encode(evidence)),
        "directional_support": tests["provisional_support"],
        "scope": "first_four_blocks_forced_tokens_on_cpu",
        "profile": c.data.archive.CAPTURE,
        "causal": False,
        "recommended_followup": tests["next_counterexperiment"],
        "max_plans": 1,
        "file_transfer_authorized": False,
        "speedup": None,
        **p.plan.DENY,
    }
    return plan, {"evidence": evidence, "decision": lesson}, files


def remember(store, folder, profile, *, restore=False):
    with p.locked(store) as db:
        last = c.parent(db)
        need(restore or p.plan.record(db, "route_claim"), "no private route claim")
        plan, report, files = analyze(folder, profile)
        claim = p.plan.save(db, "route_claim", plan["scope"], plan, [last])
        code = p.scope(
            "route_oracle", "route_memory", "route_hypothesis", "bridge_inputs"
        )
        evidence = p.plan.save(
            db, "route_evidence", code, report["evidence"], [claim], files
        )
        p.plan.save(db, "route_lesson", code, report["decision"], [evidence, last])
        return report
