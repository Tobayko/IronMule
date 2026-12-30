"""Train an ephemeral CPU policy across two correlated compiler layouts."""

import base64
import json

from ironmule import trial_transfer as transfer
from ironmule._experience_store import encode, sha

from . import dream_slots466_study as paired
from .dream_match import need

gen = paired.gen
get = paired.get
audit = paired.review.study.proof
PLAN = "6b7b0a5ce9a27a3fb1755ae40ed0c7d64c753183c013292751f6a50a5cdc9b60"


def _features(k, control):
    """Features only use syntax and the older single-step device program."""
    kind = "pxs".index(k[0])
    path = gen.path(k)
    phase = int(k[-1])
    circuit = [int(c == kind) for c in range(3)]
    design = [int(phase == v) for v in (0, 2, 3, 4)]
    blocked = int("payload_words" in control["unresolved"])
    return (kind, phase), (
        1,
        *circuit,
        *design,
        *[a * b for a in circuit for b in design],
        int(path.local.mask != 0),
        int(path.prefetched),
        int(not path.final_fence),
        blocked,
        int(control["measurements"]["late_headers"] > 0),
    )


def _elapsed(rows, observed):
    prefix = observed["record"]["elapsed_ns"]
    need(
        audit.index(prefix) and observed["end"] - observed["start"] >= prefix,
        "bad observer charge",
    )
    rows.append(prefix)


def costs(raw):
    a = get(raw, "attest461")
    b = get(raw, "attest462")
    c = get(raw, "result463")
    d = get(raw, "result464")
    jobs = get(raw, "jobs461")
    records = json.loads(audit.text(raw["dispatch462.z"], 1 << 20))
    receipts = {k: base64.b64decode(v, validate=True) for k, v in records.items()}
    front = json.loads(audit.text(raw["attest463.z"], 2 << 20))
    back = paired.review.numerical.docs(raw)
    need(a["code_count"] == 16, "ambiguous treatment alias")
    arms = {}
    for k in gen.ARMS:
        build = a["builds"][k]
        linux = jobs["answer460-" + k + ".json"]["stage"]["elapsed_ns"]
        route = get(receipts, "record-" + k)
        times = []
        for job in ("link", "probe"):
            _elapsed(times, route[job])
        p = [v for v in front["steps"] if v["arm"] == k and v["mode"] is None]
        s = [
            v for v in back["steps"] if v["arm"] == k and v["mode"] in ("stress", None)
        ]
        need(
            [v["index"] for v in p] == list(range(4))
            and [v["index"] for v in s] == [4, 0, 1, 2, 3],
            "asymmetric assessment",
        )
        arms[k] = {
            "compiler": build["compiler_ns"],
            "disassembly": build["disassembler_ns"],
            "projection": linux,
            "host": sum(times),
            "ptx": sum(v["worker"]["elapsed_ns"] for v in p),
            "sm86": sum(v["worker"]["elapsed_ns"] for v in s),
        }
        need(all(audit.index(v) for v in arms[k].values()), "invalid charge")
    overall = (
        a["ledger"]["elapsed"] + b["duration"] + c["elapsed"] + d["cpu_worker_elapsed"]
    )
    charged = sum(sum(x.values()) for x in arms.values())
    need(0 < charged < overall, "bad worker coverage")
    return {
        "by_program": arms,
        "allocated_ns": charged,
        "other_verified_worker_ns": overall - charged,
        "verified_worker_ns": overall,
        "failed_setup_ns": None,
        "training_audit_and_packaging_ns": None,
        "provider_charge_usd": 0,
    }


def menu(raw, report, account):
    programs = get(raw, "attest461")["builds"]
    previous = get(raw, "attest448")["images"]
    for k in gen.ARMS:
        parent = gen.ancestor(k)
        label = report["vs_parent"][k]
        factors, features = _features(k, previous[parent])

        def quantity(arm):
            return tuple(report["totals"][arm][metric] for metric in ("main", "stress"))

        yield transfer.Case(
            k,
            programs[k]["code"],
            factors,
            features,
            quantity(parent),
            quantity(k),
            label["fewer_instructions_and_checks_passed"],
            sum(account["by_program"][k].values()),
        )


def learn(raw, report):
    need(
        sha(raw["learning466.md"]) == PLAN and report["registered"] == list(gen.ARMS),
        "changed comparison",
    )
    account = costs(raw)
    cases = list(menu(raw, report, account))
    before = tuple(x for x in cases if x.arm[-2] == "p")
    test = tuple(x for x in cases if x.arm[-2] == "x")
    replay = transfer.compare(before, test)
    need(
        len(replay["folds"]) == 2
        and all(
            t["scores"]["random"]["traces"] == 336
            and t["scores"]["fixed"]["attempts"] == 1
            and set(t["training"]).isdisjoint(t["withheld"])
            for t in replay["folds"]
        ),
        "changed holdout",
    )
    return {
        "protocol": PLAN,
        "input": sha(encode(report)),
        "account": account,
        "evaluation": replay,
        "offline_only": True,
        "retrain_for_service": False,
        "transferable": False,
        "lease": False,
        "adopt": False,
        "g2": False,
    }
