"""Reconcile and retain a failed selection attempt without repeating its challenge."""

import json
from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_dispatch_review as review
from .dream_match import need

plan = review.plan
p = plan.p
learn = plan.learn
trace = learn.trace
PINS = {
    **plan.PINS,
    "plan.json": "9a0566ffb1ff8e0bcaafa03686da9678b2ec1cb85e8aaa2f92457050c33cbf56",
    "outcomes.json": "ec5467e0c29f98d26e7d276046cb409baed8ba36d9a94660587aa2617fd2ebe1",
    "independent.log": "cd31a6a0ce585d3dc760e24b38d25e2c8c51d61820f61015996f29dea418f45d",
    "independent.py": "da073f89648fa8172358b7af31b14173f6db76ec1115c4a765c48a2b1d762b05",
    "sensitivity.md": "5ba37f4b60561eac522dcb232976d0d7709e2774933fbe207130f455261c90e6",
    "sensitivity.json": "b4378b8d2c8d0e1bd7979b5fbfa17b64f386dda7e79ebf7ca95cb278e59db431",
}
read = trace.memory.study.memory.read


def reconcile(files, reader):
    host = json.loads(files["host.json"])
    builds = json.loads(files["build.json"])
    guard = json.loads(files["guard.log"])
    need(
        not builds["device"]
        and not builds["timing_eligible"]
        and builds["stock_preserved"] == 3
        and set(builds["arms"]) == set(trace.code.MODES),
        "wrong build",
    )
    for mode, arm in builds["arms"].items():
        need(
            arm["worker"] == sha(trace.code.program(mode))
            and arm["sites"] == 2 + int(mode.endswith("8"))
            and arm["code"] != arm["parent_code"],
            "uninstrumented worker",
        )
    need(
        not guard["device"]
        and guard["sanitizers"] == ["address", "undefined"]
        and guard["fallback"] == 2880
        and guard["accepted"] == 39
        and guard["submission_errors_uncounted"] == 13,
        "wrong guard",
    )
    for data, i in zip(host, (0, 5), strict=True):
        need(
            data["index"] == i
            and data["frame"] == sha(trace.fixture(reader, i))
            and data["shape"] == [3, 2384, 512]
            and data["synthetic"]
            and not data["device"]
            and set(data["outputs"]) == set(trace.code.MODES)
            and len(set(data["outputs"].values())) == 1,
            "wrong host",
        )


def decide(report):
    """Distinguish a calibrated score from the utility of acting on it."""
    brier = {k: Fraction(v) for k, v in report["mean_brier"].items()}
    calibrated = brier["dream"] < min(brier["pooled"], brier["half"])
    counts = report["caught"]
    improves = counts["dream"] > max(
        counts["cold"], counts["grid"], Fraction(report["random_expected"])
    )
    need(
        report["prior_supported"]
        == (calibrated and improves and report["all_channels"] == 12),
        "unsupported conclusion",
    )
    return {
        "forecast_improved": calibrated,
        "selection_improved": improves,
        "calibration_utility_conflict": calibrated and not improves,
        "selection_prior_retired": not report["prior_supported"],
        "shortcuts_allowed": False,
        "required_channels": list(trace.CHANNELS),
        "unseen_faults_required": True,
        "repeat_allowed": False,
        "g2": False,
        "service_change": False,
        **p.plan.DENY,
    }


def analyze(folder, reader):
    files = {k: read(folder / k, h) for k, h in PINS.items()}
    f, _ = plan.controls(files, reader)
    # Keep the byte-exact historical claim. The repository formatter later
    # added one empty separator between external and project imports. Prove
    # that removing just this separator reconstructs each original digest.
    fixed = json.loads(files["plan.json"])
    current = plan.plan(f)
    for module in (learn, trace):
        source = plan.p.ROOT / (module.__name__.split(".")[-1] + ".py")
        name = source.relative_to(plan.p.ROOT.parent.parent).as_posix()
        now = source.read_bytes()
        marker = b"import numpy as np\n\nfrom ironmule."
        need(
            now.count(marker) == 1 and sha(now) == current["scope"][name],
            "unexpected imports",
        )
        original = now.replace(marker, b"import numpy as np\nfrom ironmule.")
        current["scope"][name] = sha(original)
    need(encode(current) == encode(fixed), "different plan")
    reconcile(files, reader)
    raw = json.loads(files["outcomes.json"])
    report = learn.score(raw["faults"], f)
    need(
        encode(report) == encode(raw)
        and encode({**report, "host_only": True, "field_checks": 116640, "forecast": f})
        == encode(json.loads(files["independent.log"])),
        "disagreement",
    )
    training = json.loads(files["training.json"])["training"]
    effects = review.sensitivity(training, report)
    need(files["sensitivity.json"] == encode(effects) + b"\n", "unverified sensitivity")
    proof = {
        "protocol": PINS,
        "report": report,
        "host_only": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = {**decide(report), "evidence": sha(encode(proof))}
    branch = {
        "lesson": sha(encode(lesson)),
        "sensitivity": effects,
        "next": {
            "target": "native_device_projection_controls",
            "requires": [
                "complete_receipt",
                "pristine_timing_images",
                "both_local_g1_controls",
                "all_loads",
                "accuracy",
                "ttft",
                "throughput",
                "watcher",
            ],
            "execute": False,
            "allow_payment": False,
            "use_selection_prior": False,
        },
        "service_change": False,
        **p.plan.DENY,
    }
    return fixed, {"evidence": proof, "lesson": lesson, "branch": branch}, files


def verify(folder):
    old = folder / "v90"
    parent = json.loads((old / "branch.json").read_bytes())
    need(sha(encode(parent)) == plan.prior.PARENT, "different parent")
    return analyze(folder, read(old / "reader.json", trace.memory.PINS["reader.json"]))[
        1
    ]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        deps, reader = plan.parent(db)
        need(restore is True or p.plan.record(db, "dispatch_claim"), "missing claim")
        fixed, result, files = analyze(folder, reader)
        claim = p.plan.save(db, "dispatch_claim", fixed["scope"], fixed, deps)
        scope = p.scope(
            "dispatch_memory", "dispatch_review", "dispatch_learning", "dispatch_trace"
        )
        proof = p.plan.save(
            db, "dispatch_evidence", scope, result["evidence"], [claim, *deps], files
        )
        lesson = p.plan.save(
            db, "dispatch_lesson", scope, result["lesson"], [proof, claim, *deps]
        )
        p.plan.save(
            db, "dispatch_branch", scope, result["branch"], [lesson, proof, claim]
        )
    return result
