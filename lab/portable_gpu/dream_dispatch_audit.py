"""Read-only diagnostic packet verifier. No executor, benchmark or admission API.

The trusted controller supplies a local identity, unique challenges and measured
binary hashes separately from the child outputs. Consistency is not attestation.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_dispatch_memory as memory
from . import layout_oracle
from .dream_match import need

p = memory.p
trace = memory.trace
PARENT = "12195076aa5c523dcd2dfb5b382975d420ae1b1d439de59167eb49df706126d9"


def binding(db):
    records = [
        p.plan.record(db, "dispatch_" + k)
        for k in ("branch", "lesson", "evidence", "claim")
    ]
    need(all(records), "incomplete dispatch history")
    branch, lesson, proof, claim = records
    deps, reader = memory.plan.parent(db)
    need(
        branch["dependencies"] == [x["id"] for x in records[1:]]
        and lesson["dependencies"] == [proof["id"], claim["id"], *deps]
        and proof["dependencies"] == [claim["id"], *deps]
        and claim["dependencies"] == deps,
        "unlinked diagnosis",
    )
    need(
        sha(encode(branch["payload"])) == PARENT
        and branch["payload"]["lesson"] == sha(encode(lesson["payload"]))
        and lesson["payload"]["evidence"] == sha(encode(proof["payload"]))
        and sha(encode(claim["payload"]) + b"\n") == memory.PINS["plan.json"]
        and lesson["payload"]["selection_prior_retired"]
        and not lesson["payload"]["shortcuts_allowed"]
        and lesson["payload"]["required_channels"] == list(trace.CHANNELS),
        "unbound decision",
    )
    for name, pin in memory.PINS.items():
        need(sha(db.read_artifact(proof["id"], name)) == pin, "changed evidence")
    builds = json.loads(db.read_artifact(proof["id"], "build.json"))["arms"]
    return builds, trace.fixture(reader, 0)


def policy(store):
    with p.locked(store) as db:
        builds, frame = binding(db)
    return {
        "parent": PARENT,
        "required": list(trace.CHANNELS),
        "checks_per_arm": 6,
        "arms": {k: v["binary"] for k, v in builds.items()},
        "fixture": sha(frame),
        "selection_prior": None,
        "performance_eligible": False,
        "service_change": False,
        **p.plan.DENY,
    }


def identity(host, after, nonces):
    need(
        type(host) is dict
        and encode(host) == encode(after)
        and host.get("gpu") == "NVIDIA RTX A6000"
        and host.get("cc") == "8.6"
        and type(host.get("vram_mib")) is int
        and host["vram_mib"] > 44000
        and all(
            type(host.get(k)) is str and host[k]
            for k in ("cpu", "driver", "device_sha256")
        ),
        "wrong or changed device",
    )
    uid = host["device_sha256"]
    need(len(uid) == 64 and set(uid) <= set("0123456789abcdef"), "invalid identity")
    need(
        type(nonces) is dict
        and set(nonces) == set(trace.code.MODES)
        and all(
            type(n) is bytes
            and len(n) == 32
            and any(n)
            and n not in (trace.challenge(0), trace.challenge(5))
            for n in nonces.values()
        )
        and len(set(nonces.values())) == 4,
        "shared or synthetic challenge",
    )
    return uid


def validate_set(packets, builds, frame, reference, uid, nonces):
    """Consume one complete diagnostic packet per binary, streaming large arrays."""
    records = {}
    logical = None
    for mode, digest, raw in packets:
        need(
            mode in trace.code.MODES
            and mode not in records
            and builds[mode]["binary"] == digest,
            "duplicate, unknown or changed image",
        )
        result = trace.parse(raw, mode, frame, nonces[mode], uid, reference)
        need(logical is None or logical == result["logical"], "cross-arm output drift")
        logical = result["logical"]
        records[mode] = result["trace"]
    need(
        set(records) == set(trace.code.MODES) and len(set(records.values())) == 4,
        "missing or repeated trace",
    )
    return {
        "trace_digests": records,
        "logical": logical,
        "parent": PARENT,
        "diagnostic_only": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }


def audit(store, packets, host, after, nonces):
    uid = identity(host, after, nonces)
    with p.locked(store) as db:
        builds, frame = binding(db)
        reference = layout_oracle.expected(trace.tables(frame))
        return validate_set(packets, builds, frame, reference, uid, dict(nonces))
