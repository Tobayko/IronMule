"""Verify the sealed CPU transcript before interpreting routing or timing.

The trusted digest must come from an independent checkpoint. A caller
cannot replace it with a checksum recomputed from an edited run. Private
tensor bytes are checked at acquisition and numerical replay, never
exported in the routing report.
"""

import json

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_holdout661_routes as routes
from . import dream_holdout661_verify as scope
from . import dream_holdout662_clocks as clocks
from . import dream_holdout662_learning as learning
from .dream_match import need

SCHEMA = "ironmule.holdout-witness/1"
BLOBS = (
    "source661",
    "prepare661",
    "policy661",
    "groups661",
    "accepted661",
    "maps661",
    "outcome661",
    "seen662",
    "expert659",
)
MAX = 2 << 20


def witness(blobs):
    need(
        type(blobs) is dict
        and set(blobs) == set(BLOBS)
        and all(type(x) is bytes and 0 < len(x) <= MAX for x in blobs.values()),
        "unbounded evidence",
    )
    return {
        "schema": SCHEMA,
        "plan": learning.PLAN,
        "blobs": {k: sha(blobs[k]) for k in BLOBS},
    }


def check(blobs, expected):
    need(
        scope.digest(expected) and sha(encode(witness(blobs))) == expected,
        "unwitnessed worker",
    )
    decoded = {k: json.loads(v) for k, v in blobs.items()}
    for key, doc in decoded.items():
        need(encode(doc) + b"\n" == blobs[key], "noncanonical evidence")
    return decoded


def replay(blobs, expected):
    inputs = check(blobs, expected)
    prepare = inputs["prepare661"]
    seen = inputs["seen662"]
    need(
        type(seen) is list
        and seen == sorted(set(seen))
        and len(seen) == 196
        and all(map(scope.digest, seen)),
        "unknown history",
    )
    policy = inputs["policy661"]
    need(
        sha(encode(policy)) == scope.POLICY
        and sha(encode(seen)) == policy["decision"]["digest"],
        "unplanned ranking",
    )
    src = inputs["source661"]
    need(src["anchor"] == sha(blobs["policy661"]), "unbound exposure")
    groups = inputs["groups661"]
    scope.same(
        prepare,
        {
            "source": sha(blobs["source661"]),
            "t": prepare["t"],
            "order": list(scope.ORDERS),
            "cpu_only": True,
            "eligible": False,
        },
    )
    need(
        scope.index(prepare["t"])
        and policy["t"] < prepare["t"] < groups[0]["begin"]["start"],
        "late plan",
    )
    report, frames = scope.inspect(
        groups, blobs["source661"], prepare["source"], frozenset(seen)
    )
    scope.same(report, inputs["accepted661"])
    observed = inputs["outcome661"]
    cases = inputs["maps661"]
    scope.same(observed, routes.bind(cases, frames))
    samples, sequence = learning.panels(
        blobs["expert659"], policy, cases, frames, observed
    )
    results, methods = learning.analyze(samples, sequence, policy)
    costs = clocks.audit(groups, report)
    return inputs, frames, samples, results, methods, costs


def reconcile(frames, items, cases, observed):
    """Independently count from token-major routes, preserving their order."""
    scope.same(routes.histograms(frames, items), cases)
    scope.same(routes.bind(cases, frames), observed)
    assigned = 0
    for i, (entry, record) in enumerate(zip(items, observed, strict=True)):
        ids = entry[2]
        n = record["n"]
        need(
            type(ids) is bytes
            and len(ids) == 8 * n
            and record["index"] == i
            and sha(ids) == record["ids"],
            "misbound routing",
        )
        counts = [0] * 256
        for start in range(0, len(ids), 8):
            ranks = ids[start : start + 8]
            need(len(set(ranks)) == 8, "duplicated token assignment")
            for expert in ranks:
                counts[expert] += 1
        scope.same(
            counts, cases[record["call"]]["blocks"][record["segment"]][record["layer"]]
        )
        need(expert_tiles.size(tuple(counts)) == n, "wrong token count")
        assigned += sum(counts)
    need(assigned == 67944, "incomplete routing")
    return assigned
