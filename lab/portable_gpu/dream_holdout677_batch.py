"""Charge the complete unseen panel using the unchanged V646 observer format.

A holdout command is a separate scope with its own index space. The historical
two-population limits and change-only replay remain closed to this workload.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_holdout676_reference as witness
from . import dream_occupancy652_batch as core
from . import dream_occupancy652_geometry as geometry
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

STUDY = "ironmule.holdout-reader/1"
SOURCE = "b3a60b010f2f7f2a1f06eef388273ef096ef71f3243746c484b3d3885d2af45c"
IMAGES = {
    "fold": "a658da62f8351bd95676c39d186fabf674fd28d9ca4a720eb49c85b63d99b0d5",
    "pair": "dbb7180b915ddcddc9ca96861cc789620fe2713ce1db4ea0015bcd1736707a88",
    "single": "d2e1f123fae035269d7011c374f66aee394b3a3ab3fbd24c71d443ec17039528",
}
CPU = "67c050c76b39da89138bedbb04fe0c642c31b54f85ae1f97fcc2a2b784fa7bd1"
GUARD = "ea4ae8d9ac82ff6a369a4abd94abb4069a38508fe0f20fa81e37ea87fe059f98"
ORDER = "769c663ddda5c47095ef76133c8cee9cb9608ccc89a480693c819000ed1b99c6"
SUMMARY = "b956516adc6966d8d70fe6613d86ac819381719b7514bf091a5cba31262a4fcd"
CHARGES = "6ade572092a1bed6be43c40f08e121b9e35727038d428369f9318a29bf30c7f4"
LAYERS = 111
TRIALS = 3009
WAVES = 295272
GROUPS = 34374
HASHES = ("vectors", "stdout", "answers", "carries", "order")
STATS = ("ctas", "words", "size", "bytes")
LIMIT = 12


def decode(data, expected):
    raw = unpack(data)
    need(sha(raw) == expected, "changed expectation")
    obj = json.loads(raw)
    need(raw == encode(obj), "noncanonical expectation")
    return obj


def template(data):
    costs = decode(data, CHARGES)
    compact = {
        tuple(row["key"]): (bytes.fromhex(row["head"]), bytes.fromhex(row["tail"]))
        for row in costs
    }
    need(len(compact) == len(costs) == 34, "missing branch")
    return compact


def size(kind, widths):
    need(
        type(kind) is str
        and kind in IMAGES
        and type(widths) is list
        and 0 < len(widths) <= LIMIT
        and all(
            type(w) is int and 0 <= w <= 16 and core.trace.BOUND.mode(w, False) == kind
            for w in widths
        ),
        "wrong route or group count",
    )
    width = sum(widths)
    blocks = len(widths) * (16 if kind == "pair" else 8)
    n_input = (
        8
        + len(widths) * core.READER.DESCRIPTOR.size
        + sum(w > 0 for w in widths) * 2 * core.READER.direct.SLAB
        + width * core.READER.QUANTIZED
    )
    words = 1024 * width
    returned = (
        blocks * (core.SIDE + core.KERNEL[kind] * core.trace.SITE.size) + 4 * words
    )
    need(0 < n_input < 16 << 20 and 0 < returned < 8 << 20, "unbounded assignment")
    return {"ctas": blocks, "words": words, "size": n_input, "bytes": returned}


def validate(plan):
    need(
        type(plan) is dict
        and plan.keys()
        == {"scope", "index", "ordinal", "widths", "kind", *HASHES, *STATS}
        and plan["scope"] == STUDY
        and type(plan["ordinal"]) is int
        and 0 <= plan["ordinal"] < TRIALS
        and type(plan["index"]) is int
        and 0 <= plan["index"] < LAYERS
        and all(digest(plan[k]) for k in HASHES),
        "foreign command",
    )
    same({k: plan[k] for k in STATS}, size(plan["kind"], plan["widths"]))


def predict(table, index, ordinal, kind, cases, answers, packet):
    need(type(packet) is bytes and 0 < len(packet) < 16 << 20, "unbounded input")
    identity = core.identity(STUDY, index, ordinal, kind, cases)
    response, _ = core.stream(table, cases, answers)
    job = identity | {"vectors": sha(packet), "size": len(packet)} | response
    validate(job)
    return job


def verify(table, cases, answers, observed, plan):
    validate(plan)
    need(
        type(observed) is bytes
        and len(observed) == plan["bytes"]
        and sha(observed) == plan["stdout"],
        "unexpected result",
    )
    identity = core.identity(STUDY, plan["index"], plan["ordinal"], plan["kind"], cases)
    metrics, offsets = core.stream(table, cases, answers, observed)
    same(
        identity | metrics,
        {k: v for k, v in plan.items() if k not in ("size", "vectors")},
    )
    return offsets


def reconstruct(h, row, jobs):
    """Independently recover expected claims directly from the tagged table."""
    producer = row["writer"]["tagged"]
    before = {
        "identity": row["identity"],
        "widths": row["layer"]["widths"],
        "writer": producer["metrics"],
    }
    forecast = {
        "layer": row["layer"],
        "proposed": row["expected"],
        "order": row["order"],
    }
    return geometry.audit(h, core.corpus.PRIMARY, producer, before, forecast, jobs)


def signature(row, origin):
    rec = row["identity"]
    need(
        rec["ids"] == origin["ids"]
        and rec["n"] == origin["n"]
        and row["expected"]["submitted_words"] == origin["n"] * 8192
        and row["expected"]["retained"] == 0,
        "missing operands",
    )
    return {
        "index": rec["index"],
        "words": row["expected"]["submitted_words"],
        "expected": origin["output"],
        "q": origin["packed"],
        "source": witness.commitment(origin),
        "before": witness.commitment(row),
        "order": row["order"],
    }


def ordering(stamps):
    need(type(stamps) is list and len(stamps) == LAYERS, "incomplete workload")
    total = Counter()
    charges = Counter()
    position = 0
    for i, stamp in enumerate(stamps):
        need(
            type(stamp) is dict
            and set(stamp) == {"proof", "carry", "jobs"}
            and type(stamp["jobs"]) is list
            and 0 < len(stamp["jobs"]) <= 64
            and digest(stamp["carry"])
            and stamp["proof"]["index"] == i,
            "missing layer",
        )
        volume = 0
        for item in stamp["jobs"]:
            validate(item)
            need(
                item["index"] == i and item["ordinal"] == position, "wrong trial order"
            )
            total.update({k: item[k] for k in STATS})
            charges[item["kind"]] += 1
            total["groups"] += len(item["widths"])
            volume += item["words"]
            position += 1
        same(stamp["proof"]["words"], volume)
    need(
        position == TRIALS
        and total["ctas"] == WAVES
        and total["words"] == witness.WORDS
        and total["groups"] == GROUPS,
        "unaccounted physical work",
    )
    return {
        "total": dict(total),
        "kinds": dict(charges),
        "jobs": position,
        "commitment": witness.commitment(stamps),
    }


def analyze(raw, stamps, reference):
    result = ordering(stamps)
    need(
        sha(raw["decision663.json"]) == SUMMARY
        and sha(raw["start676.json"]) == SOURCE
        and sha(raw["direct251.py"]) == GUARD,
        "wrong campaign",
    )
    rows = decode(raw["expected663.z"], ORDER)
    maps = get(raw, "maps661")
    keys = []
    for stamp, row, origin in zip(stamps, rows, reference, strict=True):
        same(stamp["proof"], signature(row, origin))
        rec = row["identity"]
        h = maps[rec["call"]]["blocks"][rec["segment"]][rec["layer"]]
        identity = reconstruct(h, row, stamp["jobs"])
        same(identity, stamp["carry"])
        keys.append(identity)
    return result | {"carries": witness.commitment(keys), "population": ORDER}
