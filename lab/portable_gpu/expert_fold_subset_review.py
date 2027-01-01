"""Audit the new deletion-only producer against the previously checked consumer."""

from __future__ import annotations

import json

from ironmule._experience_store import encode, sha

from . import expert_fold_distance as distance
from . import expert_fold_review as previous
from .dream_match import need

check = previous.checks
subset = distance.subset
base = check.base
DATA = base.ROOT / "q4k-expert-subset-20270101.json"
BUILD = "c150de4d3163b6c31531433f55a17cf229225da732888fc21c064db75bb3e843"
PIN = "575f49aa896b795d2cca670a45bb38088110e75b48125c14b8fb3f31550ef4cf"


def verify(tree, folder):
    """Check the isolated build against the current source, not a reported arm name."""
    record = json.loads(check.read(folder / "build.json", BUILD))
    files = subset.code.sources(tree)
    rows = distance.inputs()
    need(record["compiler"] == base.tools.TOOLS and record["cxx"] == base.tools.CXX and
         record["training"] is None and set(record["arms"]) == {subset.ARM} and
         record["inputs"] == sha(base.cases(rows)), "wrong build")
    item = record["arms"][subset.ARM]
    unit = subset.source(files, subset.ARM, None)
    scalar = subset.scalar(files, subset.ARM, None)
    fragment = subset.program(files).encode()
    need(unit.count(fragment) == scalar.count(fragment) == 1, "writer drift")
    need(item["program"] == sha(scalar) and item["source"] == sha(unit) and
         item["flags"] == base.tools.compile_flags(base.gen.MACRO, base.OUTPUT, subset.ARM + ".o") and
         item["check"]["assignments"] == 6 * 511 + len(rows) and
         item["check"]["candidate_lanes"] == item["check"]["original_lanes"], "compiler inputs")
    image = check.images(folder, subset.ARM, item)
    report = {"record": record, "image": image, "writer": sha(fragment), "parent": previous.PIN}
    validate(report)
    return report


def validate(build):
    before = previous.records()
    modes = check.check_union(before["images"])
    image = build["image"]
    need(build["parent"] == previous.PIN and sha(encode(build["record"])) == BUILD, "build drift")
    need(build["record"]["invoked"] is build["record"]["linked"] is False
         and image["spills"] == 0 and image["architecture"] == 86, "device authority")
    entries = image["entries"]
    need(set(entries) == {check.ENTRY, check.prior.ENTRY}
         and entries[check.ENTRY] == modes["fold"][check.ENTRY], "different consumer")
    prior = {v[check.prior.ENTRY]["text"] for v in modes.values() if check.prior.ENTRY in v}
    need(entries[check.prior.ENTRY]["text"] not in prior, "unchanged producer")


def audit():
    data = previous.read(DATA, PIN)
    validate(data["build"])
    observed = distance.audit()
    need(encode(observed) == encode(data["model"]), "layout drift")
    return data


def brief(doc):
    study = doc["model"]
    return {
        "scope": "Fixed-order cold LRU model and offline checks only",
        "receipt": PIN, "maps": study["maps"], "scenarios": study["scenarios"],
        "losses": sum(v["worse"] for v in study["summary"].values()),
        "reordered": study["challenge"], "check": doc["build"]["record"]["arms"][subset.ARM]["check"],
        "producer": doc["build"]["image"]["entries"][check.prior.ENTRY],
        "work": {k: study["work"][k] for k in ("serial_149", "old_pairs", "transfer661")},
        "device_time": None, **base.maps.study.DENY,
    }


if __name__ == "__main__":
    print(json.dumps(brief(audit()), indent=2, allow_nan=False, sort_keys=True))
