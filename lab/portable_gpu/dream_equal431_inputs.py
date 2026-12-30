"""Link the post-hoc overlap audit to every preceding prompt manifest.

This supplements the frozen cohort. No input can be dropped, replaced
or counted twice in order to pass. Exact task hashes cannot measure
linguistic similarity or certify independence of task families.
"""

from ironmule._experience_store import encode, sha
from ironmule.trial_history import digest

from . import dream_equal428_study as study
from . import dream_matrix423_memory as matrix
from . import dream_partition409_memory as partition
from . import dream_serving335_memory as service
from .dream_match import need

same = study.same
EXTRA = {
    **{f"wave330-stock-{i}.z": service for i in range(4)},
    **{f"partition404-{i:02}.z": partition for i in range(40)},
    **{f"remedy407-stock-{i}.z": partition for i in range(5)},
}


def prompts(data):
    if type(data) is dict:
        if "prompt" in data:
            need(digest(data["prompt"]), "missing template fingerprint")
            yield data["prompt"]
        for sub in data.values():
            yield from prompts(sub)
    elif type(data) is list:
        for sub in data:
            yield from prompts(sub)


def _supported(raw):
    prior = study.load(raw, "prior425")
    same(sha(raw["prior425.json"]), study.study.PRIOR)
    source = study.unpack(raw["history431.z"])
    same(sorted(source), sorted([*prior["files"], *EXTRA]))
    known = set()
    for name, (expected, count) in sorted(prior["files"].items()):
        entry = bytes.fromhex(source[name])
        same(sha(entry), expected)
        previous = set(prompts(study.unpack(entry)))
        same(len(previous), count)
        known.update(previous)
    same(sorted(known), prior["excluded"])
    counts = {"predeclared": len(known)}
    for prefix in ("wave330", "partition404", "remedy407"):
        extra = set()
        for name, owner in EXTRA.items():
            if name.startswith(prefix):
                entry = bytes.fromhex(source[name])
                same(sha(entry), owner.PINS[name])
                extra.update(prompts(study.unpack(entry)))
        counts[prefix] = len(extra - known)
        known.update(extra)
    name = "groups413.json"
    same(sha(raw[name]), matrix.PINS[name])
    runs = study.load(raw, "groups413")
    same(len(runs), 6)
    sets = [
        tuple(x for item in row["doc"]["records"] for x in item["inputs"])
        for row in runs
    ]
    need(
        len(set(sets)) == 1
        and len(set(sets[0])) == len(sets[0]) == 14
        and all(digest(v) for v in sets[0]),
        "unmatched CPU inputs",
    )
    counts["capture413"] = len(set(sets[0]) - known)
    known.update(sets[0])
    return known, counts


def assemble(raw):
    known, added = _supported(raw)
    original = len(known)
    trials = {}
    for number, prefix, count, label in (
        (426, "0_", 2, "operator_selection"),
        (427, "1_", 2, "operator_holdout"),
        (428, "", 6, "engine"),
    ):
        batch = []
        for i in range(count):
            name = f"wave{number}-{prefix}stock-{i}.z"
            data = study.unpack(raw[name])
            for panel in data["panels"]:
                batch.extend(prompts(panel["inputs"]))
        if number in (426, 427):
            same(
                sorted(batch), sorted(study.load(raw, f"qualified{number}")["prompts"])
            )
        else:
            same(len(batch), sum(len(sizes) for sizes in study.audit.CASES))
        need(
            len(set(batch)) == len(batch) > 0 and known.isdisjoint(batch),
            "repeat from a previous study",
        )
        known.update(batch)
        trials[label] = batch
    return {
        "scope": "observed_token_sequence_digests_only",
        "earlier": original,
        "earlier_sources": added,
        "trials": trials,
        "excluded": sorted(known),
        "controls_unchanged": True,
        "posthoc": True,
        "source": sha(raw["history431.z"]),
        "digest": sha(encode(sorted(known))),
        "adopt": False,
        "g2": False,
    }
