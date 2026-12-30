"""Paired work comparisons for the immutable and mixed SM86 readers."""

from ironmule._experience_store import encode, sha

from . import dream_pairs493_profile as profile
from .dream_match import need

TRAFFIC = ("global_input", "shared_read", "shared_write", *profile.SAME)
AXES = {
    "control": ("old", "parent"),
    "coupled": ("old", "candidate"),
    "single": ("new", "parent"),
    "mixed": ("new", "candidate"),
}
CONTRASTS = (
    ("control", "single"),
    ("coupled", "mixed"),
    ("control", "mixed"),
    ("single", "mixed"),
)


def change(origin, trial, cost):
    a = origin["summary"]
    b = trial["summary"]
    need(
        set(a) == set(b) == profile.FIELDS and all(a[k] == b[k] for k in TRAFFIC),
        "different inputs, outputs or arithmetic",
    )
    delta = {
        k: profile.delta(origin[k], trial[k])
        for k in ("summary", "issues", "reduction", "enabled")
    }
    for label, metric in (
        ("issues", "issued"),
        ("reduction", "loop"),
        ("enabled", "enabled"),
    ):
        need(
            sum(delta[label].values()) == b[metric] - a[metric],
            "inconsistent operation count",
        )
    need(
        b["loop"] - a["loop"] == -cost
        and b["issued"] <= a["issued"]
        and b["enabled"] <= a["enabled"]
        and (not cost or b["issued"] < a["issued"]),
        "issue regression",
    )
    return delta


def shape_proof(catalog, archive):
    comparisons = profile.compare(catalog)
    need(
        len(archive["widths"]) == 17 and len(archive["legacy"]) == 9,
        "missing control width",
    )
    groups = []
    for j, item in enumerate(comparisons):
        past = archive["widths"][j]
        need(j == item["width"] == past["width"], "width drift")
        first = 3072 * ((j + 7) // 8)
        second = 8192 if j > 8 else first
        row = {
            "width": j,
            "standalone": change(past["parent"], item["parent"], first),
            "mixed": change(past["trial"], item["trial"], second),
        }
        if j <= 8:
            row["legacy"] = change(archive["legacy"][j], catalog["legacy", j], first)
        groups.append(row)
    return comparisons, groups


def project(catalog, archive, acquisitions):
    widths, groups = shape_proof(catalog, archive)
    pairs = []
    seen = {}
    for histogram, prior in zip(acquisitions, archive["matrices"], strict=True):
        trial = profile.map_cost(histogram, catalog)
        need(
            all(trial[k] == prior[k] for k in ("map", "groups", "widths")),
            "different routing",
        )
        present = {"old": prior, "new": trial}
        axes = {k: present[row][col] for k, (row, col) in AXES.items()}
        for p, q in (("control", "single"), ("coupled", "mixed")):
            need(all(axes[p][f] == axes[q][f] for f in TRAFFIC), "unequal transfer")
        pair = {"map": trial["map"], "groups": trial["groups"], "axes": axes}
        need(pair == seen.setdefault(pair["map"], pair), "nonrepeatable projection")
        pairs.append(pair)
    need(len(pairs) == 87 and len(seen) == 78, "changed archived workload")
    summaries = {}
    for left, right in CONTRASTS:

        def aggregate(seq, a=left, b=right):
            return profile.group(
                [
                    {
                        "parent": v["axes"][a],
                        "candidate": v["axes"][b],
                        "groups": v["groups"],
                    }
                    for v in seq
                ]
            )

        summaries[left + "_vs_" + right] = {
            "primary": aggregate(pairs[:9]),
            "original": aggregate(pairs[:66]),
            "repetitions": aggregate(pairs[66:]),
            "all": aggregate(pairs),
            "distinct": aggregate(seen.values()),
        }
    return {
        "widths": widths,
        "added": groups,
        "pairs": pairs,
        "unique": len(seen),
        "pairs_digest": sha(encode(pairs)),
        "metrics": summaries,
        "producer_included": False,
        "device": False,
        "grant": False,
        "performance": None,
    }
