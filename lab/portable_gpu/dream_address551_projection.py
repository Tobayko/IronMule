"""Join the paired Q4_K reader to the measured ID maps and matching producer.
Report the discrete work trade-off for each immutable control separately.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_nibble530_projection as parent
from .dream_match import need

profile = parent.profile
cross = parent.cross
both = parent.both
SUBSETS = parent.SUBSETS
PREVIOUS = "3cce64a771ca96abb7035c30f6eb66bfa4da702497f565952c6b9d1b33a47a66"
CURRENT = "4fadbf4a51184e12746c67ddb8e87eeaf5237b882f3c5415730f0c14fef9af01"
VIEWS = ("single", "pair")


def catalogue(rows, reference, old):
    need(
        set(rows) == set(VIEWS)
        and len(rows["pair"]) == 48
        and len(rows["single"]) == 72
        and len(reference) == 102,
        "incomplete control panel",
    )
    count = Counter()
    for path in VIEWS:
        part = []
        for row in rows[path]:
            case = row["sample"]
            kind = case["mode"]
            genuine = case["graph"] >= 0
            count[kind, case["width"], genuine] += 1
            if kind != "legacy":
                part.append(case)
        need(
            part == [r["sample"] for r in reference if r["sample"]["mode"] == path],
            "unmatched reference inputs",
        )
    cat = profile.transfer(rows | {"parent": reference})
    widths = profile.compare(cat)
    changes = []
    for i, rec in enumerate(widths):
        mode = "pair" if i > 8 else "single"
        need(
            count[mode, i, True] == 4
            and count[mode, i, False] == 2
            and (i > 8 or count["legacy", i, False] == 2)
            and rec["width"] == old[i]["width"] == i,
            "missing independent width",
        )
        # A single active tile issues eight resident warps on eight CTAs.
        # A pair still emits sixteen CTAs, keeping both warps and halves.
        recon = 8 * 4 * ((26 * 16 if i > 8 else 17 * 8) if i else 0)
        changes.append(cross.change(old[i]["trial"], rec["trial"], recon))
    return cat, widths, changes


def project(proof, reference, standalone, old, producer, receipt, workloads):
    need(
        sha(encode(proof) + b"\n") == CURRENT
        and not proof["grant"]
        and not proof["device"]
        and sha(encode(standalone) + b"\n") == PREVIOUS,
        "reader evidence missing",
    )
    previous = parent.project(reference, old, producer, receipt, workloads)
    need(encode(previous) == encode(standalone), "standalone projection changed")
    cat, widths, changes = catalogue(proof["rows"], reference["rows"], old["widths"])
    bound, report = both.replay(old, producer["responses"])
    need(report == receipt and len(workloads) == len(bound) == 87, "cohort drift")
    result = []
    histograms = {}
    inputs = {}
    for item, row, case in zip(workloads, bound, old["pairs"], strict=True):
        trial = profile.map_cost(item, cat)
        need(
            trial["map"] == row["map"] == case["map"]
            and trial["groups"] == row["groups"]
            and parent.consume(item, standalone["widths"]) == trial["parent"]
            and all(
                trial["candidate"][k] == case["axes"]["mixed"][k] for k in cross.TRAFFIC
            ),
            "changed routing",
        )
        current = {k: dict(row[k]) for k in ("producer", "consumer", "total")}
        for label, producer_arm, view in (
            ("x_sg6", "single", "parent"),
            ("x_pg9", "mixed", "candidate"),
        ):
            source = current["producer"][producer_arm]
            current["producer"][label] = source
            current["consumer"][label] = {k: trial[view][k] for k in both.FIELDS}
            current["total"][label] = {
                k: trial[view][k] + source[k] for k in both.FIELDS
            }
        joined = {**row, **current}
        need(
            histograms.setdefault(row["map"], joined)["consumer"] == current["consumer"]
            and inputs.setdefault(row["ids"], joined) == joined,
            "aliased workload",
        )
        result.append(joined)
    parts = (
        result[:9],
        result[:66],
        result[66:],
        result,
        list(histograms.values()),
        list(inputs.values()),
    )
    need(tuple(map(len, parts)) == (9, 66, 21, 87, 78, 84), "scope drift")
    comparisons = {}
    for origin in (*both.ORDER, "x_sg6"):
        panels = {}
        for name, subset in zip(SUBSETS, parts, strict=True):
            panels[name] = {
                part: profile.group(
                    [
                        {
                            "parent": r[part][origin],
                            "candidate": r[part]["x_pg9"],
                            "groups": r["groups"],
                        }
                        for r in subset
                    ]
                )
                for part in ("producer", "consumer", "total")
            }
        comparisons[origin] = panels
    return {
        "changes": changes,
        "widths": widths,
        "maps": sha(encode(result)),
        "comparisons": comparisons,
        "device": False,
        "service": False,
        "g2": False,
        "seconds": None,
        "ttft": None,
        "throughput": None,
        "grant": False,
    }
