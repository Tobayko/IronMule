"""Account one ID producer plus one Q4_K gate/up projection.

Keep issue and traffic estimates apart from real performance. Reversing
tokens can change the producer's active masks without changing a histogram.
"""

from ironmule._experience_store import encode, sha

from . import dream_lanes507_cross as cross
from .dream_match import need

FIELDS = (
    "issued",
    "enabled",
    "lanes",
    "global_input",
    "global_output",
    "shared_read",
    "shared_write",
)
PAIRED = frozenset({"coupled", "mixed"})
ORDER = ("control", "single", "coupled", "mixed")


def join(row, plain, tagged):
    need(
        all(
            plain[k] == tagged[k]
            for k in ("map", "ids", "n", "permutation", "empty", "before_leader")
        ),
        "unequal producer input",
    )
    need(
        row["map"] == plain["map"]
        and row["groups"] == tagged["grouped"]
        and plain["grouped"] == 0,
        "wrong pairing",
    )
    need(
        plain["hardware"] is False
        and tagged["hardware"] is False
        and plain["table"] != tagged["table"],
        "unbound descriptors",
    )
    n = plain["n"]
    need(
        type(n) is int and 2 <= n <= 256 and set(row["axes"]) == set(ORDER),
        "invalid consumer",
    )
    producer = {}
    consumer = {}
    total = {}
    access = {
        "global_input": 8192 * n,
        "global_output": 80 * n + 4096,
        "shared_read": 32 * n,
        "shared_write": 32 * n,
    }
    for key in ORDER:
        record = tagged if key in PAIRED else plain
        wr = record["metrics"]
        rd = row["axes"][key]
        need(
            set(wr) == set(FIELDS)
            and set(rd) == cross.profile.FIELDS
            and all(type(v) is int and v >= 0 for v in (*wr.values(), *rd.values())),
            "invalid metric set",
        )
        need(all(wr[k] == v for k, v in access.items()), "wrong producer transfers")
        need(
            rd["outputs"] == 4096 * n
            and rd["global_output"] == 16384 * n
            and rd["issued"] == rd["front"] + rd["loop"] + rd["tail"],
            "invalid consumer scale",
        )
        need(
            all(
                wr[k] == record["before_leader"][k] + record["leader"][k]
                for k in FIELDS[:3]
            ),
            "phase overlap",
        )
        producer[key] = wr
        consumer[key] = {k: rd[k] for k in FIELDS}
        total[key] = {k: wr[k] + rd[k] for k in FIELDS}
    need(
        all(producer["mixed"][k] > producer["single"][k] for k in FIELDS[:3]),
        "leader overhead missing",
    )
    return {
        "map": row["map"],
        "ids": plain["ids"],
        "groups": row["groups"],
        "n": n,
        "producer": producer,
        "consumer": consumer,
        "total": total,
    }


def compare(rows):
    need(rows, "empty study")
    by_map = {}
    by_id = {}
    for row in rows:
        duplicate = by_map.setdefault(row["map"], row)
        need(duplicate["consumer"] == row["consumer"], "nonrepeatable reader")
        need(by_id.setdefault(row["ids"], row) == row, "nonrepeatable ID sequence")
    subsets = {
        "primary": rows[:9],
        "original": rows[:66],
        "repetitions": rows[66:],
        "all": rows,
        "distinct": list(by_map.values()),
        "ordered": list(by_id.values()),
    }
    need(
        tuple(map(len, subsets.values())) == (9, 66, 21, 87, 78, 84),
        "changed archived strata",
    )
    contrasts = {}
    for left, right in cross.CONTRASTS:
        cases = {}
        for name, subset in subsets.items():
            stages = {}
            for part in ("producer", "consumer", "total"):
                stages[part] = cross.profile.group(
                    [
                        {
                            "parent": r[part][left],
                            "candidate": r[part][right],
                            "groups": r["groups"],
                        }
                        for r in subset
                    ]
                )
            for side in ("parent", "candidate", "delta"):
                need(
                    all(
                        stages["total"][side].get(k, 0)
                        == stages["producer"][side].get(k, 0)
                        + stages["consumer"][side].get(k, 0)
                        for k in FIELDS
                    ),
                    "rounding drift",
                )
            cases[name] = stages
        contrasts[left + "_vs_" + right] = cases
    return {
        "work": contrasts,
        "rows": sha(encode(rows)),
        "device": False,
        "grant": False,
        "performance": None,
    }


def replay(census, responses):
    need(
        census["producer_included"] is False
        and census["device"] is False
        and census["grant"] is False
        and census["performance"] is None,
        "improper parent",
    )
    need(census["pairs_digest"] == sha(encode(census["pairs"])), "changed reader order")
    rows = [
        join(*triple)
        for triple in zip(
            census["pairs"], responses["plain"], responses["tagged"], strict=True
        )
    ]
    result = compare(rows)
    for contrast, groups in census["metrics"].items():
        for group, previous in groups.items():
            delta = result["work"][contrast][group]["consumer"]
            for side in ("parent", "candidate", "delta"):
                need(
                    all(
                        delta[side].get(k, 0) == previous[side].get(k, 0)
                        for k in FIELDS
                    ),
                    "inconsistent reader contrast",
                )
    return rows, result
