"""Post-hoc necessary conditions for paired prefill on the observed CPU.

For one fixed order, let p and s denote the native times of a joint call
and of the first serial call. Reducing the same matrix family by an equal
fraction f on both paths closes at most f * (p_family - s_family) of
the gap. Allow independent fractions in [0,1] and free choice of families.
This intentionally optimistic bound assumes other intervals stay fixed.
"""

import argparse
import fcntl
import os
from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_prompt_study as study

plan, need = study.plan, study.need
PARENT = "0d86619ed0ae4af86be17d15a6c9a2cab079bb563dc159609f0f67e14c83b8d1"


def split(nodes, width, streams):
    matrices = {}
    others = Counter()
    for op, dtype, k, m, n, fused, count, ns in nodes:
        if op != "MUL_MAT":
            others[op] += ns
            continue
        need(n in (streams, streams * width) and not fused, "unmapped matrix")
        # A final output projection and a prompt projection may have the
        # same K and M. Keep one-row-per-stream operations separate.
        key = (dtype, k, m, n // streams, count)
        need(key not in matrices, "duplicate matrix")
        matrices[key] = ns
    need(
        len(matrices) == 14
        and sum(k[3] == width for k in matrices) == 11
        and sum(matrices.values()) + sum(others.values()) == sum(x[-1] for x in nodes),
        "incomplete attribution",
    )
    return matrices, others


def limit(joint, single, gap):
    need(
        gap > 0
        and joint
        and joint.keys() == single.keys()
        and all(
            type(x) is int and x > 0 for row in (joint, single) for x in row.values()
        ),
        "unmatched matrices",
    )
    shared = sum(max(0, joint[k] - single[k]) for k in joint)
    # Alternatively allow the optimization to touch the paired shape only.
    # Count the fewest zero-cost operator groups needed even in that case.
    left = gap
    count = 0
    for ns in sorted(joint.values(), reverse=True):
        left -= ns
        count += 1
        if left <= 0:
            break
    return {
        "remaining_ns": gap - shared,
        "shared_ceiling_ns": shared,
        "minimum_pair_only_groups": count if left <= 0 else None,
    }


def analyze(decision):
    need(
        sha(encode(decision)) == PARENT
        and decision["next"] == "bound_joint_savings_by_width",
        "unknown decision",
    )
    raw = study.read("profile")
    by_key = {
        (w["index"], w["width"], w["direction"], w["arm"]): w for w in raw["waves"]
    }
    rows = []
    for r in decision["rows"]:
        w = r["width"]

        def first(arm, w=w, r=r):
            return by_key[r["index"], w, r["direction"], arm]["profile"][0]

        pair, rest = split(first("P"), w, 2)
        single, base = split(first("R"), w, 1)
        gap = r["profile_call_delta"]
        positive = rest - base
        need(rest.keys() == base.keys() and positive, "unmapped residual")
        leader, ns = positive.most_common(1)[0]
        row = limit(pair, single, gap)
        rows.append(
            {
                "width": w,
                "direction": r["direction"],
                "index": r["index"],
                "gap_ns": gap,
                "other_leader": leader,
                "other_delta_ns": ns,
                "gated_delta_ns": rest["GATED_DELTA_NET"] - base["GATED_DELTA_NET"],
                **row,
            }
        )
    leaders = {r["other_leader"] for r in rows}
    strict = all(r["remaining_ns"] > 0 for r in rows)
    return {
        "rows": rows,
        "post_hoc": True,
        "common_fraction_insufficient": strict,
        "frozen_other_times": True,
        "measured_speedup": False,
        "gpu_projection": False,
        "next": "profile_gated_delta_net"
        if strict and leaders == {"GATED_DELTA_NET"}
        else "disambiguate_non_matrix_costs",
        **plan.DENY,
    }


def remember(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parent = plan.record(db, "decision")
        need(parent, "missing local decision")
        result = analyze(parent["payload"])
        plan.save(db, "bound", plan.scope("bound"), result, [parent["id"]])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    print(encode(remember(parser.parse_args().store)).decode())
