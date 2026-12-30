"""Post-hoc archived work at equal prompt counts, never a latency comparison."""

import argparse
import fcntl
import os
from itertools import combinations
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cold_lesson as lesson

plan, need = lesson.plan, lesson.need
PARENT = "3365b99b87f7f6f0976761917c907b0c8cd29888851b696dc5bc8772aa400e03"


def compare(singles, pairs):
    """Use distinct observed singles. No replication of a missing observation."""
    need(
        len(singles) >= 2
        and pairs
        and all(type(x) is int and x > 0 for x in [*singles, *pairs]),
        "observations",
    )
    both = [a + b for a, b in combinations(singles, 2)]
    return {
        "singles_ns": singles,
        "pairs_ns": pairs,
        "distinct_single_sums_ns": both,
        "extra_vs_one_ns": [min(pairs) - max(singles), max(pairs) - min(singles)],
        "savings_vs_two_ns": [min(both) - max(pairs), max(both) - min(pairs)],
        "savings_fraction": [1 - max(pairs) / min(both), 1 - min(pairs) / max(both)],
        "opposite_signs": max(singles) < min(pairs) and max(pairs) < min(both),
    }


def analyze(parent, device):
    need(
        sha(encode(parent)) == PARENT
        and sha(encode(device)) == lesson.DEVICE
        and parent["next"] == "compare_device_work_at_equal_prompt_count",
        "wrong archive or question",
    )
    rows = {}
    for seed, block in device["seeds"].items():
        tail = block["tail2_singles_ns"]
        wide = block["same_wave_55"]
        narrow = block["cross_wave_26"]
        # Both cross-wave entries refer to the SAME two 7+9 singles.
        first, other = (narrow[k] for k in ("2+14", "mixed16"))
        need(
            first["single_kernel_ns"] == other["single_kernel_ns"],
            "duplicated 26 evidence",
        )
        rows[seed] = {
            "55": compare(
                wide["single_kernel_ns"] + [sum(tail["55"].values())],
                wide["pair_kernel_ns"],
            ),
            "26": compare(
                first["single_kernel_ns"] + [sum(tail["26"].values())],
                first["pair_kernel_ns"] + other["pair_kernel_ns"],
            ),
        }
    conflict = all(r["opposite_signs"] for row in rows.values() for r in row.values())
    return {
        "seeds": rows,
        "post_hoc": True,
        "opposing_costs": conflict,
        "matched_requests": False,
        "elapsed_measured": False,
        "new_gpu": False,
        "causal_proof": False,
        "next": "localize_first_output_delay_on_matched_g1_requests"
        if conflict
        else "check_family_assignments",
        **plan.DENY,
    }


def remember(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        a, b = [plan.record(db, k) for k in ("lesson", "device")]
        need(a and b and b["id"] in a["dependencies"], "missing linked lesson")
        result = analyze(a["payload"], b["payload"])
        plan.save(db, "work", plan.scope("work"), result, [a["id"], b["id"]])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    args = cli.parse_args()
    print(encode(remember(args.store)).decode())
