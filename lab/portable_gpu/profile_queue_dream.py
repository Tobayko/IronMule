"""Replay rejected CPU queue experiments in a private Dream planner, never in the service."""

from __future__ import annotations

import argparse
import os
import platform
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import median

from ironmule import dream, experience, experience_profile, pilot
from ironmule._experience_store import DB, KEY, encode, sha

from . import paired_35b, paired_watch
from . import profile_queue_trace as trace
from .profile_queue_trace import require

KIND = "dream.queue-diagnostics.v1"
COLD = "cold-edge"
ARMS = (COLD, *(f"late-tail-{n}" for n in trace.LEADS))
LIMITS = {
    "performance_evidence": False,
    "serving_authorized": False,
    "g2": False,
    "gpu_runs": 0,
    "qualification_required": True,
}


def _host():
    """Identify the computer running this replay. The measurement CPU was never recorded."""
    cpu, features = experience_profile._cpu()
    cores = pilot.usable_cores()
    require(cpu and cores and platform.machine(), "incomplete replay host")
    facts = [platform.system(), platform.machine(), cpu, features, os.cpu_count(), cores]
    return {
        "replay_host": sha(encode(facts)),
        "python": platform.python_version(),
        "library": sha(dream.library_path().read_bytes()),
        "analysis": sha(encode([sha(Path(m).read_bytes()) for m in (__file__, trace.__file__, dream.__file__)])),
    }


def _effects(rows):
    # Compare each metric to the better control in its own matched period.
    result = []
    for row in rows:
        a, b, aa = (row["arms"][key] for key in ("A", "B", "AA"))
        loss = {k: b[k] - min(a[k], aa[k]) for k in ("ttft_p95_ns", "matched_native_ns", "long_first_ns")}
        loss.update(
            output_tps=b["output_tps"] - max(a["output_tps"], aa["output_tps"]),
            intervening=b["intervening"],
            gap_ns=b["gap_ns"],
            long_vs_placement_ns=b["long_first_ns"] - row["arms"]["S"]["long_first_ns"],
            native_vs_placement_ns=b["matched_native_ns"] - row["arms"]["S"]["matched_native_ns"],
        )
        result.append(loss)
    return result


def _diagnose(data):
    require(
        data["admissions"]
        == [{"seed": s, "lead": n, "pairs": [6, 5]} for s, n in product(paired_35b.SEEDS, trace.LEADS)],
        "unconfirmed pair loss",
    )
    full = [(s, n, list(o)) for o, s, n in product(trace.ORDERS, paired_35b.SEEDS, trace.LEADS)]
    require([(r["seed"], r["lead"], list(r["order"])) for r in data["fused"]] == full, "mixed coverage")
    eligible, summaries = [], []
    for n in trace.LEADS:
        cells = _effects(r for r in data["fused"] if r["lead"] == n)
        # A long wait between calls is not an achievable saving. Only propose
        # inspecting the actual calls if their summed native time also regressed.
        consistent = all(
            c["output_tps"] < 0
            and c["ttft_p95_ns"] > 0
            and c["matched_native_ns"] > 0
            and c["long_first_ns"] > 0
            and c["long_vs_placement_ns"] > 0
            for c in cells
        )
        if consistent:
            eligible.append((min(c["ttft_p95_ns"] for c in cells), n))
        summaries.append(
            {
                "lead": n,
                "cells": cells,
                "consistent": consistent,
                "median_ns": {
                    k: median(c[k] for c in cells)
                    for k in (
                        "long_first_ns",
                        "ttft_p95_ns",
                        "matched_native_ns",
                        "gap_ns",
                        "long_vs_placement_ns",
                        "native_vs_placement_ns",
                    )
                },
            }
        )
    eligible.sort(reverse=True)
    next_step = None
    if eligible and (len(eligible) == 1 or eligible[0][0] > eligible[1][0]):
        next_step = {
            "route": "isolate-prefix-and-continuation"
            if all(
                c["native_vs_placement_ns"] > 0
                for row in summaries
                if row["lead"] == eligible[0][1]
                for c in row["cells"]
            )
            else "separate-placement-from-prefix",
            "lead": eligible[0][1],
            "minimum_p95_loss_ns": eligible[0][0],
            "execution_authorized": False,
        }
    return summaries, next_step


def _failures(data):
    expected = list(product(range(2), paired_35b.SEEDS, paired_watch.ORDERS))
    require([(r["run"], r["seed"], tuple(r["order"])) for r in data["cold"]] == expected, "cold coverage")
    for row in data["cold"] + data["fused"]:
        b = row["arms"]["B"]
        require(
            type(b["correct"]) is int
            and 0 <= b["correct"] < 16
            and type(b["elapsed_ns"]) is int
            and b["elapsed_ns"] > 0,
            "failure or cost",
        )
        name = COLD if "lead" not in row else f"late-tail-{row['lead']}"
        yield name, b["elapsed_ns"] / 1e9


def _status(planner):
    index, score = planner.choose(ARMS, [0.0] * len(ARMS), 0.0)
    require(index == -1 and score == 0.0, "unexpected retry")
    return {arm: planner.status(arm) for arm in ARMS}


def _learn(data):
    summaries, investigation = _diagnose(data)
    # No observation of a useful speedup is possible in this corpus.
    # A rejected experiment only consumes time and registers a failure.
    with closing(dream.Planner(dream.DEFAULT_CONFIG, arms=ARMS)) as planner:
        for arm, seconds in _failures(data):
            planner.fail(arm, seconds)
        status = _status(planner)
        require(all(v["observations"] == 0 and v["failures"] > 0 for v in status.values()), "invalid training")
        return {
            "planner": status,
            "retry": None,
            "by_lead": summaries,
            "next_investigation": investigation,
        }, planner.checkpoint()


def _checkpoint(store, scope, data, report, state, *, restart):
    root = Path(store) / "offline-queue" / sha(encode(scope))
    if restart:
        require((root / DB).is_file() and (root / KEY).is_file(), "missing local checkpoint")
    require(root.resolve() == root.absolute(), "indirect checkpoint path")
    memory = experience.Memory(root)
    memory.verify()
    files = {"report.json": encode(report), "cells.json": encode(data), "planner.bin": state}
    names = {k: sha(v) for k, v in files.items()}
    payload = {"report_sha256": names["report.json"], **LIMITS}
    if not restart and not list(memory.entries()):
        memory.append(KIND, scope, payload, artifacts=files)
    memory.verify()
    records = list(memory.entries())
    require(len(records) == 1 and not records[0]["imported"], "foreign or duplicate checkpoint")
    row = records[0]
    require(
        row["kind"] == KIND
        and not row["dependencies"]
        and row["artifacts"] == names
        and encode(row["scope"]) == encode(scope)
        and encode(row["payload"]) == encode(payload),
        "checkpoint drift",
    )
    saved = memory.read_artifact(row["id"], "planner.bin")
    require(saved == state, "state drift")
    with closing(dream.Planner(dream.DEFAULT_CONFIG, saved, arms=ARMS)) as restored:
        require(
            encode(_status(restored)) == encode(report["planner"]) and restored.checkpoint() == state,
            "non-reproducible state",
        )


def replay(folder, store, *, restart=False):
    """Use only the pinned archive set, with a separate journal for every replay context."""
    source, data = trace.read(folder)
    host = _host()
    scope = {**source, **host, "kind": KIND, "arms": ARMS, "config": dream.DEFAULT_CONFIG}
    advice, state = _learn(data)
    require(_host() == host, "replay host changed")
    report = {
        "kind": KIND,
        "scope": scope,
        "cells_sha256": sha(encode(data)),
        "planner_sha256": sha(state),
        **advice,
        **LIMITS,
    }
    _checkpoint(store, scope, data, report, state, restart=restart)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the three original V55–V57 evidence ZIPs")
    parser.add_argument("store", type=Path, help="Private local replay directory")
    parser.add_argument("--restart", action="store_true", help="Require an existing verified checkpoint")
    args = parser.parse_args()
    print(encode(replay(args.folder, args.store, restart=args.restart)).decode())
