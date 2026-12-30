"""Post-hoc latency decomposition selected by the sealed cross-cohort decision."""

import argparse
import fcntl
import os
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cross_study as study

plan, need = study.plan, study.need
PARENT = "c8f67c14736dd63e5aee077d76c1c15e22f8a9c062d98fe7c36d7457dce74f23"


def parts(wave):
    # Admit only native receipts with the actual expected slot sequence.
    topo = study.grade.proof.validate(wave)
    need(topo["route"] in ("separate", "paired"), "not an exposed comparison")
    calls = wave["calls"]
    fourth = calls[3]
    last = fourth if topo["route"] == "paired" else calls[4]
    key = fourth[4][0]
    follower = wave["arrival"][7]
    c = wave["clients"][key]
    first = c["first"] - c["sent"]
    cohort = [wave["clients"][k] for k in wave["arrival"][:7]]
    need(
        first == max(r["first"] - r["sent"] for r in cohort)
        and key in wave["arrival"][:7]
        and follower == last[4][-1],
        "different critical path",
    )
    pre = fourth[1] - c["sent"]
    call = fourth[2] - fourth[1]
    post = c["first"] - fourth[2]
    emit = wave["jobs"][key]["ticks"][0] - fourth[2]
    need(
        0 <= emit <= post and min(pre, call) > 0 and pre + call + post == first,
        "first content accounting",
    )
    need(
        c["first"] >= wave["jobs"][key]["worker"][0][0]
        and last[2] <= wave["jobs"][follower]["ticks"][0],
        "early output",
    )
    return {
        "before": pre,
        "call": call,
        "after": post,
        "ttft": first,
        "emit": emit,
        "both": last[2] - fourth[1],
        "leader": key,
        "head": follower,
    }


def decompose(decision):
    need(
        sha(encode(decision)) == PARENT
        and decision["next"] == "inspect_per_request_completion_inside_pair"
        and not decision["diagnostic_survivors"],
        "unknown decision",
    )
    raw = plan.sealed.read("epyc-cross-http", study.PIN)
    waves = {(w["load"], w["direction"], w["arm"]): w for w, _ in raw["waves"]}
    rows = []
    for load in ("fit", "transfer"):
        for direction in (0, 1):
            j, t = [parts(waves[load, direction, k]) for k in "JT"]
            delta = {
                k: j[k] - t[k] for k in ("before", "call", "after", "ttft", "both")
            }
            need(
                delta["ttft"] == sum(delta[k] for k in ("before", "call", "after")),
                "unbalanced cohort comparison",
            )
            rows.append(
                {
                    "load": load,
                    "direction": direction,
                    "paired": j,
                    "separate": t,
                    "delta": delta,
                    "same_jobs": j["leader"] == t["leader"] and j["head"] == t["head"],
                }
            )
    errors = decision["search"]["mean_absolute_log_error"]
    slower = sum(r["delta"]["call"] > 0 for r in rows)
    # This can stop a proposed transfer. A win on this panel would still
    # require independent devices and would not authorize deployment.
    unreliable = errors["transfer"] >= errors["no_change"]
    return {
        "parent": PARENT,
        "post_hoc": True,
        "observations": rows,
        "joint_span_shorter": sum(r["delta"]["both"] < 0 for r in rows),
        "leader_call_longer": slower,
        "transfer_lost_to_no_change": unreliable,
        "forecast_action": "abstain" if unreliable else "request_independent_check",
        "next": "profile_cold_prompt_compute"
        if slower == len(rows)
        else "isolate_request_order",
        "causal_claim": False,
        **plan.DENY,
    }


def remember(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        d = plan.record(db, "decision")
        need(d is not None, "missing local cross diagnosis")
        cost = decompose(d["payload"])
        plan.save(db, "cost", plan.scope("cost"), cost, [d["id"]])
        db.verify()
        return cost
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    print(encode(remember(parser.parse_args().store)).decode())
