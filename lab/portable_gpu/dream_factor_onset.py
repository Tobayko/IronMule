"""Refuse credit for early advantages that precede the first changed execution.

This descriptive follow-up cannot change a prior loss, prediction or Watcher
verdict. Timings are never corrected in the original comparison.
"""

from ironmule._experience_store import encode, sha

from . import dream_factor_memory as memory
from .dream_stream_review import signature

p, need = memory.p, memory.need
PARENT = "e21b47bb217c2302ed3a9b22435246cab19aa225d4379e22fd4d0b5293e6ebc2"
PLAN = "cb21cb44cd8b5cc98b0ffd8512a8ebeeeb48a625aa784fb6bc0d9d8f71182725"


def split(a, b, at, bt):
    """Two elapsed endpoints and the corresponding intervention boundaries."""
    need(
        all(type(n) is int and n > 0 for n in (a, b, at, bt)) and a > at and b > bt,
        "terminal before intervention",
    )
    gap = a - b
    initial = at - bt
    tail = (a - at) - (b - bt)
    return {
        "before_ns": initial,
        "after_ns": tail,
        "end_ns": gap,
        "masked_regression": gap <= 0 < tail,
        "gain_predates_change": gap < 0 <= tail,
    }


def pair(a, b):
    # Inputs have passed the full replay. Neither clock nor endpoint is
    # involved in locating the first treatment.
    x, y = a["wave"], b["wave"]
    need(encode(signature(x)) == encode(signature(y)), "unmatched execution")
    flags = []
    for i, (l, r) in enumerate(zip(a["settings"], b["settings"], strict=True)):
        need(l[:2] == r[:2] and l[2] == l[3] and r[2] == r[3], "unmatched readback")
        flags.append(l[2] != r[2])
    need(
        any(flags) and len(flags) == len(x["calls"]) == len(y["calls"]),
        "no matched treatment",
    )
    n = flags.index(True)
    need(
        n > 0
        and all(flags[n:])
        and all(
            (rec[1] == 0) == f for rec, f in zip(a["settings"], flags, strict=True)
        ),
        "noncontiguous decode",
    )
    at, bt = x["calls"][n][1], y["calls"][n][1]
    jobs = {}
    early = {}
    for k, j in x["jobs"].items():
        other = y["jobs"][k]
        tx, ty = j["worker"][0][0], other["worker"][0][0]
        need(
            x["text"][k][0]
            and y["text"][k][0]
            and 0 < tx < j["terminal"]
            and 0 < ty < other["terminal"],
            "invalid visible frames",
        )
        early[k] = [tx - at, ty - bt]
        jobs[k] = split(j["terminal"], other["terminal"], at, bt)
    total = split(
        max(j["terminal"] for j in x["jobs"].values()),
        max(j["terminal"] for j in y["jobs"].values()),
        at,
        bt,
    )
    return {
        "index": n,
        "early_first_pairs": sum(max(offsets) < 0 for offsets in early.values()),
        "valid_first_control": all(max(offsets) < 0 for offsets in early.values()),
        "first_offsets_ns": early,
        "jobs": jobs,
        "total": total,
        "first_frame_credit": False,
        "causal_proof": False,
    }


def diagnose(data, assessment):
    need(sha(encode(data)) == assessment["source"], "unbound raw observations")
    blocks = []
    for records, row in zip(data["blocks"], assessment["rows"], strict=True):
        arms = {x["arm"]: x for x in records}
        pairs = {a + b: pair(arms[a], arms[b]) for a, b in ("DA", "DX", "BP")}
        blocks.append(
            {
                "panel": row["panel"],
                "lead": row["lead"],
                "pairs": pairs,
                "raw_no_loss": row["loss"]["D"] <= 0,
                "prior_advantage_against_both": all(
                    pairs[k]["total"]["gain_predates_change"] for k in ("DA", "DX")
                ),
            }
        )
    need(len(blocks) == 8, "incomplete exposure history")
    return {
        "blocks": blocks,
        "origin": assessment["source"],
        "posthoc": True,
        "labels_changed": False,
        "causal_proof": False,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = memory.proof.pinned(folder, "onset-plan.md", PLAN)
    blobs = memory.load(folder)
    assessment, fit = memory.evaluate(blobs)
    prior = memory.lesson(assessment, fit)
    report = diagnose(
        memory.proof.training_history._json(blobs["experiment.json"]), assessment
    )
    payload = {
        "plan": PLAN,
        "prior": PARENT,
        "diagnostic": sha(encode(report)),
        "veto_early_credit": True,
        "selection_prior": None,
        "retire": True,
        "require_fresh_inputs": True,
        **p.plan.DENY,
    }
    with p.locked(store) as db:
        lesson, evidence, weights = [
            p.plan.record(db, "factor_" + k) for k in ("lesson", "evidence", "fit")
        ]
        need(
            lesson
            and evidence
            and weights
            and lesson["dependencies"][:2] == [evidence["id"], weights["id"]]
            and sha(encode(lesson["payload"])) == sha(encode(prior)) == PARENT
            and db.read_artifact(evidence["id"], "experiment.json")
            == blobs["experiment.json"],
            "changed lesson",
        )
        p.plan.save(
            db,
            "factor_onset",
            p.scope("factor_onset", "factor_memory", "factor_review"),
            payload,
            [lesson["id"], evidence["id"], weights["id"]],
            {"onset.json": encode(report) + b"\n", "onset-plan.md": raw},
        )
    return report, payload
