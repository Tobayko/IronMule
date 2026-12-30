"""One-way record of a scoped CPU integration. No service promotion path."""

from pathlib import Path

from ironmule import prefill_feedback
from ironmule._experience_store import encode, sha

from . import dream_pack106 as plan
from . import dream_pack106_check as check
from .dream_match import need

p = plan.p
parent = plan.parent
PINS = {
    **parent.PINS,
    "lesson.json": "ffbfe085c6696b3cc795a65d688bed5b813f8f6aaab7411a9e3501f0d7ec640a",
    "transfer.json": "bd74f12a3c9443cee93ec7744e6be0d2632a6e472baf6d7ff6d71ad23c211476",
    "transfer.md": "31dfff256c1e427980d900cf3073b63ecc51dd8855d0efd400c40411c6968e05",
    "census.json": "74527ffb01678c7416937594eee82c007098fdded7dd9ccb57fb041315297ff0",
    "san106.json": "2ee3cc4b3dde841d67fedfdb01f3377ba0961758930da24ef692cbe25f4da8a3",
    "release106.json": "4d7fde364df93a5c9e43698e730e8ed661f8838805d50156949ec9805f41cb85",
    "stock106.json": "d1e79ce3ce9d5a6dcc52f14b992dcf828ca15168b7a9552af85910920014d129",
    "checked106.json": "7fc0cb48bd5d21d8fb35ca5e36225910953cead735f1c1d2e18b2d36f5bda434",
    "exact106.json": "007455547362a2af7c5db5ad61201a41b5f0bfbe08e25fb4f575874de0750a73",
    "timed106.json": "2a5da5f4511a2f59c4581e0e538a69334965fc020a915dbcde7de867522b9ea3",
    "comparison106.json": "05b5cf5c52375572347ba3afe541b5e4801b692d1b683c87be1b22420725822f",
    "feedback106.json": "2de7bd23191f6552b443d7b8874a1073e7f26e8514d041d316b66820ab12da30",
    "independent106.py": "54d7f3caa01496112d49327f8b9bcbe9c845ebac4be3669f63e8c4f195407c9b",
}


def read(folder):
    return {
        k: parent.study.parent.study.pinned(folder / k, digest)
        for k, digest in PINS.items()
    }


def reconcile(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "unbound transfer")
    d = parent.reconcile({k: blobs[k] for k in parent.PINS})
    d.update(
        {
            k[:-5]: parent.parse(v)
            for k, v in blobs.items()
            if k.endswith(".json") and k not in parent.PINS
        }
    )
    need(encode(parent.diagnose(d)) == encode(d["lesson"]), "changed diagnosis")
    contract = d["transfer"]
    for k, v in contract["files"].items():
        need(PINS[k] == v, "changed forecast input")
    for k, v in contract["scope"].items():
        need(
            sha((p.ROOT.parent.parent / k).read_bytes()) == v,
            "changed transfer implementation",
        )
    forecast = plan.forecast(d)
    need(
        encode(contract["forecast"]) == encode(forecast)
        and d["san106"]["sanitizer"]
        and not d["release106"]["sanitizer"]
        and d["release106"]["source"] == d["san106"]["source"],
        "changed code or prediction",
    )
    reader = d["fixture"]["identity"]
    for stage, digest in (
        ("stock", plan.gen.base.build.LIBS["ggml-cpu"]),
        ("checked", d["san106"]["binary"]),
        ("exact", d["release106"]["binary"]),
        ("timed", d["release106"]["binary"]),
    ):
        payload = d[stage + "106"]
        need(
            encode(payload["inputs"]) == encode(d["census"]),
            "changed transfer workload",
        )
        check.validate(
            payload, stage, reader, digest, None if stage == "stock" else d["stock106"]
        )
    comparison = parent.check.compare(d["timed106"]["records"])
    feedback = prefill_feedback.lesson(comparison, forecast["pair_saving"])
    need(
        encode(comparison) == encode(d["comparison106"])
        and encode(feedback) == encode(d["feedback106"]),
        "changed controls",
    )
    return d


def diagnose(d):
    feedback = d["feedback106"]
    rows = d["timed106"]["records"]
    # Thread clocks overlap. Require improvement on both workers in each
    # matched contrast, and never add those times to a wall-clock duration.
    by_case = []
    for i in range(0, len(rows), 6):
        group = rows[i : i + 6]
        directions = []
        for start in (0, 3):
            block = group[start : start + 3]
            a, b, aa = block if start == 0 else (block[1], block[0], block[2])

            def elapsed(row, j):
                return row["pair"]["workers"][j]["ns"]

            directions.append(
                [
                    1 - elapsed(b, j) / min(elapsed(a, j), elapsed(aa, j))
                    for j in range(2)
                ]
            )
        by_case.append(
            {
                "case": group[0]["case"],
                "worker_savings": directions,
                "both_orders": min(x for values in directions for x in values) > 0,
            }
        )
    repeated = sum(x["both_orders"] for x in by_case)
    checked = sum(
        w["verified"]
        for row in d["checked106"]["records"]
        for w in row["pair"]["workers"]
    )
    if feedback["clock_pass_cases"] == len(by_case):
        step = "fresh_independent_hardware_required"
    elif repeated:
        step = "measure_remaining_moe_work_and_worker_imbalance"
    else:
        step = "measure_interference_between_parallel_operators"
    return {
        "source": PINS["timed106.json"],
        "identity": sha(encode(d["timed106"]["identity"])),
        "prior": plan.PARENT,
        "generation": "offline_cpu_excerpt",
        "model": d["fixture"]["identity"]["model"],
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "regret_audit": feedback,
        "checked_values": checked,
        "quality": "excerpt_only",
        "scope": "two_workers_hoisted_8192_columns",
        "candidate": d["release106"]["source"],
        "hypothesis": d["transfer"]["forecast"],
        "device_effect": None,
        "projection_clock": by_case,
        "repeatable_worker_cases": repeated,
        "rss_kib": {
            k: d[k + "106"]["rss_kib"] for k in ("stock", "checked", "exact", "timed")
        },
        "next": step,
        "block_original_repeat": True,
        "pause_identical_trials": True,
        "change_order": False,
        "selection_prior": None,
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    blobs = read(folder)
    data = reconcile(blobs)
    summary = diagnose(data)
    scope = p.scope(
        "pack106_memory",
        "pack106",
        "pack106_check",
        "pack106_worker",
        "inner105_memory",
        "inner105_check",
    )
    scope["ironmule/prefill_feedback.py"] = sha(
        Path(prefill_feedback.__file__).read_bytes()
    )
    with p.locked(store) as db:
        prev = p.plan.record(db, "inner105_lesson")
        need(prev and sha(encode(prev["payload"])) == plan.PARENT, "wrong predecessor")
        claim = p.plan.record(db, "pack106_claim")
        need(
            claim
            and claim["dependencies"] == [prev["id"]]
            and encode(claim["payload"]) == encode(data["transfer"])
            and encode(claim["scope"]) == encode(data["transfer"]["scope"]),
            "no original registration",
        )
        tip = claim["id"]
        for key in ("pack106_evidence", "pack106_lesson"):
            row = p.plan.record(db, key)
            if row:
                tip = row["id"]
        need(list(db.entries())[-1]["id"] == tip, "stale diagnosis")
        links = [claim["id"], prev["id"]]
        evidence = p.plan.save(
            db,
            "pack106_evidence",
            scope,
            {"pins": PINS, "cpu_only": True, "trial_waves": 24, **p.plan.DENY},
            links,
            {k: v for k, v in blobs.items() if k not in parent.PINS},
        )
        p.plan.save(db, "pack106_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, trial):
    proposal = remember(store, folder)
    need(
        sha(encode(identity)) == proposal["identity"] and trial == proposal["source"],
        "foreign scope",
    )
    return {
        "observe": proposal["next"],
        "avoid": trial,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        "max_proposals": 1,
        **p.plan.DENY,
    }
