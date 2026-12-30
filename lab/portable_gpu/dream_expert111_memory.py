"""Replay signed CPU ablations. The learner can request one new probe only."""

from ironmule._experience_store import encode, sha

from . import dream_expert110_memory as prior
from . import dream_expert111_check as check
from . import dream_expert111_codegen as gen
from . import dream_order104_study as source
from .dream_match import need

p = prior.p
PARENT = "ba950624e3fcef780ac4ad0c7381d67dc0f47c439c78e922977c262cda781698"
PINS = {
    **prior.PINS,
    "lesson110.json": "5f332ee3e972d68c1cb1df6a1b0642fa4c6d649cb9d73fa233d9640115e0b1c5",
    "packet.json": "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92",
    "simd.cpp": "007c710b03c6da1e4d74bc129c4c1b9e542fb6a8538edc6fba0fd8a77f70f35f",
    "checked1.json": "fc0aaa25e7cdfb9c50560db79ee2230a24f02fe25bf75b42aaef397d031f2881",
    "release1.json": "03ce322fe02c5c09bb6814cf6adaca0ac11dd7e57d9cd97059865afe23f45100",
    "isolated.md": "17bc339fc47fc531fd3d9ff8dc46205902133af99c39f41ed829b7e3d89b7b51",
    "expert111_claim.json": "cf22e1287f7b2ef7be339cdbf8f49d4e98c11b7be4cc56303c2738805ae31e5f",
    "independent111.py": "75d9f8ee93d81667bb57d2c0fade70e304e3b789dc46ac1e597a0d0c4757ab64",
    "stock111.json": "a1d521920af1f4f76408d06b0db1ac20ae3a7bb06b7a506fc7a791cfbe1183b1",
    "checked111.json": "662996f506b1441ad1b69114af167de0274902d7551a1cba5281c7ea97781a1e",
    "exact111.json": "9393180acf5391012908e47de72b84b23b7b252f610e52f2708f83088654413f",
    "timed111.json": "19cf63e151bb1486bb57bbf7dbc0a9e4c8abc65a31662e29f6b632cc46016b47",
    "comparison111.json": "861ff070ecbae404b58cee6e2c5f80163a3de6fa6d01d7e17ccb01aaecde0b28",
}
STAGES = ("stock", "checked", "exact", "timed")


def read(folder):
    return {k: source.pinned(folder / k, digest) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound trial")
    data = prior.reconcile({k: files[k] for k in prior.PINS})
    data.update(
        {
            k[:-5]: source.PARSE(v)
            for k, v in files.items()
            if k not in prior.PINS and k.endswith(".json")
        }
    )
    claim = data["expert111_claim"]
    prior.validate_scope(claim)
    need(
        encode(prior.diagnose(data)) == encode(data["lesson110"])
        and sha(encode(data["lesson110"])) == claim["prior"] == PARENT
        and claim["max_trials"] == 1
        and claim["request"]
        == {"cases": check.CASES, "max_trials": 1, "observe": "share_expert_unpack"}
        and all(PINS[k] == v for k, v in claim["files"].items()),
        "wrong parent",
    )
    packet = gen.plan(data["assessment"], data["packet"]["isa"])
    need(
        encode(packet) == encode(data["packet"])
        and gen.emit(packet) == files["simd.cpp"],
        "different kernel",
    )
    for stage, expected in (("checked1", check.CHECKED), ("release1", check.RELEASE)):
        build = data[stage]
        need(
            build["binary"] == expected
            and build["sanitizer"] == (stage == "checked1")
            and build["objects"] == data["split"]["objects"]
            and build["cpp"] == PINS["simd.cpp"]
            and build["unit"] == "repack.cpp"
            and build["elapsed_ns"] > 0,
            "invalid build",
        )
    for stage in STAGES:
        check.validate(
            data[stage + "111"],
            stage,
            data["routed"]["identity"],
            None if stage == "stock" else data["stock111"],
        )
    old = {
        x["prompt"]
        for key in ("stock", "reference")
        for row in data[key]["records"]
        for x in row["inputs"]
    }
    need(
        not old.intersection(
            x["prompt"] for row in data["stock111"]["records"] for x in row["inputs"]
        ),
        "repeated inputs",
    )
    results = check.compare(data["timed111"]["records"])
    need(encode(results) == encode(data["comparison111"]), "changed ablation")
    return data


def node_margins(row):
    """Report each of the six nodes separately, leaving the gate unchanged."""
    check.timings(row)
    result = []
    for index, (left, right) in enumerate(row["ops"]):
        for start in (0, 6):
            arm = check.order(4, index)[start + 1]
            times = [
                max(a[3], b[3]) - min(a[2], b[2])
                for a, b in zip(
                    left[start : start + 6], right[start : start + 6], strict=True
                )
            ]
            a, b, c, d, e, f = times
            result.append([index, arm, 1 - b / min(a, c), 1 - d / min(e, f)])
    return result


def diagnose(data):
    report = data["comparison111"]
    nodes = [node_margins(r) for r in data["timed111"]["records"]]
    weak = {}
    for arm in (2, 3):
        margins = [
            m for case in nodes for i, a, *values in case if a == arm for m in values
        ]
        weak[str(arm)] = {
            "losses_or_ties": sum(m <= 0 for m in margins),
            "total": len(margins),
            "worst": min(margins),
        }
    eligible = [arm for arm, values in report["arms"].items() if values["eligible"]]
    forecasts = {arm: values["strict_wins"] for arm, values in report["arms"].items()}
    forecasts["group_better"] = sum(x > 0 for x in report["relative_margin_difference"])
    if eligible:
        destination = (
            "fresh_pair_consumption"
            if len(eligible) == 1 or report["consistent_preference"]
            else "holdout_crossover"
        )
    else:
        destination = "inspect_singleton_tail" if forecasts["group_better"] else "pause"
    return {
        "prior": PARENT,
        "identity": sha(encode(data["timed111"]["identity"])),
        "trial": PINS["timed111.json"],
        "program": PINS["simd.cpp"],
        "comparison": PINS["comparison111.json"],
        "arms": report["arms"],
        "eligible_cpu_arms": eligible,
        "forecast_hits_out_of_ten": forecasts,
        "node_risks": weak,
        "peak_kib": max(data[key + "111"]["rss_kib"] for key in STAGES),
        "compile_ns": sum(data[key]["elapsed_ns"] for key in ("checked1", "release1")),
        "scope": "six_full_cpu_nodes_four_blocks",
        "next": destination,
        "advisory_only": True,
        "cause_confirmed": False,
        "service_transfer": None,
        "measurement_qualified": False,
        "usd": 0,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    data = reconcile(raw)
    summary = diagnose(data)
    scope = p.scope(
        "expert111_check",
        "expert111_memory",
        "expert111_codegen",
        "expert111_build",
        "expert111_worker",
        "expert110_memory",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "expert110_lesson")
        claim = p.plan.record(db, "expert111_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and claim["scope"] == data["expert111_claim"]["scope"]
            and encode(claim["payload"]) == encode(data["expert111_claim"]),
            "missing registration",
        )
        links = [claim["id"], parent["id"]]
        tip = claim
        for key in ("expert111_evidence", "expert111_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db,
            "expert111_evidence",
            scope,
            {"pins": PINS, **p.plan.DENY},
            links,
            {k: v for k, v in raw.items() if k not in prior.PINS},
        )
        p.plan.save(db, "expert111_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["timed111.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["timed111.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "arms": tip["eligible_cpu_arms"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": int(tip["next"] != "pause"),
        **p.plan.DENY,
    }
