"""Verified post-mortem of the narrow output path, strictly separate from serving."""

from pathlib import Path

from ironmule import operator_transfer as ml
from ironmule._experience_store import encode, sha

from . import dream_head108_check as check
from . import dream_head108_diagnosis as audit
from . import dream_head108_plan as plan
from .dream_match import need

prior = plan.prior
p = prior.p
PINS = {
    **prior.PINS,
    "lesson.json": "b7e2fb13c4889a0b70fc8c3a32d97a51e24230022037c20056c24b8ae24b7bea",
    "claim108.json": "7b4bb4e6961aa9e33c088ff8e1577f01097dd2cdb0634403f9c0725e9425d576",
    "inputs108.json": "eb533a1180ced0d83c3a8147d3a319d5e4431f232332d512999510ae49b9988d",
    "integration.md": "a5dd903a9dbee258814ba7bf07f26b5fd775c90fc3d92d3cf41fe041bab1aad4",
    "independent108.py": "f922762fa6a29f70271e6955dff5809361a2bc346b97ee63fd8c7af7d5bc3948",
    "calibration.json": "6093da60981bbefb61e1e0c4bd4f0754d4a83cf76c12f27e6bc9480e0a293c42",
    "stock108.json": "ef6b6ee679ea808dd5e43a49ba40b73e2c1d8482069324db00934c3e9c32369d",
    "checked108.json": "bfc5ee2cc3775c28161c5a245d81e200e350436b3e7356e0e13cfe3321f4b0bd",
    "exact108.json": "38e7bae0e05604973ddfdf4323d4a6ba4c23cf1f57ee7ad8abec0dc307a01724",
    "timed108.json": "24a021a95ff55e3b83fdca8f82fed6e554fcce09e4d5449f3cd946af3674d28c",
    "comparison108.json": "3bcf52c5b768013f1938fd16ddb7e197668871ec687485c125bfd34cda25ea7e",
    "feedback108.json": "b334ada81a8d0be7c408807a97c0a183a8235c7ad0d3d6efca6c10413b950e15",
    "attribution.json": "b09dd7e6fda0a3aab37f6fa4517ea6efe0dafc2834cb66db11882b3bedc192af",
}


def read(folder):
    return {
        k: prior.prior.prior.parent.study.parent.study.pinned(folder / k, digest)
        for k, digest in PINS.items()
    }


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound integration")
    d = prior.reconcile({k: files[k] for k in prior.PINS})
    d.update(
        {
            k[:-5]: prior.PARSE(v)
            for k, v in files.items()
            if k.endswith(".json") and k not in prior.PINS
        }
    )
    claim = d["claim108"]
    need(
        encode(prior.diagnose(d)) == encode(d["lesson"])
        and encode(claim["forecast"]) == encode(plan.predict(d))
        and claim["max_trials"] == 1,
        "changed projection claim",
    )
    for k, digest in claim["files"].items():
        need(PINS[k] == digest, "changed trial input")
    for k, digest in claim["scope"].items():
        need(
            sha((p.ROOT.parent.parent / k).read_bytes()) == digest,
            "changed integration",
        )
    need(
        d["calibration"]["code"] == sha(Path(ml.__file__).read_bytes())
        and d["calibration"]["inputs"] == PINS["comparison.json"],
        "changed auxiliary model",
    )
    inputs = d["inputs108"]
    old = {x["prompt"] for row in d["inputs"] for x in row}
    old.update(
        x["prompt"] for row in d["wide_trace"]["records"] for x in row["prompts"]
    )
    need(
        not old.intersection(x["prompt"] for row in inputs for x in row),
        "duplicated input",
    )
    for stage, binary in (
        ("stock", check.STOCK),
        ("checked", d["check1"]["binary"]),
        ("exact", d["release1"]["binary"]),
        ("timed", d["release1"]["binary"]),
    ):
        check.validate(
            d[stage + "108"],
            stage,
            d["wide_trace"]["identity"],
            binary,
            inputs,
            None if stage == "stock" else d["stock108"],
        )
    result = audit.diagnose(d)
    need(
        encode(result["pair_audit"]) == encode(d["feedback108"])
        and encode(result) == encode(d["attribution"]),
        "changed integration audit",
    )
    return d


def diagnose(d):
    study = d["attribution"]
    cases = study["cases"]
    passes = [x["case"] for x in cases if x["all_clocks"]]
    repeated = sum(x["sum_projections"] for x in cases)
    if len(passes) == len(cases):
        step = "require_unseen_hardware_and_full_depth"
    elif repeated:
        step = "separate_prefill_expert_work_from_head_costs"
    else:
        step = "isolate_execution_order_and_partition_risk"
    return {
        "prior": plan.PARENT,
        "source": PINS["timed108.json"],
        "candidate": PINS["candidate.cpp"],
        "identity": sha(encode(d["timed108"]["identity"])),
        "model": d["timed108"]["identity"]["model"],
        "scope": "two_worker_four_block_narrow_outputs",
        "projection_clock_cases": repeated,
        "passes_isolated_clocks": passes,
        "pair_clock_cases": sum(x["pair"] for x in cases),
        "wave_clock_cases": sum(x["wave"] for x in cases),
        "risk": study["operator_audit"],
        "measurement_qualified": False,
        "pair_prediction_beat_zero": study["pair_audit"]["forecast_better_than_zero"],
        "mixed_prediction_beat_zero": study["mixed_wave_mae"]
        < study["zero_mixed_wave_mae"],
        "next": step,
        "max_proposals": 1,
        "retire_original_trial": True,
        "service_gain": None,
        "cause_confirmed": False,
        "gpu_effect": None,
        "checked_values": sum(
            c[3][3] for row in d["checked108"]["records"] for c in row["calls"] if c[3]
        ),
        "peak_kib": {
            k: d[k + "108"]["rss_kib"] for k in ("stock", "checked", "exact", "timed")
        },
        "usd": 0,
        "advisory_only": True,
        **p.plan.DENY,
    }


def remember(store, folder):
    blobs = read(folder)
    data = reconcile(blobs)
    summary = diagnose(data)
    scope = p.scope(
        "head108_memory",
        "head108_check",
        "head108_diagnosis",
        "head108_worker",
        "head108_plan",
        "head107_memory",
    )
    scope["ironmule/operator_transfer.py"] = sha(Path(ml.__file__).read_bytes())
    with p.locked(store) as db:
        parent = p.plan.record(db, "head107_lesson")
        registration = p.plan.record(db, "head108_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == plan.PARENT
            and registration
            and registration["dependencies"] == [parent["id"]]
            and encode(registration["payload"]) == encode(data["claim108"])
            and registration["scope"] == data["claim108"]["scope"],
            "missing registration",
        )
        tip = registration
        for key in ("head108_evidence", "head108_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [registration["id"], parent["id"]]
        eid = p.plan.save(
            db,
            "head108_evidence",
            scope,
            {"pins": PINS, "trial_waves": 36, **p.plan.DENY},
            links,
            {k: v for k, v in blobs.items() if k not in prior.PINS},
        )
        p.plan.save(db, "head108_lesson", scope, summary, [eid, *links])
    return summary


def next_probe(store, folder, identity, source):
    need(
        source == PINS["timed108.json"]
        and encode(identity)
        == encode(prior.PARSE(read(folder)["timed108.json"])["identity"]),
        "foreign integration",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "avoid": source,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        "max_proposals": 1,
        **p.plan.DENY,
    }
