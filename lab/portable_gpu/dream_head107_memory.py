"""Reconcile the scoped operator study and nominate at most one new intervention."""

from statistics import mean, median

from ironmule._experience_store import encode, sha

from . import dream_head107_check as check
from . import dream_head107_codegen as gen
from . import dream_wave106_memory as prior
from .dream_match import need

p = prior.p
PINS = {
    "claim.json": "da5be4cf9f473e9e4bd8d7f91316a07a15af60eb866fbfc9a4e922499634b305",
    "origin.json": "e28257e8e36fc2cb3e4d39ed22340cb01bcdc564a8f37df666c562e663d158f9",
    "plan.json": "c2b31ca502642c456997d37eab6405e2c00be3a9bac1a6ec2f4d9626d40b6220",
    "gpu.json": "339cc4c8c1cb8a1f44c1cb7a0736ed80a42f1e28a87914a51708e05423eb640d",
    "candidate.cpp": "4fc71b52630516980847ddfa977b178f68604529a271081306c6ac33dd6a08c5",
    "inputs.json": "99a595880ae9f74cf75bc7ac35e77bb554a2f133f43792612aed910e9b060535",
    "check1.json": "31c078cd047b41f956285e2540061d7f08fe8f1b737ec77d50d0e870e2e8aa68",
    "release1.json": "9528627da6217a920dc75964b60a55bb68ae2c3157047ed6bcd95e8666cc4706",
    "protocol.md": "96372b9e85f38c52c9e6eba8dd3468dfe667de2c9be4874926121a27b23a72af",
    "independent.py": "48e8eba9d496169fc0ebd22382a7fe8b32ecfc70dcc17ca3d3de3e0a5a887671",
    "registered-check.py": "0812cb68bcb3adef94f4be910e747a5108be888e33db23e1929bea56815b81a4",
    "stock.json": "6cbe95788a99f84dbc4ebde2ac55b440b7e5c865e510769a90da79fb679ebd36",
    "checked.json": "db034ec600e9baae9cc5d6f6fb129ca1406091e47a8cd73c0a690dd5195aed08",
    "exact.json": "403b095e433d32327d2087e567b8c578e386455511dfb66898ebf049dc949ca6",
    "timed.json": "ddb30b662647220b2f0f7744a7b1f2047db78244f388c5854942aeb4366b028a",
    "comparison.json": "47f42d8d81e96655b129ec87e7dbb1dd36847eef5c45308bdabca16d917bef5b",
    "wide_trace.json": "78f7e11a2d0f87d4ad3c0abd904302667a9b747f3feb0e8066f42233b6ad1e58",
    "wide-lesson.json": "95031652fb562634ed51eafb1cc04caaa3278ed51ebfd40dc9e3ee128b2807d7",
}
PARSE = prior.prior.parent.parse


def read(folder):
    return {
        k: prior.prior.parent.study.parent.study.pinned(folder / k, digest)
        for k, digest in PINS.items()
    }


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound study")
    d = {k[:-5]: PARSE(v) for k, v in files.items() if k.endswith(".json")}
    claim = d["claim"]
    need(
        claim["parent"] == gen.PARENT
        and d["origin"]["prior"] == claim["parent"]
        and claim["predicted_saving"] == 0
        and claim["max_trials"] == 1,
        "changed registration",
    )
    for k, digest in claim["files"].items():
        need(PINS[k] == digest, "changed trial input")
    for k, digest in claim["scope"].items():
        if k == "lab/portable_gpu/dream_head107_check.py":
            # Preserve the measured checker. Revalidate with the hardened
            # checker as well, without ever importing the archived source.
            need(PINS["registered-check.py"] == digest, "changed registered checker")
        else:
            need(
                sha((p.ROOT.parent.parent / k).read_bytes()) == digest,
                "changed implementation",
            )
    need(PINS["wide_trace.json"] == prior.PINS["wide_trace.json"], "changed profile")
    recipe = gen.plan(
        d["wide-lesson"], d["wide_trace"]["records"], set(d["plan"]["isa"])
    )
    need(
        encode(recipe) == encode(d["plan"])
        and gen.emit(recipe) == files["candidate.cpp"]
        and d["check1"]["cpp"]
        == d["release1"]["cpp"]
        == claim["candidate"]
        == PINS["candidate.cpp"]
        and d["check1"]["source"] == d["release1"]["source"]
        and d["check1"]["sanitizer"]
        and not d["release1"]["sanitizer"],
        "incorrect candidate",
    )
    for stage, binary in (
        ("stock", check.STOCK),
        ("checked", d["check1"]["binary"]),
        ("exact", d["release1"]["binary"]),
        ("timed", d["release1"]["binary"]),
    ):
        check.validate(
            d[stage],
            stage,
            d["wide_trace"]["identity"],
            binary,
            d["inputs"],
            None if stage == "stock" else d["stock"],
        )
    need(
        encode(check.assess(d["timed"])) == encode(d["comparison"]),
        "unverified decision",
    )
    return d


def diagnose(d):
    results = d["comparison"]
    groups = {}
    for regime in ("narrow", "wide"):
        obs = [r for r in results["rows"] if (r["width"] < 8) == (regime == "narrow")]
        changes = [v["savings"] for r in obs for v in r["orders"]]
        groups[regime] = {
            "widths": [x["width"] for x in obs],
            "repeated": sum(x["repeated"] for x in obs),
            "worst_fraction": min(changes),
            "median_fraction": median(changes),
            "zero_prediction_mae": mean(abs(x) for x in changes),
            "max_control_gap": max(v["control_gap"] for r in obs for v in r["orders"]),
            "opposite_signs": sum(
                r["orders"][0]["both"] != r["orders"][1]["both"] for r in obs
            ),
            "worst_case_regret_ns": max(v["loss_ns"] for r in obs for v in r["orders"]),
        }
    eligible = results["integration_eligible"]
    widths = sorted(n for k in eligible for n in groups[k]["widths"])
    return {
        "prior": gen.PARENT,
        "source": PINS["timed.json"],
        "candidate": PINS["candidate.cpp"],
        "identity": sha(encode(d["timed"]["identity"])),
        "model": d["timed"]["identity"]["model"],
        "observation": "two_thread_cpu_operator",
        "scope": "isolated_q6_outputs_only",
        "groups": groups,
        "tested_only": widths,
        "block_same_panel": True,
        "max_proposals": 1,
        "allow_untested_widths": False,
        "gpu_effect": None,
        "confirmed_transfer": False,
        "service_gain": None,
        "cause_confirmed": False,
        "next": "test_selected_widths_in_fresh_wave"
        if widths
        else "separate_unpack_and_parallel_partition_costs",
        "checked_values": sum(r["runs"][0][3] for r in d["checked"]["records"]),
        "peak_kib": {
            k: d[k]["rss_kib"] for k in ("stock", "checked", "exact", "timed")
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
        "head107_memory",
        "head107_check",
        "head107_worker",
        "head107_codegen",
        "head107_build",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "wave106_lesson")
        registration = p.plan.record(db, "head107_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == gen.PARENT
            and registration
            and registration["dependencies"] == [parent["id"]]
            and encode(registration["payload"]) == encode(data["claim"])
            and registration["scope"] == data["claim"]["scope"],
            "missing claim",
        )
        tip = registration
        for key in ("head107_evidence", "head107_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale probe")
        links = [registration["id"], parent["id"]]
        eid = p.plan.save(
            db,
            "head107_evidence",
            scope,
            {"pins": PINS, "isolated": True, **p.plan.DENY},
            links,
            blobs,
        )
        p.plan.save(db, "head107_lesson", scope, summary, [eid, *links])
    return summary


def next_probe(store, folder, identity, source):
    need(
        source == PINS["timed.json"]
        and encode(identity) == encode(PARSE(read(folder)["timed.json"])["identity"]),
        "foreign probe",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "widths": tip["tested_only"],
        "avoid": source,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        "max_proposals": 1,
        **p.plan.DENY,
    }
