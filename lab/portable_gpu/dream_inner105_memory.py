"""Verifiable links from the order veto to a distinct preparation experiment."""

from pathlib import Path
from statistics import median

from ironmule import prefill_feedback
from ironmule._experience_store import encode, sha

from . import dream_inner105_ablation as abl
from . import dream_inner105_check as check
from . import dream_inner105_codegen as gen
from . import dream_inner105_plan as study
from .dream_match import need

p = study.p
parse = study.parent.PARSE
PINS = {
    "plan.json": "ae52e7ad02f12f024b0f0c2cb349c56183a8f4682e0daf12ef10764886af6750",
    "graph3.json": "7cd4e3f960d800b14915bd75785ea853cd466081928d7db4984663ad8177e446",
    "profile.json": "e8615b3b9216ccbbe8df51702b8cc6647d241dc9b2ae86b63d34a02b6c0335b5",
    "fixture.json": "391f78afdf6a3cfecca8497485d419d6df8feddc7db75c99e1447c7c694ab22b",
    "protocol.md": "c87ef513cdbca81f90ac81f6681710fa295309a2fc45d024455f3d08ba0fc213",
    "family.md": "23f17f4b9d0d9614eaa5124010f8fb207af977c18ccbb129c6f69ad7ab4259cc",
    "replication.json": "1805d1a27fddda147fa9cf6eec4114c3a256e8b2ace93eedbc10b0bd89a5e6f0",
    "pairs.json": "614be58cd89ba6abcc102c457b9129e19edcf015001b59bcc323fa0d6ceedcb5",
    "potential.json": "a87dc791bf13c5897c843b235fef06fa927d49580b926dcf024dc8a01445a51d",
    "layout.json": "3be8378d98d24057c1fbbb4f47ead5c72b1a63536fb5da6cba255e44ca4aa02e",
    "check1.json": "a7138b00f39c3efc1a52e270f61e12fb14f61ad65e7e9f41d43ab917bbece24c",
    "opt1.json": "ff1013654dbe6e5e5b0bbd9261f9e0e291b959c0935c411307e5358712707cb6",
    "trial.md": "045ca0a5053bf70243f68dde69032862cac48b85792d006ad73d0fdf03e2e774",
    "forecast.json": "dd2580a80a2be91b3529f9138caf6ea478d34869fada83264cab00799c6ee2e8",
    "timed.json": "d53d95e5aceacb17e83b8001a3a7e033a7b9bdc0504c988687445123e5d0cf3c",
    "exact.json": "f3c663eee8d1a21b2051f73cbd04c788965c2813cf150d3442bc80bb95605101",
    "stock.json": "f3c5d2e067562e60df3bab631427056485d4b0975651dd16c2716f3f27e27bd3",
    "checked.json": "0aada31cd36f43ecbb7da4fc7cd5766773b748f0f59996929ff30f248177dd86",
    "independent.py": "5360a8b84fc5aa651c5290f439d62caf45dfc5b7f5ded7f494f262c3ae9b3043",
    "independent.json": "4f7eb76e4a77dad68263661b9090477a33587e2521e593ce761d0a3ac3ba4559",
    "independent_trial.py": "00207d094c2e29c3ea6d8b208b92c682d282bfa5bc3b7d601bd810a1d95449be",
    "independent-trial.json": "09edfb553f45f1a59fa197fc90deeabb55e34f2d0ba8698d4fb1f932ffa2284f",
    "comparison.json": "86456fe30950e4e4212b65477b502c6dcb64f5d8afa7360ce781b80137d3ba04",
    "feedback.json": "fcd39aa90f5efb053f857066aa82e08961603fb0945edae359ab3fccba9c7bb0",
    "guard.json": "581bd74d81701962048cef2ee8b39aeba4d6924e93b9e837631fa531aee7865a",
    "ablation.md": "bbf89c339ee7b3342e2f96996f8ffaf13c5f7eb786e764618b96d34550cbc213",
    "ab2.json": "32cb5eb0423f507ecf8493e55c5c26f1c8985797bff7d5fc9c408d269056cba6",
    "hypothesis.json": "335aee0b11d124221829f4b1fd9b063a6f681c31e7556410e0ab67670338856f",
    "materialized.json": "d046ffeee4fe0ac1855cdcc951a02be6b87c1b607f118f68aec90d0ee7755167",
}
CLAIMS = ("claim", "family", "forecast", "ablation")
RECEIPTS = ("plan", "replication", "forecast", "hypothesis")


def read(folder):
    return {
        k: study.parent.study.pinned(folder / k, digest) for k, digest in PINS.items()
    }


def reconcile(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "unbound study")
    d = {k[:-5]: parse(v) for k, v in blobs.items() if k.endswith(".json")}
    need(
        encode(study.plan(d["fixture"], d["graph3"], blobs["protocol.md"]))
        == encode(d["plan"]),
        "changed profiler",
    )
    for record in ("replication", "forecast", "hypothesis"):
        fixed = d[record]
        for k, v in fixed["scope"].items():
            need(
                sha((p.ROOT.parent.parent / k).read_bytes()) == v,
                "changed implementation",
            )
    a, b = d["profile"], d["pairs"]
    reader = d["fixture"]["identity"]
    need(
        a["identity"] == b["identity"] == reader
        and [r["inputs"] for r in a["records"]] == d["fixture"]["jobs"]
        and encode(gen.base.diagnose(a["records"])) == encode(a["diagnosis"])
        and a["diagnosis"]["dominant"] is None,
        "unexpected shape claim",
    )
    need(
        encode(gen.family.decide(b["records"])) == encode(b["diagnosis"])
        and encode(gen.plan(b["records"], d["layout"]["isa"]))
        == encode(d["layout"])
        == encode(d["forecast"]["layout"]),
        "changed family result",
    )
    need(
        d["check1"]["source"] == d["opt1"]["source"]
        and d["check1"]["sanitizer"]
        and not d["opt1"]["sanitizer"],
        "wrong proof",
    )
    for stage, library in (
        ("stock", gen.base.build.LIBS["ggml-cpu"]),
        ("checked", d["check1"]["binary"]),
        ("exact", d["opt1"]["binary"]),
        ("timed", d["opt1"]["binary"]),
    ):
        check.validate(
            d[stage], stage, reader, library, d["stock"] if stage != "stock" else None
        )
    comparison = check.compare(d["timed"]["records"])
    feedback = prefill_feedback.lesson(
        comparison, d["layout"]["predicted_pair_fraction_saved"]
    )
    need(
        encode(d["comparison"]) == encode(comparison)
        and comparison["veto"]
        and encode(d["feedback"]) == encode(feedback)
        and feedback["next"] == "separate_operand_packing_from_dot_product_cost",
        "wrong rejection",
    )
    probe = d["materialized"]
    need(
        probe["identity"]
        == {**reader, "native": {**reader["native"], "libggml-cpu": d["ab2"]["binary"]}}
        and probe["seed"] == abl.SEED
        and probe["replay_cores"] == [0]
        and encode(abl.assess(probe["rows"])) == encode(probe["assessment"]),
        "wrong ablation",
    )
    return d


def diagnose(d):
    x = d["materialized"]
    verified = sum(
        w["verified"] for r in d["checked"]["records"] for w in r["pair"]["workers"]
    )
    observed = [
        median(r[4] + r[5] for r in x["rows"] if r[3] == mode) for mode in range(3)
    ]
    passed = x["assessment"]["all_net"]
    return {
        "source": PINS["timed.json"],
        "identity": sha(encode(d["fixture"]["identity"])),
        "prior": study.PARENT,
        "generation": "offline_cpu_excerpt",
        "model": d["fixture"]["identity"]["model"],
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "regret_audit": d["feedback"],
        "checked_values": verified,
        "quality": "excerpt_only",
        "failed_single_shape": True,
        "candidate": d["opt1"]["source"],
        "device_effect": None,
        "ablation": {
            "status": "repeated_component_only" if passed else "unresolved",
            "values": x["assessment"]["verified_values"],
            "median_ns": observed,
            "packed_bytes": x["assessment"]["packed_bytes"],
            "source": PINS["materialized.json"],
        },
        "next": "test_hoisted_inputs_on_fresh_cpu_pairs" if passed else "pause",
        "block_original_repeat": True,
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
        "inner105_memory", "inner105_check", "inner105_guard", "inner105_ablation"
    )
    scope["ironmule/prefill_feedback.py"] = sha(
        Path(prefill_feedback.__file__).read_bytes()
    )
    with p.locked(store) as db:
        links = [study.origin(db)]
        for kind, name in zip(CLAIMS, RECEIPTS, strict=True):
            tag = "inner105_" + kind
            need(p.plan.record(db, tag), "no original registration")
            item = data[name]
            links.insert(0, p.plan.save(db, tag, item["scope"], item, [links[0]]))
        tip = links[0]
        for key in ("inner105_evidence", "inner105_lesson"):
            row = p.plan.record(db, key)
            if row:
                tip = row["id"]
        need(list(db.entries())[-1]["id"] == tip, "stale diagnosis")
        evidence = p.plan.save(
            db,
            "inner105_evidence",
            scope,
            {
                "pins": PINS,
                "cpu_only": True,
                "profile_waves": 6,
                "trial_waves": 24,
                "single_thread_replays": 48,
                **p.plan.DENY,
            },
            links,
            blobs,
        )
        p.plan.save(db, "inner105_lesson", scope, summary, [evidence, *links])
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
        "max_proposals": int(proposal["next"] != "pause"),
        **p.plan.DENY,
    }
