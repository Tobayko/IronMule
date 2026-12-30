"""Learn a bounded diagnostic conclusion from the two-worker GGML experiment."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_clock160_memory as prior
from . import dream_ggml161_build as build
from . import dream_ggml162 as trace
from . import dream_ggml163 as study
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "1d149f494a81089be184277627d2a518b657a040dcb106a8e9809375e8c68e7b"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k] for k in ("calibration160.json", "hook160.json", "worker160.json")
}
PINS = {
    "pre161.md": "191679c0a9da9367e224c2b9f978103a62e44a57dde0f7af3a5df85d260312c2",
    "pre163.md": "c864d91bd279c24a13e944ab9705542607ef86ad401df0e86a567c9ee4d4ca95",
    "backlog161.md": "9b8e0deeaaf8cfb853e0506375120d86ab54160ca2c9c6b27b424fa2650de1ed",
    "lesson160.json": "da9843a0130554eec37527f676f1f9a099cc4aef00e8a5d9eff8361416d61290",
    "packet111.json": "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92",
    "includes161.json": "fd23a9620702aebb626466b1f70c8431d9d454c2de716ef80aa7e2247a588a92",
    "build161.json": "3d879367d746f61c3c68e3ba706e81996c5723d33a8feb916a6c5792d89f8d3a",
    "receipts161.json": "e32af042bc042a5d89090965fe1959b5ee0edb55368250cef025a2ce5160c486",
    "transport-log.md": "e6bf5810c0945d750c69a5ad2b93611d72e4876da632627a1f7504c83b051270",
    "profile-started.json": "f94edce2125f6e6b407f60a7d2fd36f342d84dc5b113eb7e7ade32e5d588be95",
    "stock.txt": "677148070f0287e2f15f16e7aff9e1ab3a1f54340bb76f873c1c55b12e14e392",
    "old.txt": "ea062bdcad3490c710b32869bf6a6552a27ae417642152334ab68034e85c47f7",
    "check.txt": "00ebb7d502fca642397b7860a66999cfd1abe8d7bddc683ce3533d02bad8e287",
    "fresh.txt": "c2871311097b8100664974eda56953a7669a5c306760cbe5675ae34bd8fb9acc",
    "validation.txt": "998ddcdd506272bc5a375d03ffc0f4fe24978d89dfb1c969a3ddf6856d261207",
    "ablation.txt": "6cdae2f1c96a45c8b49d9995e0bf79aed8b479091f3556d92934a550b3ba0eab",
    "study163.json": "94d6546447b646c910735ae5eea3c81e98c839798cac923696ac0cf6c0799d44",
}
OTHER = {
    "lab/portable_gpu/dream_ggml161.cpp": "d8f85482f7555b96b0ff6ae3eeb7ee0fbf7982db787687aa90cf494abfe3a95f",
    "lab/portable_gpu/dream_ggml161.hpp": "5810103088f3af317d976cbf8655d67fa2cd0551e1c7c35848ada9c5fb71caac",
    "tests/engine/test_dream_ggml161.py": "7f46c4555bd422036898fcefe6b00f1e63d9feea2c0e109b438d042e271b0065",
    "lab/portable_gpu/dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def refusals(data):
    """Attack the structural checks separately from the outer digest."""
    trace.parse(data, "ablation")
    lines = data.splitlines(keepends=True)
    # First measured stripe graph, including both worker blocks.
    g = 34
    i, j = g + 1, g + 9

    def patch(index, column, value):
        cols = lines[index].split()
        cols[column] = str(value).encode()
        return b" ".join(cols) + b"\n"

    edits = {
        "crossed": {i: lines[j], j: lines[i]},
        "duplicate": {j: lines[i]},
        "missing": {i: b""},
        "stale": {i: lines[i - 17]},
        "late": {i: lines[i + 17]},
        "ticket": {i: patch(i, 7, 0)},
        "worker": {i: patch(i, 12, 0)},
        "quant": {i: patch(i, 14, 110)},
        "tail": {i + 6: patch(i + 6, -1, 1)},
        "order": {g: patch(g, 5, 2)},
        "start": {i: patch(i, 5, 0)},
        "cross_lane_cpu": {i: patch(i, 17, 0)},
        "unexpected_delay": {i: patch(i, -1, 1)},
        "extra": {len(lines) - 1: lines[-1] + lines[-1]},
    }
    for name, edits_ in edits.items():
        bad = b"".join(edits_.get(k, line) for k, line in enumerate(lines))
        need(bad != data, "ineffective fault")
        try:
            trace.parse(bad, "ablation")
        except ValueError:
            continue
        raise ValueError("unrejected fault " + name)
    return sorted(edits)


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson160")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY)
        and all(
            parse("calibration160")[k] == v
            for k, v in parent["model_free_controls"].items()
        )
        and parse("worker160")["next"] == "pause",
        "missing veto",
    )
    setup = parse("build161")
    need(
        setup["previous"] == build.OBJECTS["old"]
        and {k.split("/")[-1]: v for k, v in setup["source"].items()} == build.SOURCES
        and parse("includes161")["files"] == build.hook.INCLUDES
        and all(
            sha(Path(__file__).with_name(k).read_bytes()) == v
            for k, v in build.LOCAL.items()
        ),
        "unbound headers or repack",
    )
    objects = {k: v for k, v in build.OBJECTS.items() if k != "old"}
    objects.update({"exe-" + k: v for k, v in build.IMAGES.items()})
    need(
        {k: v["digest"] for k, v in setup["objects"].items()} == objects
        and all(min(v["ns"], v["bytes"]) > 0 for v in setup["objects"].values()),
        "changed build",
    )
    logs = parse("receipts161")
    need(
        set(logs) == set(build.MENU)
        and parse("profile-started")
        == {"menu": trace.schedule("profile"), "program": build.IMAGES["hook-profile"]}
        and "profile" not in build.MENU,
        "failed panel was reused",
    )
    counts = {}
    for name, bundle in logs.items():
        stage = bundle["record"]
        begin = bundle["begin"]
        data = raw[name + ".txt"]
        family = "fresh" if name in ("fresh", "validation", "ablation") else "stock"
        need(
            build.admit(begin["program"], begin["menu"].encode(), name in build.REFS)
            == name
            and stage["start"] == sha(encode(begin) + b"\n")
            and stage["binary"] == begin["program"]
            and stage["references"] == build.REFS[family]
            and stage["digest"] == sha(data)
            and stage["ns"] > 0,
            "invalid receipt",
        )
        if family == "fresh":
            need(
                bundle["transport"]
                == {
                    "stdout": sha(data),
                    "stderr": sha(b"repack: repack tensor  with q4_K_8x8\n"),
                    "children": [0],
                },
                "unverified isolation",
            )
        rows = trace.parse(data, name)
        counts[name] = len(rows)
    report = study.audit(raw["ablation.txt"])
    need(encode(report) + b"\n" == raw["study163.json"], "changed analysis")
    return parent, counts, report, refusals(raw["ablation.txt"])


def diagnose(reports):
    _parent, counts, report, rejected = reports
    decision = report["decision"]
    cases = [row for row in report["rows"] if 1 <= row["trial"] <= 6]
    need(len(cases) == 18, "unexpected comparisons")
    primary = report["primary"]
    loses = [
        [c["seed"], c["order"]]
        for c in primary
        if not c["metrics"]["prepare"]["passes"]
    ]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["ablation.txt"],
        "level": "isolated_real_cpu_backend_synthetic_tensors",
        "scope": {
            "workers": 2,
            "k": 2048,
            "m": 512,
            "experts": 256,
            "used": 8,
            "type": "Q4_K",
            "objects": build.hook.native.OBJ_HASH,
            "widths": [n for _, n in trace.FRESH],
        },
        "hypothesis": "striping_reduces_preparation_and_lane1_barrier_in_every_order",
        "observation": decision,
        "preparation_misses": loses,
        "forecast_error_count": len(loses),
        "rows": counts,
        "metric_deltas": [
            {
                "ticket": c["tickets"][1],
                "metrics": {k: x["delta"] for k, x in c["metrics"].items()},
            }
            for c in primary
        ],
        "partition_ns": {
            k: sum(r[k] for r in cases)
            for k in ("prepare", "sync", "evaluate", "post", "other", "wall")
        },
        "cpu_overlap_min_fraction": min(r["overlap"][0] / r["wall"] for r in cases)
        if all(r["clock_feasible"] for r in cases)
        else None,
        "pulse_controls": report["calibration"],
        "integrity_refusals": rejected,
        "technical_failure": "excluded_profile_incomplete_transport_evidence",
        "unresolved": [
            "historical_drift",
            "cpu_rate_variation",
            "model_transfer",
            "gpu_effect",
            "http_effect",
        ],
        "training_labels": 0,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": decision["direction"],
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "clock160_memory",
        "ggml161",
        "ggml161_build",
        "ggml162",
        "ggml163",
        "ggml164_memory",
        "worker160",
        "charge117",
        "native_cpu",
        "expert111_build",
        "expert111_codegen",
        "expert110_profile",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "clock160_lesson")
        proof = p.plan.record(db, "clock160_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("ggml164_evidence", "ggml164_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "ggml164_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "ggml164_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["ablation.txt"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
