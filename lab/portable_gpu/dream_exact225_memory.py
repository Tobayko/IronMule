"""Retain the arithmetic repair, including the scope of its bit comparisons."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_exact222 as synth
from . import dream_exact223 as fixture
from . import dream_exact224 as judge
from . import dream_exact224_support as support
from . import dream_exact224_terms as terms
from . import dream_round221_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "e9e823ecf0e7b99c5152ac967c7d5458d56745cfaa163909fe5442e94f16df0b"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in ("numeric221.json", "ranks201.bin", "source201.json", "reference.json")
}
PINS = {
    "lesson221.json": "3f2cd42a7abaa8d01c977756f22b70d4d1f38e491ac6217ff6ee2decd36b6ce3",
    "pre222.md": "1a3bf66313d61935c01a08d54e0301a4f3e91f4e16ac55cda48b5d048a86e3cd",
    "synthesis222.json": "af751bb3583cc39ac940ed946a55bc336a5746789487402cf825be70e45c9355",
    "repair.cpp": "d629e3095f3a2131bfdf7c6e4601e97ca7252f1f3900089c61a165d710b61e7c",
    "bench_worker.py": "721cf6c9e458ecc5c15007add94f7fee4740b1fcd24be9d76a1e22febe2d37a9",
    "bench_build.py": "d67d1bfe921e6e198aa2a33e2767a882e01de72250a0db36cd516d9015828723",
    "kernel.s": "049f9a7ce296435cb20b896373889ec6a9df488f03ec2493b57ed85716e7e868",
    "preflight.sha256": "6b62ea38927b9c10f8eee18ad830891ecbe09e4a957bfe49c6bb65df70af7deb",
    "preflight-cc.txt": "06c47765f21a72013517f20e73884871fd37138dfc3809adb5e19eac327879e5",
    "cc-monitor.txt": "3b9a92048fa5624678313fb2a8579c9ffd4560928414bda8c7635438ad10b27a",
    "as-monitor.txt": "3fd4aee71a806b2738a769c941264bb8e16da8b86b2931ea21d0e1565e428b96",
    "link-monitor.txt": "3eeb7baea46883d813a75ef7ee95bf1052a94dcf657787e18374823554703d60",
    "object.json": "80a73373731eee20ca2d2d61d64f8da633c61ebfe79640ccfa36533f0c8060a5",
    "image.json": "0660a1387af8c3eab0b936e518611db1339956dbe0bd45ac0609bde0f747816b",
    "freeze.json": "e46406849b63b70bd06a23b371f695b5f13c042214bf9801fa451e94ec57d5e7",
    "start.json": "982f846235cd6e8ba6520eccb050c8cd04cfeaf60a55c65d549cc568f4a30655",
    "actual.txt": "a771db92c302e182d38aa539e69c7b87acea5b5f6b9b163cf88c5c655598c77c",
    "receipt.json": "bed1a5c5ab8c901714642b7a5f97947da4d3ba9ad747d8f655c6c28cdde1fc9e",
    "end.json": "73a0cfae78043a1fa991f5db411881709036ec914733d88175b86af609443af0",
    "equality224.json": "6083cb4b0f2d45a6472e1f7af406e66d3dc380bd7a93e1fb5d29dedc29cd1572",
    "post224.md": "ca7b4ce78c9dd3d4dc3352a602d48361f9b27888c65cf027e780e2154135b6c4",
    "terms224.json": "e8fbb55e2755a367ebf3f2b215f1802e0060516bd7de32f23d24865d200db16c",
    "support224.json": "94a91e26275a559049c07d3c8dfb02dbee810a9328762ef15028767461a27a39",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_exact222.cpp": "7e3002e7fc233032e6230f943f829d939482742e8ce99f187afdd3ff37b4aba5",
    "tests/engine/test_dream_exact222.py": "4c8ab572b9ea653d0e0c880b9af29a9625bc6217bd1783f951d5018465405fd0",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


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

    parent = parse("lesson221")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["numeric221.json"]
        and parent["max_proposals"] == 0,
        "stale diagnosis",
    )
    old = parse("numeric221")
    src, report = synth.generate(old)
    need(
        src == raw["repair.cpp"]
        and digest(report) == PINS["synthesis222.json"]
        and len(report["eliminated"]) == 63,
        "different synthesis",
    )
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_exact222.cpp",
        "dream_exact222.py",
        "dream_exact223.py",
        "dream_exact224.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"] == parent["cpu_libraries"]
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["source"] == PINS["repair.cpp"]
        and frozen["design"] == PINS["pre222.md"]
        and frozen["report"] == PINS["synthesis222.json"],
        "different numerical build",
    )
    assembly = raw["kernel.s"]
    need(
        obj["assembly"]["digest"]
        == PINS["kernel.s"]
        == raw["preflight.sha256"].decode().strip()
        and obj["assembly"]["bytes"] == len(assembly)
        and 0 < obj["assembly"]["ns"] < obj["ns"]
        and image["ns"] > 0
        and frozen["assembly"]
        == {k: assembly.count(k.encode()) for k in ("vpmaddubsw", "vphaddd", "vfmadd")}
        and min(frozen["assembly"].values()) > 0,
        "assembly drift",
    )
    for k in ("preflight-cc", "cc-monitor", "as-monitor", "link-monitor"):
        prior.supervisor.validate(raw[k + ".txt"], 0, [])
    start, run, end = map(parse, ("start", "receipt", "end"))
    prior.supervisor.validate(run["monitor"].encode(), run["exit"], run["orphans"])
    items = fixture.cases(frozen["image"])
    data = fixture.schedule(items)
    need(
        start
        == {
            "freeze": PINS["freeze.json"],
            "menu": sha(data),
            "bytes": len(data),
            "cases": [x.header(i) for i, x in enumerate(items)],
        }
        and end["receipt"] == PINS["receipt.json"]
        and end["process_ns"] > 0
        and run["start"] == PINS["start.json"]
        and run["stderr"] == sha(b"")
        and run["stdout"] == PINS["actual.txt"],
        "broken evidence chain",
    )
    result = judge.audit(raw["actual.txt"], items, old)
    detail = terms.explain(raw["actual.txt"], items, old, result["records"])
    need(
        digest(result) == PINS["equality224.json"]
        and digest(detail) == PINS["terms224.json"],
        "different arithmetic",
    )
    ablation = support.contribution(report, old)
    need(
        digest(ablation) == PINS["support224.json"] and not ablation["drop_checks"],
        "different constraint coverage",
    )
    return parent, result, detail, report, frozen, start, end, ablation


def diagnose(reports):
    parent, result, detail, report, frozen, start, end, ablation = reports
    need(
        result["all"]["positions"] == 5872
        and result["held"]["cases"] == 20
        and result["held"]["legacy_positions"] == 608
        and not result["all"]["disagreements"]
        and result["held"]["legacy_disagreements"] == 321
        and not result["qualifies"]
        and not result["device_run"]
        and result["service_labels"] == 0
        and detail["all"]["old_unexplained"]
        == detail["all"]["repair_unexplained"]
        == 0,
        "unexpected diagnostic result",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["equality224.json"],
        "level": "isolated_x86_cpu_ggml_numerical_intervention",
        "hypothesis": "preserving_integer_reduction_and_fma_order_recovers_single_row_bits",
        "observation": "bit_match_on_all_constructed_inputs_only",
        "rules": report["rules"],
        "arithmetic_constraints": {
            k: ablation[k]
            for k in (
                "eliminated_alone",
                "remaining_without",
                "minimal_sets",
                "drop_checks",
                "search_superiority",
            )
        },
        "source": report["unit"],
        "image": frozen["image"],
        "cpu_libraries": frozen["library"],
        "input_bytes": start["bytes"],
        "worker_process_ns": end["process_ns"],
        "comparisons": {
            k: result[k] for k in ("regression", "directed", "held", "held_orders")
        },
        "retrospective_simulation": detail["held"],
        "model_answers": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_serving_speed_or_token_identity_from_isolated_arithmetic",
        ],
        "unresolved": parent["unresolved"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "check_independent_quantized_layout_and_scatter_coverage_without_performance_search",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "exact225_memory",
        "round221_memory",
        "exact222",
        "exact223",
        "exact224",
        "exact224_terms",
        "exact224_support",
        "round221",
        "drift220_memory",
        "drift217",
        "drift218",
        "drift219",
        "worker160",
        "stream172_memory",
        "origin212_memory",
        "packet213",
        "packet213_build",
        "packet214",
        "packet214_worker",
        "packet215",
        "packet216_memory",
        "stream169",
        "stream170",
        "stream171",
        "ggml161_build",
        "ggml162",
        "support201",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "round221_lesson")
        proof = p.plan.record(db, "round221_evidence")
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
        for key in ("exact225_evidence", "exact225_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "exact225_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "exact225_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["equality224.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
