"""Independently reconstruct the two admissions and the combined binary lineage."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_cold_archive as cold
from . import dream_dense349_memory as ed
from . import dream_joint_cpu as cpu
from . import dream_joint_forecast as prediction
from . import dream_joint_verify as live
from . import dream_sparse_study as first
from .dream_match import need

PLAN = "222a0c8250c075427fd202cb611057713065b0fefc551d953c3456968725b625"
SOURCE = "8f211766dd3f7c5fd7a9f76737f02a9c0c1a2cb4460c1ec5014075d5b71b5914"
RECEIPTS = {
    "checked": "5ea8e388679b0f1bb0c22282ba2eed139a620ca54c0c66e8b9786e2af68228b5",
    "release": "27b11db71f353d3ce59f362df423fc08b455df9fdf7f4e456cacb3436e758bef",
}
MODULE = "lab.portable_gpu.dream_joint_worker"
ROOT = Path(__file__).parent
REFERENCE = (340, 342, 345, 348)
same = cold.same
load = cold.load
unpack = live.unpack


def sequence(timed):
    return cold.sequence(timed, 355, live)


def prior_inputs(raw):
    used = set()
    for version, n in zip((*REFERENCE, 352), (2, 2, 6, 4, 2), strict=True):
        for j in range(n):
            key = f"wave{version}-stock-{j}.z"
            if version != 352:
                need(sha(raw[key]) == ed.PINS[key], "foreign history")
            for panel in unpack(raw[key])["panels"]:
                used.update(v["prompt"] for v in panel["inputs"])
    need(len(used) == 121, "unrecognized prior sample")
    return used


def binary(unit, source, digest):
    return {
        "unit": unit,
        "source": source,
        "binary": digest,
        "objects": cpu.sparse.builder.native.OBJ_HASH,
    }


def builds(raw, plan):
    source = load(raw, "source354")
    need(
        sha(raw["source354.json"]) == SOURCE == plan["source"]
        and source["compiler"] == sha(cpu.PROGRAM.encode())
        and source["parent"] == cpu.sparse.builder.PARENT
        and source["dense"] == cpu.DENSE
        and source["sparse"] == cpu.SPARSE == load(raw, "source350")["unit"]
        and source["route"] == sha(raw["route353.json"]) == plan["route"]
        and source["generator"] == sha(Path(cpu.__file__).read_bytes())
        and source["staged"] == sha(raw["staged354.json"])
        and source["script"] == sha(raw["build354.py"])
        and source["sandbox"] == plan["sandbox"] == sha(raw["record354.py"])
        and raw["record354.py"]
        == raw["record350.py"]
        .replace(b"dream_sparse_cpu", b"dream_joint_cpu")
        .replace(b"dream_sparse_worker", b"dream_joint_worker")
        and not source["adopt"],
        "changed build",
    )
    cost = 0
    last = source["stamp"]
    need(
        last > unpack(raw["monitor352.z"])["wave352-timed-1"]["end"]["end"],
        "premature combination",
    )
    for option, stage in (("checked", "checked"), ("release", "exact")):
        name = "build354-" + option
        need(sha(raw[name + ".json"]) == RECEIPTS[option], "foreign object")
        d = load(raw, name)
        ctrl = d["control"]
        cold.prior.trace.prior._process(
            ctrl,
            name,
            ["-c", cpu.PROGRAM, option],
            raw[name + ".monitor"].decode(),
            b"",
        )
        need(
            d["source"] == SOURCE
            and d["sanitizer"] is (option == "checked")
            and last < d["start"] <= d["end"] - ctrl["elapsed_ns"]
            and d["end"] < plan["stamp"],
            "unverified joint compiler",
        )
        parent = binary("repack.cpp", source["parent"], live.BINARY["parent"])
        matrix = binary(
            "llamafile/sgemm.cpp", source["dense"], live.dense.matrix.BINARY[stage]
        )
        doc = binary("ggml-cpu.c", source["unit"], live.BINARY[stage])
        obj = d["receipt"]
        linked = obj["linked"]
        same(linked[:2], [cold.prior.trace.OBJECT] * 2)
        need(
            len(linked) == 3 and len({*linked, obj["object"]}) == 3,
            "missing sparse or dense object",
        )
        doc.update(parent=parent, matrix=matrix, linked=linked, object=obj["object"])
        same(doc, obj)
        need(
            sha((json.dumps(doc) + "\n").encode()) == ctrl["stdout"],
            "changed compiler output",
        )
        cost += ctrl["elapsed_ns"]
        last = d["end"]
    return cost


def design(raw):
    need(sha(raw["plan355.json"]) == PLAN, "unknown crossover")
    plan = load(raw, "plan355")
    need(
        plan["pre"] == sha(raw["pre355.md"])
        and plan["runner"] == sha(raw["launch355.py"])
        and plan["estimator"] == sha(Path(prediction.__file__).read_bytes())
        and plan["forecast"] == sha(raw["forecast353.json"])
        and plan["worker"] == sha((ROOT / "dream_joint_worker.py").read_bytes()),
        "changed controller",
    )
    for key in ("route343.json", "scores342.json", "programs340.json"):
        need(sha(raw[key]) == ed.PINS[key], "unknown dense source")
    score = first.score(raw)
    same(score.pop("observations"), load(raw, "series352"))
    same(score, load(raw, "attest352"))
    same(prediction.estimate(raw), load(raw, "forecast353"))
    same(plan["sequence"], [v[2] for v in sequence(True)])
    same(
        plan["schedule"],
        [[live.schedule("timed", c, j) for c in range(16)] for j in range(3)],
    )
    same(plan["binaries"], live.BINARY)
    same(plan["cases"], live.CASES)
    same(plan["split"], live.PARTS)
    cost = builds(raw, plan)
    manifest = load(raw, "staged350")
    for sub, num in (("worker", "350"), ("ready", "352")):
        manifest["lab/portable_gpu/dream_sparse_" + sub + ".py"] = load(
            raw, "plan" + num
        )["worker"]
    manifest["lab/portable_gpu/dream_joint_cpu.py"] = load(raw, "source354")[
        "generator"
    ]
    same(manifest, load(raw, "staged354"))
    manifest[MODULE.replace(".", "/") + ".py"] = plan["worker"]
    return sha(encode(manifest)), prior_inputs(raw), cost


def evidence(raw, timed):
    staged, used, cost = design(raw)
    q, result, resource = cold.sessions(
        raw,
        timed,
        revision=355,
        live=live,
        module=MODULE,
        design=PLAN,
        staged=staged,
        envelope=used,
    )
    need(
        q["checked"]["dense_weights"] == load(raw, "scores342")["checked"]["weights"]
        and q["checked"]["sparse_weights"]
        == load(raw, "attest352")["criteria"]["weights"]
        and q["checked"]["input_tokens"] == 3149,
        "foreign matrix or expert",
    )
    return q, result, resource | {"build_ns": cost}
