"""Reconcile compiler stages, immutable inputs and local arithmetic probes.

No compiler, host executable, driver or model is loaded on replay. A
report can authenticate the study bytes against independent pins. It
cannot demonstrate physical execution on a target GPU.
"""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_matrix420_receipts as prior
from . import dream_warp433_build as pipeline
from . import dream_warp434 as cpu
from .dream_match import need

gen = pipeline.gen
planner = gen.planner
get = prior.get
same = prior.same
index = prior.index
digest = prior.digest
unpack = prior.plain
SUPPORT = (
    "ironmule/warp_exchange.py",
    "lab/portable_gpu/dream_warp432.py",
    "lab/portable_gpu/dream_warp433.py",
    "lab/portable_gpu/dream_warp433_build.py",
    "lab/portable_gpu/dream_warp434.py",
    "lab/portable_gpu/dream_matrix415.cpp",
    "lab/portable_gpu/dream_inner105_sandbox.py",
    "lab/portable_gpu/dream_reap115.py",
)
AUDIT = (
    "forge433.py",
    "host434.py",
    "disasm433.py",
    "direct251.py",
    "launch254.txt",
    "protocol432.md",
    "policy432.json",
    "counters435.md",
    "catalog432.json",
    "steps433.json",
    "expected414.json",
)
ANCHORS = (
    "attest271.json",
    "attest281.json",
    "attest296.json",
    "attest421.json",
    "begin418.json",
    "entry-packed.z",
    "entry-wide.z",
    "images280.json",
    "images294.json",
    "inventory230.json",
    "lesson291.json",
    "machine416.json",
    "mmq-load-tiles.cuh",
    "policy292.json",
    "policy410.json",
    "policy417.json",
    "pre292.md",
    "protocol410.md",
    "protocol417.md",
    "sass-packed.z",
    "sass-wide.z",
    "stock293.z",
    "begin419b.json",
    *pipeline.MATERIAL,
)
PINS = {k: (planner.parent.INPUTS | planner.parent.PINS)[k] for k in ANCHORS}


class Provenance(prior.Processes):
    def __init__(self, raw):
        self.monitors = get(raw, "monitors435")
        self.elapsed = {}
        self.workers = set()
        jobs = get(raw, "jobs435")
        keys = {
            f"{word}-{arm}{tail}.json"
            for arm in planner.ARMS
            for word, tail in (("spent", "a"), ("built", "a"), ("window", ""))
        }
        keys.update(("spent434.json", "built434.json"))
        keys.update("answer434-" + arm + ".json" for arm in cpu.ARMS)
        need(
            type(jobs) is dict and set(jobs) == keys and not keys & raw.keys(),
            "missing or shadowed build",
        )
        self.raw = raw | {k: encode(v) + b"\n" for k, v in jobs.items()}
        self.last = 0

    def window(self, d, elapsed):
        start, end = d["start"], d["end"]
        need(
            index(start)
            and index(end)
            and index(elapsed)
            and self.last < start
            and 0 < elapsed <= end - start,
            "unaccounted process window",
        )
        self.last = end

    def finish(self):
        need(
            set(self.elapsed) == set(self.monitors)
            and len(self.workers) == len(self.elapsed) == 105,
            "unmatched processes",
        )
        return {
            "workers": len(self.elapsed),
            "summed_worker_ns": sum(self.elapsed.values()),
        }


def frozen(raw):
    need(
        sha(raw["counters435.md"])
        == "88f8d2669aa7e47ae94c8dfe0fbd5ab8e7e7fd75b3828330c11e249ad28bb059",
        "changed counting protocol",
    )
    need(all(sha(raw[k]) == pin for k, pin in PINS.items()), "changed archived control")
    design = planner.plan(raw)
    same(get(raw, "policy432"), design)
    plan = get(raw, "begin433")
    vault = get(raw, "locked433")
    steps = pipeline.arguments(raw)
    same(steps, get(raw, "steps433"))
    original = get(raw, "catalog432")
    pipeline.verify(original, raw)
    baseline = unpack(raw["stock293.z"])
    need(sha(baseline) == plan["stock"], "wrong ggml header")
    units = {}
    for arm in planner.ARMS:
        header = sha(gen.generate(baseline, raw, design, arm))
        units[arm] = {
            "sources": sha(encode(original | {pipeline.HEADER: header})),
            "header": header,
            "recipe": sha(encode(steps)),
        }
    same(
        plan,
        pipeline.contract(raw)
        | {
            "study": design["protocol"],
            "policy": sha(raw["policy432.json"]),
            "sources": units,
        },
    )
    need(
        len(
            {v["header"] for v in units.values()}
            | {x["source"] for x in design["parents"].values()}
        )
        == 12,
        "duplicate kernel",
    )
    root = Path(__file__).parents[2]
    pins = {k: sha((root / k).read_bytes()) for k in SUPPORT} | {
        k: sha(raw[k]) for k in AUDIT
    }
    same(
        vault,
        {
            "plan": sha(encode(plan)),
            "order": list(planner.ARMS),
            "sources": pins,
            "predecessor": sha(encode(get(raw, "lesson431"))),
            "t": vault["t"],
        },
    )
    need(index(vault["t"]), "missing freeze")
    return plan, design, steps, vault["t"]


def _invoke(raw, args):
    return [
        "/usr/bin/python3",
        "-I",
        "-B",
        "-c",
        raw["launch254.txt"].decode(),
        json.dumps(args),
    ]


def native(jobs, plan, steps):
    raw = jobs.raw
    submitted = sha(raw["begin433.json"])
    script = get(raw, "images294")
    abi = get(raw, "signatures435")
    need(sorted(abi) == sorted(planner.ARMS), "different entry inventory")
    table = {}
    parts = {}
    for arm in planner.ARMS:
        tag = arm + "a"
        state = get(raw, "built-" + tag)
        same(get(raw, "spent-" + tag), {"arm": arm, "begin": submitted})
        same(
            [state["arm"], state["begin"], state["device_execution"]],
            [arm, submitted, False],
        )
        frame = get(raw, "window-" + arm)
        need(
            frame["stamp"] == sha(raw["built-" + tag + ".json"]),
            "different build receipt",
        )
        elapsed = sum(
            jobs.accept(job, tag + str(i), _invoke(raw, step))
            for i, (job, step) in enumerate(zip(state["stages"], steps, strict=True))
        )
        jobs.window(frame, elapsed)
        stamp = get(raw, "asm-" + arm)
        image = stamp["image"]
        info = abi[arm]
        need(
            all(digest(state[k]) for k in ("archive", "ptx", "object", "cubin"))
            and image["image"] == state["cubin"]
            and image["unchanged"] == 128
            and image["section"] == gen.symbol(arm) == ".text." + info["name"]
            and info["extent"] == 60
            and info["parameters"] == 9
            and digest(info["info"])
            and all(info[k] == image[k] for k in ("registers", "image", "code"))
            and index(state["bytes"])
            and state["bytes"] >= image["bytes"] > 0,
            "foreign object or missing symbols",
        )
        entry = unpack(raw["entry-" + arm + ".z"])
        need(
            sha(entry) == image["entry"]
            and entry.startswith(b".entry " + info["name"].encode() + b"("),
            "wrong specialization",
        )
        prior.cross.launch(entry, 1)
        parts[arm] = {k: state[k] for k in ("cubin", "object", "ptx")}
        table[arm] = {
            "header": plan["sources"][arm]["header"],
            "cubin": state["cubin"],
            "cubin_bytes": state["bytes"],
            "object": state["object"],
            "code": image["code"],
            "compiler_ns": elapsed,
        }
    for arm in planner.ARMS:
        stamp = get(raw, "asm-" + arm)
        need(
            stamp["tool"] == script["kit"]
            and stamp["argv"] == script["argv"]
            and stamp["blocked"] is True
            and stamp["end"] - stamp["start"] == stamp["elapsed_ns"],
            "different disassembler or clock",
        )
        text = unpack(raw["sass-" + arm + ".z"])
        elapsed = jobs.accept(
            stamp["step"],
            "dis" + arm,
            _invoke(raw, ["/kit/nvdisasm", *stamp["argv"]]),
            sha(text),
        )
        jobs.window(stamp, elapsed)
        prior.cross.review.m.parse(text, stamp["image"])
        table[arm]["disassembler_ns"] = elapsed
    private = get(raw, "native435")
    need(
        private["private"] is True
        and private["execute"] is False
        and digest(private["archive"])
        and index(private["size"]),
        "invalid private backup",
    )
    for row, (key, arm) in zip(
        private["parts"],
        [(x, k) for x in ("object", "ptx", "cubin") for k in planner.ARMS],
        strict=True,
    ):
        same(row, [arm, key, row[2], parts[arm][key]])
        need(
            index(row[2]) and (key != "cubin" or row[2] == table[arm]["cubin_bytes"]),
            "unexpected member",
        )
    need(
        len({v["cubin"] for v in table.values()})
        == len({v["code"] for v in table.values()})
        == 10,
        "collapsed physical programs",
    )
    return table


def numeric(jobs, plan, design):
    raw = jobs.raw
    source = Path(__file__).with_name("dream_matrix415.cpp").read_bytes()
    names = list(cpu.ARMS)
    headers = {k: m["source"] for k, m in design["parents"].items()} | {
        arm: v["header"] for arm, v in plan["sources"].items()
    }
    cpp, header = cpu.program(source, raw, design, headers)
    oracle = get(raw, "expected414")
    args = get(raw, "begin419b")["args"]
    need(
        len(args) == 4
        and "-Werror" in args[0]
        and "-fsanitize=undefined,bounds" in args[0]
        and "-ffp-contract=off" in args[0]
        and oracle["count"] == 96
        and oracle["from_cpu"] == 72
        and oracle["output_bytes"] == 886784 * 4,
        "different numerical controls",
    )
    desc = get(raw, "begin434")
    build = get(raw, "built434")
    same(
        desc,
        {
            "args": args,
            "sources": headers,
            "program": sha(cpp),
            "header": sha(header),
            "order": names,
            "oracle": sha(raw["expected414.json"]),
            "supervisor": sha(raw["direct251.py"]),
            "runner": sha(raw["host434.py"]),
            "lowering": sha(Path(cpu.__file__).read_bytes()),
            "simulation": True,
        },
    )
    same(desc, {k: build[k] for k in desc})
    same(
        get(raw, "spent434"),
        {
            "image": build["binary"],
            "menu": oracle["vectors"],
            "expected": oracle["expect"],
            "order": names,
        },
    )
    assembly = prior._bound(raw["assembly434.z"])
    need(
        unpack(raw["cpp434.z"]) == cpp
        and unpack(raw["header434.z"]) == header
        and digest(build["binary"])
        and digest(build["objects"])
        and b"__ubsan_handle" in assembly
        and b"read_im_header293_wide" in assembly
        and all(b"Matrix_" + k.encode() + b"E" in assembly for k in names),
        "different lowered programs",
    )
    compiled = sum(
        jobs.accept(stage, "lanes" + str(i), step)
        for i, (stage, step) in enumerate(zip(build["stages"], args[:3], strict=True))
    )
    jobs.window(get(raw, "cc434"), compiled)
    times = {}
    for i, k in enumerate(names):
        record = get(raw, "answer434-" + k)
        same(
            [record[a] for a in ("arm", "actual", "identical", "length")],
            [k, oracle["expect"], True, oracle["output_bytes"]],
        )
        times[k] = jobs.accept(
            record["stage"], "lanes" + str(i + 3), args[3] + [k], oracle["expect"]
        )
        jobs.window(record, times[k])
    return {
        "image": build["binary"],
        "sources": headers,
        "expected": oracle["expect"],
        "values_each": oracle["output_bytes"] // 4,
        "duration_ns": times,
        "compile_ns": compiled,
        "controls": list(planner.PARENTS),
        "order": names,
        "checked_projections": len(names),
        "speed_claim": False,
        "simulation": True,
    }


def replay(raw):
    plan, design, steps, start = frozen(raw)
    jobs = Provenance(raw)
    jobs.last = start
    host = numeric(jobs, plan, design)
    results = native(jobs, plan, steps)
    return {
        "start": start,
        "end": jobs.last,
        "timing_is_gpu": False,
        "projections": host,
        "images": results,
        "preserved_per_image": 128,
        "device_execution": False,
        "activation_allowed": False,
        "g2": False,
        "supervision": jobs.finish(),
    }
