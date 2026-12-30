"""Reconstruct the numerical challenge and each isolated process receipt.

No artifact is executed on replay. The model weights, activations, toolchain
and intermediate objects stay private. Separate verification on the source
host is required to regenerate that part of the proof.
"""

import json
import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_matrix414_oracle as oracle
from . import dream_matrix420 as cross
from .dream_match import need

record = cross.record
get = record.get
same = oracle.evidence.same
index = oracle.evidence.index
digest = oracle.evidence.digest
plain = cross.review.plain
RECEIPTS = {
    "begin411.json": oracle.evidence.PLAN,
    "begin415.json": "db5e34a0d43469f4766d30ae1a2700d01e90bf2b0238028a8e629e415c2a78d4",
    "begin418.json": "0f757f27826e462e6db1325ef391efd496f3fc5ef5d798a8839d3950070f3fdb",
    "begin419.json": "604a081ebf15653ecefa972cae956f3bc8d735e4316d06717a501adc72e97e58",
    "begin419b.json": "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd",
    "expected414.json": "dfb34f8690a07029dd29d49be10f94e7d7ceaa0122e386cf85720ad95968b957",
    **{
        k: record.SEAL[k]
        for k in (
            "begin293.json",
            "begin295.json",
            "steps293.json",
            "launch254.txt",
            "direct251.py",
            "expected278.json",
        )
    },
}


class Processes:
    def __init__(self, raw):
        self.monitors = get(raw, "monitors420")
        self.elapsed = {}
        self.workers = set()

    def accept(self, job, tag, args, output=record.EMPTY):
        need(tag in self.monitors and tag not in self.elapsed, "repeated child")
        data = self.monitors[tag].encode("ascii")
        pid = record.plan.audit.monitor.validate(data, job["status"], job["children"])[
            "child-pid"
        ]
        same(
            job,
            {
                "tag": tag,
                "argv": sha(encode(args)),
                "monitor": sha(data),
                "status": 0,
                "children": [],
                "stderr": record.EMPTY,
                "stdout": output,
                "elapsed_ns": job["elapsed_ns"],
            },
        )
        need(
            pid not in self.workers
            and index(job["elapsed_ns"])
            and job["elapsed_ns"] < 121_000_000_000,
            "reused process or bad timer",
        )
        self.workers.add(pid)
        self.elapsed[tag] = job["elapsed_ns"]
        return job["elapsed_ns"]

    def finish(self):
        need(
            set(self.monitors) == set(self.elapsed)
            and len(self.elapsed) == 13 * 9 + 11 + 7,
            "incomplete process set",
        )
        return {
            "workers": len(self.elapsed),
            "summed_worker_ns": sum(self.elapsed.values()),
        }


def _bound(data):
    stream = zlib.decompressobj()
    raw = stream.decompress(data, (1 << 20) + 1)
    need(
        stream.eof
        and 0 < len(raw) <= 1 << 20
        and not stream.unused_data
        and not stream.unconsumed_tail
        and b"\0" not in raw,
        "assembly envelope",
    )
    return raw


def challenge(raw):
    groups = get(raw, "groups413")
    summary, frames = oracle.evidence.inspect(groups, raw["source413.json"])
    same(summary, get(raw, "accepted413"))
    original = get(raw, "expected278")
    doc = get(raw, "expected414")
    window = get(raw, "window414")
    held = doc["held_out"]
    need(
        len(held) == 24
        and len({r["hidden"] for r in held}) == 24
        and not {r["hidden"] for r in held}.intersection(
            r["hidden"] for r in original["records"]
        ),
        "not held out",
    )
    for i, ((n, stage), row) in enumerate(zip(frames, held, strict=True)):
        same(
            [row[k] for k in ("tag", "layer", "tokens", "routes", "hidden")],
            [["blind", i // 3], i % 3, n, stage["routes"], stage["values"]],
        )
        need(
            len(row["weights"]) == 2
            and all(digest(x) for x in (*row["weights"], row["output"], row["ds4"]))
            and type(row["split_fma_changes"]) is int
            and 0 <= row["split_fma_changes"] <= 1024 * row["width"],
            "invalid hidden or oracle binding",
        )
    lengths = [oracle.extent(r["width"]) for r in original["records"] + held]
    need(
        {r["width"] for r in held} == set(range(1, 9))
        and len(lengths) == 96
        and sum(n for n, _ in lengths) + 8 == doc["input_bytes"]
        and sum(n for _, n in lengths) == doc["output_bytes"] == 3547136
        and summary["end"] < window["start"] < window["stop"]
        and window["controls"] == sha(encode(groups))
        and window["oracle"] == sha(encode(doc)),
        "sample topology or timing",
    )
    same(
        [
            doc[k]
            for k in (
                "count",
                "from_cpu",
                "synthetic",
                "overlap",
                "prior",
                "prefix",
                "device",
                "adopt",
            )
        ],
        [96, 72, 24, 48, original["answer"], original["vectors"], False, False],
    )
    return {
        "runs": len(groups),
        "outputs": summary["outputs"],
        "captured_layers": summary["layers"],
        "cases": len(lengths),
        "fresh": len(held),
        "vectors": doc["vectors"],
        "results": doc["expect"],
        "bytes": doc["output_bytes"],
        "values": doc["output_bytes"] // 4,
        "new_rounding_sensitive": sum(row["split_fma_changes"] for row in held),
        "max_rss_kib": summary["rss_kib"],
        "summed_process_ns": summary["elapsed_ns"],
        "oracle_ns": window["stop"] - window["start"],
        "raw_private": True,
        "executed_device": False,
    }


def repair(raw):
    first = get(raw, "begin419")
    good = get(raw, "begin419b")
    patch = get(raw, "repair419")
    error = raw["cross0.stderr"]
    monitor = raw["cross0.monitor"]
    need(
        patch["first"] == sha(raw["begin419.json"])
        and patch["error"] == sha(error)
        and patch["monitor"] == sha(monitor)
        and patch["measurement"] is False
        and len(monitor.splitlines()) == 2
        and json.loads(monitor.splitlines()[1]) == {"exit-code": 1}
        and error.count(b"-Werror=unused-function")
        == error.count(b"error:")
        == len(patch["remove"])
        == 3
        and first["lowering"] == sha(plain(raw["failed419.z"]))
        and first["runner"] == sha(raw["host419.py"]),
        "missing failed harness build",
    )
    for k in (
        "header",
        "oracle",
        "sources",
        "args",
        "order",
        "simulation",
        "supervisor",
    ):
        same(first[k], good[k])
    source = plain(raw["cpp419.z"])
    need(
        sha(source) == first["program"]
        and plain(raw["header419.z"]) == plain(raw["header419b.z"]),
        "changed projectors",
    )
    for line in patch["remove"]:
        token = line.encode("ascii")
        need(
            source.count(token) == 1 and token.strip() in error,
            "removed a used definition",
        )
        source = source.replace(token, b"")
    need(source == plain(raw["cpp419b.z"]), "changed replay after compiler error")
    return {"failed_compiles": 1, "retained_error": sha(error), "runs_before_repair": 0}


def numeric(raw, suffix, accept):
    need(suffix in ("415", "419b"), "unknown replay")
    old = suffix == "415"
    prefix = "model" if old else "rows"
    lower = cross.projection.host if old else cross.projection
    order = list(lower.ARMS)
    state = get(raw, "begin" + suffix)
    build = get(raw, "built" + suffix)
    doc = get(raw, "expected414")
    source = Path(__file__).with_name("dream_matrix415.cpp").read_bytes()
    args = get(raw, "begin295")["args"]
    need(
        len(args) == 4
        and "-Werror" in args[0]
        and "-fsanitize=undefined,bounds" in args[0]
        and "-ffp-contract=off" in args[0],
        "unchecked replay",
    )
    bound = {"wide": get(raw, "begin293")["sources"]["wide"]["header"]}
    for wave in ("411", "418"):
        bound.update(
            {k: v["header"] for k, v in get(raw, "begin" + wave)["sources"].items()}
        )
    selected = order if old else [*lower.planner.PARENTS, *lower.planner.ARMS]
    images = {k: bound[k] for k in selected}
    cpp, header = lower.program(
        source, raw, get(raw, "policy410" if old else "policy417"), images
    )
    same(
        state,
        {
            "args": args,
            "sources": images,
            "order": order,
            "supervisor": sha(raw["direct251.py"]),
            "program": sha(cpp),
            "header": sha(header),
            "oracle": sha(raw["expected414.json"]),
            "simulation": True,
            "runner": sha(raw[f"host{suffix}.py"]),
            "lowering": sha(Path(lower.__file__).read_bytes()),
        },
    )
    same(state, {k: build[k] for k in state})
    same(
        get(raw, "spent" + suffix),
        {
            "image": build["binary"],
            "menu": doc["vectors"],
            "expected": doc["expect"],
            "order": order,
        },
    )
    assembly = _bound(raw["assembly" + suffix + ".z"])
    need(
        plain(raw["cpp" + suffix + ".z"]) == cpp
        and plain(raw["header" + suffix + ".z"]) == header
        and digest(build["binary"])
        and digest(build["objects"])
        and b"__ubsan_handle" in assembly
        and b"read_im_header293_wide" in assembly
        and all(b"Matrix_" + k.encode() + b"E" in assembly for k in order),
        "different projection",
    )
    compile_ns = sum(
        accept(step, prefix + str(i), cmd)
        for i, (cmd, step) in enumerate(zip(args[:3], build["stages"], strict=True))
    )
    times = {}
    last = get(raw, "window414")["stop"]
    if not old:
        last = max(last, get(raw, "locked418")["t"])
    for i, arm in enumerate(order):
        result = get(raw, "answer" + suffix + "-" + arm)
        start, end = result["start"], result["end"]
        same(
            [result["arm"], result["actual"], result["identical"], result["length"]],
            [arm, doc["expect"], True, doc["output_bytes"]],
        )
        elapsed = accept(
            result["stage"], prefix + str(i + 3), args[3] + [arm], doc["expect"]
        )
        need(
            index(start) and index(end) and last < start and 0 < elapsed <= end - start,
            "unverified simulation window",
        )
        times[arm] = elapsed
        last = end
    return {
        "program": sha(cpp),
        "image": build["binary"],
        "output": doc["expect"],
        "last": last,
        "order": order,
        "compile_ns": compile_ns,
        "duration_ns": times,
        "values_each": doc["output_bytes"] // 4,
        "simulation": True,
        "controls_rebuilt": not old,
        "speed_claim": False,
    }


def _validate_recipe(raw, stage, emitter, design):
    plan = get(raw, "begin" + stage)
    sealed = get(raw, "locked" + stage)
    baseline = get(raw, "begin293")
    steps = get(raw, "steps" + stage)
    for k in ("toolchain", "launcher", "supervisor", "stock"):
        same(plan[k], baseline[k])
    need(
        encode(steps)
        == encode(get(raw, "steps293")).replace(
            b"IRONMULE_V293_OFFLINE", emitter.MARKER.encode()
        )
        and len(steps) == 8
        and plan["study"] == design["protocol"]
        and plan["policy"] == sha(encode(design) + b"\n")
        and sealed["plan"] == sha(encode(plan))
        and set(plan["sources"]) == set(design["order"])
        and index(sealed["t"])
        and sealed["order"] == design["order"] == list(emitter.planner.ARMS),
        "recipe drift",
    )
    paths = {
        "ironmule/matrix_layout.py",
        "lab/portable_gpu/dream_matrix410.py",
        "lab/portable_gpu/dream_matrix411.py",
    }
    if stage == "418":
        paths.update(
            {
                "ironmule/matrix_experiment.py",
                "lab/portable_gpu/dream_matrix417.py",
                "lab/portable_gpu/dream_matrix418.py",
            }
        )
    need({k for k in sealed["sources"] if "/" in k} == paths, "generator identity")
    for path, identity in sealed["sources"].items():
        if path in paths:
            data = (Path(__file__).parents[2] / path).read_bytes()
        else:
            data = raw[path]
        need(sha(data) == identity, "modified generator")
    return plan, sealed, steps


def native(raw, stage, accept):
    need(stage in ("411", "418"), "unknown CUDA study")
    emitter = cross.review.gen if stage == "411" else cross.device
    design = emitter.planner.plan(raw)
    plan, sealed, steps = _validate_recipe(raw, stage, emitter, design)
    launcher = raw["launch254.txt"].decode()

    def invoke(cmd):
        return ["/usr/bin/python3", "-I", "-B", "-c", launcher, json.dumps(cmd)]

    stock = plain(raw["stock293.z"])
    need(sha(stock) == plan["stock"], "wrong Q4 source")
    baseline = get(raw, "images294")
    stamp = sealed["t"]
    data = {}
    for arm in design["order"]:
        run = arm + "a"
        state = get(raw, "built-" + run)
        receipt = get(raw, "asm-" + arm)
        image = receipt["image"]
        source = emitter.generate(stock, raw, design, arm)
        desc = plan["sources"][arm]
        signature = get(raw, "signatures420")[arm]
        stamp_hash = sha(raw["begin" + stage + ".json"])
        same(get(raw, "spent-" + run), {"arm": arm, "begin": stamp_hash})
        same(
            [state["begin"], state["arm"], state["device_execution"]],
            [stamp_hash, arm, False],
        )
        need(
            desc["header"] == sha(source)
            and desc["recipe"] == sha(encode(steps))
            and digest(desc["sources"])
            and all(digest(state[k]) for k in ("archive", "ptx", "object", "cubin"))
            and image["image"] == state["cubin"]
            and image["unchanged"] == 128
            and image["section"] == emitter.symbol(arm) == ".text." + signature["name"]
            and signature["parameters"] == 9
            and signature["extent"] == 60
            and digest(signature["info"])
            and all(image[k] == signature[k] for k in ("registers", "image", "code"))
            and index(state["bytes"])
            and state["bytes"] >= image["bytes"] > 0,
            "wrong object, launch or rollback",
        )
        window = get(raw, "window-" + arm)
        duration = sum(
            accept(job, run + str(i), invoke(arg))
            for i, (job, arg) in enumerate(zip(state["stages"], steps, strict=True))
        )
        need(
            window["stamp"] == sha(raw["built-" + run + ".json"])
            and index(window["start"])
            and index(window["end"])
            and stamp < window["start"]
            and duration <= window["end"] - window["start"],
            "build overlap or incomplete window",
        )
        stamp = window["end"]
        need(
            receipt["argv"] == baseline["argv"]
            and receipt["tool"] == baseline["kit"]
            and receipt["blocked"] is True,
            "changed disassembly command",
        )
        dis = accept(
            receipt["step"],
            "dis" + arm,
            invoke(["/kit/nvdisasm", *receipt["argv"]]),
            sha(plain(raw["sass-" + arm + ".z"])),
        )
        need(
            index(receipt["elapsed_ns"]) and receipt["elapsed_ns"] >= dis,
            "bad disassembly timing",
        )
        cross.launch(
            plain(raw["entry-" + arm + ".z"]), design["cases"][arm].get("bounds") or 1
        )
        data[arm] = {
            "compiler_ns": duration,
            "disassembly_ns": dis,
            "image": image["image"],
            "object": state["object"],
            "native_bytes": state["bytes"],
            "header": desc["header"],
        }
    return {
        "start": sealed["t"],
        "end": stamp,
        "order": design["order"],
        "units": data,
        "preserved_sections_each": 128,
        "summed_compile_ns": sum(x["compiler_ns"] for x in data.values()),
        "executed": False,
    }


def unpack(raw):
    need(all(sha(raw[k]) == v for k, v in RECEIPTS.items()), "wrong input")
    sessions = get(raw, "jobs420")
    need(
        type(sessions) is dict and not set(sessions).intersection(raw),
        "shadowed receipt",
    )
    return raw | {k: encode(v) + b"\n" for k, v in sessions.items()}


def replay(raw):
    raw = unpack(raw)
    workers = Processes(raw)
    challenge_doc = challenge(raw)
    repair_doc = repair(raw)
    a = native(raw, "411", workers.accept)
    b = native(raw, "418", workers.accept)
    projection = numeric(raw, "415", workers.accept)
    extra = numeric(raw, "419b", workers.accept)
    need(
        a["end"] < b["start"]
        and projection["last"] < b["start"]
        and projection["image"] != extra["image"]
        and len({u["image"] for run in (a, b) for u in run["units"].values()}) == 13
        and set(get(raw, "signatures420")) == set(a["order"] + b["order"]),
        "unfrozen crossover",
    )
    return {
        "cuda": [a, b],
        "simulations": [projection, extra],
        "instrument": challenge_doc,
        "technical": repair_doc,
        "processes": workers.finish(),
        "inference": False,
        "adopt": False,
    }
