"""Reconcile compiler stages, immutable inputs and local arithmetic probes.

No compiler, host executable, driver or model is loaded on replay. A
report can authenticate the study bytes against independent pins. It
cannot demonstrate physical execution on a target GPU.
"""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_matrix420_receipts as prior
from . import dream_pipeline440_build as pipeline
from . import dream_pipeline441 as cpu
from . import dream_pipeline442_correction as correction
from . import dream_pipeline443 as wide
from . import dream_warp435_receipts as old
from .dream_match import need

gen = pipeline.gen
planner = gen
get = prior.get
same = prior.same
index = prior.index
digest = prior.digest
unpack = prior.plain
SUPPORT = (
    "ironmule/tile_pipeline.py",
    "ironmule/tile_flow.py",
    "lab/portable_gpu/dream_pipeline440.py",
    "lab/portable_gpu/dream_pipeline440_build.py",
    "lab/portable_gpu/dream_pipeline441.py",
    "lab/portable_gpu/dream_pipeline441.cpp",
    "lab/portable_gpu/dream_warp439_memory.py",
    "lab/portable_gpu/dream_matrix415.cpp",
    "lab/portable_gpu/dream_inner105_sandbox.py",
    "lab/portable_gpu/dream_reap115.py",
)
AUDIT = (
    "forge440.py",
    "host441.py",
    "disasm440.py",
    "archive442.py",
    "direct251.py",
    "launch254.txt",
    "protocol440.md",
    "policy440.json",
    "catalog440.json",
    "steps440.json",
    "expected414.json",
    "source_witness.json",
    "staged440.json",
    "checkpoints443.md",
)
PINS = (
    old.PINS
    | pipeline.MATERIAL
    | {
        "lesson439.json": "30a9eb4d08cc7a30a604ddc2135266e62d10405a9b92875a4b20866dffd853e7"
    }
)
WITNESS = "e75238a35b07e915fa91dd95388d92737f56bce9f81436327ab61141bfd38b96"
EXPANDED = "a38ba7b4586c19178873915a04ca36ad9deae329819748a25a3a01e6a8f2059e"


class Provenance(prior.Processes):
    def __init__(self, raw):
        self.monitors = get(raw, "monitors442")
        self.elapsed = {}
        self.workers = set()
        jobs = get(raw, "jobs442")
        keys = {
            f"{word}-{arm}{tail}.json"
            for arm in planner.ARMS
            for word, tail in (("spent", "a"), ("built", "a"), ("window", ""))
        }
        keys.update(("spent441.json", "built441.json"))
        keys.update("answer441-" + arm + ".json" for arm in gen.ARMS)
        need(
            type(jobs) is dict and set(jobs) == keys and not keys & raw.keys(),
            "missing or shadowed build",
        )
        self.raw = raw | {k: encode(v) + b"\n" for k, v in jobs.items()}
        self.last = 0

    window = old.Provenance.window

    def finish(self):
        need(
            set(self.elapsed) == set(self.monitors)
            and len(self.workers) == len(self.elapsed) == 143,
            "unmatched processes",
        )
        return {
            "workers": len(self.elapsed),
            "summed_worker_ns": sum(self.elapsed.values()),
        }


def frozen(raw):
    need(
        all(sha(raw[k]) == pin for k, pin in PINS.items())
        and sha(raw["source_witness.json"]) == WITNESS,
        "different study inputs",
    )
    need(
        sha(raw["checkpoints443.md"])
        == "4447d016eebacdd976b06c194e7f37f19107b68e3ab95e8c6195ea05cecb2bca",
        "changed proof protocol",
    )
    previous = get(raw, "lesson439")
    need(
        previous["next"] == "pause"
        and not previous["launch_authorized"]
        and not previous["g2"],
        "unexpected source evidence",
    )
    attestation, design = pipeline.certified(raw)
    same(get(raw, "policy440"), design)
    plan = get(raw, "begin440")
    vault = get(raw, "locked440")
    steps = pipeline.arguments(raw)
    same(steps, get(raw, "steps440"))
    original = get(raw, "catalog440")
    pipeline.verify(original, raw)
    baseline = unpack(raw["stock293.z"])
    need(sha(baseline) == plan["stock"], "wrong ggml header")
    units = {}
    headers = gen.program(baseline, raw, attestation, design)
    for arm, source in headers.items():
        key = sha(source)
        units[arm] = {
            "sources": sha(encode(original | {pipeline.HEADER: key})),
            "header": key,
            "recipe": sha(encode(steps)),
        }
    parent = design["selection"]["for_followup_only"]
    control = get(raw, "begin433")["sources"][parent]["header"]
    same(
        plan,
        pipeline.contract(raw)
        | {
            "study": pipeline.PROTOCOL,
            "policy": sha(raw["next438.json"]),
            "sources": units,
            "parent": parent,
            "control": control,
        },
    )
    witness = get(raw, "source_witness")
    same(witness["headers"], {k: sha(v) for k, v in headers.items()})
    need(
        witness["plan"] == sha(encode(plan))
        and witness["design"] == sha(encode(design))
        and len(set(witness["headers"].values()) | {control, plan["stock"]}) == 16,
        "changed program inventory",
    )
    root = Path(__file__).parents[2]
    pins = {k: sha(correction.material(root / k)) for k in SUPPORT} | {
        k: sha(raw[k]) for k in AUDIT
    }
    same(
        get(raw, "staged440"),
        {
            "code": {k: pins[k] for k in SUPPORT if "/dream_pipeline" in k},
            "inputs": PINS,
        },
    )
    same(
        vault,
        {
            "plan": sha(encode(plan)),
            "order": list(planner.ARMS),
            "sources": pins,
            "predecessor": sha(encode(previous)),
            "t": vault["t"],
        },
    )
    need(index(vault["t"]), "missing freeze")
    return plan, design, steps, vault["t"]


_invoke = old._invoke


RESUME = {
    "complete443.py": "47943c065481f7b9db6148eb5b4a3eacd48dcac25dce149dec7983fd4e2faf9a",
    "remaining443.py": "4973bfb010a9712ba8434f0d103ec110f6cc3077210bcced73c9640b0443e605",
    "first443.py": "ba58e420c9080a455d5bdbbd036060f014b799d0a441c9f1f1556ba314f0da4c",
    "finish443.err": "b84d168d07a28cd9031c1c141d3e6980c0d555506f062fffe6d3a324ff5e50ce",
    "interruption443.json": "d1c932ef96491c328fdce5a8469acb1de0ce1bd171dce331df22140213abcedf",
    "width443.json": "06d5a8dcf29fb70e526b58178bb14478dd1329ae776c6cb8a9694eda37407ad4",
    "first443.monitor": wide.FIRST,
    "disasm440.err": wide.MESSAGE,
}
EXTENDED = {
    "j16p4": (
        263205,
        "53b03a47203f964c0d349e0144e3d5250034eeef980809f140ac979ec3f54b41",
    ),
    "j16x4": (
        265045,
        "1289e4613cd78a8d80c09fcc6c3efa2662b94b3839e3e14f0b719e3288ef1922",
    ),
}


def disassembly(raw, arm):
    packed = raw["sass-" + arm + ".z"]
    if arm not in EXTENDED:
        return unpack(packed)
    need(type(packed) is bytes and 0 < len(packed) <= 256 << 10, "disassembly size")
    text = prior._bound(packed)
    need((len(text), sha(text)) == EXTENDED[arm], "wrong long transcript")
    return text


def recovery(raw):
    need(all(sha(raw[f]) == pin for f, pin in RESUME.items()), "missing read history")
    first = get(raw, "interruption443")
    second = get(raw, "width443")
    same(wide.interruption(raw), first["evidence"])
    same(first["cubes"], {k: get(raw, "built-" + k + "a")["cubin"] for k in gen.ARMS})
    same(first["preserved"], {k: sha(raw["asm-" + k + ".json"]) for k in gen.ARMS[:11]})
    need(
        first["reader"] == RESUME["first443.py"]
        and first["collector"] == RESUME["complete443.py"]
        and second["reader"] == sha(Path(wide.__file__).read_bytes())
        and second["collector"] == RESUME["remaining443.py"]
        and second["payload"] == sha(raw["sass-j16p4.z"])
        and second["stamp"] == sha(raw["asm-j16p4.json"])
        and get(raw, "asm-j16p0")["end"] < first["t"] < get(raw, "asm-j16p4")["start"]
        and get(raw, "asm-j16p4")["end"] < second["t"] < get(raw, "asm-j16x0")["start"],
        "changed recovery order",
    )
    return first["evidence"] | {
        "framing_failure": second["fault"],
        "extended_arms": sorted(EXTENDED),
    }


def native(jobs, plan, steps):
    raw = jobs.raw
    submitted = sha(raw["begin440.json"])
    script = get(raw, "images294")
    abi = get(raw, "signatures442")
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
        text = disassembly(raw, arm)
        elapsed = jobs.accept(
            stamp["step"],
            "dis" + arm,
            _invoke(raw, ["/kit/nvdisasm", *stamp["argv"]]),
            sha(text),
        )
        jobs.window(stamp, elapsed)
        wide.parse(text, stamp["image"], arm)
        table[arm]["disassembler_ns"] = elapsed
    private = get(raw, "native442")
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
    need(len({v["cubin"] for v in table.values()}) == 14, "collapsed named objects")
    # Reserving dynamic memory at launch need not change device instructions.
    # Preserve the equivalence classes for analysis instead of treating equal
    # bodies as separate performance evidence.
    for arm, item in table.items():
        item["same_code"] = sorted(
            k for k, v in table.items() if k != arm and v["code"] == item["code"]
        )
    return table


def numeric(jobs, plan, design):
    raw = jobs.raw
    source = Path(__file__).with_name("dream_matrix415.cpp").read_bytes()
    names = list(gen.ARMS)
    headers = {k: v["header"] for k, v in plan["sources"].items()}
    body = correction.material(Path(__file__).with_name("dream_pipeline441.cpp"))
    base = unpack(raw["stock293.z"])
    cpp, header = cpu.program(base, raw, get(raw, "attest436"), design, source, body)
    witness = get(raw, "source_witness")
    need(
        witness["cpp"] == sha(cpp) and witness["decl"] == sha(header),
        "different host projection",
    )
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
    ref = witness["oracle"]
    cases = ref["cases"]
    need(
        ref["width8"] == oracle["expect"]
        and ref["width16"] == EXPANDED
        and ref["sizes"] == [oracle["output_bytes"], 816 * 8192]
        and len(cases) == 96
        and ref["column_reuse"] is True
        and ref["fresh_data"] is False
        and ref["service_qualification"] is False,
        "different reference table",
    )
    for n, (width, cols) in enumerate(cases):
        need(index(width) and 1 <= width <= 8, "unavailable column")
        offset = 1 + n % (width - 1) if width > 1 else 0
        order = [j % width for j in range(8)] + [(offset + j) % width for j in range(8)]
        same(cols, order[: 1 + (7 - 3 * n) % 16])
    desc = get(raw, "begin441")
    build = get(raw, "built441")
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
            "runner": sha(raw["host441.py"]),
            "lowering": sha(Path(cpu.__file__).read_bytes()),
            "body": sha(body),
            "challenge": WITNESS,
            "simulation": True,
        },
    )
    same(desc, {k: build[k] for k in desc})
    same(
        get(raw, "spent441"),
        {
            "image": build["binary"],
            "menu": oracle["vectors"],
            "expanded": EXPANDED,
            "expected": oracle["expect"],
            "order": names,
        },
    )
    assembly = prior._bound(raw["assembly441.z"])
    need(
        unpack(raw["cpp441.z"]) == cpp
        and unpack(raw["header441.z"]) == header
        and digest(build["binary"])
        and digest(build["objects"])
        and b"__ubsan_handle" in assembly
        and b"read_im_header293_wide" in assembly
        and all(b"Trace_" + k.encode() + b"E" in assembly for k in names),
        "different lowered programs",
    )
    compiled = sum(
        jobs.accept(stage, "lanes" + str(i), step)
        for i, (stage, step) in enumerate(zip(build["stages"], args[:3], strict=True))
    )
    jobs.window(get(raw, "cc441"), compiled)
    times = {}
    for i, k in enumerate(names):
        record = get(raw, "answer441-" + k)
        wide = gen.path(k).local.width == 16
        expected = EXPANDED if wide else oracle["expect"]
        length = ref["sizes"][int(wide)]
        same(
            [record[a] for a in ("arm", "actual", "identical", "length")],
            [k, expected, True, length],
        )
        times[k] = jobs.accept(
            record["stage"], "lanes" + str(i + 3), args[3] + [k], expected
        )
        jobs.window(record, times[k])
    return {
        "image": build["binary"],
        "sources": headers,
        "expected": oracle["expect"],
        "width16": EXPANDED,
        "values_each": {"8": oracle["output_bytes"] // 4, "16": ref["sizes"][1] // 4},
        "correlated_columns": True,
        "duration_ns": times,
        "compile_ns": compiled,
        "reference": "V414 two rounding paths",
        "order": names,
        "checked_projections": len(names),
        "speed_claim": False,
        "simulation": True,
    }


def collector(jobs, plan, host):
    raw = jobs.raw
    need(
        sha(raw["released442.json"])
        == "ac6e86b64ca6c5a6658cac1b8c967d2edf20f02c858c4980cc353c5b2c6d0337"
        and sha(raw["collector442.json"])
        == "3b53eed3b29c08007ff281316d8272b8f8ba670a99cf1aa311f8cc6a8f8bfb21",
        "unbound collector",
    )
    frozen = get(raw, "released442")
    evidence = frozen["raw"]
    need(
        len(evidence) == 78 and all(sha(raw[k]) == d for k, d in evidence.items()),
        "changed preflight material",
    )
    same(
        frozen,
        {
            "ns": frozen["ns"],
            "prior": sha(encode(get(raw, "origin442"))),
            "current": sha(encode(host)),
            "completed": 17,
            "last": jobs.last,
            "toolchain": plan["toolchain"],
            "input_plan": sha(encode(plan)),
            "phase": "restricted_offline_translation",
            "raw": evidence,
            "device_execution": False,
            "launch_authorized": False,
        },
    )
    item = get(raw, "collector442")
    same(item["prior"], {"arm": "j8p0", "begin": sha(raw["begin440.json"])})
    need(
        item["program"] == sha(raw["repair442.py"])
        and item["program"]
        == "aa8476a701929a2557ed6fb1b630fa043921017947f7db43e4006ddf6b882e84"
        and item["source"] == plan["sources"]["j8p0"]["sources"]
        and len(item["monitors"]) == len(item["previous_log"]) == 8
        and item["results_selected"] == item["substitutions"] == 0
        and not item["device_execution"]
        and not item["archive_available"]
        and not item["artifact_verified"]
        and "AttributeError" in item["failure"]
        and "b=pipeline.backend" in item["failure"],
        "unaccounted interruption",
    )
    pids = set()
    cost = 0
    for i, rec in enumerate(item["previous_log"]):
        need(
            rec[:2] == ["j8p0a", str(i)] and len(rec) == 3 and rec[2].isdecimal(),
            "wrong interrupted stage",
        )
        timer = int(rec[2])
        need(0 < timer < 121_000_000_000, "unaccounted worker cost")
        doc = item["monitors"]["j8p0a" + str(i)].encode("ascii")
        pid = prior.record.plan.audit.monitor.validate(doc, 0, [])["child-pid"]
        need(pid not in pids and pid not in jobs.workers, "duplicate failed worker")
        pids.add(pid)
        cost += timer
    need(
        jobs.last < frozen["ns"] <= item["t"] - cost
        and item["t"] < get(raw, "window-j8p0")["start"],
        "wrong restart order",
    )
    return {
        "workers": 8,
        "elapsed_ns": cost,
        "fault": "collector_module_reference",
        "result_retained": False,
        "replacement_inputs_changed": False,
        "performance_evidence": False,
    }


def replay(raw):
    plan, design, steps, start = frozen(raw)
    jobs = Provenance(raw)
    jobs.last = start
    host = numeric(jobs, plan, design)
    failure = correction.audit(raw)
    same(failure, get(raw, "origin442"))
    interrupted = collector(jobs, plan, host)
    results = native(jobs, plan, steps)
    return {
        "start": start,
        "end": jobs.last,
        "timing_is_gpu": False,
        "projections": host,
        "rejected_model": failure,
        "collector_interruption": interrupted,
        "reader_interruption": recovery(jobs.raw),
        "images": results,
        "preserved_per_image": 128,
        "device_execution": False,
        "activation_allowed": False,
        "g2": False,
        "supervision": jobs.finish(),
    }
