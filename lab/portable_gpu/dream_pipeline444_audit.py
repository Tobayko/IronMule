"""Audit the entire recording-runtime challenge without executing a program."""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline442_receipts as stamps
from . import dream_pipeline444 as route
from .dream_match import need

get = stamps.get
same = stamps.same
digest = stamps.digest
ARMS = route.gen.ARMS
OLD_OBJECT = "23c39567da9b76668b5aa2b099c67db1f4b6de8f5b727dc22ee30897abbe590f"
TOOLS = {
    "harness444.py": "88647dacacb05fc1529d576de924ff9f3079e0b800be83b8e8e8ffcc93de700a",
    "treatments444.py": "5d3192288d8f9bafa2d3b395a28ad1da351e53df9b2deb7efc3eacdc974ab9f4",
    "parent444.py": "b0bc1afaf89d7b4f6a99acd392f7bbc35a477a9959606554bdd8168f1a845a7f",
}
INTERRUPTION = {
    "api0.monitor": "90618fa71cd72d820f4339db10862c97a40ae53567520e37110ed92efa7da659",
    "api0.stderr": "a1d5c0ac5287bd9ef2cb295ac759bd68d81904a6f684498ff99802333cfa65e3",
    "freeze.json": "1440f6251c5870d3f5de6789f55e94a1c50756789224a3070c4551dfb048a4af",
    "dream_pipeline444.py": "00f6a93ff126368eb9dea1f1c79359dcb3a07b77aa204b9c079d13c9b10b1ff8",
}
SYMBOL = "_Z14mul_mat_q_caseIL9ggml_type12EL9ggml_prec30EEvR25ggml_backend_cuda_contextRK8mmq_argsP11CUstream_st"


def expand(raw):
    parts = json.loads(stamps.prior._bound(raw["dispatch444.z"]))
    docs = {k: base64.b64decode(v, validate=True) for k, v in parts.items()}
    keys = {"freeze.json", "api.json", "fixture.json", "symbols.txt", "enrollment.json"}
    keys.update("api" + str(i) + ".monitor" for i in range(2))
    keys.update("abi" + str(i) + ".monitor" for i in range(9))
    keys.update("first-" + k for k in INTERRUPTION)
    for k in (route.PARENT, *ARMS):
        keys.update(
            {
                k + ".z",
                "lk" + k + ".monitor",
                "go" + k + ".monitor",
                "record-" + k + ".json",
                "verified-" + k + ".json",
            }
        )
    need(set(docs) == keys, "extra or missing dispatch evidence")
    return docs


def setup(raw, docs):
    first = get(docs, "first-freeze")
    record = get(docs, "freeze")
    need(
        all(sha(docs["first-" + k]) == v for k, v in INTERRUPTION.items())
        and all(sha(raw[k]) == d for k, d in TOOLS.items())
        and sha(docs["freeze.json"])
        == "cfefd8970851c9fc0f04e4a5a5695d2f6325ac9e22aa64aa6348f903831796fc",
        "different recorder evidence",
    )
    source = Path(route.__file__).read_bytes()
    need(
        docs["first-dream_pipeline444.py"].replace(
            b"-I/kit/targets/x86_64-linux/include", b"-I/kit/include"
        )
        == source
        and b"cuda_runtime.h: No such file" in docs["first-api0.stderr"]
        and json.loads(docs["first-api0.monitor"].splitlines()[-1]) == {"exit-code": 1}
        and first["t"] < record["t"],
        "unaccounted missing header",
    )
    plan = get(raw, "begin440")
    choices = route.selector(raw)
    same(
        record["protocol"],
        {
            "design": choices,
            "origin": TOOLS["harness444.py"],
            "setup": sha(source),
            "gpu": False,
            "driver": False,
            "activation": False,
            "sources": {
                k: sha(Path(route.__file__).with_name(k).read_bytes())
                for k in (
                    "dream_pipeline444_launch.cu",
                    "dream_pipeline444_recorder.cpp",
                )
            },
            "compiler": plan["toolchain"],
            "older": plan["control"],
            "header": plan["stock"],
            "order": [route.PARENT, *ARMS],
            "cases": sha(encode([list(t) for t in route.cases()])),
            "count": route.TOTAL,
        },
    )
    same(
        first["protocol"]
        | {
            "setup": sha(source),
            "design": first["protocol"]["design"] | {"recipe": choices["recipe"]},
        },
        record["protocol"],
    )
    return record["t"]


class Ledger(stamps.prior.Processes):
    def __init__(self, docs, start):
        self.monitors = {
            k[:-8]: v.decode("ascii")
            for k, v in docs.items()
            if k.endswith(".monitor") and not k.startswith("first-")
        }
        self.workers = set()
        self.elapsed = {}
        self.last = start

    def check(self, event, label, args, output=b""):
        elapsed = self.accept(event["record"], label, args, sha(output))
        stamps.old.Provenance.window(self, event, elapsed)

    def unknown(self, name):
        need(name not in self.elapsed and name in self.monitors, "repeated calibration")
        ident = stamps.prior.record.plan.audit.monitor.validate(
            self.monitors[name].encode("ascii"), 0, []
        )["child-pid"]
        need(ident not in self.workers, "overlapping worker identities")
        self.workers.add(ident)
        self.elapsed[name] = None


def compile_checks(raw, docs):
    ledger = Ledger(docs, setup(raw, docs))
    args = route.recipes(raw)
    for prefix, name, k in (("api", "api", "recorder"), ("abi", "fixture", "fixture")):
        setup_record = get(docs, name)
        need(
            digest(setup_record["object"]) and digest(setup_record["assembly"]),
            "missing compiled support",
        )
        for i, (step, cmd) in enumerate(
            zip(setup_record["steps"], args[k], strict=True)
        ):
            ledger.check(
                step,
                prefix + str(i),
                cmd if prefix == "api" else stamps.old._invoke(raw, cmd),
            )
    fixture = get(docs, "fixture")
    text = docs["symbols.txt"]
    hits = [
        line.split()
        for line in text.decode("ascii").splitlines()
        if "mul_mat_q_case" in line
    ]
    need(
        fixture["symbols"] == sha(text)
        and hits == [["U", SYMBOL]]
        and fixture["external"] == SYMBOL,
        "wrong call boundary",
    )
    ledger.check(fixture["inspection"], "abi8", ["/usr/bin/nm", "-g", "/obj"], text)
    return ledger, args


def one(raw, docs, ledger, args, arm, obj):
    row = get(docs, "record-" + arm)
    stream = stamps.prior._bound(docs[arm + ".z"])
    need(
        row["transcript"] == sha(stream)
        and digest(row["host"])
        and row["object"] == obj
        and not row["gpu"],
        "foreign recording",
    )
    if arm == route.PARENT:
        need(
            sha(docs["record-lxmh1.json"])
            == "75553c4583b4805df2602a9362d6c0ea32c055128115c4f03484e950f2750360"
            and row["link"] is row["probe"] is row["elapsed_ns"] is None
            and row["repeat"] == 0
            and "PosixPath" in row["instrumentation_error"],
            "unreported calibration error",
        )
        for prefix in ("lk", "go"):
            name = prefix + arm
            need(
                sha(docs[name + ".monitor"]) == row["monitors"][name],
                "calibration status",
            )
            ledger.unknown(name)
    else:
        ledger.check(row["link"], "lk" + arm, args["link"])
        ledger.check(row["probe"], "go" + arm, args["probe"], stream)
    report = route.inspect(raw, arm, stream)
    same(report, get(docs, "verified-" + arm))
    return report


def replay(raw, assertion):
    docs = expand(raw)
    ledger, args = compile_checks(raw, docs)
    reference = one(raw, docs, ledger, args, route.PARENT, OLD_OBJECT)
    enrollment = get(docs, "enrollment")
    need(
        ledger.last < enrollment["t"]
        and assertion["end"] < enrollment["t"]
        and sha(encode(assertion) + b"\n") == sha(raw["attest442.json"]),
        "wrong qualification time",
    )
    same(
        enrollment,
        {
            "t": enrollment["t"],
            "order": list(ARMS),
            "plan": sha(encode(args)),
            "input": sha(raw["attest442.json"]),
            "diagnostic": TOOLS["treatments444.py"],
            "driver": False,
        },
    )
    ledger.last = enrollment["t"]
    table = {
        k: one(raw, docs, ledger, args, k, assertion["images"][k]["object"])
        for k in ARMS
    }
    need(
        set(ledger.elapsed) == set(ledger.monitors)
        and len(ledger.workers) == len(ledger.elapsed) == 41
        and sum(v is None for v in ledger.elapsed.values()) == 2,
        "incomplete process inventory",
    )
    need(
        all(
            row["unmodified_rows"]
            == (reference["unmodified_rows"] if row["width"] == 8 else [298])
            for row in table.values()
        ),
        "unexplained coverage change",
    )
    return {
        "parent": reference,
        "observed": table,
        "treatments": len(table),
        "calibration_cases": reference["calls"],
        "cases": sum(v["calls"] for v in table.values()),
        "specialized": sum(v["specialized"] for v in table.values()),
        "fallback": sum(v["fallback"] for v in table.values()),
        "monitored_successes": 41,
        "fixture_setup_failures": 1,
        "workers_without_duration": 2,
        "known_worker_ns": sum(v for v in ledger.elapsed.values() if v is not None),
        "host_path": "linked_Q4_K_recording_runtime",
        "driver": False,
        "gpu_execution": False,
        "observed_service_frequency": None,
        "ttft": None,
        "service_qualification": False,
    }
