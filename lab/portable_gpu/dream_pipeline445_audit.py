"""Replay the closed PTX challenge using transcripts and the locked oracle.

Private responses are compared where the study is sealed. The portable
review verifies digests against the pre-run commitment, process receipts,
code identity, control flow and counter obligations. It cannot regenerate
model activations or prove actual device execution.
"""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline442_receipts as provenance
from . import dream_pipeline445_results as results
from .dream_match import need

ir = results.ir
ARMS = ir.gen.ARMS
get = provenance.get
same = provenance.same
digest = provenance.digest
TOOLS = {
    "build445.py": "0db12271a01f58a283bdc0c2eca20ad30ae86721a64c4ed64b013c9871fb5e24",
    "markers445.py": "f725965757ce3605be0e4f9722a5c373facbf568077b216ec65914b42c05cea7",
    "negative445.py": "cb282da339e4b482054847f2f660e57a4970499083d20077b89b212a06d4fa21",
    "negative445.err": "79854c1e6660bed216f68b54440129783508b1536f6ed97d39476bf63238f7d7",
    "negative445.log": "aa9ee34eb9cd1db1d2bd856edd8bef2628779046bc48a3927759576af97c4703",
    "probes445.py": "9417d07ff6aeeb0815578ca36c9645b3c404fba90108aca7bb75910db12231f5",
    "numeric445.py": "cbdf5e673310383387c7132244586e482f7de730d1eda7485c9f2c4250ab2bac",
    "protocol445.md": "b6e7b19481a23eb96abc6611e04aecc47dc2d5e194a45f1c8b2bdb8ced0a8fa4",
}
PIN = "fe404abd26f2f206c171f39cb7023724a2832a5aba9774befb3458ceafec6efa"
SAMPLES = ("j8p0", "j8x3", "j16p4")
FAULTS = (
    "copysource",
    "inactive",
    "nofence",
    "mask",
    "cross",
    "output",
    "rounding",
    "logistic",
)
HOST = "/bin198/host"


def tags():
    for k in ARMS:
        for i in range(4):
            yield k, i, "part" + k + "a" + str(i)


def inventory():
    names = {
        "begin.json",
        "built.json",
        "host.z",
        "markers.json",
        "errors.json",
        "faults.json",
        "consumed",
        "launch.json",
        "finished.json",
    }
    names.update("scope445cc" + str(i) + ".monitor" for i in range(3))
    for k in SAMPLES:
        names.update(
            ("pre-" + k + ".json", "marker-" + k + ".json", "marker" + k + ".monitor")
        )
    for name in FAULTS:
        names.update(("rejected-" + name + ".json", "fault" + name + ".monitor"))
    for _, _, tag in tags():
        names.update(lead + tag + ".json" for lead in ("use-", "step-", "answer-"))
        names.add(tag + ".monitor")
    return names


def expand(raw):
    packed = raw["check445.z"]
    need(type(packed) is bytes and 0 < len(packed) <= 256 << 10, "bad receipt")
    payload = provenance.prior._bound(packed)
    obj = json.loads(payload)
    need(
        type(obj) is dict and encode(obj) == payload and set(obj) == inventory(),
        "incomplete receipts",
    )
    return {k: base64.b64decode(v, validate=True) for k, v in obj.items()}


class Ledger(provenance.prior.Processes):
    def __init__(self, docs):
        self.elapsed = {}
        self.workers = set()
        self.monitors = {
            k[:-8]: v.decode("ascii") for k, v in docs.items() if k.endswith(".monitor")
        }

    def finish(self):
        need(
            len(self.workers) == len(self.elapsed) == 70
            and set(self.monitors) == set(self.elapsed),
            "bad worker census",
        )
        return {
            "workers": 70,
            "sum_worker_ns": sum(self.elapsed.values()),
            "gpu_time": False,
        }


def program(raw, launch, arm):
    entry = provenance.unpack(raw["entry-" + arm + ".z"])
    jobs = get(raw, "jobs442")
    source = jobs["built-" + arm + "a.json"]
    image = get(raw, "asm-" + arm)["image"]
    need(
        source["arm"] == arm
        and source["cubin"] == image["image"]
        and sha(entry) == image["entry"],
        "entry mismatch",
    )
    p = ir.translate(entry, arm)
    same(
        launch["programs"][arm],
        {
            "arm": arm,
            "entry": sha(entry),
            "ptx": source["ptx"],
            "image": image["image"],
            "meta": p.metadata(),
        },
    )
    return p


def bootstrap(raw, docs, ledger):
    need(
        all(sha(raw[f]) == pin for f, pin in TOOLS.items())
        and sha(docs["launch.json"]) == PIN
        and docs["consumed"] == b"",
        "unregistered study",
    )
    launch = get(docs, "launch")
    for f, pin in launch["bindings"].items():
        data = docs[f[9:]] if f.startswith("scope445/") else raw[f]
        need(sha(data) == pin, "substituted source")
    need(
        launch["order"] == list(ARMS)
        and set(launch["programs"]) == set(ARMS)
        and launch["parts"] == 4
        and not launch["device_run"]
        and not launch["promotion"]
        and launch["vectors"] == get(raw, "expected414")["vectors"]
        and launch["protocol"] == TOOLS["protocol445.md"],
        "wrong design",
    )
    root = Path(__file__).parent
    begin = get(docs, "begin")
    build = get(docs, "built")
    same(
        begin,
        {
            "body": sha((root / "dream_pipeline445.cpp").read_bytes()),
            "parser": sha(Path(ir.__file__).read_bytes()),
            "guard": sha(raw["direct251.py"]),
            "plan": TOOLS["protocol445.md"],
            "recipe": sha(raw["begin419b.json"]),
            "build": TOOLS["build445.py"],
            "extractor": sha(raw["disasm440.py"]),
            "loader": sha(raw["forge440.py"]),
            "simulation": True,
            "t": begin["t"],
        },
    )
    for k, v in begin.items():
        if k != "t":
            same(build[k], v)
    need(
        sha(Path(results.__file__).read_bytes())
        == "485a41cf15f1ee0213882468135261384e5b687a57ab79f582dd5c052cf2abcb"
        and sha(provenance.prior._bound(docs["host.z"])) == build["asm"]
        and digest(build["object"])
        and launch["binary"] == build["binary"]
        and len(build["stages"]) == 3,
        "wrong host",
    )
    args = get(raw, "begin419b")["args"]
    span = sum(
        ledger.accept(item, "scope445cc" + str(i), args[i])
        for i, item in enumerate(build["stages"])
    )
    need(0 < begin["t"] <= build["t"] - span < launch["t"], "host time")
    return launch


def check_markers(docs, ledger, programs):
    markers = get(docs, "markers")
    need(
        sha(docs["markers.json"])
        == "848091cd5cd015202e70aa41e773b65868a933572e727adba8a2a3d8ab1c67dc"
        and markers["instances"] == list(SAMPLES)
        and markers["runner"] == TOOLS["markers445.py"],
        "marker set",
    )
    for arm in SAMPLES:
        row = get(docs, "marker-" + arm)
        plan = get(docs, "pre-" + arm)
        need(
            plan["test"] == markers["runner"]
            and plan["case"] == arm
            and row["matches"] is True
            and row["output"]
            == row["oracle"]
            == markers["expected"][str(ir.gen.path(arm).local.width)],
            "marker failure",
        )
        same(plan["ir"], programs[arm].metadata())
        same({k: row[k] for k in plan}, plan)
        ledger.accept(row["step"], "marker" + arm, [HOST, "0"], row["step"]["stdout"])
        w = ir.gen.path(arm).local.width
        cols = [i % 8 + 1 if w == 8 else (7 - 3 * i) % 16 + 1 for i in range(96)]
        stats = dict(zip(results.COUNTERS, row["counters"], strict=True))
        same(
            {k: stats[k] for k in results.COUNTERS[:-2]}, results.expected(arm, cols, 0)
        )
    plan = get(docs, "errors")
    audit = get(docs, "faults")
    need(
        sha(docs["errors.json"])
        == "ec4a735edb645d16df92c90b7e668e91880edbf53af1dff94663b83a3e65bb9e"
        and plan["predecessor"] == sha(docs["marker-j8p0.json"])
        and audit["first_summary_passed"] is False
        and audit["marker_workers_repeated"] == 0
        and audit["reader"] == TOOLS["probes445.py"]
        and set(audit["observed"]) == set(FAULTS),
        "missing first summary",
    )
    parent = get(docs, "marker-j8p0")
    for name, spec, data in results.perturb(programs["j8p0"]):
        row = get(docs, "rejected-" + name)
        same(plan["variants"][name], spec)
        same(row["spec"], spec)
        observed = audit["observed"][name]
        need(
            row["arm"] == "j8p0"
            and row["name"] == name
            and sha(data) == spec["sha256"]
            and row["rejected"] == observed["reason"],
            "negative input",
        )
        if name in ("cross", "rounding"):
            need(
                row["rejected"] == "unverified CPU experiment (fused stream mismatch)"
                and row["observed"] != parent["output"]
                and row["mismatches"] == observed["mismatch"] > 0
                and row["first"] == observed["first"],
                "missed corruption",
            )
            *values, mask = results.REPORT.unpack(bytes.fromhex(row["trailer"]))
            same(values, parent["counters"])
            stats = dict(zip(results.COUNTERS, values, strict=True))
            facts = results.evaluate(
                stats,
                int.from_bytes(mask, "little"),
                "j8p0",
                programs["j8p0"],
                [i % 8 + 1 for i in range(96)],
                0,
            )
            same(facts, observed["active"])
            output = row["step"]["stdout"]
        else:
            need(
                row["diagnostic"].startswith(
                    "rejected " + spec["reason"] + " sample=0 cta=0 "
                )
                and row["rejected"] == spec["reason"],
                "wrong rejection",
            )
            output = sha(row["diagnostic"].encode("ascii"))
        ledger.accept(row["step"], "fault" + name, [HOST, "0", "probe"], output)
    return {
        "numeric_changes": {
            k: audit["observed"][k]["mismatch"] for k in ("cross", "rounding")
        },
        "checked": len(FAULTS),
        "first_summary_passed": False,
        "repeated": 0,
    }


def replay(raw):
    docs = expand(raw)
    ledger = Ledger(docs)
    launch = bootstrap(raw, docs, ledger)
    programs = {k: program(raw, launch, k) for k in ARMS}
    probes = check_markers(docs, ledger, programs)
    complete = get(docs, "finished")
    proofs = []
    clock = launch["t"]
    table = {}
    for arm, index, tag in tags():
        w = ir.gen.path(arm).local.width
        target = launch["oracle"][str(w)]
        cols = results.active(get(raw, "source_witness")["oracle"]["cases"], w)
        start, end = results.partition(cols, index)
        a, b, expected = target["parts"][index]
        issue = get(docs, "use-" + tag)
        same(issue, {"arm": arm, "index": index, "launch": PIN, "t": issue["t"]})
        step = get(docs, "step-" + tag)
        receipt = get(docs, "answer-" + tag)
        *values, bits = results.REPORT.unpack(bytes.fromhex(step["tail"]))
        need(
            cols == target["columns"]
            and (a, b) == (start, end)
            and step["bytes"] == end - start + results.REPORT.size
            and receipt["bytes"] == end - start
            and receipt["observed"] == expected
            and bits.hex() == receipt["used"]
            and digest(step["sha"]),
            "scope or oracle mismatch",
        )
        stats = dict(zip(results.COUNTERS, values, strict=True))
        same(stats, receipt["stats"])
        facts = results.evaluate(
            stats, int.from_bytes(bits, "little"), arm, programs[arm], cols, index
        )
        same(facts, receipt["activity"])
        cost = ledger.accept(step["step"], tag, [HOST, str(index)], step["sha"])
        need(clock < issue["t"] <= step["t"] - cost, "overlapping execution")
        clock = step["t"]
        proofs.append(
            {"arm": arm, "index": index, "proof": sha(docs["answer-" + tag + ".json"])}
        )
        row = table.setdefault(
            arm,
            {
                "width": w,
                "checked": 0,
                "counters": dict.fromkeys(results.COUNTERS, 0),
                "fused": target["fused"],
                "used": sha(bits),
                "active": facts["visited"],
                "inactive": facts["inactive"],
            },
        )
        need(row["used"] == sha(bits), "path mismatch")
        row["checked"] += (end - start) // 4
        for k, v in stats.items():
            row["counters"][k] += v
    same(complete, {"t": complete["t"], "launch": PIN, "proofs": proofs})
    need(clock < complete["t"] and len(proofs) == 56, "incomplete challenge")
    return {
        "programs": table,
        "partitions": 56,
        "calibration": probes,
        "supervision": ledger.finish(),
        "private_data_included": False,
        "symbolic_activation": True,
        "device_execution": False,
        "serving_qualified": False,
        "g2": False,
        "adopt": False,
    }
