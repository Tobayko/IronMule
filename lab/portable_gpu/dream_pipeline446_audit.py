"""Audit machine-program replays, including rejected counts and lost attempts.

The input images are offline evidence. This module never compiles or loads
them. No timestamp in the worker evidence is a GPU latency.
"""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline445_audit as ptx
from . import dream_pipeline446_faults as inject
from . import dream_pipeline446_repeat as separate
from .dream_match import need

activity = separate.audit
si = activity.si
link = ptx.provenance
same = link.same
get = link.get
digest = link.digest
ARMS = ptx.ARMS
MARKERS = ("j8p0", "j8x3", "j16p4", "j16x0")
INPUTS = {
    "protocol446.md": "6ed3cc5566ce4a73c1a48100a704335fad5268adb6b4a49d65c201f992572bc6",
    "build446.py": "d728d836ca03adc9e1e4d0bbaf2754eb69b7aa10853b754558b2b9cf2f67e86a",
    "build446.err": "da1c5e83c0e2ee510946a81e6321eb2e688e89f6559934438368ac7d9ae7fff3",
    "smoke446.py": "347f7b4a15126672a8c8a3420427fbfb9310704e9b20b1fde9cdeb624b463c6c",
    "workflow446.py": "ab00dbf730c2e92df5c1e272b04f5511f468e97a9ace598b8b1c5fe27081a838",
    "observe446.py": "83f530fba574df0802ad79de72d2493cfce1422607e9ac39a119427cc214b0ba",
    "reload446.md": separate.PLAN,
    "negative446.py": "d06eca27be574f9b639c2e8981beb372e4354d68a35163cd5e2297c89cc27b3f",
    "addresses446.err": "58d924c1453eb2ceae4c942ac01f4876ffe4007bda049750cf43db66d85daa6f",
    "check445.z": "30faf68d779027a88f1cd489cfdbc69b0f53ccedbde4f3fc2b2e2ba4e4a02719",
    "private445.json": "dcd0a8f29239bddcce3b2fdda0d7f70e94c6bf0a36b96c9b10897973cbe6e7bd",
    "attest445.json": "cf9ffdf48c1b5578eb70e16a5f3d32a715a3c9c9bdb920ae3afa25a4c3d96e75",
}
PIN = "2da0bb1fc29230fc1d65729ede12b6476cf72fdec37dfb81f743ac6219d86449"
STATIC = {
    "first-begin.json": "41f8d4f84ff60b331d459f7045f84da38db0f11828f933cbf3d50277be127483",
    "first-scope446cc0.monitor": "e4301d11158e28345748ffc35c705b9f730bbe8300c1fe75e4d364b0970f1bc4",
    "first-scope446cc0.stderr": "99d9157d9a9e5f468e227d4464216851332d1a7a17d7530e927fee2032be9d14",
    "first-host.cpp": "6e708ea2d4970615fd2c4c20adf7becec7ac1072a8276233bb9a796185d95b23",
    "launch.json": PIN,
    "built.json": "14f36c266393def13df89f8672c35a76bb16d2a50650c261185909f54e2a2ec5",
    "markers.json": "b721b5e0ba2381c2c7b5d3df54823b77300067c807580f54eafc549a68dcf481",
    "negative.json": "e56a766ac7ddd321f0a185d4910c4b0e04a6aa782261545cef74a0d8f54f98f4",
    "faults.json": "dc8184e96524c143634a243c7a80b852a1adc98f14cb0add2b2426e74bb4de81",
    "addresses.json": "fdeb72865b009421eb6736d0e9a80691fbd312bce9e95dcf01efead9ed5b632a",
    "resumed.json": "982812a7914f910c3d68d992f2a5baf4aada6f44ff704d5c8a74842b7cb1e256",
    "step-mj8p2a4.json": "21f5ba01f5d538cc2defa9c90b9e5d9eecadce13146a9da78e9391b4a3efdd45",
    "trace-mj8p2a4.z": "17cf468d4863c9e1a48971ef5883f9194e8dbb29b1c73d905f282fb4e98b7989",
}


def order(full):
    for arm in ARMS:
        yield arm, 4
    if full:
        for arm in ARMS:
            for i in range(4):
                yield arm, i


def inventory(negative, full):
    out = set(STATIC)
    out.update(
        {"begin.json", "host.z", "addresses.spent", "remaining.spent", "numeric.spent"}
    )
    out.update("scope446acc" + str(i) + ".monitor" for i in range(3))
    if full:
        out.add("finished.json")
    for arm in MARKERS:
        out.update(
            (
                "marker-" + arm + ".json",
                "marker-" + arm + ".z",
                "marker" + arm + ".monitor",
            )
        )
    for name in negative:
        out.update(("fault" + name + ".monitor", "rejected-" + name + ".json"))
    for arm, i in order(full):
        tag = "m" + arm + "a" + str(i)
        out.update(
            (
                "use-" + tag + ".json",
                "step-" + tag + ".json",
                "trace-" + tag + ".z",
                "decision-" + tag + ".json",
                tag + ".monitor",
            )
        )
        if arm not in separate.RELOAD:
            out.add("answer-" + tag + ".json")
    return out


def expand(raw):
    packed = raw["check446.z"]
    need(type(packed) is bytes and 0 < len(packed) <= 512 << 10, "bad transcript")
    data = link.prior._bound(packed)
    docs = json.loads(data)
    need(type(docs) is dict and data == encode(docs), "noncanonical archive")
    return {k: base64.b64decode(v, validate=True) for k, v in docs.items()}


class Ledger(ptx.Ledger):
    def __init__(self, docs):
        super().__init__({k: v for k, v in docs.items() if not k.startswith("first-")})
        self.last = 0

    def trial(self, record, tag, part, output, start, end, *, probe=False):
        need(digest(output), "output digest")
        duration = self.accept(
            record, tag, [ptx.HOST, str(part)] + (["probe"] if probe else []), output
        )
        need(self.last <= start <= end - duration and 0 < duration, "overlap")
        self.last = end

    def finish(self):
        need(
            len(self.workers) == len(self.elapsed) == 94
            and set(self.monitors) == set(self.elapsed),
            "bad worker census",
        )
        return {
            "workers": 94,
            "failed_compilers": 1,
            "sum_worker_ns": sum(self.elapsed.values()),
            "failed_compiler_ns": None,
            "gpu_time": False,
        }


def controls(raw, docs, ledger):
    need(
        all(sha(raw[f]) == pin for f, pin in INPUTS.items())
        and all(sha(docs[f]) == pin for f, pin in STATIC.items()),
        "changed inputs",
    )
    parent = ptx.expand(raw)
    pre = get(parent, "launch")
    plan = get(docs, "launch")
    for k, v in plan["bindings"].items():
        data = docs[k[10:]] if k.startswith("scope446a/") else raw[k]
        need(sha(data) == v, "unbound material")
    need(
        plan["pre"] == sha(parent["launch.json"]) == ptx.PIN
        and plan["parts"] == list(range(4))
        and plan["order"] == list(ARMS)
        and plan["vectors"] == pre["vectors"]
        and plan["activity"] == sha(Path(activity.__file__).read_bytes())
        and not plan["device_run"]
        and not plan["promotion"],
        "different program list",
    )
    first = get(docs, "first-begin")
    begin = get(docs, "begin")
    build = get(docs, "built")
    need(
        b"sign-compare" in docs["first-scope446cc0.stderr"]
        and b'"exit-code": 1' in docs["first-scope446cc0.monitor"],
        "lost compiler failure",
    )
    body = Path(__file__).with_name("dream_pipeline446.cpp").read_bytes()
    need(
        body
        == docs["first-host.cpp"].replace(
            b"&& r-neg<first_constant+m.literals",
            b"&& U(r-neg)<first_constant+m.literals",
        )
        and first["t"] < begin["t"],
        "different diagnostic repair",
    )
    same(first, begin | {"t": first["t"], "body": STATIC["first-host.cpp"]})
    same(
        begin,
        {
            "base": {k: v for k, v in get(parent, "begin").items() if k != "t"},
            "body": sha(body),
            "parser": sha(Path(si.__file__).read_bytes()),
            "ir": INPUTS["attest445.json"],
            "plan": INPUTS["protocol446.md"],
            "runner": INPUTS["build446.py"],
            "simulation": True,
            "t": begin["t"],
        },
    )
    for k, v in begin.items():
        if k != "t":
            same(build[k], v)
    need(
        plan["binary"] == build["binary"]
        and sha(link.prior._bound(docs["host.z"])) == build["asm"]
        and digest(build["object"])
        and len(build["stages"]) == 3,
        "host binding",
    )
    args = get(raw, "begin419b")["args"]
    duration = sum(
        ledger.accept(item, "scope446acc" + str(i), args[i])
        for i, item in enumerate(build["stages"])
    )
    need(
        begin["t"] <= build["t"] - duration < get(docs, "markers")["t"],
        "build duration",
    )
    programs = {}
    for arm in ARMS:
        info = get(raw, "asm-" + arm)
        image = info["image"]
        text = link.disassembly(raw, arm)
        need(
            info["step"]["stdout"] == sha(text)
            and image["image"] == pre["programs"][arm]["image"],
            "foreign body",
        )
        program = si.decode(text, image, arm)
        same(
            plan["arms"][arm],
            {
                "arm": arm,
                "program": program.report(),
                "listing": sha(text),
                "image": image["image"],
                "section": image["code"],
            },
        )
        programs[arm] = program
    ledger.last = build["t"]
    return programs, plan, pre


def calibration(docs, programs, plan, ledger):
    m = get(docs, "markers")
    need(
        m["order"] == list(MARKERS)
        and m["source"] == INPUTS["smoke446.py"]
        and ledger.last < m["t"],
        "unplanned calibration",
    )
    ledger.last = m["t"]
    for arm in MARKERS:
        same(m["cases"][arm], plan["arms"][arm])
        p = programs[arm]
        n = si.ir.gen.path(arm).local.width
        cols = [i % 8 + 1 if n == 8 else (7 - 3 * i) % 16 + 1 for i in range(96)]
        report = activity.inflate(docs["marker-" + arm + ".z"], activity.extent(p))
        activity.activity(report, arm, p, activity.ptx.expected(arm, cols, 0))
        job = get(docs, "marker-" + arm)
        need(
            job["matches"] is True
            and job["oracle"] == job["observed"]
            and job["report"] == sha(report)
            and job["test"] == arm,
            "incorrect calibration",
        )
        ledger.trial(
            job["step"], "marker" + arm, 0, job["step"]["stdout"], ledger.last, job["t"]
        )
    need(ledger.last < plan["t"], "unsealed calibration")
    ledger.last = plan["t"]


def negative(docs, programs, ledger):
    plan = get(docs, "negative")
    test = get(docs, "faults")
    todo = list(inject.probes(programs))
    need(
        plan["generator"] == sha(Path(inject.__file__).read_bytes())
        and plan["runner"] == INPUTS["negative446.py"]
        and len(todo) == 17
        and plan["order"] == [name for name, _, _ in todo]
        and test["inputs"] == STATIC["negative.json"]
        and test["all_rejected"] is True
        and ledger.last < plan["t"],
        "bad probe binding",
    )
    ledger.last = plan["t"]
    changes = {}
    for name, spec, data in todo:
        same(spec, plan["probes"][name])
        row = get(docs, "rejected-" + name)
        same(spec, row["spec"])
        need(
            row["reason"] == spec["reason"]
            and sha(data) == spec["sha256"]
            and row["expected"] is test["expected"][name] is True,
            "undetected mutation",
        )
        if spec["reason"] == "numeric":
            need(
                digest(row["oracle"])
                and digest(row["output"])
                and row["output"] != row["oracle"]
                and row["mismatches"] > 0
                and 0 <= row["first"] < row["bytes"] // 4,
                "numeric counterexample",
            )
            output = row["step"]["stdout"]
            changes[name] = row["mismatches"]
        else:
            need(
                row["diagnostic"].startswith("rejected " + spec["reason"] + " "),
                "diagnostic",
            )
            output = sha(row["diagnostic"].encode("ascii"))
        ledger.trial(
            row["step"],
            "fault" + name,
            spec["index"],
            output,
            ledger.last,
            row["t"],
            probe=True,
        )
    need(ledger.last < test["t"], "late evidence")
    ledger.last = test["t"]
    return {
        "checked": len(todo),
        "same_opcodes": sum(int(x["same_opcodes"]) for _, x, _ in todo),
        "numeric_changes": changes,
    }


def sample(docs, plan, pre, program, ledger, arm, i):
    tag = "m" + arm + "a" + str(i)
    receipt = get(docs, "step-" + tag)
    use = get(docs, "use-" + tag)
    same(use, {"index": i, "arm": arm, "t": use["t"], "launch": PIN})
    report = activity.inflate(docs["trace-" + tag + ".z"], activity.extent(program))
    width = si.ir.gen.path(arm).local.width
    if i == 4:
        stream, answer = activity.marker(width)
        same(
            plan["stress"][str(width)],
            {
                "records": sha(stream),
                "count": len(activity.descriptors(width)),
                "expected": sha(answer),
                "size": len(answer),
            },
        )
        expected = activity.address_counts(arm)
        size = len(answer)
        need(sha(answer + report) == receipt["sha"], "changed stress response")
        oracle = sha(answer)
    else:
        bound = pre["oracle"][str(width)]
        cols = bound["columns"]
        a, b, oracle = bound["parts"][i]
        need((a, b) == activity.ptx.partition(cols, i), "wrong numerical partition")
        expected = activity.ptx.expected(arm, cols, i)
        size = b - a
    need(
        receipt["tail"] == sha(report)
        and receipt["observed"] == receipt["oracle"] == oracle
        and receipt["bytes"] == size + len(report),
        "different observation",
    )
    ledger.trial(receipt["step"], tag, i, receipt["sha"], use["t"], receipt["t"])
    decision = separate.diagnose(report, arm, program, expected)
    same(decision, get(docs, "decision-" + tag))
    if decision["strict_counts"]:
        same(decision["diagnostic"], get(docs, "answer-" + tag))
    else:
        need("answer-" + tag + ".json" not in docs, "rejected row passed")
    index = {
        "tag": tag,
        "step": sha(docs["step-" + tag + ".json"]),
        "decision": sha(docs["decision-" + tag + ".json"]),
        "strict": decision["strict_counts"],
    }
    return index, decision, size // 4


def _check_end(docs, name, proofs, ledger):
    doc = get(docs, name)
    same(
        doc,
        {
            "launch": PIN,
            "t": doc["t"],
            "strict": sum(v["strict"] for v in proofs),
            "complete": proofs,
        },
    )
    need(doc["t"] > ledger.last, "missing end")
    ledger.last = doc["t"]


def validate(raw, docs, full):
    ledger = Ledger(docs)
    programs, plan, pre = controls(raw, docs, ledger)
    need(
        set(docs) == inventory(get(docs, "negative")["order"], full)
        and all(
            docs[k] == b""
            for k in ("numeric.spent", "addresses.spent", "remaining.spent")
        ),
        "partial inventory",
    )
    calibration(docs, programs, plan, ledger)
    first = get(docs, "resumed")
    need(
        first["reader"] == sha(Path(separate.__file__).read_bytes())
        and first["runner"] == INPUTS["observe446.py"]
        and first["plan"] == separate.PLAN
        and first["spent"] == list(ARMS[:3])
        and first["passes"] is False,
        "lost prediction failure",
    )
    proofs = []
    observations = {}
    for arm in ARMS:
        sig, decision, size = sample(docs, plan, pre, programs[arm], ledger, arm, 4)
        proofs.append(sig)
        if arm == ARMS[2]:
            need(
                ledger.last < first["t"] and sig["strict"] is False,
                "lost failed reading",
            )
            ledger.last = first["t"]
        verified = decision["diagnostic"]
        observations[arm] = {
            "stress": verified,
            "stress_words": size,
            "counts_match": sig["strict"],
            "failure": decision["failure"],
            "repeated": decision["reload"],
            "selected": False,
        }
    _check_end(docs, "addresses", proofs, ledger)
    probes = negative(docs, programs, ledger)
    if not full:
        return observations, probes
    checks = []
    for arm in ARMS:
        total = 0
        data = []
        for i in range(4):
            sig, decision, size = sample(docs, plan, pre, programs[arm], ledger, arm, i)
            checks.append(sig)
            need(
                sig["strict"] == observations[arm]["counts_match"],
                "nonrepeating prediction",
            )
            total += size
            data.append(decision["diagnostic"])
        width = si.ir.gen.path(arm).local.width
        need(total == {8: 443392, 16: 835584}[width], "numeric coverage")
        observations[arm].update(
            checked=total,
            width=width,
            late_headers=sum(x["header_after_wait"] for x in data),
            counters={
                k: sum(item["stats"][k] for item in data) for k in activity.ptx.COUNTERS
            },
            active_warp_sites=sum(item["active_warp_sites"] for item in data),
            reduction_warp_sites=sum(item["reduction_warp_sites"] for item in data),
            masks=sorted({item["mask"] for item in data}),
        )
    _check_end(docs, "finished", checks, ledger)
    return {
        "programs": observations,
        "supervision": ledger.finish(),
        "failed_build": "host_sign_comparison",
        "checked_partitions": len(checks),
        "negative": probes,
        "known_failures": [k for k, v in observations.items() if not v["counts_match"]],
        "hardware_measurement": False,
        "independent_replications": 0,
        "device_run": False,
        "g2": False,
        "serving_qualified": False,
        "adopt": False,
    }


def replay(raw):
    return validate(raw, expand(raw), True)
