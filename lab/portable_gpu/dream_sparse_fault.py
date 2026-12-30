"""Reconstruct the failed reference and two single-variable interventions."""

from ironmule._experience_store import encode, sha

from . import dream_sparse_archive as old
from .dream_match import need

same = old.same
load = old.load
FILES = (
    "wave350-stock-0-start.json",
    "wave350-stock-0-end.json",
    "wave350-stock-0.monitor",
    "wave350-stock-0.stderr",
    "wave350-stock-0.z",
    "wave350-checked-0-start.json",
    "wave350-checked-0.monitor",
    "wave350-checked-0.stderr",
    "record_fault350.py",
    "record_origin351.py",
    "fault350.py",
    "origin351.py",
    "pre351.md",
    *(
        f"{test}-{kind}.{ext}"
        for test in ("boundary350", "origin351")
        for kind in ("checked", "release")
        for ext in ("json", "monitor")
    ),
)
WITNESS = "ccf511fdefd8e464e381f943a5a0978a263afbc2509da905a0d5adcc1790e5c1"
TABLE = "b636c5716ff84d972782faf02d0194cb8951526bea4cc487082feb47b1860ddf"


def failed(raw, plan, staged):
    """Distinguish a preflight failure from an unfavorable time comparison."""
    same(
        sorted(k for k in raw if k.startswith("wave350-")),
        sorted(k for k in FILES if k.startswith("wave350-")),
    )
    need(
        "qualified350.json" not in raw
        and "receipts350.json" not in raw
        and sha(encode({name: sha(raw[name]) for name in FILES})) == WITNESS,
        "failure history changed",
    )
    name = "wave350-stock-0"
    record = {
        "start": load(raw, name + "-start"),
        "end": load(raw, name + "-end"),
        "stderr": raw[name + ".stderr"].decode(),
        "monitor": raw[name + ".monitor"].decode(),
    }
    doc = old.panel.delivery.unpack(raw[name + ".z"])
    ctrl = old.verify_process(
        record,
        doc,
        stage="stock",
        index=0,
        name=name,
        binary=plan["binaries"]["stock"],
        staged=staged,
        module=old.MODULE,
        worker=plan["worker"],
        protocol=old.PLAN,
    )
    old.panel.inspect(doc, "stock", 0, None)
    halted = load(raw, "wave350-checked-0-start")
    need(
        plan["stamp"]
        < record["start"]["start"]
        < record["end"]["end"]
        < halted["start"]
        and halted["binary"] == plan["binaries"]["checked"]
        and halted["source"] == staged
        and halted["qualified"] is None
        and halted["worker"] == plan["worker"]
        and halted["protocol"] == old.PLAN
        and raw["wave350-checked-0.monitor"].endswith(b'{ "exit-code": 1 }\n')
        and b"edge = stress(lib)" in raw["wave350-checked-0.stderr"]
        and raw["wave350-checked-0.stderr"].endswith(
            b"(failed sparse numeric or red-zone check)\n"
        ),
        "wrong failure site",
    )
    return halted["start"], ctrl["elapsed_ns"]


def conditions(phases):
    """Crossover within the same process, then a second, idempotent init."""
    cold, hot, repeat = phases
    same(repeat, hot)
    same(cold["table"], {"nonzero": 0, "wrong": 65535, "digest": sha(bytes(4 * 65536))})
    same(hot["table"], {"nonzero": 65534, "wrong": 0, "digest": TABLE})
    warm = []
    failures = []
    need(len(cold["frames"]) == len(hot["frames"]) == 7, "missing widths")
    for n, (before, after) in enumerate(
        zip(cold["frames"], hot["frames"], strict=True), 1
    ):
        need(
            before["inputs"] == after["inputs"]
            and before["output"] == sha(bytes(n * 8 * 2048 * 4))
            and before["nonzero"] == before["first"] == 0
            and after["first"] == 63 * 128 * 256
            and after["nonzero"] == n * 15216,
            "changed synthetic inputs or invalid known answer",
        )
        for arm in range(9):
            count = n * 7608 if arm else 0
            failures.append([n, arm, n, [count, 0], [count, 0]])
            warm.append([n, arm, n, [0, 0], [0, 0]])
    same(cold["rows"], failures)
    same(hot["rows"], warm)
    return hot["frames"]


def intervention(raw, plan, staged):
    last, cost = failed(raw, plan, staged)
    installed = load(raw, "staged350")
    installed[old.MODULE.replace(".", "/") + ".py"] = plan["worker"]
    witnesses = {}
    controls = []
    for tag, name in (("boundary350", "diagnose"), ("origin351", "origin")):
        module = "lab.portable_gpu.dream_sparse_" + name
        code = sha((old.ROOT / f"dream_sparse_{name}.py").read_bytes())
        manifest = sha(encode({**installed, module.replace(".", "/") + ".py": code}))
        for kind, stage in (("checked", "checked"), ("release", "exact")):
            key = tag + "-" + kind
            packet = load(raw, key)
            ctrl = packet["receipt"]
            check = packet["diagnostic"]
            binary = plan["binaries"][stage]
            old.trace.prior._process(
                ctrl,
                key,
                ["-m", module, binary, kind, "0"],
                raw[key + ".monitor"].decode(),
                b"",
            )
            need(
                packet["code"] == code
                and packet["manifest"] == manifest
                and ctrl["stdout"] == sha(encode(check) + b"\n")
                and last < packet["start"] <= packet["end"] - ctrl["elapsed_ns"]
                and check["model_execution"] is check["adopt"] is check["g2"] is False
                and check["timing_labels"] == 0,
                "unverified intervention",
            )
            identity = old.panel.check.identity("stock")["native"]
            identity["libggml-cpu"] = binary
            same(check["native"], identity)
            last = packet["end"]
            cost += ctrl["elapsed_ns"]
            controls.append(ctrl["monitor"])
            if tag == "boundary350":
                witnesses[kind] = check["rows"]
            else:
                phases = check["phases"]
                same(witnesses[kind], phases[0]["rows"])
                witnesses[kind] = conditions(phases)
    same(witnesses["checked"], witnesses["release"])
    need(len(set(controls)) == 4, "duplicated worker")
    return {
        "witness": WITNESS,
        "protocol": old.PLAN,
        "scope": "synthetic_Q5_reference_on_this_CPU_before_engine_load",
        "failure": "uninitialized_cpu_reference",
        "evidence": "intervention_on_two_builds_same_machine",
        "trigger": "ggml_cpu_init_before_synthetic_dot",
        "frames": witnesses["checked"],
        "table": TABLE,
        "values_per_program": 458752,
        "errors_before_per_program": 426048,
        "errors_after_per_program": 0,
        "cost_ns_excluding_failed_process": cost,
        "failed_elapsed_ns": None,
        "end": last,
        "transfer": False,
        "action": "quarantine_V350",
        "timing_labels": 0,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }
