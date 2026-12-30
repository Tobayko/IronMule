"""Offline replay of the bounded CPU builds and complete cold-wave experiment.

The archive contains inert data. No worker, DSO, model, driver, command,
network address, account or live journal is opened during replay.
"""

import json
import re
import zlib
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_serving330 as build
from . import dream_serving331 as report
from . import dream_serving331_check as check
from .dream_match import need

PLAN = "558178204902d014f5e7634c5b723df9dc2b3401e039affde1761876c94a1779"
UNIT = "807439382e6f457e308215d7884392c008317133c7f984ab15fb5318c6fb3f2d"
PYTHON = "89ed7cba8c1480f17887a7e5d83a15cd9022df1e1e91c99e30953d52a10efd2f"
ROOT = Path(__file__).parent
NAMESPACES = ("cgroup", "ipc", "mnt", "net", "pid", "uts")
ORDER = (0, 1, 2, 3, 2, 3, 0, 1, 1, 0, 3, 2)
ABSOLUTE = tuple(chunk + 4 * (pos // 4) for pos, chunk in enumerate(ORDER))
CONTINUATION = "dc49ba380ed5e25641368644677fd220c3b051147114a2eb708d8dea3dfa7f56"
MODULE = "lab.portable_gpu.dream_serving330_worker"
LIMIT = 2 << 20


def pack(records):
    plain = encode(records) + b"\n"
    need(len(plain) <= LIMIT, "oversize")
    return zlib.compress(plain, 6)


def unpack(blob):
    need(type(blob) is bytes and 0 < len(blob) <= LIMIT, "archive length")
    z = zlib.decompressobj()
    try:
        plain = z.decompress(blob, LIMIT + 1)
    except zlib.error as exc:
        raise ValueError("invalid experiment compression") from exc
    need(
        z.eof and len(plain) <= LIMIT and not z.unused_data and not z.unconsumed_tail,
        "incomplete or trailing data",
    )
    records = json.loads(plain)
    need(encode(records) + b"\n" == plain, "noncanonical experiment")
    return records


def tags():
    for stage in ("stock", "checked", "exact", "timed"):
        for i in (
            ABSOLUTE
            if stage == "timed"
            else (0, 3, 1, 2)
            if stage == "stock"
            else range(4)
        ):
            yield stage, i, f"wave330-{stage}-{i}"


def load(raw, label):
    data = raw[label + ".json"]
    obj = json.loads(data)
    need(encode(obj) + b"\n" == data, "noncanonical metadata")
    return obj


def _monitor(text):
    need(
        type(text) is str
        and len(text) <= 4096
        and text.endswith("\n")
        and text.count("\n") == 2,
        "exit frames",
    )

    def fields(pairs):
        need(len(pairs) == len(dict(pairs)), "repeated monitor key")
        return dict(pairs)

    start, stop = (json.loads(k, object_pairs_hook=fields) for k in text.splitlines())
    check.same(stop, {"exit-code": 0})
    need(
        set(start) == {"child-pid", *(f"{key}-namespace" for key in NAMESPACES)}
        and all(check.number(v) for v in start.values())
        and len(set(start.values())) == len(start),
        "unverified namespaces",
    )
    return sha(text.encode())


def _process(doc, tag, args, monitor, stderr):
    check.same(doc["status"], 0)
    check.same(doc["children"], [])
    need(
        doc["tag"] == tag
        and doc["argv"] == sha(encode(["/venv/bin/python", "-B", *args]))
        and check.number(doc["elapsed_ns"])
        and doc["elapsed_ns"] <= 240_000_000_000
        and doc["monitor"] == _monitor(monitor)
        and sha(stderr) == doc["stderr"],
        "wrong process",
    )


def provenance(raw):
    config = load(raw, "preregister331")
    need(sha(raw["preregister331.json"]) == PLAN, "unknown preregistration")
    for name, value in config["sealed"].items():
        data = (ROOT / name).read_bytes() if name.startswith("dream_") else raw[name]
        need(sha(data) == value, "different program")
    source = load(raw, "source330")
    need(
        source["unit"] == UNIT
        and source["upstream"] == build.build.PIN
        and source["staged"] == sha(raw["staged330.json"])
        and source["legacy"] == build.gen.LEGACY
        and source["packet"] == sha(raw["packet.json"]) == build.gen.PACKET
        and source["program"] == sha(build.legacy.PROGRAM.encode())
        and source["sandbox"] == sha(raw["record330.py"]),
        "inconsistent build inputs",
    )
    worker = config["sealed"]["dream_serving330_worker.py"]
    manifest = load(raw, "staged330")
    manifest["lab/portable_gpu/dream_serving330_worker.py"] = worker
    need(sha(encode(manifest)) == PYTHON, "unbound staged tree")
    elapsed = 0
    for option in ("checked", "release"):
        tag = "build330-" + option
        item = load(raw, tag)
        check.same(item["sanitizer"], option == "checked")
        need(item["source"] == sha(raw["source330.json"]), "wrong build")
        control = item["control"]
        _process(
            control,
            tag,
            ["-c", build.legacy.PROGRAM, option],
            raw[tag + ".monitor"].decode(),
            b"",
        )
        receipt = {
            "unit": "repack.cpp",
            "source": UNIT,
            "objects": build.build.native.OBJ_HASH,
            "binary": check.CHECKED if option == "checked" else check.RELEASE,
        }
        check.same(receipt, item["receipt"])
        # _compile prints the insertion order of its fields.
        wire = {k: receipt[k] for k in ("unit", "source", "binary", "objects")}
        need(
            sha((json.dumps(wire) + "\n").encode()) == control["stdout"],
            "unbound compiler stdout",
        )
        elapsed += control["elapsed_ns"]
    return config, worker, elapsed


def evidence(raw):
    config, worker, build_ns = provenance(raw)
    passed = load(raw, "qualified330")
    records = {s: [None] * (12 if s == "timed" else 4) for s in check.BINARY}
    continuation = load(raw, "continuation332")
    need(
        sha(raw["continuation332.json"]) == CONTINUATION
        and continuation["plan"] == PLAN
        and continuation["completed"] == 4
        and continuation["repeat"] == 0
        and continuation["correction"] == sha(raw["continue332.py"])
        and continuation["stop"]
        == load(raw, "faults332")[2]["hash"]
        == "f203e5a54ba0b40e6e2c4cd1b028e43368027318b8e4506fa8fb2047375792e4"
        and continuation["schedule"] == list(ABSOLUTE)
        and sorted(ABSOLUTE) == list(range(12)),
        "changed continuation",
    )
    retained = {}
    previous = last_utc = elapsed = 0
    correct = {}
    monitors = set()
    for stage, index, name in tags():
        part = unpack(raw[name + ".z"])
        need(
            set(part) == {"start", "end", "result", "stderr", "monitor"},
            "unknown panel fields",
        )
        begin, end, doc = part["start"], part["end"], part["result"]
        ctrl = end["receipt"]
        _process(
            ctrl,
            name,
            ["-m", MODULE, check.BINARY[stage], stage, str(index)],
            part["monitor"],
            part["stderr"].encode(),
        )
        need(ctrl["monitor"] not in monitors, "duplicate exit")
        monitors.add(ctrl["monitor"])
        output = encode(doc) + b"\n"
        need(
            sha(output) == ctrl["stdout"]
            and sha(encode(begin) + b"\n") == end["start"]
            and begin["argv"] == ctrl["argv"]
            and begin["source"] == PYTHON
            and begin["worker"] == worker
            and begin["binary"] == check.BINARY[stage]
            and begin["mode"] == stage
            and type(begin["index"]) is int
            and begin["index"] == index
            and begin["protocol"] == (PLAN if stage == "timed" else None),
            "unbound session",
        )
        log = part["stderr"]
        need(
            log.count("attach_threadpool: call")
            == log.count("detach_threadpool: call")
            == 1
            and "matches expectation" in log
            and not re.search(
                r"(?i)fatal|error:|failed|traceback|runtime error|abort|sanitizer|invalid (?:argument|value)|mismatch",
                log.replace("set_abort_callback: call\n", ""),
            ),
            "runtime error",
        )
        started = begin["start"]
        now = datetime.fromisoformat(begin["utc"])
        need(
            check.number(started)
            and check.number(end["end"])
            and now.tzinfo is not None
            and now.timestamp() > last_utc
            and previous < started < doc["groups"][0]["preparation"][0]
            and doc["groups"][-1]["records"][-1]["run"][1] < end["end"]
            and end["end"] - started >= ctrl["elapsed_ns"]
            and doc["rss_kib"] <= config["plan"]["max_rss_kib"],
            "overlap, container time or footprint",
        )
        if stage == "timed":
            if index < 4:
                need(end["end"] < continuation["t0"], "repeated first cycle")
                for suffix, value in (
                    (".json", doc),
                    ("-start.json", begin),
                    ("-end.json", end),
                ):
                    retained[name + suffix] = sha(encode(value) + b"\n")
                for field in ("stderr", "monitor"):
                    retained[name + "." + field] = sha(part[field].encode())
            else:
                need(started > continuation["t0"], "unbound continuation")
            need(
                config["t0"] < started and datetime.fromisoformat(config["utc"]) < now,
                "early test",
            )
        else:
            need(
                end["end"] < config["t0"]
                and now < datetime.fromisoformat(config["utc"]),
                "late reference",
            )
            for suffix, data in (("", doc), ("-start", begin), ("-end", end)):
                correct[name + suffix + ".json"] = sha(encode(data) + b"\n")
        elapsed += ctrl["elapsed_ns"]
        previous, last_utc = end["end"], now.timestamp()
        records[stage][index] = doc
    check.same(retained, continuation["old"])
    check.same(passed["pieces"], correct)
    need(
        passed["guard"] == config["sealed"]["dream_serving331_check.py"]
        and len(monitors) == 24
        and config["order"] == list(ORDER),
        "missing controller",
    )
    return (
        config,
        passed["score"],
        records,
        {"build_ns": build_ns, "process_wall_ns": elapsed, "workers": len(monitors)},
    )


def analyze(raw):
    config, audit, records, cost = evidence(raw)
    prior = [load(raw, k) for k in ("assessment", "comparison111", "decision310")]
    score, contrasts = report.assess(**records, plan=config["plan"], prior=prior)
    check.same(score["check"], audit)
    need(encode(score) + b"\n" == raw["result331.json"], "different result")
    return score, contrasts, records, cost
