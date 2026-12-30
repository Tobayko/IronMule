"""Re-establish graph observer lineage and the failed first capture without executing it."""

import json
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_ledger450_build as observer
from . import dream_ledger450_verify as tech
from .dream_match import need

same = tech.same
load = tech.load
EARLY = "316593be533d6af0138f53d486bb58a33be7f6d04cc20de3630640ba5dea0ae4"
INITIAL = "ff8a3cb8df68e4de5a6728da5ef23a835d339b4a0a1f253ed25e80086552ce16"
OLD = "825da42e4da93132692c71f8550bfab3725607160c77d49119c727babc95f28b"


def _compile(raw, descriptor, mode, after):
    tag = f"build450-{mode}"
    row = load(raw, tag)
    same(sorted(row), ["control", "end", "receipt", "sanitizer", "source", "start"])
    ctl = row["control"]
    code = observer.compiler()
    args = ["-c", code, mode]
    tech.prior.study.survey.processes._process(
        ctl, tag, args, raw[tag + ".monitor"].decode("ascii"), b""
    )
    need(
        after < row["start"] < row["end"]
        and row["end"] - row["start"] >= ctl["elapsed_ns"],
        "build overlap",
    )
    parent = load(raw, "build425-" + mode)
    links = observer.pins(parent, mode)
    before = parent["receipt"]
    same(descriptor["inputs"][mode], links)
    same(row["source"], INITIAL)
    same(row["sanitizer"], mode == "checked")
    doc = row["receipt"]
    expected = {
        "unit": "ggml-cpu.c",
        "source": observer.OBSERVER,
        "binary": tech.BINARY["checked" if mode == "checked" else "observer"],
        "objects": before["objects"],
        "reference": before["binary"],
        "sanitizer": mode == "checked",
        "linked": links,
        "object": doc["object"],
    }
    same(doc, expected)
    target = raw[tag + ".stdout"]
    need(
        sha(target) == ctl["stdout"]
        and target == (json.dumps(expected) + "\n").encode()
        and doc["binary"] != doc["reference"]
        and doc["object"] != links["cpu.o"],
        "changed compiler receipt",
    )
    return (
        row["end"],
        ctl["elapsed_ns"],
        {
            mode + ".o": doc["object"],
            mode + ".so": doc["binary"],
            mode + "-parent.so": doc["reference"],
            **{mode + "-" + key: value for key, value in links.items()},
        },
    )


def _image(raw, pins):
    record = load(raw, "native450")
    need(not record["executed"] and record["private"] is True, "archive policy")
    same(sorted(record["files"]), sorted(pins))
    cursor = 0
    for name in sorted(pins):
        f = record["files"][name]
        same(f["sha256"], pins[name])
        need(
            f["base"] == cursor and tech.check.number(f["length"]),
            "non-contiguous private object",
        )
        cursor += f["length"]
    need(
        cursor == record["expanded_bytes"]
        and 0 < record["compressed_bytes"] < cursor
        and len(pins) == 14,
        "incomplete native archive",
    )
    return record["sha256"]


def _lineage(raw, descriptor):
    for k, pin in observer.INPUTS.items():
        same(sha(raw[k]), pin)
    before = raw["record425.py"]
    for old, new in (
        (b"dream_equal425_cpu", b"dream_ledger450_build"),
        (b"dream_equal426_worker", b"dream_ledger450_worker"),
    ):
        need(before.count(old) == 1, "wrong guard change")
        before = before.replace(old, new)
    same(sha(before), descriptor["guard"])
    need(
        raw["record450.py"] == before and sha(raw["staged428.json"]) == OLD,
        "altered guard or parent source",
    )
    stage = load(raw, "staged428")
    for module, key in ((observer.trace, "hooks"), (observer, "generator")):
        src = Path(module.__file__)
        name = "lab/portable_gpu/" + src.name
        same(sha(src.read_bytes()), descriptor[key])
        need(name not in stage, "observer collision")
        stage[name] = descriptor[key]
    same(load(raw, "staged450"), stage)
    for k, path in (
        ("staged", "staged450.json"),
        ("runner", "build450.py"),
        ("protocol", "protocol450.md"),
        ("memory", "restored450.json"),
    ):
        same(sha(raw[path]), descriptor[k])
    same(descriptor["compiler"], sha(observer.compiler().encode()))
    same(descriptor["sequence"], ["checked", "release"])
    same(descriptor["source"], observer.trace.PARENT)
    need(not descriptor["adopt"], "unsupervised build")
    return stage


def _incomplete(raw, plan):
    # The first model process exited normally. Its host harness discarded
    # the stock-only output before saving it. Retain the failure, never score it.
    key = "tech450-stock-0"
    same(
        sorted(plan["failed"]),
        sorted((key + "-start.json", key + ".stderr", key + ".monitor")),
    )
    for name, pin in plan["failed"].items():
        same(sha(raw[name]), pin)
    need(
        key + ".z" not in raw and key + "-end.json" not in raw,
        "scored incomplete capture",
    )
    start = load(raw, key + "-start")
    early = load(raw, "plan450")
    same(
        [start["binary"], start["phase"], start["protocol"], start["id"]],
        [tech.BINARY["stock"], "stock", EARLY, 0],
    )
    same(sha(raw["launch450.py"]), early["runner"])
    same(sha(raw["recover450.py"]), plan["runner"])
    same(plan["previous"], EARLY)
    need(
        early["stamp"] < start["start"] < plan["stamp"]
        and b"matches expectation" in raw[key + ".stderr"],
        "missing technical rejection",
    )
    tech.prior.study.survey.processes._monitor(raw[key + ".monitor"].decode("ascii"))
    for j in set(early) - {"stamp", "runner"}:
        same(early[j], plan[j])


def replay(raw):
    for path, pin in (
        ("begin450", INITIAL),
        ("plan450", EARLY),
        ("probe450", tech.PIN),
    ):
        same(sha(raw[path + ".json"]), pin)
    descriptor = load(raw, "begin450")
    stage = _lineage(raw, descriptor)
    after = descriptor["stamp"]
    pins = {}
    total = 0
    for mode in descriptor["sequence"]:
        after, elapsed, entries = _compile(raw, descriptor, mode, after)
        total += elapsed
        pins.update(entries)
    native = _image(raw, pins)
    probe = load(raw, "probe450")
    need(after < load(raw, "plan450")["stamp"], "premature response")
    _incomplete(raw, probe)
    for k, pin in probe["source"].items():
        same(sha(raw[k]), pin)
    key = "lab/portable_gpu/dream_ledger450_worker.py"
    same(load(raw, "linked450"), stage | {key: probe["worker"]})
    same(sha(raw["linked450.json"]), probe["staged"])
    same(sha((Path(__file__).parent / Path(key).name).read_bytes()), probe["worker"])
    same(probe["sandbox"], descriptor["guard"])
    same(probe["model"], tech.check.MODEL)
    return {
        "build_ns": total,
        "native_archive": native,
        "files": len(pins),
        "compiler_runs": 2,
        "unscored_stock_capture": 1,
        "control_binary_identical": True,
        "adopt": False,
    }
