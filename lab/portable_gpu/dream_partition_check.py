"""Audit monitored partition interventions using only conserved evidence."""

import base64
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_partition_design as oracle
from .dream_match import need

same = oracle.same
panels = oracle.panels
archive = panels.archive
check = panels.check
PROTOCOL = "7cbd6d0b126c3f8c108cfaae9c1453e3edec66079a36492ab605df579a954317"
ROOT = Path(oracle.__file__).absolute().parents[2]
VOCAB = 248320
SCOPE = "stock_partition_diagnostic_only"
PLAN = "design404.json"
INPUTS = (
    "record403.py",
    "stage403.py",
    "plan403.py",
    "launch403.py",
    "design403.md",
    "restored403.json",
    "common.py",
    "staged403.json",
    *oracle.ORIGINALS,
)
OUTPUTS = tuple(f"partition404-{i:02}" for i in range(40))


def protocol(raw):
    need(sha(raw[PLAN]) == PROTOCOL, "changed intervention")
    plan = archive.load(raw, "design404")
    same(
        [plan["version"], plan["scope"], plan["binary"], plan["permissions"]],
        [404, SCOPE, oracle.BINARY, oracle.DENY],
    )
    same(plan["agenda"], oracle.planned())
    same(
        plan["disagreements"],
        [{"client": 9, "token": 1, "left": 13845, "right": 235013}],
    )
    same(sorted(plan["inputs"]), sorted(INPUTS))
    for k, v in plan["inputs"].items():
        need(sha(raw[k]) == v, "changed evidence source")
    staged = archive.load(raw, "staged403")
    same(sha(encode(staged)), plan["source"])
    worker = oracle.WORKER.replace(".", "/") + ".py"
    same(plan["worker"], staged[worker])
    for k, v in plan["sources"].items():
        need(sha((ROOT / k).read_bytes()) == v, "source drift")
        if not k.endswith("design.py"):
            same(staged[k], v)
    need(check.number(plan["stamp"]), "missing design timestamp")
    return plan


def _digest(s):
    return type(s) is str and bool(DIGEST.fullmatch(s))


def vector(data, digest):
    """Check all float32s before computing a margin. No object deserialization."""
    import numpy as np

    need(
        type(data) is str and len(data) == 4 * ((4 * VOCAB + 2) // 3), "invalid payload"
    )
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid vector") from exc
    need(
        len(raw) == 4 * VOCAB
        and sha(raw) == digest
        and base64.b64encode(raw).decode() == data,
        "changed output vector",
    )
    values = np.frombuffer(raw, dtype="<f4")
    need(bool(np.isfinite(values).all()), "nonfinite vector")
    return values


def rank(values):
    """Ties go to the lowest index, as in the cold engine."""
    top = int(values.argmax())
    other = values.copy()
    other[top] = -float("inf")
    runner = int(other.argmax())
    return {
        "first": top,
        "second": runner,
        "gap": float(values[top]) - float(values[runner]),
        "rivals": [float(values[k]) for k in (13845, 235013)],
    }


def inspect(doc, expected, baseline):
    """Reconstruct every pick, input, and native boundary independently."""
    same(
        sorted(doc),
        sorted(
            (
                "stage",
                "index",
                "case",
                "spec",
                "identity",
                "tokenization",
                "text_digest",
                "inputs",
                "span",
                "rss_kib",
                "calls",
                "answers",
                "vectors",
            )
        ),
    )
    case, spec = expected
    same([doc["case"], doc["spec"]], [case, spec])
    same(
        [doc["inputs"], doc["text_digest"]],
        [baseline["inputs"], baseline["text_digest"]],
    )
    same(doc["identity"], check.identity("stock"))
    need(
        type(doc["rss_kib"]) is int and 2_500_000 < doc["rss_kib"] <= 8 * 1024**2,
        "footprint",
    )
    check.vector(doc["tokenization"], 2)
    check.vector(doc["span"], 2)
    lo, hi = doc["span"]
    need(doc["tokenization"][0] < doc["tokenization"][1] < lo < hi, "input timing")
    n = len(spec["order"])
    calls = [(p, slots) for p in ("prefill", "decode") for slots in spec[p]]
    need(
        type(doc["calls"]) is list and len(doc["calls"]) == len(calls),
        "missing computation",
    )
    tokens = [[] for _ in range(n)]
    logits = [[] for _ in range(n)]
    last = lo
    for call, (phase, slots) in zip(doc["calls"], calls, strict=True):
        same(
            sorted(call),
            sorted(
                (
                    "phase",
                    "slots",
                    "rows",
                    "outputs",
                    "inputs",
                    "native",
                    "picks",
                    "distributions",
                )
            ),
        )
        check.vector(call["native"], 2)
        begin, end = call["native"]
        need(last < begin < end < hi, "unmeasured or overlapping computation")
        last = end
        same([call["phase"], call["slots"]], [phase, slots])
        need(
            type(call["picks"]) is list
            and type(call["distributions"]) is list
            and len(slots) == len(call["picks"]) == len(call["distributions"]),
            "missing result",
        )
        count = 0
        outputs = []
        hashes = []
        pre = phase == "prefill"
        for slot, token, score in zip(
            slots, call["picks"], call["distributions"], strict=True
        ):
            j = spec["order"][slot]
            need(
                len(tokens[j]) == (0 if pre else 1)
                and type(token) is int
                and 0 <= token < VOCAB
                and _digest(score),
                "unreachable output",
            )
            count += doc["inputs"][j]["length"] if pre else 1
            outputs.append(count - 1)
            hashes.append(doc["inputs"][j]["prompt"] if pre else sha(encode(tokens[j])))
            logits[j].append(score)
            tokens[j].append(token)
        same([call["inputs"], call["outputs"], call["rows"]], [hashes, outputs, count])
    same(tokens, doc["answers"])
    same(logits[spec["target"]], doc["vectors"])
    need(all(len(v) == 2 for v in tokens), "uncovered input")
    return {"tokens": tokens, "logits": logits}


def verify_process(raw, plan, i, doc, record, cache):
    name = OUTPUTS[i]
    same([doc["stage"], doc["index"]], ["stock", i])
    need(
        type(doc["vectors"]) is list
        and len(doc["vectors"]) == 2
        and all(_digest(x) for x in doc["vectors"]),
        "unknown vector key",
    )
    data = []
    for tag in doc["vectors"]:
        if tag not in cache:
            text = archive.unpack(raw[f"values404-{tag}.z"])
            cache[tag] = (text, vector(text, tag))
        data.append(cache[tag][0])
    actual = {**doc, "vectors": data}
    ctrl = panels.prior.verify_process(
        record,
        actual,
        stage="stock",
        index=i,
        name=name,
        binary=oracle.BINARY,
        staged=plan["source"],
        module=oracle.WORKER,
        worker=plan["worker"],
        protocol=PROTOCOL,
    )
    same(
        sorted(record["start"]),
        sorted(
            (
                "source",
                "worker",
                "binary",
                "protocol",
                "argv",
                "mode",
                "index",
                "start",
                "utc",
            )
        ),
    )
    same(sorted(record["end"]), ["end", "receipt", "start"])
    same(
        sorted(ctrl),
        sorted(
            (
                "tag",
                "argv",
                "elapsed_ns",
                "status",
                "children",
                "stderr",
                "stdout",
                "monitor",
            )
        ),
    )
    return ctrl


def check_run(raw, plan, i, record, state):
    """Check a single linked receipt. Advance the clock only after validation."""
    doc = archive.unpack(raw[OUTPUTS[i] + ".z"])
    case, spec = plan["agenda"][i]
    baseline = state["anchors"][case]
    observed = inspect(doc, (case, spec), baseline)
    ctrl = verify_process(raw, plan, i, doc, record, state["cache"])
    need(ctrl["monitor"] not in state["monitors"], "duplicate process")
    begin = record["start"]
    stamp = datetime.fromisoformat(begin["utc"])
    end = record["end"]["end"]
    need(
        stamp.tzinfo is not None
        and stamp.timestamp() > state["utc"]
        and check.number(begin["start"])
        and check.number(end)
        and state["last"]
        < begin["start"]
        < doc["tokenization"][0]
        < doc["span"][1]
        < end
        and doc["span"][1] - doc["span"][0]
        < ctrl["elapsed_ns"]
        <= end - begin["start"],
        "overlapping or incomplete process",
    )
    ranks = [rank(state["cache"][tag][1]) for tag in doc["vectors"]]
    focal = observed["tokens"][spec["target"]]
    same([ranked["first"] for ranked in ranks], focal)
    original = spec["role"] == "original" or (
        case != 9 and spec["role"] in ("A", "AA") and len(spec["decode"]) == 1
    )
    if original:
        same(
            [observed["tokens"], observed["logits"]],
            [baseline["answers"], baseline["logits"]],
        )
    state["last"] = end
    state["utc"] = stamp.timestamp()
    state["monitors"].add(ctrl["monitor"])
    return {
        "case": case,
        "spec": spec,
        "original": original,
        "ranked": ranks,
        "focus": focal,
        "answers": observed,
        "vectors": doc["vectors"],
        "rss_kib": doc["rss_kib"],
        "elapsed_ns": ctrl["elapsed_ns"],
        "calls": len(doc["calls"]),
        "native_ns": sum(c["native"][1] - c["native"][0] for c in doc["calls"]),
    }


def start(raw):
    plan = protocol(raw)
    return plan, {
        "last": plan["stamp"],
        "utc": 0,
        "monitors": set(),
        "cache": {},
        "anchors": oracle.anchors(raw),
    }


def run(raw):
    plan, state = start(raw)
    log = {}
    for part in range(2):
        chunk = archive.unpack(raw[f"monitor404-{part}.z"])
        same(sorted(chunk), OUTPUTS[20 * part : 20 * (part + 1)])
        log.update(chunk)
    same(sorted(log), OUTPUTS)
    rows = [check_run(raw, plan, i, log[name], state) for i, name in enumerate(OUTPUTS)]
    vector_keys = {f"values404-{k}.z" for k in state["cache"]}
    need(
        {k for k in raw if k.startswith("values404-")} == vector_keys
        and {k for k in raw if k.startswith("partition404-")}
        == {name + ".z" for name in OUTPUTS},
        "unregistered partition data",
    )
    return rows, {tag: vals for tag, (_, vals) in state["cache"].items()}, state["last"]
