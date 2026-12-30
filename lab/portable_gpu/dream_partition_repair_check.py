"""Audit free greedy feedback after replaying both native switches."""

from datetime import datetime

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_partition_followup as link
from . import dream_router_audit as v88
from .dream_match import need

gate = link.gate
same = gate.same
archive = gate.archive
WORKER = "lab.portable_gpu.dream_partition_repair_worker"
READER = "1610d3c59d719bec2f94dcbd96cb17c6e11994e088d23c30e49d2c1a9c817571"
BINARY = {"stock": gate.oracle.BINARY, "reader": READER}
ARMS = ("stock", "adaptive", "router_only", "adaptive_plus_router")
ROLES = ("A", "B", "AA", "B", "A", "AA")
DENY = gate.oracle.DENY
SCOPE = "isolated_reduced_greedy_two_streams"
load = archive.load


def sequence(full=True):
    for stage in BINARY:
        if stage == "stock" or full:
            for j in range(5):
                yield stage, j, f"remedy407-{stage}-{j}"


def orders(stage):
    for swap in range(2):
        for arm in ARMS if stage == "reader" else ARMS[:1]:
            for role in ROLES:
                yield role, arm, ["equal", 0, 0, arm if role == "B" else "serial", swap]


def one(sample, inputs, mode, lab, last):
    _, _, key = mode
    same(sorted(sample), sorted(("arm", "role", "answers", "case", "span", "steps")))
    same([sample["role"], sample["arm"], sample["case"]["key"]], mode)
    v88.verify(key, sample["case"], lab)
    answers = sample["answers"]
    need(
        type(answers) is list
        and len(answers) == 2
        and all(
            type(v) is list
            and len(v) == 3
            and all(type(t) is int and 0 <= t < gate.VOCAB for t in v)
            for v in answers
        ),
        "missing greedy result",
    )
    streams = sample["case"]["streams"]
    for row, token_ids in zip(streams, answers, strict=True):
        stamps = v88.prev.ends(row)
        same([v[1] for v in stamps], [sha(encode(t)) for t in token_ids])
    ids = [i ^ key[4] for i in range(2)]
    if key[3] == "serial":
        groups = [[i] for i in ids]
    else:
        groups = [ids]
    schedule = [
        (
            [i ^ key[4] for i in group],
            [inputs[k]["prompt"] for k in group],
            55 * len(group),
        )
        for group in groups
    ]
    for j in range(2):
        schedule.append(([0, 1], [sha(encode([answers[i][j]])) for i in ids], 2))
    steps = sample["steps"]
    need(
        type(steps) is list and len(steps) == len(schedule),
        "extra or missing native call",
    )
    gate.check.vector(sample["span"], 2)
    lo, hi = sample["span"]
    need(last < lo < hi, "invalid boundary")
    for step, expected in zip(steps, schedule, strict=True):
        same(sorted(step), ["input", "native", "rows", "slots"])
        same([step["slots"], step["input"], step["rows"]], expected)
        gate.check.vector(step["native"], 2)
        begin, end = step["native"]
        need(lo < begin < end < hi, "overlapping calls")
        lo = end
    return hi


def evaluate(doc, stage, index, prior, receipt):
    same(
        sorted(doc),
        sorted(("stage", "index", "inputs", "identity", "rss_kib", "records")),
    )
    same([doc["stage"], doc["index"]], [stage, index])
    identity = gate.check.identity("stock")
    identity.update(sequences=2, context=512)
    identity["native"]["libggml-cpu"] = BINARY[stage]
    same(doc["identity"], identity)
    need(
        type(doc["rss_kib"]) is int and 2_500_000 < doc["rss_kib"] <= 8 * 1024**2,
        "worker memory",
    )
    inputs = doc["inputs"]
    need(
        type(inputs) is list and len(inputs) == 2 and inputs[0] != inputs[1],
        "unknown inputs",
    )
    for entry in inputs:
        same(sorted(entry), ["length", "prompt"])
        need(
            type(entry["prompt"]) is str and DIGEST.fullmatch(entry["prompt"]),
            "unbound prompt",
        )
        same(entry["length"], 55)
    if index < 2:
        same(inputs, receipt[index])
    if stage == "reader":
        same(inputs, prior["inputs"])
    conditions = list(orders(stage))
    records = doc["records"]
    need(type(records) is list and len(records) == len(conditions), "missing contrasts")
    observed = {}
    last = 0
    count = 0
    for sample, mode in zip(records, conditions, strict=True):
        last = one(sample, inputs, mode, stage == "reader", last)
        count += len(sample["steps"])
        _, _, key = mode
        arm = key[3]
        position = (arm, key[4])
        value = (sample["answers"], sample["case"]["streams"])
        same(observed.setdefault(position, value), value)
        if stage == "reader" and arm in ("serial", "stock"):
            reference = prior["arms"][position]
            same([value[0], v88.prev.public(value[1])], reference)
    return {"inputs": inputs, "arms": observed, "calls": count}


def canonical(raw, protocol):
    need(sha(raw["plan407.json"]) == protocol, "plan mismatch")
    plan = load(raw, "plan407")
    same(
        [plan["revision"], plan["scope"], plan["binaries"], plan["rights"]],
        [407, SCOPE, BINARY, DENY],
    )
    same(plan["jobs"], list(sequence()))
    same(plan["orders"], {k: list(orders(k)) for k in BINARY})
    for k, v in plan["inputs"].items():
        same(sha(raw[k]), v)
    for k, v in plan["sources"].items():
        same(sha((gate.ROOT / k).read_bytes()), v)
    staged = load(raw, "staged406")
    same(sha(encode(staged)), plan["source"])
    same(plan["worker"], staged["lab/portable_gpu/dream_partition_repair_worker.py"])
    advice = load(raw, "advice405")
    same(advice["pairs"], plan["selected"])
    need(
        gate.check.number(plan["stamp"])
        and advice["advice"]["diagnosis"] == "prefill_pairing"
        and not any(advice["advice"][k] for k in link.reduction.RESTRICTED),
        "diagnosis unsupported",
    )
    return plan


def _original(result, pairs):
    # Compare both members after reduction. Retain the effect of many-to-two
    # context change on the second vector separately from the token question.
    report = []
    for i, case in enumerate((7, 9)):
        target = 9
        pair = pairs[i]["inputs"]
        cells = [
            v
            for v in result["cells"]
            if v["case"] == case and v["split"] == (case == 9)
        ]
        need(len(cells) == 2, "missing anchor")
        slot = 0 if i == 0 else 1
        for item in cells:
            kind = "stock" if item["joint"] else "serial"
            for swap in range(2):
                answers, streams = pairs[i]["arms"][kind, swap]
                ends = v88.prev.ends(streams[slot])
                same(answers[slot][:2], item["answer"])
                same(ends[0][0], item["digests"][0])
                report.append(
                    {
                        "case": case,
                        "client": target,
                        "pair": pair,
                        "arm": kind,
                        "swap": swap,
                        "same_prefill": True,
                        "same_answers": True,
                        "same_second_logits": ends[1][0] == item["digests"][1],
                    }
                )
    return report


def evidence(raw, protocol, full):
    plan = canonical(raw, protocol)
    entries = archive.unpack(raw["process407.z"])
    same(sorted(entries), sorted(name for _, _, name in sequence(full)))
    seen = set()
    last, wall = plan["stamp"], 0
    decision = None
    clean = []
    probe = []
    resources = {"processes": 0, "elapsed_ns": 0, "calls": 0, "peak_kib": 0}
    for stage, index, name in sequence(full):
        meta = entries[name]
        obj = archive.unpack(raw[name + ".z"])
        ctrl = gate.panels.prior.verify_process(
            meta,
            obj,
            stage=stage,
            index=index,
            name=name,
            binary=BINARY[stage],
            staged=plan["source"],
            module=WORKER,
            worker=plan["worker"],
            protocol=protocol,
        )
        need(ctrl["monitor"] not in seen, "reused process")
        seen.add(ctrl["monitor"])
        when = datetime.fromisoformat(meta["start"]["utc"])
        start = meta["start"]["start"]
        end = meta["end"]["end"]
        first = obj["records"][0]["span"][0]
        final = obj["records"][-1]["span"][1]
        need(
            when.tzinfo is not None
            and when.timestamp() > wall
            and gate.check.number(start)
            and gate.check.number(end)
            and last < start < first < final < end
            and final - first < ctrl["elapsed_ns"] <= end - start,
            "unaccounted process",
        )
        if stage == "reader":
            need(decision is not None, "premature use of reader")
            gate_doc = load(raw, "gate407")
            same(gate_doc["decision"], decision)
            need(
                gate.check.number(gate_doc["stamp"])
                and decision["end_ns"] < gate_doc["stamp"] < start,
                "missing stock controls",
            )
            same(meta["start"]["gate"], sha(raw["gate407.json"]))
        else:
            same(meta["start"]["gate"], None)
        row = evaluate(
            obj,
            stage,
            index,
            None if stage == "stock" else clean[index],
            plan["selected"],
        )
        resources["calls"] += row["calls"]
        resources["processes"] += 1
        resources["elapsed_ns"] += ctrl["elapsed_ns"]
        resources["peak_kib"] = max(resources["peak_kib"], obj["rss_kib"])
        if stage == "stock":
            clean.append(row)
            if index == 4:
                keys = [p["prompt"] for row in clean for p in row["inputs"]]
                need(len(keys) == 10 and len(set(keys)) == 9, "unmatched test pairs")
                decision = {
                    "protocol": protocol,
                    "end_ns": end,
                    "reduction": _original(load(raw, "attest405"), clean),
                    "rights": DENY,
                }
        else:
            probe.append(row)
        wall, last = when.timestamp(), end
    need(decision is not None, "missing reduction")
    return decision, clean, probe, {**resources, "end_ns": last}
