"""Independent accounting for a fixed, request-local redundancy study."""

import re
from datetime import datetime
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha
from ironmule.row_reuse import bounds, partition

from . import dream_joint_archive as frozen
from . import dream_serving332 as processes
from .dream_match import need

live = frozen.live
check = live.check
same = check.same
vector = live.vector
MODULE = "lab.portable_gpu.dream_equal424_worker"
DESIGN = "3e33b83b13ec25f4b7440c35343726e5d1ca5d44f4cf2b91debb10b7078279d6"
CASES = ((55, 55),) * 7 + (
    (55, 26),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    live.CASES[10],
    (137, 137),
)
PARTS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9), (10,), (11,))
SEQUENCE = tuple((a, i) for a in ("stock", "trace") for i in range(len(PARTS)))
MODES = ("both", "capture", "both", "capture", "both", "both")


def process(
    doc,
    record,
    *,
    name,
    args,
    protocol,
    source,
    position,
    stage,
    binary,
    previous,
    first,
    last,
):
    same(sorted(record), ["end", "monitor", "start", "stderr"])
    start, end = record["start"], record["end"]
    ctrl = end["receipt"]
    same(sorted(end), ["end", "receipt", "start"])
    same(
        sorted(ctrl),
        [
            "argv",
            "children",
            "elapsed_ns",
            "monitor",
            "status",
            "stderr",
            "stdout",
            "tag",
        ],
    )
    text = record["stderr"]
    processes._process(ctrl, name, args, record["monitor"], text.encode())
    same(
        start,
        {
            "id": position,
            "phase": stage,
            "start": start["start"],
            "binary": binary,
            "argv": ctrl["argv"],
            "protocol": protocol,
            "source": source,
            "utc": start["utc"],
        },
    )
    when = datetime.fromisoformat(start["utc"])
    need(
        when.tzinfo is not None
        and when.timestamp() > previous[1]
        and check.number(start["start"])
        and check.number(end["end"])
        and previous[0] < start["start"] < first < last < end["end"]
        and end["end"] - start["start"] >= ctrl["elapsed_ns"],
        "nonserial worker",
    )
    need(
        ctrl["stdout"] == sha(encode(doc) + b"\n")
        and end["start"] == sha(encode(start) + b"\n"),
        "unbound response",
    )
    need(
        text.count("attach_threadpool: call")
        == text.count("detach_threadpool: call")
        == 1
        and "matches expectation" in text
        and not re.search(
            r"(?i)fatal|error:|failed|traceback|runtime error|abort|sanitizer|invalid (?:argument|value)|mismatch",
            text.replace("set_abort_callback: call\n", ""),
        ),
        "worker diagnostics",
    )
    return end["end"], when.timestamp()


def _verify_design(raw):
    need(sha(raw["plan424.json"]) == DESIGN, "unknown survey")
    plan = frozen.load(raw, "plan424")
    staged = frozen.load(raw, "staged424")
    same(plan["sequence"], SEQUENCE)
    same(plan["binaries"], {"stock": check.STOCK, "trace": live.BINARY["exact"]})
    need(
        plan["previous"] == frozen.PLAN
        and plan["model"] == check.MODEL
        and plan["worker"]
        == sha((Path(__file__).parent / "dream_equal424_worker.py").read_bytes())
        == staged[MODULE.replace(".", "/") + ".py"]
        and all(
            sha(raw[file]) == plan[key]
            for key, file in (
                ("protocol", "protocol424.md"),
                ("runner", "launch424.py"),
                ("source", "staged424.json"),
                ("rule", "record424.py"),
            )
        ),
        "unbound source",
    )
    return plan


def _sessions(raw):
    plan = _verify_design(raw)
    metadata = live.unpack(raw["monitor424.z"])
    same(sorted(metadata), sorted(f"wave424-{stage}-{i}" for stage, i in SEQUENCE))
    stats, docs = [], {}
    previous = plan["stamp"], 0
    for stage, i in SEQUENCE:
        name = f"wave424-{stage}-{i}"
        record = metadata[name]
        doc = live.unpack(raw[name + ".z"])
        binary = plan["binaries"][stage]
        expected = check.identity("stock")
        expected["native"]["libggml-cpu"] = binary
        same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
        same([doc["stage"], doc["index"], doc["identity"]], [stage, i, expected])
        need(
            check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024,
            "footprint",
        )
        groups = doc["panels"]
        vector(groups, len(PARTS[i]))
        first = groups[0]["records"][0]["trial"]["wave"]["run"][0]
        last = groups[-1]["records"][-1]["trial"]["wave"]["run"][1]
        previous = process(
            doc,
            record,
            name=name,
            args=["-m", MODULE, binary, stage, str(i)],
            protocol=DESIGN,
            source=plan["source"],
            stage=stage,
            position=i,
            binary=binary,
            previous=previous,
            first=first,
            last=last,
        )
        stats.append(record["end"]["receipt"])
        docs[stage, i] = groups
    need(len({c["monitor"] for c in stats}) == len(stats), "duplicate monitor")
    return docs, {
        "workers": len(stats),
        "process_wall_ns": sum(x["elapsed_ns"] for x in stats),
        "peak_rss_kib": max(
            live.unpack(raw[f"wave424-{s}-{i}.z"])["rss_kib"] for s, i in SEQUENCE
        ),
    }


def _classes(values):
    # Fresh canonical labels in the original call order.
    lookup = {}
    return [lookup.setdefault(x, k) for k, x in enumerate(values)]


def _request_partition(sizes, panel, reference):
    entries = panel["records"]
    calls = entries[1]["trial"]["wave"]["calls"][:-1]
    first = entries[1]["equality"]
    vector(first, len(calls))
    same(first, entries[3]["equality"])
    by_position = panel["symbols"]
    vector(by_position, sum(sizes))
    need(
        all(type(k) is int and 0 <= k <= i for i, k in enumerate(by_position)),
        "token ordinals",
    )
    same(by_position, _classes(by_position))
    ordered = sorted(sizes)
    sequence = [
        by_position[sum(ordered[:i]) : sum(ordered[: i + 1])] for i in range(len(sizes))
    ]
    plans = []
    evidence = []
    for call, blocks in zip(calls, first, strict=True):
        vector(blocks, 4)
        width = call["rows"]
        lengths = tuple(ordered[s] for s in call["slots"])
        need(width == sum(lengths), "row boundary")
        tokens = _classes([v for s in call["slots"] for v in sequence[s]])
        for i, node in enumerate(blocks):
            same(sorted(node), ["operand", "result", "verified"])
            same(node["verified"], width * 8192)
            plan = partition(lengths, node["operand"], node["result"])
            plans.append(plan)
            evidence.append(
                {
                    "rows": width,
                    "layer": i,
                    "unique_tokens": len(set(tokens)),
                    "token_partition_matches": tokens == node["operand"],
                    "global": len(set(node["operand"])),
                    "local": len(plan.rows),
                    "tiles": list(plan.tiles(6)),
                }
            )
    samples = []
    for item in entries:
        trial = item["trial"]
        if trial["arm"] == "capture":
            continue
        vector(item["equality"], 0)
        wave = trial["wave"]
        offsets = []
        start, stop = wave["run"]
        for entry in trial["dense"]:
            m = entry["ledger"]
            for j in range(4):
                a, b = live.interval([m[j], m[j + 4]], 3)
                offsets.append((a - start, b - start))
        spans = [(a, b, p) for (a, b), p in zip(offsets, plans, strict=True)]
        complete = bounds(stop - start, spans, width=6)
        need(
            complete["operators_ns"] == reference[len(samples)]["clocks"]["dense"],
            "lost time",
        )
        layers = []
        for k in range(4):
            layers.append(bounds(stop - start, spans[k::4], width=6))
        need(
            sum(row["eligible_ns"] for row in layers) == complete["eligible_ns"],
            "double count",
        )
        samples.append({"whole": complete, "layers": layers})
    vector(samples, 4)
    return {"operators": evidence, "samples": samples}


def score(raw):
    sessions, summary = _sessions(raw)
    stock = {}
    inputs = set()
    report = []
    for stage, part in SEQUENCE:
        cursor = 0
        for data, i in zip(sessions[stage, part], PARTS[part], strict=True):
            same(sorted(data), ["case", "inputs", "records", "symbols"])
            same(data["case"], i)
            sizes = CASES[i]
            vector(data["inputs"], len(sizes))
            for item, n in zip(data["inputs"], sizes, strict=True):
                same(sorted(item), ["length", "prompt"])
                same(item["length"], n)
                need(DIGEST.fullmatch(item["prompt"]), "input")
                if stage == "stock":
                    need(item["prompt"] not in inputs, "duplicate survey prompt")
                    inputs.add(item["prompt"])
            if stage == "stock":
                order = ("off",)
                ref = None
            else:
                order = MODES
                start = stock[i]
                same(
                    [data[k] for k in ("inputs", "symbols")],
                    [start[k] for k in ("inputs", "symbols")],
                )
                ref = start["records"][0]["trial"]["wave"]
            vector(data["records"], len(order))
            controls = []
            markers = []
            for record, mode in zip(data["records"], order, strict=True):
                same(sorted(record), ["equality", "trial"])
                metrics, proof, cursor = live.measure(
                    record["trial"], sizes, stage, mode, ref, cursor
                )
                if mode == "capture":
                    marks = record["trial"]["dense"]
                    vector(record["equality"], len(marks))
                    markers.append(proof)
                else:
                    vector(record["equality"], 0)
                    controls.append(metrics)
            if stage == "stock":
                stock[i] = data
                continue
            same(markers[0], markers[1])
            report.append(
                {
                    "case": i,
                    "sizes": list(sizes),
                    "reference": sha(encode([ref[k] for k in check.KEYS])),
                    **_request_partition(sizes, data, controls),
                }
            )
    need(len(stock) == len(report) == len(CASES), "incomplete survey")
    return {
        "schema": "row-survey/1",
        "design": DESIGN,
        "cases": report,
        "resources": summary,
        "unique_prompts": len(inputs),
        "accuracy": "four_block_logits_tokens_events",
        "adopt": False,
        "device_execution": False,
        "training_labels": 0,
        "g2": False,
    }
