"""Independent four-block crossover accounting for both orders and the holdout.

No measurement from an observer has a serving or promotion path here.
Only validated events can leave the receipt reader.
"""

from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_ledger450_faults as faults
from .dream_match import need

tech = faults.verified
same = tech.same
load = tech.load
PLAN = "c353cbe508b1fd01ff0acca96536e675aa33fec2ff50c9abb69744c1e1b9b409"
MODULE = "lab.portable_gpu.dream_ledger451_worker"
BINARY = {**tech.BINARY, "timed": tech.BINARY["observer"]}
CASES = (
    (55, 55),
    (55, 26),
    (26, 26),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
    (149, 149),
    (64, 64),
    (55, 55),
    (65, 65),
    (17, 37),
    (31, 31),
    (26, 55),
    (55, 55),
    (79, 19, 79, 115),
    (43, 35, 43, 59, 61, 24, 107, 24, 59, 52, 61, 35, 66, 33, 33, 52),
)
PARTS = ((0, 1, 2, 3), (4, 6), (5,), (7, 8, 9, 10), (11, 12, 13, 14), (15,))
DISCOVERY = tuple(range(9))
HOLDOUT = tuple(range(9, 16))
PROBE = tuple(
    (s, i) for s in ("stock", "baseline", "checked", "observer") for i in range(6)
)
TIMED = tuple(("timed", i) for i in range(12))
SUFFIX = ("-start.json", "-end.json", ".monitor", ".stderr", ".z")


def order(tag, i, cycle):
    modes = ("both", "bundle") if i % 2 == cycle else ("bundle", "both")
    if tag == "stock":
        return [("off", False)]
    if tag == "baseline":
        return [(m, False) for m in ("capture", *modes)]
    if tag == "checked":
        return [(m, True) for m in modes]
    if tag == "observer":
        return [(m, t) for m in modes for t in (False, True)]
    need(tag == "timed", "unknown panel")
    return [(m, idx in (1, 3)) for m in modes for idx in range(6)]


def name(stage, index):
    return f"wave451-{stage}-{index}"


def history(raw):
    listing = raw["prior450.list"]
    need(
        sha(listing)
        == "c3b4b844d973589a1271fd4a5d63ca76072f91bd7b4ac5d5bd714abd281c1f0c",
        "unknown exclusion set",
    )
    previous = {}
    for line in listing.decode("ascii").splitlines():
        pin, key = line.split()
        need(key.startswith("history/") and sha(raw[key]) == pin, "substituted history")
        previous[Path(key).name] = raw[key]
    used = tech.prior.inputs(previous)
    for i, part in enumerate(tech.prior.audit.PARTS):
        root = tech.unpack(previous[f"wave428-stock-{i}.z"])
        same([root["stage"], root["index"]], ["stock", i])
        for data, j in zip(root["panels"], part, strict=True):
            same(data["case"], j)
            tech.prior.study._check_inputs(
                data["inputs"], tech.prior.audit.CASES[j], used
            )
    need(len(used) == 752, "input history")
    accepted = load(raw, "accepted450")
    for path, pin in accepted["sealed"].items():
        same(sha(raw[path]), pin)
    same(tech.tech(raw, used), accepted["validation"])
    same(faults.verify(raw), load(raw, "attacks450"))
    need(len(used) == 758, "missing technical prompts")
    return used


def freeze(raw):
    need(sha(raw["plan451.json"]) == PLAN, "changed crossover")
    plan = load(raw, "plan451")
    sequence = PROBE + TIMED
    same(plan["sequence"], sequence)
    same(plan["binary"], BINARY)
    same(
        [plan[k] for k in ("cases", "parts", "discovery", "heldout")],
        [CASES, PARTS, DISCOVERY, HOLDOUT],
    )
    same(
        [plan[k] for k in ("adopt", "g2", "paid", "preflight", "cycles")],
        [False, False, False, 24, 2],
    )
    same(plan["controls"], ["A_B_AA", "B_A_AA"])
    for key, pin in plan["links"].items():
        data = raw[key]
        same(sha(data), pin)
        if key.startswith("next/"):
            same(sha((Path(__file__).parent / Path(key).name).read_bytes()), pin)
    for key, source in (
        ("orders", "orders451.json"),
        ("runner", "launch451.py"),
        ("sandbox", "record451.py"),
        ("worker", "next/dream_ledger451_worker.py"),
        ("staged", "linked451.json"),
    ):
        same(sha(raw[source]), plan[key])
    guard = raw["record450.py"]
    token = b"dream_ledger450_worker"
    need(
        guard.count(token) == 1
        and guard.replace(token, b"dream_ledger451_worker") == raw["record451.py"],
        "new guard capabilities",
    )
    prior = load(raw, "probe450")
    same(sha(guard), prior["sandbox"])
    same(sha(raw["linked450.json"]), prior["staged"])
    staged = load(raw, "linked450")
    key = "lab/portable_gpu/dream_ledger451_worker.py"
    need(key not in staged, "duplicate worker")
    same(load(raw, "linked451"), staged | {key: plan["worker"]})
    same(
        load(raw, "orders451"),
        [[t, j, [[i, order(t, i, j // 6)] for i in PARTS[j % 6]]] for t, j in sequence],
    )
    excluded = history(raw)
    same(sha(encode(sorted(excluded))), plan["history"])
    return plan, excluded


def _summarize(record, metrics, ledger):
    wave = record["trial"]["wave"]
    begin = wave["run"][0]
    calls = wave["calls"]
    ns = metrics["ns"]
    fields = []
    for call in calls:
        a, b, c, d = call["window"]
        fields.append(
            {
                "rows": call["rows"],
                "slots": [wave["order"][j] for j in call["slots"]],
                "prefill": call["prefill"],
                "enter": a - begin,
                "leave": b - begin,
                "wall": b - a,
                "caller_cpu": d - c,
                "wrapper": call["marks"][2] - call["marks"][1] - (b - a),
            }
        )
    partition = {
        "outer": metrics["outer"],
        "checks": metrics["checks"],
        "prefill_bridge": sum(x["wrapper"] for x in fields[:-1]),
        "native_prompt": sum(x["wall"] for x in fields[:-1]),
        "decode_bridge": fields[-1]["wrapper"],
        "native_decode": fields[-1]["wall"],
    }
    same(sum(partition.values()), ns["wall"])
    need(min(partition.values()) >= 0, "negative partition")
    return {
        "clock": ns,
        "cpu": metrics["cpu"],
        "envelopes": metrics["clocks"],
        "partition": partition,
        "calls": fields,
        "graph": ledger,
    }


def _membership(gold):
    return sha(encode([gold[i] for i in range(len(CASES))]))


def validate(raw, *, timed):
    plan, used = freeze(raw)
    origins = {}
    monitors = set()
    signatures = {}
    peak = 0
    elapsed = 0
    last = (plan["stamp"], 0)
    counts = Counter()
    pre = {}
    samples = []
    records = PROBE + TIMED if timed else PROBE
    for stage, index in records:
        if stage == "timed" and index == 0:
            release = load(raw, "qualified451")
            same(release["qualification"], pre)
            need(
                tech.check.number(release["stamp"]) and release["stamp"] > pre["stamp"],
                "premature timing",
            )
            last = release["stamp"], last[1]
        tag = name(stage, index)
        cycle, part = divmod(index, 6)
        doc, start, last, ctl = tech.process(
            raw, tag, plan["staged"], PLAN, BINARY[stage], stage, index, MODULE, last
        )
        need(ctl["monitor"] not in monitors, "duplicate observer process")
        monitors.add(ctl["monitor"])
        elapsed += ctl["elapsed_ns"]
        bound = stage in ("checked", "observer", "timed")
        tech.identity(doc, stage, index, BINARY[stage], bound)
        peak = max(peak, doc["rss_kib"])
        data = tech.inspect(
            doc,
            cases=CASES,
            ids=PARTS[part],
            order=lambda i, s=stage, c=cycle: order(s, i, c),
            origins=origins,
            used=used,
            start=start,
            end=last[0],
            instrumented=bound,
        )
        occurrence = Counter()
        for i, mode, row, metrics, graphs in data:
            pos = occurrence[i]
            occurrence[i] += 1
            counts.update(
                waves=1, tokens=2 * metrics["n"], logits=2 * 248320 * metrics["n"]
            )
            if graphs:
                counts.update(observed=1)
                for j, e in enumerate(graphs):
                    key = f"{i}-{mode}-{j}"
                    sig = [
                        e[k]
                        for k in (
                            "routes",
                            "synchronization",
                            "barrier_calls",
                            "rows",
                            "slots",
                        )
                    ]
                    if stage == "checked":
                        need(key not in signatures, "duplicate checked observation")
                        signatures[key] = sig
                    else:
                        same(signatures[key], sig)
                    counts.update(
                        graphs=1, nodes=tech.graph.WIDTH, barriers=e["barrier_calls"]
                    )
            if stage == "timed":
                samples.append(
                    {
                        "case": i,
                        "arm": mode,
                        "cycle": cycle,
                        "position": pos,
                        "start": row["span"][0],
                        "end": row["span"][1],
                        "rss_kib": doc["rss_kib"],
                        **_summarize(row, metrics, graphs),
                    }
                )
        if stage == "observer" and index == 5:
            completed = load(raw, "preflight451")
            same(
                completed,
                {
                    "answers": _membership(origins),
                    "stamp": completed["stamp"],
                    "link": PLAN,
                    "prompts": sha(encode(sorted(used))),
                    "end": last[0],
                    "timed": False,
                },
            )
            need(
                tech.check.number(completed["stamp"]) and completed["stamp"] > last[0],
                "premature preflight",
            )
            pre = {
                "correct": True,
                "timing_only": True,
                "plan": PLAN,
                "stamp": completed["stamp"],
                "counts": dict(counts),
                "profiles": len(signatures),
                "observer_topologies": sha(encode(signatures)),
                "receipts": sha(
                    encode([sha(raw[name(*k) + s]) for k in PROBE for s in SUFFIX])
                ),
                "gold": _membership(origins),
                "rss_kib": peak,
                "elapsed_ns": elapsed,
                "prompts": len(used) - 758,
                "adopt": False,
                "g2": False,
                "paid": False,
            }
    multipliers = 10 + 24 * int(timed)
    loads = sum(len(x) for x in CASES)
    graphs = sum(len(tech.check.layout(s)[1]) for s in CASES)
    need(
        len(signatures) == 2 * graphs
        and len(monitors) == len(records)
        and len(used) == 758 + loads
        and counts["waves"] == multipliers * 16
        and counts["tokens"] == 2 * multipliers * loads
        and counts["observed"] == (4 + 8 * int(timed)) * 16
        and counts["graphs"] == (4 + 8 * int(timed)) * graphs
        and len(samples) == 384 * int(timed),
        "incomplete panel",
    )
    return (
        pre,
        {
            "counts": dict(counts),
            "rss_kib": peak,
            "elapsed_ns": elapsed,
            "processes": len(monitors),
            "end": last[0],
        },
        samples,
    )
