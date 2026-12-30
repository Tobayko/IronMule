"""Only after a complete replay, bind disjoint prefill work to each delivery."""

from pathlib import Path

from ironmule import engine_deadlines as bounds
from ironmule import engine_evidence as stream
from ironmule._experience_store import encode, sha

from . import dream_equal429_score as score
from .dream_match import need

audit = score.audit
trial = score.transfer
same = score.same
FREEZE = "379c21bd5ee49b245dc11c9061e2fc7ea4d41fe73f77097af2b6932a08ab6baa"
SELECTION = (0, 1, 2, 5, 8, 9, 10, 11)
HOLDOUT = (3, 4, 6, 7, 12, 13, 14, 15)


def preregistration(raw):
    need(sha(raw["freeze430.json"]) == FREEZE, "unknown selection criteria")
    plan = trial.load(raw, "freeze430")
    same(plan["plan"], trial.PLAN)
    same(audit.CONTROLS, stream.CONTROLS)
    logs = trial.unpack(raw["monitor428-pre.z"])
    same(
        sorted(plan["closed"]),
        sorted(f"wave428-{k}-{i}-end.json" for k, i in trial.sequence(False)[:15]),
    )
    for key, pin in plan["closed"].items():
        entry = logs[key.removesuffix("-end.json")]["end"]
        same(sha(encode(entry) + b"\n"), pin)
        need(entry["end"] < plan["stamp"], "post hoc selection")
    need(plan["stamp"] < logs["wave428-exact-0"]["start"]["start"], "late selection")
    for path, pin in plan["links"].items():
        if path.startswith("next/"):
            data = (Path(__file__).parent / Path(path).name).read_bytes()
        else:
            data = raw[path]
        same(sha(data), pin)
    return plan


def _span(pair, end, field):
    elapsed = max(v[end] for v in pair) - min(v[0] for v in pair)
    cpu = sum(v[field + 1] - v[field] for v in pair)
    need(elapsed > 0 and cpu > 0, "empty interval")
    return elapsed, cpu


def _segment(wave, call, dense, sparse, receipt):
    # The upstream verifier requires disjoint envelopes across all nodes.
    # Derive a second ledger here directly from physical worker receipts.
    wall = [0] * 4
    cpu = [0] * 4
    for pos, (rows, end, field) in enumerate(((dense, 3, 4), (sparse, 2, 3))):
        for j in range(4):
            k = 2 if pos else int(j != 0)
            t, u = _span([rows[j], rows[4 + j]], end, field)
            wall[k] += t
            cpu[k] += u
    need(
        len(call["ops"]) == (6 if call["rows"] <= 128 else 0), "wrong grouped dispatch"
    )
    for entry in call["ops"]:
        a, b = entry[0][0], entry[1][0]
        wall[3] += max(a[3], b[3]) - min(a[1], b[1])
        cpu[3] += a[12] - a[11] + b[12] - b[11]
    same([wall[0], cpu[0]], [receipt["elapsed_ns"], receipt["cpu_ns"]])
    start = wave["run"][0]
    return {
        "begin": call["marks"][1] - start,
        "end": call["marks"][2] - start,
        "slots": [wave["order"][j] for j in call["slots"]],
        "saved": receipt["before"] - receipt["tiles"],
        "wall": wall,
        "cpu": cpu,
    }


def _row(record, metrics):
    entry = record["trial"]
    wave = entry["wave"]
    begin = wave["run"][0]
    initial = sum(
        _span([v["ledger"][i] for i in (0, 4)], 3, 4)[0] for v in entry["dense"]
    )
    segments = []
    if entry["arm"] == "bundle":
        for c, d, s, x in zip(
            wave["calls"][:-1],
            entry["dense"],
            entry["sparse"],
            metrics["first_layer"],
            strict=True,
        ):
            segments.append(_segment(wave, c, d["ledger"], s["ledger"], x))
        for field, suffix in (("wall", ""), ("cpu", "_thread")):
            parts = [sum(v[field][j] for v in segments) for j in range(4)]
            clocks = metrics["clocks"]
            key = "parent" + suffix
            # The verified counter has no parent field if every prefill
            # is too wide. Never substitute zero for a missing live call.
            active = any(c["rows"] <= 128 for c in wave["calls"][:-1])
            need((key in clocks) == active, "missing or extraneous grouped clocks")
            same(
                [parts[0] + parts[1], parts[2], parts[3]],
                [
                    clocks["dense" + suffix],
                    clocks["sparse" + suffix],
                    clocks[key] if active else 0,
                ],
            )
    result = {
        "arm": entry["arm"],
        "start": record["span"][0],
        "span": record["span"][1] - record["span"][0],
        "wall": wave["run"][1] - begin,
        "cpu": wave["process"][1] - wave["process"][0],
        "prefill": sum(c["marks"][2] - c["marks"][1] for c in wave["calls"][:-1]),
        "first": [v - begin for v in wave["first"]],
        "finish": [v - begin for v in wave["finish"]],
        "initial": initial,
        "prefills": segments,
    }
    for k in ("wall", "prefill"):
        same(result[k], metrics["ns"][k])
    same([result["cpu"], result["span"]], [metrics["cpu"], metrics["instrumented_ns"]])
    return result


def _tasks(raw, cells):
    same(sorted(SELECTION + HOLDOUT), list(range(len(audit.CASES))))
    tasks = [
        {
            "split": "selection" if i in SELECTION else "holdout",
            "sample": None,
            "lengths": list(sizes),
            "blocks": [],
        }
        for i, sizes in enumerate(audit.CASES)
    ]
    paths = iter(cells)
    for index in range(trial.COUNT):
        doc = trial.unpack(raw[f"wave428-timed-{index}.z"])
        for panel in doc["panels"]:
            case = panel["case"]
            task = tasks[case]
            digest = sha(encode(panel["inputs"]))
            if task["sample"] is None:
                task["sample"] = digest
            same(task["sample"], digest)
            for block in range(3):
                runs = []
                for pos in range(6):
                    i, k, j, t, arm, metric = next(paths)
                    entry = panel["records"][6 * block + pos]
                    same(
                        [i, j, t, arm],
                        [case, len(task["blocks"]) % 6, pos, entry["trial"]["arm"]],
                    )
                    runs.append(_row(entry, metric))
                task["blocks"].append(
                    {"control": runs[0]["arm"], "cycle": k, "slot": j, "runs": runs}
                )
    need(next(paths, None) is None, "unused observations")
    return tasks


def _bind(ship, verified, records):
    key = {(v["case"], v["cycle"], v["slot"], v["direction"]): v for v in records}
    same(len(key), len(verified))
    for row in verified:
        prev = key.pop((row["task"], row["cycle"], row["slot"], row["order"]))
        same(row["base"], prev["control"])

        def rename(x):
            return {
                "instrumented_ns": "span",
                "latency_median": "latency_median_x2",
                "ttft_median": "ttft_median_x2",
            }.get(x, x)

        same(sorted(row["misses"]), sorted(rename(v) for v in prev["violations"]))
        same(sorted(row["extra"]), sorted(rename(v) for v in prev["additional_vetoes"]))
        same(row["all_checks"], prev["accepted"])
        same(row["tiles_saved"], prev["eligibility"][1]["tiles_removed"])
        for k in prev["elapsed"]:
            if rename(k) in row["margins"]:
                a, b, c = prev["elapsed"][k]
                same(
                    row["margins"][rename(k)],
                    int((min(a, c) - b) * (2 if k.endswith("_median") else 1)),
                )
        same(
            list(row["parts"]["wall"]),
            [prev["partitions"][1][name] for name in stream.FAMILIES],
        )
    need(not key, "omitted direction")
    for name in stream.CONTROLS:
        expected = ship["views"]["all"][name]
        rows = [r for r in verified if r["base"] == name]
        same(
            [
                len(rows),
                sum(r["all_checks"] for r in rows),
                sum(not r["misses"] for r in rows),
            ],
            [expected["n"], expected["strict_all"], expected["strict_time"]],
        )


def evidence(raw):
    preregistration(raw)
    aggregate = trial.load(raw, "attest429")
    expected = trial.unpack(raw["series429.z"])
    need(
        aggregate["records"] == sha(encode(expected))
        and not aggregate["adopt"]
        and not aggregate["g2"],
        "changed summary",
    )
    gate, cells, bill = trial.replay(raw, timed=True)
    same(gate["answers"], aggregate["verified"])
    same(bill, aggregate["resources"])
    rows = score.gather(raw, cells)
    same(rows, expected)
    machine = trial.unpack(raw["wave428-timed-0.z"])["identity"]
    data = {
        "schema": stream.FORMAT,
        "identity": {
            "hardware": sha(
                encode({k: machine[k] for k in ("cpu", "affinity", "threads", "gpu")})
            ),
            "model": trial.check.MODEL,
            "binary": audit.BINARY["timed"],
            "predecessor": audit.BINARY["prior"],
            "program": sha(encode([trial.study.SOURCE, audit.ARM])),
            "plan": trial.PLAN,
            "verification": gate["answers"],
            "observations": aggregate["records"],
        },
        "orders": list(stream.ORDERS),
        "controls": list(stream.CONTROLS),
        "families": list(stream.FAMILIES),
        "tasks": _tasks(raw, cells),
    }
    payload = encode(data) + b"\n"
    report, directions = bounds.study(stream.decode(payload, sha(payload)))
    _bind(aggregate, directions, rows)
    same(report["selection"]["observations"] + report["holdout"]["observations"], 1728)
    return payload, report, directions
