"""Verify the frozen cold-engine crossover and the held-out operator decision."""

from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_equal426_score as operator
from . import dream_equal428_verify as audit
from .dream_match import need

same = audit.same
vector = audit.vector
check = audit.check
study = operator.trial
load = study.load
unpack = study.unpack
MODULE = "lab.portable_gpu.dream_equal428_worker"
PLAN = "9ba90a5b14f3a63044a3cfd2166d1c4a330c49c6fd677a0295851a96f4a86c55"
BLIND = "9e5ccdb5434c56713d628b29f3cc46a09b8eab7c790ad73d366aec45a857230c"
PRE = ("stock", "parent", "prior", "checked", "exact")
COUNT = 36


def sequence(timed):
    return [(s, i) for s in PRE for i in range(6)] + (
        [("timed", i) for i in range(COUNT)] if timed else []
    )


def schedule():
    """Check physical as well as planned transitions, including each process cut."""
    slots, links, real, cycles = (Counter() for _ in range(4))
    arrays = []
    for cycle in range(3):
        for i in range(16):
            row = []
            for half in range(2):
                block = audit.schedule("timed", i, cycle, half)
                programs = block[::6]
                same(
                    block,
                    [v for c in programs for v in (c, "bundle", c, "bundle", c, c)],
                )
                arrays.append(block)
                real.update(pairwise(programs))
                row.extend(programs)
            need(len(row) == 6 and set(row) == set(audit.CONTROLS), "missing ablation")
            slots.update(enumerate(row))
            cycles.update((cycle, j, v) for j, v in enumerate(row))
            links.update(pairwise(row))
    need(
        len(links) == 30
        and set(links.values()) == {8}
        and len(slots) == 36
        and set(slots.values()) == {8}
        and Counter(real.values()) == {6: 18, 7: 12}
        and Counter(cycles.values()) == {2: 36, 3: 72},
        "imbalanced placement",
    )
    for case in range(16):
        sides = set()
        seen = set()
        for cycle in range(3):
            offset = 2 * (case + cycle * 16)
            for k, trial in enumerate(arrays[offset : offset + 2]):
                for j, v in enumerate(trial[::6]):
                    sides.add((k, v))
                    seen.add((k, j, v))
        need(len(sides) == 12 and len(seen) == 18, "local position imbalance")
    return sha(encode(arrays))


def prior(raw):
    need(sha(raw["plan428.json"]) == PLAN, "unknown transfer protocol")
    plan = load(raw, "plan428")
    for key, pin in plan["protocol"].items():
        need(sha(raw[key]) == pin, "modified preregistration")
    same(plan["sequence"], sequence(True))
    same(plan["orders"], ["A_B_AA", "B_A_AA"])
    same(plan["cases"], audit.CASES)
    same(plan["parts"], audit.PARTS)
    same(plan["binary"], audit.BINARY)
    same(load(raw, "balance428")["programs"], audit.RELABEL)
    scope = load(raw, "staged426")
    new = load(raw, "staged428")
    same(new, {**scope, MODULE.replace(".", "/") + ".py": plan["worker"]})
    need(
        plan["sandbox"] == sha(raw["record428.py"])
        and plan["runner"] == sha(raw["launch428.py"])
        and plan["source"] == study.SOURCE
        and plan["schedule"] == schedule()
        and plan["staged"] == sha(raw["staged428.json"])
        and plan["model"] == check.MODEL
        and plan["worker"]
        == sha((Path(__file__).parent / "dream_equal428_worker.py").read_bytes())
        and plan["nominee"] == audit.ARM == 1
        and plan["paid"] is plan["g2"] is plan["adopt"] is False,
        "unknown service scope",
    )
    for fold, pin in enumerate((study.DESIGN, BLIND)):
        number = 426 + fold
        result, tasks = operator.evaluate(raw, fold, pin)
        same(result, load(raw, f"attest{number}"))
        same(tasks, unpack(raw[f"series{number}.z"]))
        report = result["reports"][0]
        need(
            result["nominee"] == audit.ARM
            and report["passed"]
            and report["overall"]["passed"] == 48
            and result["admitted_for_research"] is bool(fold)
            and result["finished"] < plan["stamp"],
            "inadmissible nominee",
        )
    forecast = load(raw, "forecast428")
    measured = unpack(raw["series426.z"])[0]["arms"][0]["summary"]["median"]
    share = median(
        x["layers"][0]["operators_ns"] / x["whole"]["wall_ns"]
        for profile in load(raw, "attest424")["cases"][:3]
        for x in profile["samples"]
    )
    same(
        [
            forecast["training"],
            forecast["share"],
            forecast["predicted"],
            forecast["measured"],
        ],
        [measured, share, measured * share, None],
    )
    return plan


def inputs(raw):
    seen = set(load(raw, "prior425")["excluded"])
    for number in (426, 427):
        group = load(raw, f"qualified{number}")["prompts"]
        need(
            len(set(group)) == len(group) == 14 and not seen.intersection(group),
            "reused prompts",
        )
        seen.update(group)
    return seen


def validate(doc, tag, index, origins, used, start):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = audit.BINARY[tag]
    same([doc["stage"], doc["index"], doc["identity"]], [tag, index, identity])
    need(
        check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024,
        "address limit",
    )
    group, part = divmod(index, 6)
    cycle, half = divmod(group, 2)
    vector(doc["panels"], len(audit.PARTS[part]))
    cursor = start
    total = 0
    waves = []
    for data, i in zip(doc["panels"], audit.PARTS[part], strict=True):
        same(sorted(data), ["case", "inputs", "records"])
        same(data["case"], i)
        sizes = audit.CASES[i]
        if tag == "stock":
            need(i not in origins, "repeated reference")
            study._check_inputs(data["inputs"], sizes, used)
            origins[i] = {"inputs": data["inputs"]}
        gold = origins[i]
        same(data["inputs"], gold["inputs"])
        order = audit.schedule(tag, i, cycle, half)
        vector(data["records"], len(order))
        before = sha(encode(gold))
        for pos, (row, mode) in enumerate(zip(data["records"], order, strict=True)):
            metrics, cursor = audit.validate(row, sizes, tag, mode, gold, cursor)
            total += 1
            if tag == "timed":
                waves.append((i, cycle, half * 3 + pos // 6, pos % 6, mode, metrics))
        same(
            sorted(gold),
            sorted(
                {"inputs", "answer"}
                | ({"packets"} if tag != "stock" else set())
                | ({"shapes"} if tag not in ("stock", "parent") else set())
                | (
                    {"operators", "captures"}
                    if tag in ("checked", "exact", "timed")
                    else set()
                )
            ),
        )
        if tag in ("exact", "timed"):
            need(before == sha(encode(gold)), "changed snapshot")
    return total, cursor, waves


def summary(origins, metadata, finished):
    same(sorted(origins), list(range(16)))
    active = idle = 0
    weights = set()
    samples = set()
    jobs = []
    projections = 0
    for i, record in sorted(origins.items()):
        sizes = audit.CASES[i]
        _, layout = check.layout(sizes)
        vector(record["captures"], len(layout) - 1)
        for snapshot, slots in zip(record["captures"], layout[:-1], strict=True):
            weights.add(snapshot["witness"][0])
            samples.add(snapshot["witness"][1])
            packing = audit.partition(snapshot, sizes, slots)
            full, packed = packing.tiles(6)
            active += packed < full
            idle += packed == full
            projections += len(packing.source) * 8192
            jobs.append(
                [i, slots, len(packing.source), len(packing.rows), full, packed]
            )
    need(
        len(weights) == 1
        and len(samples) == len(jobs)
        and len(jobs) == active + idle
        and active > 0
        and idle > 0,
        "unrecognized operator panel",
    )
    sentinel = [j for j in jobs if j[0] == 7]
    same(sentinel, [[7, [0, 1], 110, 110, 19, 19]])
    prompts = sum(map(len, audit.CASES))
    return {
        "plan": PLAN,
        "preflight": sha(encode(metadata)),
        "answers": sha(encode([origins[k] for k in sorted(origins)])),
        "finished": finished,
        "prompts": prompts,
        "jobs": jobs,
        "prefills": len(jobs),
        "logits_per_set": prompts * 2 * 248320,
        "first_operator_probes": projections * 3 * 2,
        "eligible": active,
        "no_tile_saved": idle,
        "full_correctness": True,
        "timing_only": True,
        "adopt": False,
    }


def replay(raw, *, timed):
    plan = prior(raw)
    metadata = unpack(raw["monitor428-" + ("timed" if timed else "pre") + ".z"])
    names = [f"wave428-{t}-{i}" for t, i in sequence(timed)]
    same(sorted(metadata), sorted(names))
    seen = inputs(raw)
    origins = {}
    times = []
    monitors = set()
    last = plan["stamp"], 0
    peak = wall = count = 0
    qualification = {}
    for tag, index in sequence(timed):
        if tag == "timed" and index == 0:
            previous = load(raw, "qualified428")
            same(previous, qualification | {"stamp": previous["stamp"]})
            need(
                last[0]
                < previous["stamp"]
                < metadata["wave428-timed-0"]["start"]["start"],
                "unfinished preflight",
            )
        name = f"wave428-{tag}-{index}"
        doc = unpack(raw[name + ".z"])
        record = metadata[name]
        num, end, cells = validate(
            doc, tag, index, origins, seen, record["start"]["start"]
        )
        binary = audit.BINARY[tag]
        first = doc["panels"][0]["records"][0]["span"][0]
        last = study.survey.process(
            doc,
            record,
            name=name,
            args=["-m", MODULE, binary, tag, str(index)],
            protocol=PLAN,
            source=plan["staged"],
            stage=tag,
            position=index,
            binary=binary,
            previous=last,
            first=first,
            last=end,
        )
        status = record["end"]["receipt"]
        need(status["monitor"] not in monitors, "duplicate worker")
        monitors.add(status["monitor"])
        wall += status["elapsed_ns"]
        count += num
        peak = max(peak, doc["rss_kib"])
        times.extend(cells)
        if tag == "exact" and index == 5:
            observed = {k: metadata[k] for k in names[:30]}
            same(observed, unpack(raw["monitor428-pre.z"]))
            qualification = summary(origins, observed, last[0])
            need(count == 16 * (1 + 1 + 5 + 3 + 8), "incomplete preflight")
    need(
        len(times) == (1728 if timed else 0) and count == 288 + len(times),
        "incomplete transfer",
    )
    return (
        qualification,
        times,
        {
            "workers": len(monitors),
            "waves": count,
            "wall_ns": wall,
            "peak_rss_kib": peak,
            "finished": last[0],
        },
    )
