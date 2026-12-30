"""Portable replay of one bounded, isolated, local CPU study. No executable loading."""

import json
import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_vertical304 as post
from .dream_match import need

score = post.scoring
learn = score.learn
M = learn.M
v = M.verify
d = v.design
INPUTS = {
    "sessions305.json": "a9d3e1f21e48e8c7074c6fae3df3b091e5a69b84138b0f852fe39c6fd8927b2b",
    "monitors305.json": "0fb9757b7080d5b629d099148c1a721553769f68e2e97083f1d21bbfb75239ea",
    "plan299.json": v.PLAN,
    "pre298.md": d.data.STUDY,
    "panels298.json": d.MANIFEST,
    "decision270.json": d.data.PRIOR,
    "prelearn.md": M.PRELEARN,
    "forecasts302.json": score.FORECASTS,
    "seal302.json": "de4f29cbc341fc99ac52cb6a070001bc5f1bee85e432cf6ec9ba6c91de09926e",
}


def expand(blob, limit):
    reader = zlib.decompressobj()
    raw = reader.decompress(blob, limit + 1)
    need(
        reader.eof
        and not reader.unused_data
        and not reader.unconsumed_tail
        and 0 < len(raw) <= limit,
        "invalid stream",
    )
    return raw


def table(s):
    """Match the dispatch ABI, including width and exact specializations."""
    first = "_Z7executeILb0ELb1ELb1EEiRK5PanelPKhPf"
    entries = [first]
    for width, op, reuse in d.PARAMS:
        name = f"v{width}_{op}"
        entries.append(f"_ZN{len(name)}{name}L7computeILi{reuse}EEEiRK5PanelPKhPf")
    marker = "_ZL7kernels:\n"
    need(s.count(marker) == 1, "missing dispatch table")
    rows = s.split(marker)[1].splitlines()
    need(
        rows[:9] == ["\t.quad\t" + e for e in entries]
        and not rows[9].startswith("\t.quad")
        and all(s.count("\n" + symbol + ":\n") == 1 for symbol in entries),
        "dispatch mismatch",
    )
    tally = {
        k: s.count("\t" + k)
        for k in (
            "vpmaddubsw",
            "vpmaddwd",
            "vphaddd",
            "vpshufb",
            "vcvtph2ps",
            "vpdpbusd",
            "vfmadd",
            "vfnmadd",
            "vfmsub",
            "vfnmsub",
        )
    }
    need(
        all(list(tally.values())[:6]) and not any(list(tally.values())[6:]),
        "arithmetic instruction drift",
    )
    return tally


def workers(raw):
    need(all(sha(raw[k]) == p for k, p in INPUTS.items()), "foreign CPU study")
    plan = json.loads(raw["plan299.json"])
    book = json.loads(raw["panels298.json"])
    sessions = json.loads(raw["sessions305.json"])
    monitors = json.loads(raw["monitors305.json"])
    need(
        len(sessions) == 24
        and len(monitors) == len(set(monitors.values())) == 16
        and sha(raw["direct251.py"]) == plan["supervisor"]
        and sha(raw["begin261.json"]) == plan["prior"]
        and plan["source"] == sha(d.generate())
        and plan["design"]
        == d.strategy(d.REQUIRED, json.loads(raw["decision270.json"]), book),
        "unsafe baseline, schedule or toolchain",
    )
    costs = {}
    for kind in ("check", "native"):
        commands = plan["commands"][kind]
        need(
            commands
            == d.data.old.emit.old.commands(
                json.loads(raw["begin261.json"])["args"], kind == "check"
            ),
            "different toolchain",
        )
        image = sessions["image299" + kind]
        assembly = expand(raw["assembly299" + kind + ".z"], 4 << 20)
        need(
            sha(assembly) == image["assembly"]
            and image["plan"] == v.PLAN
            and table(assembly.decode()) == image["ops"]
            and len(image["steps"]) == 3,
            "machine evidence",
        )
        for i, stage in enumerate(image["steps"]):
            tag = f"v299{kind}{i}"
            v.monitor(stage, monitors[tag].encode(), commands[i], tag, b"")
            costs[tag] = stage["elapsed_ns"]
    runs = {}
    setup = {}
    need(
        sessions["spent300_0"] == sessions["spent300r0"]
        and "run300_0" not in monitors
        and sessions["image299native"]["binary"] != sessions["image299check"]["binary"],
        "unexpected diagnostic worker",
    )
    for trial in (0, *d.ROUNDS):
        tag = "run300r" + str(trial)
        record = sessions[tag]
        need(
            encode({k: val for k, val in record.items() if k != "stage"})
            == encode(sessions["spent300r" + str(trial)]),
            "different job claim",
        )
        run, cost = v.check_run(
            record,
            monitors[tag].encode(),
            raw[tag + ".z"],
            trial,
            plan,
            book,
            sessions["image299native" if trial else "image299check"],
        )
        costs[tag] = record["stage"]["elapsed_ns"]
        if trial:
            runs[trial] = run
            setup[trial] = cost
        else:
            need(not run, "unexpected timing control")
    schedule = sessions["scheduled300"]
    need(
        schedule["check"] == sha(encode(sessions["run300r0"]) + b"\n")
        and schedule["plan"] == v.PLAN
        and schedule["verification"] == sha(Path(v.__file__).read_bytes())
        and schedule["rounds"] == list(d.ROUNDS)
        and schedule["cpu"] == v.CPU
        and schedule["prelearning"] == M.PRELEARN,
        "unplanned measurement",
    )
    return runs, M.all_costs(setup), costs


def audit(raw):
    book = json.loads(raw["panels298.json"])
    runs, setup, costs = workers(raw)
    seal = json.loads(raw["seal302.json"])
    training = [M.panel(runs, i, setup) for i in M.TRAIN]
    predictions = learn.freeze(training, book)
    need(
        list(M.TRAIN) == seal["training"]
        and seal["cap_ns"] == M.CAP
        and seal["cpu"] == v.CPU
        and seal["forecasts"] == score.FORECASTS
        and all(
            seal["code"][Path(x.__file__).name] == sha(Path(x.__file__).read_bytes())
            for x in (M, learn)
        )
        and encode(predictions) + b"\n" == raw["forecasts302.json"],
        "forecast drift",
    )
    full = [M.panel(runs, i, setup) for i in range(d.data.COUNT)]
    groups = M.grouped(full)
    need(
        encode({"groups": groups, "setup": setup}) + b"\n" == raw["decision301.json"],
        "changed comparison",
    )
    study = score.evaluate([full[i] for i in learn.EVALUATE], predictions)
    need(encode(study) + b"\n" == raw["decision303.json"], "retrospective tuning")
    explain = post.diagnose(runs, full, book, predictions)
    need(
        encode(explain["graph"]) == expand(raw["graph304.z"], 2 << 20)
        and encode(explain["audit"]) + b"\n" == raw["audit304.json"],
        "different causal account",
    )
    primary = d.LABELS[-1]
    wall = sum(g["wall_cost_ns"] for g in groups["all"]["arms"].values())
    thread = sum(g["thread_cost_ns"] for g in groups["all"]["arms"].values())
    need(
        wall == sum(w for trial in runs.values() for w, _ in trial.values())
        and thread == sum(c for trial in runs.values() for _, c in trial.values()),
        "overlap or lost samples",
    )
    return {
        "scope": v.PLAN,
        "workers": len(costs),
        "checked_calls": d.data.COUNT * 9,
        "warmups": d.data.COUNT * 9 * len(runs),
        "timed": sum(len(r) for r in runs.values()),
        "values": sum(row["tokens"] for row in book["panels"]) * 8 * 32,
        "unique_programs": 9,
        "checked_ns": costs["run300r0"],
        "compile_and_link_ns": sum(t for k, t in costs.items() if k.startswith("v299")),
        "native_sandbox_ns": sum(costs[f"run300r{i}"] for i in d.ROUNDS),
        "measured_wall_ns": wall,
        "measured_thread_ns": thread,
        "setup": setup,
        "packing_bytes": book["packing_bytes"],
        "selection_fit_ns": seal["wall_ns"],
        "selection_score_ns": json.loads(raw["scoring303.json"])["wall_ns"],
        "primary": primary,
        "observations": {
            g: groups[g]["arms"][primary] for g in ("all", "equal", "joined")
        },
        "comparisons": study["comparisons"],
        "contextual_advantage": study["contextual_advantage"],
        "learning_curve_better": study["extra_training_always_helped"],
        "audit": {
            k: x for k, x in explain["audit"].items() if k != "training_interventions"
        },
        "graph_sha256": sha(raw["graph304.z"]),
        "training_sha256": sha(encode(training)),
        "measurement_matrix": sha(encode(full)),
        "rejected_before_exec": 1,
        "action": "pause",
        "service": False,
        "gpu": False,
        "g2": False,
        "cost_usd": 0,
    }


def private(raw, path):
    """Optional independent reference replay with the local weight excerpt."""
    original, book = d.data.plan.prepare(raw, path)
    old, previous = d.data.old.extend(book, original)
    vectors, current = d.data.extend(previous, old)
    need(
        encode(current) + b"\n" == raw["panels298.json"]
        and sha(vectors) == current["vectors"],
        "different weights or references",
    )
    return vectors
