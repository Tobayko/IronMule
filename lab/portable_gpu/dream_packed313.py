"""Reproduce all native Q8_K contrasts from private input digests and raw clocks."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_packed312 as policy
from . import dream_vertical305 as old
from .dream_match import need

M = policy.M
g = M.gen
check = M.verify
SEALED = {
    "pre307.md": "8a671c0cb7221e91364f88e877e989ffa5d7e0c321cf5b98faa372710cba615f",
    "prelearn310.md": "27f502114016f2c56ca29213e99f738ceec58e6b898078218e8d90234842036a",
    "panels307.json": "008cbafb5ee2951d04658dfb765dddafc8a3eece15afe0dd374a576ce1fd1e81",
    "assessment.json": "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
    "packet.json": "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92",
    "comparison111.json": "861ff070ecbae404b58cee6e2c5f80163a3de6fa6d01d7e17ccb01aaecde0b28",
    "comparison112.json": "8ef26f7671b70a690b0086be1e3b0f4fff740bb5024a62fdd7fc0e66f5f5800c",
    "plan308.json": "558e62a0b7e243b76ab426eef9e3b21aaf151f6a7b88c36456bec41f7fb8a96d",
    "seal311.json": "1fb4acd9f79340439f266f72e2a7a19a808faf9bda015a5ceded13464ab9fe11",
    "forecasts311.json": "0115f21925f17710bc9fe9d464454d3803cd3298541a150e40fe1ee0059a715b",
    "decision310.json": "6f3d02484f1ecceb39bd1832f280f3a70346a17201b3aff2843eb99a14a26d3b",
    "decision312.json": "51621a2ac8105380115f51c2e6e474df81ccd1346e692561ea03f462bc94ef2a",
    "overhead312.json": "9fe12b78de4b87881085388d2158cc4a4d1a2aef78b0e80d049e2f888ea976a6",
    "assembly308native.z": "905047887c5ed7fee363a9c20a92e5b3bdc9c47e1042be4c125c9f414896bc3d",
    "assembly308check.z": "dd5e65db9ef240ed48d43ce3f7dfaac3c347345875f68f6866b14fd5b183af82",
    "sessions313.json": "e44df6fe220dba5b8d2d80cc312ab4ece54e521d9b3a506b0f3d17847bb24467",
    "monitors313.json": "433924f2d5ae5857972991d13eb2a6e6229e1b7bce94c22296958547a67266e9",
    "reference309.json": "271bfb95ea802922ad67cd1cf8a9a90e3653db08b4960f8d32a96619b9939596",
    "lesson306.json": "6d4f46926bf20d2d76156edf37b77b925ce16dcb9780e316cd18c482882a8c13",
}


def attest_assembly(code):
    table = "_ZL9functions:\n" + "".join(
        f"\t.quad\t_Z7executeILi{i}EEiR5Panel\n" for i in range(8)
    )
    need(
        code.count(table) == 1
        and all(code.count(f"\n_Z7executeILi{i}EEiR5Panel:\n") == 1 for i in range(8)),
        "missing arm, duplicate control or wrong dispatch",
    )
    ops = {
        k: code.count("\t" + k)
        for k in ("vpsrlvd", "vpackssdw", "vphaddw", "vpdpwssd", "vpdpbusd", "vfmadd")
    }
    need(
        all(ops.values())
        and "ggml_gemv_q4_K_8x8_q8_K" in code
        and "quantize_row_q8_K" in code,
        "switched computation",
    )
    return ops


def workers(raw):
    need(
        all(sha(raw[k]) == value for k, value in SEALED.items()),
        "changed job registration",
    )

    def get(name):
        return json.loads(raw[name + ".json"])

    plan = get("plan308")
    book = get("panels307")
    sessions = get("sessions313")
    monitors = get("monitors313")
    need(
        plan["design"]
        == g.provision(get("assessment"), get("packet"), set(get("packet")["isa"]))
        and plan["source"] == sha(g.generate(get("packet")))
        and plan["manifest"] == g.BOOK
        and plan["supervisor"] == sha(raw["direct251.py"])
        and plan["prior"] == sha(raw["begin261.json"])
        and len(sessions) == 67
        and len(monitors) == len(set(monitors.values())) == 38,
        "different program, head or process set",
    )
    elapsed = {}
    for kind in ("check", "native"):
        image = sessions["image308" + kind]
        asm = old.expand(raw["assembly308" + kind + ".z"], 8 << 20)
        need(
            image["plan"] == check.PLAN
            and image["assembly"] == sha(asm)
            and image["ops"] == attest_assembly(asm.decode())
            and len(image["steps"]) == 3,
            "machine evidence",
        )
        args = g.commands(get("begin261")["args"], kind == "check")
        need(args == plan["commands"][kind], "different compiler")
        for i, stage in enumerate(image["steps"]):
            tag = f"p308{kind}{i}"
            check.check.monitor(stage, monitors[tag].encode(), args[i], tag, b"")
            elapsed[tag] = stage["elapsed_ns"]
    need(
        sessions["image308native"]["binary"] != sessions["image308check"]["binary"],
        "worker alias",
    )
    schedule = sessions["scheduled309"]
    need(
        schedule["check"] == sha(raw["reference309.json"])
        and schedule["prelearning"] == M.SEAL
        and schedule["plan"] == check.PLAN
        and schedule["verification"] == sha(Path(check.__file__).read_bytes())
        and schedule["rounds"] == list(check.ROUNDS)
        and schedule["cpu"] == check.CPU,
        "unplanned intervention",
    )
    reference = get("reference309")
    need(len(reference) == len(set(reference.values())) == 128, "missing baseline")
    runs = {}
    for trial in (0, *check.ROUNDS):
        full = {}
        for part in check.PARTS:
            tag = f"q309r{trial}s{part}"
            item = sessions[tag]
            need(
                encode({k: x for k, x in item.items() if k != "stage"})
                == encode(sessions["spent" + tag]),
                "foreign job",
            )
            timing, target = check.validate(
                plan,
                book,
                sessions["image308native" if trial else "image308check"],
                item,
                monitors[tag].encode(),
                raw[tag + ".z"],
                trial,
                part,
            )
            need(
                all(reference[k] == h for k, h in target.items())
                and not set(full) & set(timing),
                "panel count or reference changed",
            )
            full.update(timing)
            elapsed[tag] = item["stage"]["elapsed_ns"]
        if trial:
            need(len(full) == 128 * 42, "missing raw clock")
            runs[trial] = full
        else:
            need(not full, "timed safety check")
    return plan, book, runs, elapsed


def audit(raw):
    plan, book, runs, costs = workers(raw)
    seal = json.loads(raw["seal311.json"])
    train = [M.panel(runs, i) for i in M.CV]
    predictions = policy.learn.freeze(book, train)
    need(
        seal["code"]
        == {
            **seal["code"],
            **{
                Path(k.__file__).name: sha(Path(k.__file__).read_bytes())
                for k in (policy, policy.learn, M)
            },
        }
        and seal["targets"] == sha(encode(train))
        and seal["plan"] == check.PLAN
        and seal["train"] == list(M.CV)
        and seal["criterion"] == M.SEAL
        and seal["forecast"] == sha(raw["forecasts311.json"])
        and encode(predictions) + b"\n" == raw["forecasts311.json"],
        "forecast substitution",
    )
    full = [M.panel(runs, i) for i in range(128)]
    groups = M.evaluate(full, book)
    cases, study = policy.evaluate(
        [full[i] for i in M.HELD], predictions, seal["forecast"]
    )
    need(
        encode(groups) + b"\n" == raw["decision310.json"]
        and encode(study) + b"\n" == raw["decision312.json"],
        "post-hoc selection",
    )
    bound = M.ceiling(
        json.loads(raw["comparison111.json"])["arms"]["3"], plan["design"]
    )
    wall = sum(w for trial in runs.values() for w, _ in trial.values())
    cpu = sum(c for trial in runs.values() for _, c in trial.values())
    need(
        wall == sum(v["cost_ns"] for v in groups["all"]["arms"].values())
        and cpu == sum(v["cpu_ns"] for v in groups["all"]["arms"].values()),
        "overlap or missing sample",
    )
    return {
        "workers": len(costs),
        "checked_calls": 1024,
        "warmup_calls": 1024 * len(runs),
        "native_calls": sum(map(len, runs.values())),
        "cells": 128 * 7,
        "values": sum(2048 * row["tokens"] for row in book["inputs"]),
        "stock_samples": 16 * 128,
        "model": book["excerpt"],
        "activation": book["activation_source"],
        "arithmetic": "Q4_Kx8_times_Q8_K",
        "control": "V111_width3",
        "matrix": sha(encode(full)),
        "replay": sha(encode(cases)),
        "wall_ns": wall,
        "cpu_ns": cpu,
        "worker_ns": sum(
            t
            for k, t in costs.items()
            if k.startswith("q309r") and not k.startswith("q309r0")
        ),
        "check_ns": sum(t for k, t in costs.items() if k.startswith("q309r0")),
        "build_ns": sum(t for k, t in costs.items() if k.startswith("p308")),
        "prior_ceiling": bound,
        "primary": {
            key: groups[key]["arms"]["XYZ"]
            for key in ("equal", "real", "short", "joined", "novel", "all")
        },
        "comparisons": study["verdict"],
        "advantage": study["contextual_advantage"],
        "choice": study["learned_first_choice"],
        "training_positives": predictions["models"]["full"]["hits"],
        "training_ns": seal["wall_ns"],
        "scoring_ns": json.loads(raw["overhead312.json"])["wall_ns"],
        "next": "pause",
        "service": False,
        "gpu": False,
        "g2": False,
        "adopt": False,
    }


def private(raw, path, archive, frames):
    data = g.data
    vector, book = data.generate(
        path,
        raw,
        data.captured.observation.read_archive(archive),
        frames,
        json.loads(raw["panels298.json"]),
    )
    need(
        encode(book) + b"\n" == raw["panels307.json"]
        and sha(vector) == book["vectors"],
        "private input disagreement",
    )
    return vector
