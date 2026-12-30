"""Rebind cold trials to the measured library, exact prompts, states and observed execution."""

import re
from math import log
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_cold as plan
from . import dream_cold_score as timing
from . import dream_prompt_review as audit

need, p = plan.need, plan.p


def checkpoints(raw, events):
    need(len(raw["waves"]) == 60, "wave count")
    items = [("reference-" + a, raw["workers"][a]) for a in "ACX"]
    items.extend((f"wave-{i:02}", row) for i, row in enumerate(raw["waves"], 1))
    items.append(("complete", {"raw": sha(encode(raw))}))
    last = 0
    for (name, t, pin), (key, value) in zip(events, items, strict=True):
        need(
            type(t) is int
            and last < t
            and key == name
            and sha(encode(value) + b"\n") == pin,
            "changed or reordered checkpoint",
        )
        last = t


def references(workers, tok):
    need(type(workers) is dict and set(workers) == set(plan.BINS), "worker coverage")
    ref = workers["A"]["reference"]
    cores = workers["A"]["header"]["cores"]
    for a, digest in plan.BINS.items():
        w = workers[a]
        need(
            encode(w)
            == encode(
                {"header": audit.library.header(w["header"], digest), "reference": ref}
            )
            and w["header"]["cores"] == cores,
            "engine drift",
        )
    refs = {}
    for task, (key, digest, ids, reason, verdict) in zip(
        plan.tasks(), ref, strict=True
    ):
        need(
            task.key == key
            and digest == sha(encode(p.render(tok, task)))
            and verdict == p.quality(tok, task, ids, reason) == "correct",
            "reference drift",
        )
        refs[key] = ids
    need(len(refs) == 30, "missing reference")
    return refs


def compare_states(states, width):
    need(type(states) is list and len(states) == 8, "state packet")
    seen = set()
    for slot, (idx, size, digest) in enumerate(states):
        need(
            type(idx) is type(size) is int
            and idx == slot
            and size == (20879320 if slot >= 6 and width == 55 else 20522272)
            and type(digest) is str
            and re.fullmatch("[a-f0-9]{64}", digest)
            and digest not in seen,
            "state coverage",
        )
        seen.add(digest)
    return sum(size for _, size, _ in states)


def packets(group, step, order, cell, deadline):
    i, w, layout, _ = cell
    captured = None
    arms = {}
    size = 0
    counts = None
    for row, arm in zip(group, order, strict=True):
        need(
            set(row) == {"step", "arm", "wave", "evidence", "states", "wall"}
            and type(row["step"]) is int
            and row["step"] == step
            and row["arm"] == arm
            and type(row["wall"]) is int
            and 0 < row["wave"]["elapsed"] < row["wall"] <= deadline,
            "wrong worker or budget",
        )
        if arm == "C":
            counts = plan.proof.verify(row["evidence"], plan.shapes(w, layout))
        else:
            need(row["evidence"] == [], "instrumented control")
        if i == 2:
            size = compare_states(row["states"], w)
            if captured is None:
                captured = row["states"]
            need(encode(captured) == encode(row["states"]), "state mismatch")
        else:
            need(row["states"] == [], "state capture during timing")
        arms[arm] = row["wave"]
    need(counts and set(arms) == set(plan.BINS), "arm coverage")
    return arms, counts, size


def review(raw, design, tok):
    need(
        set(raw) == {"design", "workers", "waves"}
        and raw["design"] == sha(encode(design))
        and len(raw["waves"]) == 60
        and design["enrollment"] == p.identity(plan.tasks()),
        "raw drift",
    )
    refs = references(raw["workers"], tok)
    sums = {k: {"direct": 0, "stock": 0} for k in ("timing", "proof")}
    table = []
    states = 0
    for step, (cell, order, pin) in enumerate(design["schedule"]):
        tasks = plan.panel(*cell)
        ids = {t.key: p.render(tok, t) for t in tasks}
        need(p.identity(tasks) == pin, "trial identity")
        arms, counts, size = packets(
            raw["waves"][3 * step : 3 * step + 3],
            step,
            order,
            cell,
            design["deadline_ns"],
        )
        states += size
        i, w, a, d = cell
        for row in arms.values():
            record = {**row, "index": i, "width": w, "direction": d}
            need(
                set(row) == timing.WAVE
                and "errors"
                not in audit.validate_wave(record, (i, w, d, a), ids, refs, design),
                "response drift",
            )
        phase = "proof" if i == 2 else "timing"
        for k, v in counts.items():
            sums[phase][k] += v
        if phase == "timing":
            table.append({"cell": cell, "arms": arms})
    need(len(table) == 16 and states > 0, "incomplete study")
    return {
        "workers": 3,
        "references_per_worker": len(refs),
        "checked_answers": 480,
        "timed_answers": 384,
        "state_bytes_per_worker": states,
        "state_checks_per_worker": 32,
        "dispatch_chunks": sums,
        **plan.DENY,
    }, timing.score(table)


def diagnose(results, design):
    predictions = design["forecast"]["elapsed_ratio"]
    need(
        encode(design["forecast"]) == encode(plan.forecast(design["build"]["tile"])),
        "forecast drift",
    )
    rows = []
    for item in results["details"]:
        cell = item["cell"]
        ns = {a: r["elapsed"] for a, r in item["times"].items()}
        pred = log(predictions[str(cell[1]) + cell[2]])
        actual = log(ns["C"] / (ns["A"] * ns["X"]) ** 0.5)
        spread = abs(log(ns["A"] / ns["X"]))
        rows.append(
            {
                "cell": cell,
                "faster": ns["C"] < min(ns["A"], ns["X"]),
                "slower": ns["C"] > max(ns["A"], ns["X"]),
                "control_log_spread": spread,
                "predicted_log": pred,
                "observed_log": actual,
                "forecast_error": abs(actual - pred),
                "null_error": abs(actual),
            }
        )
    need(
        len(rows) == 16 and all(not row["faster"] or not row["slower"] for row in rows),
        "forecast coverage",
    )
    error = fmean(r["forecast_error"] for r in rows)
    baseline = fmean(r["null_error"] for r in rows)
    wins = sum(r["faster"] for r in rows)
    losses = sum(r["slower"] for r in rows)
    return {
        "observations": rows,
        "faster_both": wins,
        "slower_both": losses,
        "within_stock_range": len(rows) - wins - losses,
        "forecast_mae": error,
        "null_mae": baseline,
        "falsified": wins != 16,
        "median_control_spread": median(r["control_log_spread"] for r in rows),
        "retire_projection": error >= baseline or wins != 16,
        "new_gpu": False,
        "change_service": False,
        "next": "assess_device_prompt_work"
        if not results["all_clear"]
        else "independent_cpu_confirmation",
        **plan.DENY,
    }
