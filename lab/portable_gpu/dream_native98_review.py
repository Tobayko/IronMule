"""Decode the worker receipts into timing contrasts and a held policy challenge."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_native98_capture as cap

plan, need, fit, worker = cap.plan, cap.need, cap.fit, cap.worker
p = plan.p


def activity(r):
    totals = {"26": 0, "55": 0}
    saved = copies = 0
    onset = None
    jobs = r["wave"]["jobs"]
    for event, call in zip(r["events"], r["wave"]["calls"], strict=True):
        mode, (physical, copy, _) = event
        _, begin, end, _, members, _ = call
        if mode != "A" and onset is None:
            onset = begin
        if len(members) == 2 and all(jobs[k]["ticks"][0] > begin for k in members):
            n = int(members[0].split(".")[1])
            totals[str(n)] += end - begin
            saved += 2 * n - sum(item[1] for item in physical)
        copies += int(copy is not None)
    return {
        "saved": saved,
        "copies": copies,
        "pairs_ns": totals,
        "pair_total": sum(totals.values()),
        "onset": onset,
        "visible_before": None
        if onset is None
        else sum(j["worker"][0][0] <= onset for j in jobs.values()),
        "native_calls": sum(len(ev[1][0]) for ev in r["events"]),
        "copy_enqueue_ns": sum(
            ev[1][1][-1] - ev[1][1][-2] for ev in r["events"] if ev[1][1] is not None
        ),
    }


def assess(block, spec, order, serial):
    metrics = {}
    shifts = {}
    for r, arm in zip(block, order, strict=True):
        metrics[arm] = worker.verify(r, (*spec, arm), serial, block[0]["wave"])
        shifts[arm] = activity(r)
    need(
        shifts["L"]["saved"] + shifts["S"]["saved"] == shifts["C"]["saved"]
        and [shifts[k]["copies"] for k in "ABCLSX"] == [0, 0, 7, 2, 5, 0],
        "broken factorial",
    )
    digest = {}
    comparisons = {}
    for k, m in metrics.items():
        a, x = [worker.audit.delta(m, metrics[c]) for c in "AX"]
        digest[k] = [
            m["latest_first"],
            m["latest_end"],
            *[d["slower"][field] for field in ("first", "end") for d in (a, x)],
            shifts[k]["saved"],
            shifts[k]["copies"],
        ]
        comparisons[k] = {
            "tps": m["tps"],
            "clean": a["no_loss"] and x["no_loss"],
            "vs": {c: d["delta"] for c, d in zip("AX", (a, x), strict=True)},
        }

    def contrast(t):
        mid = (t["A"] + t["X"]) / 2
        return {
            "stock_gap": abs(t["A"] - t["X"]),
            "split_minus_stock": t["B"] - mid,
            "copy_minus_split": t["C"] - t["B"],
            "net_copy": t["C"] - mid,
            "interaction": t["C"] - t["L"] - t["S"] + mid,
        }

    return {
        "panel": spec[0],
        "lead": spec[1],
        "digest": digest,
        "activity": shifts,
        "comparisons": comparisons,
        "target": fit.target(block),
        "contrasts": {
            k: contrast(t)
            for k, t in {
                "latest_first": {a: r["latest_first"] for a, r in metrics.items()},
                "latest_end": {a: r["latest_end"] for a, r in metrics.items()},
                "pairs": {a: r["pair_total"] for a, r in shifts.items()},
                **{
                    w: {a: r["pairs_ns"][w] for a, r in shifts.items()}
                    for w in ("26", "55")
                },
            }.items()
        },
    }


def evaluate(weights, held):
    rows = []
    for grid, r in zip(fit.ARMS, held, strict=True):
        label = str(r["lead"])
        pred = weights["predictions"][label]
        y = r["target"]
        regret = {k: y[k] - min(y.values()) for k in fit.ARMS}
        policies = {**weights["policies"][label], "grid": grid}
        rows.append(
            {
                "forecast": pred,
                "picks": policies,
                "regret": {
                    **{k: regret[v] for k, v in policies.items()},
                    "uniform": fmean(regret.values()),
                },
                "mae": fmean(abs(y[k] - pred[k]) for k in fit.ARMS),
                "zero": fmean(abs(v) for v in y.values()),
                "clean": r["comparisons"][policies["dream"]]["clean"],
            }
        )
    scores = {k: fmean(r["regret"][k] for r in rows) for k in rows[0]["regret"]}
    return {
        "blocks": rows,
        "regret": scores,
        "mae": fmean(r["mae"] for r in rows),
        "zero": fmean(r["zero"] for r in rows),
        "beats_all": all(
            scores["dream"] < v for k, v in scores.items() if k != "dream"
        ),
        "dream_clean": sum(r["clean"] for r in rows),
    }


def equal_budget(data, score):
    """Charge every method all training and control waves plus one blinded choice.

    Use the original per-wave timeout. Idle credit cannot buy an extra
    query. Uniform search reports its exact expected time over the menu.
    """
    cap_ns = plan.prior.prior.CAP
    shared = [r["wave"]["elapsed"] for b in data["train"] for r in b]
    shared += [
        r["wave"]["elapsed"] for b in data["held"] for r in b if r["arm"] in "AX"
    ]
    need(len(shared) == 32, "unequal training or controls")
    costs = dict.fromkeys(score["regret"], sum(shared))
    for block, study in zip(data["held"], score["blocks"], strict=True):
        times = {r["arm"]: r["wave"]["elapsed"] for r in block if r["arm"] in fit.ARMS}
        need(set(times) == set(fit.ARMS), "unequal held budget")
        for method, pick in study["picks"].items():
            costs[method] += times[pick]
        costs["uniform"] += fmean(times.values())
    need(all(0 < v <= 36 * cap_ns for v in costs.values()), "study over budget")
    return {
        "shared_waves": len(shared),
        "shared_ns": sum(shared),
        "picks_per_method": 4,
        "wave_limit_ns": cap_ns,
        "worker_ns": costs,
        "actual_equal_runtime": False,
        "equal_query_budget": True,
    }


def review(data, serial):
    plan.verify(serial)
    need(
        set(data) == {"train", "held", "scope", "fit", *p.plan.DENY}
        and data["scope"] == sha(encode(cap.mandate()))
        and all(data[k] is False for k in p.plan.DENY),
        "untrusted mandate",
    )

    def blocks(name, specs, orders):
        return [
            assess(b, s, o, serial)
            for b, s, o in zip(data[name], specs, orders, strict=True)
        ]

    train = blocks("train", plan.TRAIN, fit.TRAIN)
    weights = fit.fit(data["train"])
    need(encode(weights) == encode(data["fit"]), "changed train-only fit")
    held = blocks("held", plan.HELD, fit.HELD)
    score = evaluate(weights, held)
    return {
        "train": train,
        "held": held,
        "score": score,
        "budget": equal_budget(data, score),
        "clean": {k: sum(r["comparisons"][k]["clean"] for r in held) for k in fit.ARMS},
        "train_waves": 24,
        "held_waves": 24,
        "held_queries_per_method": 4,
        "equal_gpu_budget_proof": False,
        "distribution_match": False,
        **p.plan.DENY,
    }
