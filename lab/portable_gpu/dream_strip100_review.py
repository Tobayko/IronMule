"""Audit the V100 prefill intervention and score the frozen predictions."""

from math import log
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_strip100_capture as cap

plan, p, need = cap.plan, cap.p, cap.need


def compare(digest, arm):
    """Separate the time spent in the target from whole-call latency.

    A and X are two independent timings of the identical unsplit operation.
    The spread is a conservative sensitivity check, not a significance test.
    """
    need(arm in ("B", "C") and set(digest) == set("ABCX"), "unknown intervention")
    a, x, c = (digest[k] for k in ("A", "X", arm))
    gaps = [min(a[i], x[i]) - c[i] for i in range(3)]
    noise = [abs(a[i] - x[i]) for i in range(3)]
    return {
        "first": gaps[0] >= 0,
        "through_end": gaps[1] >= 0,
        "clear": all(gaps[i] > noise[i] for i in (0, 1)),
        "target_ahead": gaps[2] > 0,
        "first_log_cost": log(c[0] / min(a[0], x[0])),
        "target_log_cost": log(c[2] / min(a[2], x[2])),
        "control_spread": [noise[i] / min(a[i], x[i]) for i in (0, 1)],
    }


def summarize(serial, block, spec):
    panel, n, arms = spec
    need(type(block) is list and len(block) == 4, "incomplete block")
    digest = {}
    for rec, arm in zip(block, arms, strict=True):
        need(
            set(rec) == {"spec", "rows"}
            and encode(rec["spec"]) == encode([panel, n, arm]),
            "wrong case or order",
        )
        rows = rec["rows"]
        cap.probe.validate(serial, panel, n, arm, rows)
        t, parts = rows[0][3]
        digest[arm] = [t, sum(row[3][0] for row in rows), sum(v[4] for v in parts)]
    for v in digest.values():
        v.append(all(v[i] <= digest[k][i] for i in (0, 1) for k in "AX"))
    return {
        "panel": panel,
        "n": n,
        "digest": digest,
        "contrasts": {k: compare(digest, k) for k in "BC"},
    }


def score(train, held, fit):
    """All rules pay for training, both held controls and one held variant.

    Uniform integrates both possible picks per block. The fixed elapsed
    envelope covers every possible policy on this table without reinvestment.
    """
    common = sum(v[1] for b in train for v in b["digest"].values()) + sum(
        b["digest"][k][1] for b in held for k in "AX"
    )
    cap_ns = common + sum(max(b["digest"][k][1] for k in "BC") for b in held)
    mae = {
        name: fmean(
            abs(
                b["contrasts"][k]["first_log_cost"]
                - (fit["forecasts"][name][str(b["n"])][k] if name != "zero" else 0)
            )
            for b in held
            for k in "BC"
        )
        for name in (*fit["forecasts"], "zero")
    }
    rules = {}
    for rule in (*fit["choices"], "grid", "uniform"):
        selections = []
        for i, b in enumerate(held):
            arms = (
                "BC"
                if rule == "uniform"
                else "BC"[i % 2]
                if rule == "grid"
                else fit["choices"][rule][str(b["n"])]
            )
            d = b["digest"]
            fastest = min(d[k][0] for k in "BC")
            selections.append(
                [
                    fmean(x)
                    for x in zip(
                        *(
                            (
                                log(d[k][0] / fastest),
                                d[k][3],
                                b["contrasts"][k]["clear"],
                                d[k][1],
                            )
                            for k in arms
                        ),
                        strict=True,
                    )
                ]
            )
        regret, clean, clear, ns = map(sum, zip(*selections, strict=True))
        need(common + ns <= cap_ns, "budget exceeded")
        rules[rule] = {
            "regret": regret / len(held),
            "no_loss": clean,
            "clear": clear,
            "charged_ns": common + ns,
        }
    return {
        "mae": mae,
        "methods": rules,
        "common_ns": common,
        "ceiling_ns": cap_ns,
        "queries": 4 * len(train) + 3 * len(held),
        "held_blocks": len(held),
    }


def review(d, serial, probe, kernel):
    cap.probe.verify_serial(serial)
    cap.screen(serial, kernel, probe)
    need(
        set(d) == {"scope", "cpu", "train", "held", "fit", *p.plan.DENY}
        and d["scope"] == sha(encode(cap.mandate()))
        and encode(d["cpu"]) == encode(probe["cpu"])
        and all(d[k] is False for k in p.plan.DENY),
        "invalid timing envelope",
    )

    def stage(first):
        data = d["train" if first else "held"]
        need(type(data) is list and len(data) == 8, "wrong panel size")
        return [
            summarize(serial, b, s)
            for b, s in zip(data, plan.specs(first), strict=True)
        ]

    train = stage(True)
    fit = cap.fit(d["train"])
    need(encode(fit) == encode(d["fit"]), "forecast not reproducible from training")
    held = stage(False)
    return {
        "train": train,
        "held": held,
        "score": score(train, held, fit),
        **p.plan.DENY,
    }
