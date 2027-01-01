"""Separate research domain for both-order CPU feedback on the hybrid experiment.

No reconstructed CPU observation enters a 35B service domain. Learn the seven
performance dimensions per load and retain independent quality vetoes.
"""

from __future__ import annotations

from statistics import fmean

from ironmule import performance_learning as learn
from ironmule._experience_store import encode, sha

from . import recurrent_assessment as audit
from . import recurrent_panel as p


def digest(obj):
    return sha(encode(obj))


DOMAIN = digest(["hybrid-cpu/1", p.trace.probe.MODEL, "native-visible-tokens", learn.LOADS])
AXES = p.paired.HIGHER + p.paired.LOWER


def signal(plan, source, hardware, teacher):
    """Plan-time inputs only. No timing, response or status from this trial."""
    p.require(plan["stage"] in ("unseen", "transfer") and plan["match"] == teacher["selected"]
              and plan["model"] == hardware["model"] == p.trace.probe.MODEL, "forecast scope")
    selected, = (x for x in teacher["grid"] if x["match"] == teacher["selected"])
    anchored = int(plan.get("anchored", False))
    sharing = int("fanout" in plan)
    params = [plan["depth"], plan["match"], anchored, sharing]
    device = digest(hardware)
    parent = digest([DOMAIN, hardware, plan["seq_ctx"], plan["slots"], "paired-split"])
    scope = digest([parent, plan, source])
    feats = (1.0, plan["depth"] / 4, plan["match"] / 12, float(anchored), float(sharing),
             plan["max_rows"] / 64, plan["slots"] / 16)
    # The only directly priced workload is the pair. Do not copy its
    # throughput estimate into unobserved loads or into first-token latency.
    prior = fmean(x["control_ns"] / x["expected_ns"] - 1 for x in selected["pair"])
    direct = (max(-1.0, min(1.0, prior)),) + (0.0,) * (learn.ORDER - 1)
    return learn.Signal(DOMAIN, scope, device, parent, digest([scope, params, teacher]),
                        digest(params), feats, direct)


def effect(x, examples, anchors):
    require = p.require
    require(len(examples) == 20 and len({(e["order"], e["name"]) for e in examples}) == 20,
            "complete observation")
    elapsed = sum(e[k]["elapsed"] for e in examples for k in audit.ORDINARY)
    gains, spread = [], []
    for order in range(2):
        for load in learn.LOADS:
            names = ({"copy_" + k for k in learn.LOADS[:4]} if load == "aggregate" else
                     {"mixed" if load == "mixed" else "copy_" + load})
            batch = [e for e in examples if e["order"] == order and e["name"] in names]
            require(len(batch) == len(names), "missing forecast axis")
            a, b, aa = (audit.metrics([e[k] for e in batch]) for k in audit.ORDINARY)
            first, second = audit.margins(b, a), audit.margins(b, aa)
            for key in AXES:
                gains.append(min(first[key], second[key]))
                spread.append(abs(a[key] - aa[key]) / max(a[key], aa[key]))
    # A fail-closed research outcome. There is deliberately no synthetic
    # positive service label for an isolated comparison.
    require(any(audit.comparison(e)["reject"] for e in examples), "requires separate independent review")
    return learn.Effect(x, digest([x.scope, anchors]), False, tuple(gains), tuple(spread),
                        (True,) * learn.COUNT, elapsed)


def forecast(teacher, hardware, initial_plan, transfer, first, anchors):
    """Fit once, forecast the unseen transfer panel before its first run."""
    initial = signal(initial_plan["plan"], initial_plan["source"], hardware, teacher)
    learner = learn.Learner(initial)
    initial_prediction = learner.predict(initial, baselines=True)
    observed = effect(initial, first, anchors)
    learner.observe((observed,))
    next_signal = signal(transfer["design"], transfer["source"], hardware, teacher)
    prediction = learner.predict(next_signal, baselines=True)
    return {"schema": "hybrid-forecast/1", "initial": initial_prediction, "first": observed.wire(),
            "transfer": prediction, "plan_digest": digest(transfer),
            "held_measurement": list(anchors), "watcher_vote": None, **p.DENY}


def score(prediction, observed):
    """Order-preserving losses for the model and every simple prior."""
    p.require(prediction["features"] == digest(observed.signal.wire()) and not prediction["permission"],
              "forecast identity")
    results = {}
    for k, values in {"model": prediction["projected"], **prediction["baselines"]}.items():
        differences = [actual - guess for actual, guess in zip(observed.gains, values, strict=True)]
        results[k] = {"mae": fmean(map(abs, differences)), "bias": fmean(differences),
                      "false_positive_axes": sum(guess > 0 and actual < 0 for actual, guess in
                                                 zip(observed.gains, values, strict=True))}
    return {"trial": observed.trial, "losses": results, "actual": list(observed.gains),
            "control_spread": list(observed.spread), "estimate": prediction["projected"],
            "model_advantage_established": False, "held_devices": 0, "next": "pause", **p.DENY}
