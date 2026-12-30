"""Chronological device-blocked CPU validation of the 35B performance learner."""

from __future__ import annotations

from collections import Counter
from math import comb
from statistics import fmean

from ironmule import performance_audit as audit
from ironmule import performance_learning as pl
from ironmule._experience_store import encode, sha

from . import dream_performance_archive as archive
from . import dream_performance_input as inputs
from . import performance_observation as obs

LOCK = "f466cb11dbc2b75c5a9255bde134c097fde2bc3d749e88429d6ba81ec201e4f1"
TRAIN = (2, 4, 8)
CONTROLS = ("neutral", "median", "noise", "probe", "previous")
KEYS = (
    "mae",
    "regret",
    "repeated_loss",
    "direct_axes_mae",
    "tested_mae",
    "positive_bias",
    "load_match",
    "match",
    "abstained",
)
DENY = {
    "permission": False,
    "auto_select": False,
    "g2": False,
    "causal_proof": False,
    "hardware_maximum": False,
}


def _check(rule):
    if not rule:
        raise ValueError("invalid retrospective performance experiment")


def pre(host):
    data = []
    for r in host["chain"]:
        model = r["proposal"]
        data.append(inputs.signal(host["base"], host["hardware"], model, model["grid"]))
    _check(len({x.source for x in data}) == len(data))
    return tuple(data)


def learn(hosts):
    """The fit API has no path to evaluation hosts."""
    _check(set(hosts) == set(archive.SPLIT["fit"]))
    out = {}
    for index, name in enumerate(archive.SPLIT["fit"], 1):
        host = hosts[name]
        signals = pre(host)[1:]
        if index == 1:
            model = pl.Learner(signals[0])
        _check(
            len(signals) == 3 and host["hardware"]["device_sha256"] not in model.devices
        )
        effects = tuple(
            inputs.effect(x, row["evidence"], row["seconds"])
            for x, row in zip(signals, host["chain"][1:], strict=True)
        )
        model.observe(effects)
        if index in TRAIN:
            out[index] = model.branch()
    return out


def freeze(models, signals):
    """Make all device-transfer forecasts before accepting test labels."""
    _check(tuple(models) == TRAIN and type(signals) is tuple and 1 <= len(signals) <= 3)
    _check(len({x.device for x in signals}) == len({x.parent for x in signals}) == 1)
    _check(len({x.source for x in signals}) == len(signals))
    _check(
        all(
            len(m.devices) == k and signals[0].device not in m.devices
            for k, m in models.items()
        )
    )
    return [
        {str(k): m.predict(x, baselines=k == 8) for k, m in models.items()}
        for x in signals
    ]


def _avg(records, keys):
    out = {}
    for key in keys:
        available = [r[key] for r in records if r[key] is not None]
        out[key] = fmean(available) if available else None
    return out


def score_host(models, host, frozen):
    """Optional online control observes a child only after its own score."""
    signals = pre(host)[1:]
    _check(encode(frozen) == encode(freeze(models, signals)))
    trained = models[8]
    updated = trained.branch()
    last = [0.0] * pl.COUNT
    rows = []
    for signal, forecast, r in zip(signals, frozen, host["chain"][1:], strict=True):
        online = updated.predict(signal)
        comparisons = {k: forecast["8"]["baselines"][k] for k in CONTROLS[:-1]}
        comparisons.update({f"fit{k}": forecast[str(k)]["projected"] for k in TRAIN})
        comparisons.update(previous=last, online=online["projected"])
        ticket = sha(encode([forecast, last, online]))
        actual = inputs.effect(signal, r["evidence"], r["seconds"])
        diagnostic = audit.diagnose(forecast["8"], actual, obs.AXES)
        scores = {k: audit.score(x, actual) for k, x in comparisons.items()}
        _check(scores["fit8"] == diagnostic["gain"])
        rows.append(
            {
                "ticket": ticket,
                "prediction": forecast,
                "scores": scores,
                "observed": actual.trial,
                "online": online,
                "audit": diagnostic,
                "online_brier": (online["pass_probability"] - int(actual.passed)) ** 2,
            }
        )
        updated.observe((actual,))
        last = [max(-1.0, min(1.0, x)) for x in actual.gains]
    return {
        "device": signals[0].device,
        "rows": rows,
        "brier": fmean(r["audit"]["brier"] for r in rows),
        "online_brier": fmean(r["online_brier"] for r in rows),
        "methods": {
            k: _avg([r["scores"][k] for r in rows], KEYS) for k in rows[0]["scores"]
        },
    }


def _paired(devices, method):
    d = [x["methods"][method]["mae"] - x["methods"]["fit8"]["mae"] for x in devices]
    w = sum(v > 0 for v in d)
    n = sum(v != 0 for v in d)
    p = sum(comb(n, k) for k in range(w, n + 1)) / 2**n
    return {
        "wins": w,
        "losses": n - w,
        "ties": len(d) - n,
        "delta_mae": fmean(d),
        "p_one_sided": p,
    }


def summarize(results):
    devices = list(results.values())
    _check(len(devices) == len({r["device"] for r in devices}) and devices)
    methods = {
        k: _avg([r["methods"][k] for r in devices], KEYS) for k in devices[0]["methods"]
    }
    tests = {k: _paired(devices, k) for k in CONTROLS}
    ok = len(devices) >= 8 and all(
        r["delta_mae"] > 0
        and r["p_one_sided"] <= 0.01
        and methods["fit8"]["regret"] <= methods[k]["regret"]
        and methods["fit8"]["load_match"] is not None
        and methods["fit8"]["load_match"] >= methods[k]["load_match"]
        for k, r in tests.items()
    )
    return {
        "devices": len(devices),
        "trials": sum(len(r["rows"]) for r in devices),
        "brier": fmean(r["brier"] for r in devices),
        "online_brier": fmean(r["online_brier"] for r in devices),
        "methods": methods,
        "paired": tests,
        "research_gate": ok,
        **DENY,
    }


def history(data):
    trials = [
        r for group in data.values() for host in group.values() for r in host["chain"]
    ]
    parents = [r for r in trials if r["proposal"]["parent"] is None]
    children = [r for r in trials if r["proposal"]["parent"] is not None]

    def summarize_arm(arms):
        points = [r["evidence"] for r in arms]
        label = Counter()
        for p in points:
            label[",".join(p["pareto"]["front"])] += 1
        hits = sum(p["status"] == "passed" for p in points)
        return {
            "trials": len(points),
            "passed": hits,
            "answers": sum(p["answers"] for p in points),
            "identity": sum(p["identity"] for p in points),
            "axes": len(points) * pl.COUNT,
            "watcher_axes": sum(sum(p["tested"]) for p in points),
            "pareto_observations": dict(label),
            "seconds_after_selection": sum(r["seconds"] for r in arms),
            "usd_per_pass": None,
            "metered_cost": False,
        }

    return {"parent": summarize_arm(parents), "child": summarize_arm(children)}


def analyze(data):
    census = archive.validate(data)
    models = learn(data["fit"])
    frozen = {
        g: {name: freeze(models, pre(data[g][name])[1:]) for name in archive.SPLIT[g]}
        for g in ("later", "older")
    }
    before = sha(encode(frozen))
    raw = {
        g: {name: score_host(models, data[g][name], x) for name, x in h.items()}
        for g, h in frozen.items()
    }
    _check(before == sha(encode(frozen)))
    results = {k: summarize(v) for k, v in raw.items()}
    return {
        "plan": [archive.LOCK, LOCK],
        "census": census,
        "forecasts": before,
        "source": sha(encode(data)),
        "evidence": sha(encode(raw)),
        "summary": results,
        "history": history(data),
        "states": {str(k): m.state for k, m in models.items()},
        "recommendation": "independent_replication"
        if results["later"]["research_gate"]
        else "retain_existing_selector",
        **DENY,
    }, raw
