"""Forward error and decision loss for the archived admission forecasts."""

from pathlib import Path
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_offset_forecast as fore
from . import dream_offset_study as study
from .dream_match import need

PIN = "8cc2ce5b94bf44585ec00b93a23e38c183c9eccc93cc36867777d218b3b2ef90"
audit = fore.audit
NAMES = fore.estimator.OPTIONS
TARGETS = ("first", "finish", "max_first", "max_finish", "wall")
REQUIRED = TARGETS[:-1]


def _residual(y, x):
    need(y > 0 and x > 0, "invalid response")
    return {
        "actual": y,
        "predicted": x,
        "relative": abs(x - y) / y,
        "absolute_ns": abs(x - y),
        "signed_ns": x - y,
        "bias": (x - y) / y,
    }


def _flatten(key, items):
    return {f"{key}_{k}": mean(r[k] for r in items) for k in items[0]}


def assess_row(hat, observed):
    clients = observed["clients"]
    truth = [c["ahead"] > c["own"] for c in clients]
    ahead = hat["ahead"]
    n = len(clients)
    need(
        n == len(truth) == len(ahead)
        and 2 <= n <= 16
        and all(type(x) is bool for x in ahead),
        "unaligned cases",
    )
    details = {}
    result = {
        "ahead_accuracy": sum(a == b for a, b in zip(truth, ahead, strict=True)) / n,
        "ahead_false_positive": sum(
            not a and b for a, b in zip(truth, ahead, strict=True)
        )
        / n,
        "always_earlier": sum(truth) / n,
        "always_own": 1 - sum(truth) / n,
    }
    for key in ("first", "finish"):
        entries = [_residual(c[key], x) for c, x in zip(clients, hat[key], strict=True)]
        details[key] = entries
        top = "max_" + key
        details[top] = [_residual(observed["metrics"][key], max(hat[key]))]
        result.update(_flatten(key, entries))
        result.update(_flatten(top, details[top]))
    details["wall"] = [_residual(observed["metrics"]["wall"], hat["work"])]
    result.update(_flatten("wall", details["wall"]))
    details.update({"actual_wait_majority": truth, "forecast_wait_majority": ahead})
    return result, details


def _slices():
    families = [row[-1] for row in audit.CASES]
    return {
        "all": list(range(len(families))),
        "delayed": [i for i, (_, _, lag, _) in enumerate(audit.CASES) if lag],
        "new_language": list(range(11, len(families))),
        **{
            f"family_{j}": [i for i, k in enumerate(families) if j == k]
            for j in sorted(set(families))
        },
        **{
            f"omit_{j}": [i for i, k in enumerate(families) if j != k]
            for j in sorted(set(families))
        },
    }


def _test(summary):
    grouped = {}
    beats = {}
    for key, indices in _slices().items():
        grouped[key] = {
            method: study._value_map([summary[method][i] for i in indices], mean)
            for method in NAMES
        }
        final = grouped[key]["selected"]
        beats[key] = {
            m: all(
                final[t + "_relative"] < grouped[key][m][t + "_relative"]
                for t in REQUIRED
            )
            for m in fore.estimator.METHODS
        }
    win = all(all(v.values()) for k, v in beats.items() if not k.startswith("family_"))
    superior = all(
        m["selected"]["ahead_accuracy"]
        > max(m["selected"][k] for k in ("always_own", "always_earlier"))
        for k, m in grouped.items()
        if not k.startswith("family_")
    )
    return grouped, beats, win, superior


def prove(raw, reference):
    load = audit.archive.load
    commit = load(raw, "committed400")
    need(
        sha(raw["committed400.json"]) == PIN
        and commit["fit_ns"] > 0
        and all(sha(raw[k]) == v for k, v in commit["inputs"].items())
        and sha(Path(fore.__file__).read_bytes())
        == commit["source"]["dream_offset_forecast.py"]
        and sha(Path(fore.estimator.__file__).read_bytes())
        == commit["source"]["arrival_forecast.py"],
        "unbound cost model",
    )
    need(
        load(raw, "precommit399")["stamp"]
        < commit["stamp"]
        < load(raw, "qualified398")["stamp"],
        "post hoc prediction",
    )
    plan = fore.freeze(raw)
    audit.same(plan, load(raw, "forecast400"))
    new = {item["prompt"] for group in reference.values() for item in group["inputs"]}
    need(new and new.isdisjoint(plan["inputs"]), "prompt reuse")
    return plan


def score(raw):
    _, ref, _, _ = audit.evidence(raw, study.PLAN, True)
    plan = prove(raw, ref)
    summary, trace = study.analyze(raw)
    results, full = {}, {}
    for method in NAMES:
        outcomes = []
        frames = []
        for case, observed in zip(plan["targets"], trace["waves"], strict=True):
            scored = [assess_row(case[method], row) for row in observed]
            outcomes.append(study._value_map([v for v, _ in scored], mean))
            frames.append([f for _, f in scored])
        results[method] = outcomes
        full[method] = frames
    grouped, beats, win, classification = _test(results)
    detailed = {"cases": results, "paths": full}
    return {
        "methods": NAMES,
        "fit": {k: plan["model"][k]["selected"] for k in ("prefill", "decode")},
        "calls": len(plan["samples"]),
        "forward": summary["paths"],
        "arms": grouped,
        "dominance": beats,
        "timing_advantage": win,
        "classification_advantage": classification,
        "model": sha(encode(plan["model"])),
        "audit": summary["trace"],
        "trace": sha(encode(detailed)),
        "scope": "advisory_cpu_timings_only",
        "rights": audit.WRITES,
        "causal_mechanism_established": False,
        "hardware_transfer": False,
        "trained_on_sham": False,
        "usd": 0,
    }, detailed
