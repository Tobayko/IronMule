"""Separate causal intervention effects, predictive performance and original fidelity."""

from fractions import Fraction
from itertools import combinations

from ironmule._experience_store import encode

from . import dream_segment_audit as audit
from .dream_match import need

study = audit.study
predict = study.predict
trace = audit.trace
MASKS = tuple(range(8))


def first(x, y):
    for b, (a, c) in enumerate(zip(x["layers"], y["layers"], strict=True)):
        for name in trace.ORDER:
            for t, (left, right) in enumerate(
                zip(a["stages"][name], c["stages"][name], strict=True)
            ):
                if left != right:
                    return [b, name, t]
    return None


def rows(left, right, b):
    return [
        8 * t + r
        for t, (a, c) in enumerate(
            zip(left["layers"][b]["ranks"], right["layers"][b]["ranks"], strict=True)
        )
        for r, (x, y) in enumerate(zip(a, c, strict=True))
        if x != y
    ]


def invariant(a, c, b):
    return (
        a["layers"][:b] == c["layers"][:b]
        and all(
            a["layers"][b][k] == c["layers"][b][k] for k in ("conv", "state", "ids")
        )
        and all(
            a["layers"][b]["stages"][k] == c["layers"][b]["stages"][k]
            for k in trace.ORDER[: trace.ORDER.index("down")]
        )
    )


def aligned_ranks(left, right):
    return all(
        a["ids"] == b["ids"]
        for a, b in zip(left["layers"], right["layers"], strict=True)
    )


def audit_edges(data, i, cut):
    # All twelve edges of the cube. Change exactly one layer while holding
    # every other treatment fixed, independently for each geometry.
    checks = []
    for mask in MASKS:
        for b in range(3):
            off = mask ^ (1 << b)
            if mask < off:
                continue
            a, af = data[i, cut, mask]
            c, cf = data[i, cut, off]
            need(invariant(a, c, b), "changed upstream path")
            lo = b * 440
            need(
                af[:lo] == cf[:lo] and not any(cf[lo : lo + 440]),
                "intervention leakage",
            )
            switched = [j for j, t in enumerate(af[lo : lo + 440]) if t]
            observed = rows(a, c, b)
            checks.append(
                {
                    "on": mask,
                    "layer": b,
                    "changed_dispatch": len(switched),
                    "changed_down": len(observed),
                    "coincide": observed == switched,
                    "changed_ends": a["ends"] != c["ends"],
                }
            )
    return checks


def compare(data, i, cut):
    full, fa = data[i, 0, 7]
    split, sa = data[i, cut, 7]
    x = data[i, 0, 6][0]
    y = data[i, cut, 6][0]
    switches = [p != q for p, q in zip(fa, sa, strict=True)]
    need(len(switches) == len(predict.POINTS), "incomplete dispatch")
    diffs = [j for j, v in enumerate(switches[:440]) if v]
    direct = rows(full, split, 0)
    observed = first(full, split)
    before = invariant(full, split, 0)
    local = (
        before
        and bool(diffs)
        and observed == [0, "down", diffs[0] // 8]
        and direct == diffs
        and x["layers"][0] == y["layers"][0]
    )
    result = {
        "i": i,
        "cut": cut,
        "first": observed,
        "flips": [sum(switches[b * 440 : (b + 1) * 440]) for b in range(3)],
    }
    for key in (
        "same",
        "native",
        "endpoint",
        "argmax",
        "harm",
        "states",
        "cache",
        "matched_ids",
    ):
        result[key] = []
    for mask in MASKS:
        a = data[i, 0, mask][0]
        c = data[i, cut, mask][0]
        decisions = {
            "same": a == c,
            "native": full == c,
            "endpoint": a["ends"] == c["ends"],
            "argmax": all(
                v[1] == w[1] for v, w in zip(a["ends"], c["ends"], strict=True)
            ),
            "harm": a != full,
            "states": all(
                l[k] == r[k]
                for l, r in zip(a["layers"], c["layers"], strict=True)
                for k in ("conv", "state")
            ),
            "cache": all(a["edge"][k] == c["edge"][k] for k in trace.old.CACHE),
            "matched_ids": aligned_ranks(a, c),
        }
        for key, value in decisions.items():
            if value:
                result[key].append(mask)
    return {
        **result,
        "all_vector_first": first(data[i, 0, 0][0], data[i, cut, 0][0]),
        "rank_changes": bytes(switches).hex(),
        "first_switch": diffs[:1],
        "first_down": direct[:1],
        "first_layer_switch_set_exact": diffs == direct,
        "prefix_matched": before,
        "first_layer_restored": x["layers"][0] == y["layers"][0],
        "local": local,
        "forced_drift": [
            a != c for a, c in zip(full["ends"], split["ends"], strict=True)
        ],
    }


def group_scores(cases, forecast):
    train = [[bool(z) for z in bytes.fromhex(x)] for x in forecast["labels"]]
    need(encode(predict.fit(train)) == encode(forecast), "changed prior")
    models = {
        k: predict.estimate(v, train)
        for k, v in (("chosen", forecast["rule"]), ("pooled", "pooled"))
    }
    models["none"] = [Fraction()] * len(predict.POINTS)

    def score(row, p):
        return predict.brier(p, [bool(x) for x in bytes.fromhex(row["rank_changes"])])

    out = []
    for task, start in (("record", 0), ("copy", 2)):
        for cut in (26, 29):
            subset = [
                r for r in cases if start <= r["i"] < start + 2 and r["cut"] == cut
            ]
            need(len(subset) == 2, "held-out group")
            vals = {k: sum(score(r, p) for r in subset) / 2 for k, p in models.items()}
            out.append(
                {
                    "task": task,
                    "cut": cut,
                    "brier": {k: str(v) for k, v in vals.items()},
                    "eligible": all(7 in r["matched_ids"] for r in subset),
                    "improved": vals["chosen"] < min(vals["pooled"], vals["none"]),
                }
            )
    return out


def search(cases, queries, field):
    need(
        field in ("same", "native") and set(queries) == {"dream", "grid", "coordinate"},
        "policy coverage",
    )

    def score(q):
        need(
            len(q) == len(set(q)) == 2
            and all(type(m) is int and m in range(7) for m in q),
            "unequal budget",
        )
        return sum(7 not in r[field] and bool(set(q) & set(r[field])) for r in cases)

    random = [score(q) for q in combinations(range(7), 2)]
    return {
        "budget": 3,
        "rescues": {k: score(v) for k, v in queries.items()},
        "uniform": str(Fraction(sum(random), len(random))),
        "uniform_subsets": len(random),
        "unsolved": sum(not r[field] for r in cases),
        "stock_matches": sum(7 in r[field] for r in cases),
        "touched_intact": {
            k: sum(m in r["harm"] for r in cases for m in q) for k, q in queries.items()
        },
    }


def report(data, forecast):
    expected = {key[:3] for key in audit.panel.jobs(True)}
    need(set(data) == expected, "incomplete study")
    cases = [compare(data, i, cut) for i in range(4) for cut in (26, 29)]
    controls = [
        {
            "i": i,
            "exact": data[i, 0, 7][0] == data[i, 0, 0][0],
            "ends": data[i, 0, 7][0]["ends"] == data[i, 0, 0][0]["ends"],
        }
        for i in (4, 5)
    ]
    return {
        "forecast": forecast,
        "cases": cases,
        "scores": group_scores(cases, forecast),
        "search": {
            k: search(cases, forecast["queries"], k) for k in ("native", "same")
        },
        "short_controls": controls,
        "edges": [
            {"i": i, "cut": cut, "contrasts": audit_edges(data, i, cut)}
            for i in range(4)
            for cut in audit.panel.CUTS
        ],
        "count": {"stock": 42, "reader": 300},
        "timing": False,
    }


def decide(report):
    rows = report["cases"]
    scores = report["scores"]
    need(
        [(r["i"], r["cut"]) for r in rows]
        == [(i, c) for i in range(4) for c in (26, 29)]
        and [(s["task"], s["cut"]) for s in scores]
        == [(k, c) for k in ("record", "copy") for c in (26, 29)]
        and len(report["edges"]) == 12
        and all(len(e["contrasts"]) == 12 for e in report["edges"]),
        "partial evaluation",
    )
    transfer = all(s["eligible"] and s["improved"] for s in scores)
    local = all(r["local"] for r in rows)
    consistent = all(t["coincide"] for e in report["edges"] for t in e["contrasts"])
    common = [m for m in MASKS[:-1] if all(m in r["native"] for r in rows)]
    if not consistent:
        next_step = "check_actual_down_inputs_and_reduction"
    elif not local:
        next_step = "trace_earliest_counterexample"
    elif any(0 not in r["same"] for r in rows):
        next_step = "isolate_residual_with_fixed_arithmetic"
    elif not common:
        next_step = "avoid_split_preserve_complete_prompt"
    else:
        next_step = "challenge_on_unseen_full_inputs"
    return {
        "local_effect_on_every_case": local,
        "all_edges_match_dispatch": consistent,
        "forecast_supported": transfer,
        "retire_rule": not transfer,
        "native_common": common,
        "generalization_proven": False,
        "service_change": False,
        "gpu": False,
        "timing_eligible": False,
        "next": {
            "target": next_step,
            "fresh_only": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        **study.p.plan.DENY,
    }
