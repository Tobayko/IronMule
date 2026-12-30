"""Postmortem of a fixed experiment, with no route back to the serving path.

Identify changes in the CPU model from deleting one *training* group at a
time. This can establish why the fitted model changed, not the physical
cause of an outlier or the result of a future service request.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_vertical303 as scoring
from .dream_match import need

learn = scoring.learn
M = learn.M
AXES = (("row_width", 4), ("integer_reduction", 2), ("live_reuse", 1))


def faults(runs, i, j):
    problems = []
    for trial in M.design.ROUNDS:
        for order in range(2):
            a, b, aa = [runs[trial][i, j + 1, order, role] for role in range(3)]
            mask = sum((1 << c) for c in range(2) if b[c] >= min(a[c], aa[c]))
            if mask:
                problems.append([trial, order, mask])
    return problems


def influence(training, book, forecast):
    """Freeze the regularizer and chosen mixture when omitting a training family."""
    need(
        tuple(row["panel"] for row in training) == M.TRAIN
        and sha(encode(training)) == forecast["models"]["dream"]["training"],
        "wrong fitting inputs",
    )
    features = learn.features(book)
    mix = forecast["models"]["dream"]["mix_halves"]
    membership = {i: learn.groups(book["panels"][i]) for i in M.TRAIN}
    excluded = {}
    for group in sorted(set(membership.values())):
        keep = [r for r in training if membership[r["panel"]] != group]
        fit = learn.solve(
            [features[r["panel"]] for r in keep], [learn.numeric(r) for r in keep]
        )
        excluded[group] = [
            learn.pick(learn.predict(fit, features[i], mix)) for i in learn.EVALUATE
        ]
    report = []
    for k, item in enumerate(forecast["cases"]):
        arm = item["dream"]["first"]
        predicted = item["dream"]["forecast"]
        gain_choice = max(learn.ARMS, key=lambda j: (predicted[j]["gain"], -j))
        report.append(
            {
                "panel": item["panel"],
                "first": arm,
                "first_partial": item["partial"]["first"],
                "gain_only_diagnostic": gain_choice,
                "choice_changed_without": {
                    g: v[k] for g, v in excluded.items() if v[k] != arm
                },
            }
        )
    return report


def diagnose(runs, full, book, forecasts):
    need(
        sha(encode(forecasts) + b"\n") == scoring.FORECASTS
        and [r["panel"] for r in full] == list(range(M.data.COUNT)),
        "foreign results",
    )
    errors = influence([full[i] for i in M.TRAIN], book, forecasts)
    decisions = {r["panel"]: r for r in forecasts["cases"]}
    by_round = Counter()
    by_clock = Counter()
    nodes = []
    for index, row in enumerate(full):
        for j, item in enumerate(row["arms"]):
            failures = faults(runs, index, j)
            need(
                item["strict"] == (not failures)
                and item["lost_triples"]
                == [
                    sum(bool(mask & (1 << k)) for _, _, mask in failures)
                    for k in (0, 1)
                ],
                "veto mismatch",
            )
            by_round.update(t for t, _, _ in failures)
            by_clock.update(mask for _, _, mask in failures)
            forecast = None
            if index in decisions:
                prediction = decisions[index]["dream"]
                forecast = {
                    "first": prediction["first"] == j,
                    "prediction": prediction["forecast"][j],
                    "error_ppm": prediction["forecast"][j]["score"] - item["score"],
                }
            nodes.append(
                {
                    "id": 8 * index + j,
                    "case": index,
                    "arm": j,
                    "ablate": {axis: 8 * index + (j ^ bit) for axis, bit in AXES},
                    "positive": item["weak_ppm"] > 0,
                    "weak_ppm": item["weak_ppm"],
                    "strict": item["strict"],
                    "signed_evidence": sha(encode(item)),
                    "cost_ns": item["cost_ns"],
                    "cpu_ns": item["cpu_ns"],
                    "both_medians": item["median_win"],
                    "warning": item["warnings"],
                    "failed_clock_masks": failures,
                    "forecast": forecast,
                    "hypothesis": "fewer_horizontal_reductions",
                    "candidate_source": M.verify.PLAN,
                    "hardware_local_only": True,
                    "cause": "unresolved" if failures else "mechanism_unseparated",
                    "proof": "observed_isolated_contrast",
                    "service_watcher": None,
                }
            )
    counts = {}
    for group, indices in (("related", M.data.SEEN), ("novel", M.data.NEW)):
        subset = [e for e in errors if e["panel"] in indices]

        def missed(pair):
            arms = full[pair["panel"]]["arms"]
            return arms[pair["first"]]["score"] < max(v["score"] for v in arms)

        counts[group] = {
            "different_with_more_data": sum(
                e["first"] != e["first_partial"] for e in subset
            ),
            "different_without_one_group": sum(
                bool(e["choice_changed_without"]) for e in subset
            ),
            "different_from_predicted_gain": sum(
                e["first"] != e["gain_only_diagnostic"] for e in subset
            ),
            "missed_best": sum(missed(e) for e in subset),
            "missed_with_switch": sum(
                missed(e) and e["first"] != e["first_partial"] for e in subset
            ),
            "missed_after_veto": sum(
                missed(e) and not full[e["panel"]]["arms"][e["first"]]["strict"]
                for e in subset
            ),
        }
    vetoed = [n for n in nodes if not n["strict"]]
    return {
        "graph": {
            "format": 1,
            "ids": "case_times_eight_plus_arm",
            "nodes": nodes,
            "plan": M.verify.PLAN,
            "scope": M.design.MANIFEST,
            "parent": M.data.PRIOR,
            "programs": list(M.design.LABELS),
            "anchor": "predecessor_cpu_M",
            "service_generation": None,
            "control": "J8",
        },
        "audit": {
            "training_interventions": errors,
            "sensitivity": counts,
            "vetoed": len(vetoed),
            "single_round_only": sum(
                len({t for t, _, _ in n["failed_clock_masks"]}) == 1 for n in vetoed
            ),
            "concurrent_clock_vetoes": [by_clock[k] for k in (1, 2, 3)],
            "vetoed_triples_by_round": [by_round[k] for k in M.design.ROUNDS],
            "never_exclude_rounds": True,
            "hardware_cause": None,
            "performance_transfer": None,
            "approval": False,
        },
    }
