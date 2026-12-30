"""Diagnose paired prefill trials and isolated interventions without changing serving policy."""

from math import isfinite, log
from statistics import fmean, mean


def _check(ok):
    if not ok:
        raise ValueError("unmatched prefill observations")


def _block(observations):
    # Wall time to first token, sum of call durations to EOS and the
    # aggregate work of the target on two workers. Do not subtract worker
    # time from wall time: the workers can overlap.
    _check(set(observations) == set("ABCX"))
    for v in observations.values():
        _check(
            len(v) == 3
            and all(type(t) is int and 0 < t <= 180_000_000_000 for t in v)
            and v[0] < v[1]
            and v[2] <= 2 * v[0]
        )
    return observations


def contrast(observations, arm):
    """Diagnose a single intervention under two bracketing controls."""
    _check(arm in ("B", "C"))
    d = _block(observations)
    a, x, c = d["A"], d["X"], d[arm]
    margin = [min(a[i], x[i]) - c[i] for i in range(3)]
    spread = [abs(a[i] - x[i]) for i in range(3)]
    if margin[0] < 0:
        cause = "target_only" if margin[2] > 0 else "first_call_loss"
    elif margin[1] < 0:
        cause = "later_calls_erase_gain"
    elif any(margin[i] <= spread[i] for i in (0, 1)):
        cause = "within_control_spread"
    else:
        cause = "clear_in_block"
    return cause


def diagnose(blocks, forecasts):
    """Audit disjoint held panels. Each panel must expose the same sizes.

    Require agreement with both controls in every panel before suggesting a
    confirmation. A forecast model is compared to each ablation and the zero
    forecast separately in each panel. These are diagnostics only.
    """
    _check(set(forecasts) == {"pooled", "shape", "dream"})
    sizes = set(forecasts["dream"])
    _check(
        sizes
        and all(
            type(s) is str and s.isdecimal() and str(int(s)) == s and int(s) > 0
            for s in sizes
        )
    )
    for model in forecasts.values():
        _check(set(model) == sizes)
        for row in model.values():
            _check(
                set(row) == set("BC")
                and all(
                    type(x) in (float, int) and isfinite(x) and abs(x) < 100
                    for x in row.values()
                )
            )
    panels = {}
    for panel, n, d in blocks:
        _check(
            type(panel) is int
            and panel >= 0
            and type(n) is int
            and str(n) in sizes
            and str(n) not in panels.setdefault(panel, {})
        )
        panels[panel][str(n)] = _block(d)
    _check(len(panels) >= 2 and all(set(panel) == sizes for panel in panels.values()))
    errors = {}
    votes = {}
    for panel, table in sorted(panels.items()):
        costs = {
            (s, k): log(d[k][0] / min(d["A"][0], d["X"][0]))
            for s, d in table.items()
            for k in "BC"
        }
        scores = {
            name: fmean(
                abs(y - (0 if name == "zero" else forecasts[name][s][k]))
                for (s, k), y in costs.items()
            )
            for name in (*forecasts, "zero")
        }
        errors[str(panel)] = scores
        votes[str(panel)] = scores["dream"] < min(
            x for k, x in scores.items() if k != "dream"
        )
    groups = {}
    for s in sorted(sizes, key=int):
        by_arm = {
            k: [contrast(table[s], k) for _, table in sorted(panels.items())]
            for k in "BC"
        }
        cases = [cause for outcomes in by_arm.values() for cause in outcomes]
        if any(
            all(v == "clear_in_block" for v in outcomes) for outcomes in by_arm.values()
        ):
            question = "confirm_with_fresh_prompts"
        elif "later_calls_erase_gain" in cases:
            question = "isolate_decode_after_prefill"
        elif "target_only" in cases:
            question = "trace_non_target_and_barriers"
        elif "within_control_spread" in cases or "clear_in_block" in cases:
            question = "measure_background_variation"
        else:
            question = "profile_other_operators"
        groups[s] = {"outcomes": by_arm, "next": question}
    return {
        "by_size": groups,
        "panel_mae": errors,
        "better_in_every_panel": all(votes.values()),
        "causal_proof": False,
        "adopt": False,
    }


def lesson(comparison, forecast):
    """Report each direction. Omit transfer and policy updates on sparse evidence."""
    items = comparison["orders"]
    if (
        type(forecast) not in (int, float)
        or not 0 < forecast < 1
        or not items
        or len(items) % 2
        or comparison["adopt"] is not False
    ):
        raise ValueError("unverified contrast")
    cases = []
    errors = []
    zero = []
    for i in range(0, len(items), 2):
        rows = items[i : i + 2]
        if rows[0]["case"] != rows[1]["case"] or [r["order"] for r in rows] != [
            ["A", "B", "AA"],
            ["B", "A", "AA"],
        ]:
            raise ValueError("missing reverse order")
        contrasts = []
        for row in rows:
            vals = row["values"]
            target = vals["B"]
            controls = [vals["A"], vals["AA"]]
            changes = {}
            for key in ("pair", "wave"):
                a, b = (r[key] for r in controls)
                best = min(a, b)
                changes[key] = {
                    "observed_saving": 1 - target[key] / best,
                    "control_gap": abs(a - b) / best,
                    "ahead_of_both": target[key] < best,
                    "behind_both": target[key] > max(a, b),
                }
            actual = changes["pair"]["observed_saving"]
            errors.append(abs(forecast - actual))
            zero.append(abs(actual))
            changes["pair"]["forecast_error"] = forecast - actual
            changes["violations"] = row["losses"]
            contrasts.append(changes)
        repeated = all(r["pair"]["ahead_of_both"] for r in contrasts)
        passed = all(
            not r["violations"] and r["wave"]["ahead_of_both"] for r in contrasts
        )
        cases.append(
            {
                "case": rows[0]["case"],
                "contrasts": contrasts,
                "repeated_pair_gain": repeated,
                "passes_isolated_clocks": passed and repeated,
            }
        )
    hits = sum(c["repeated_pair_gain"] for c in cases)
    successes = sum(c["passes_isolated_clocks"] for c in cases)
    if successes == len(cases):
        step = "independent_cpu_holdout_before_any_integration"
    elif hits:
        step = "isolate_pair_time_from_other_work_on_fresh_arrivals"
    else:
        step = "separate_operand_packing_from_dot_product_cost"
    return {
        "cases": cases,
        "pair_gain_cases": hits,
        "clock_pass_cases": successes,
        "mean_absolute_error": mean(errors),
        "zero_mean_absolute_error": mean(zero),
        "forecast_better_than_zero": mean(errors) < mean(zero),
        "next": step,
        "evidence_level": "repeated_local_pair_observation"
        if hits
        else "local_observation",
        "device_transfer": None,
        "cause_confirmed": False,
        "pause_identical_trials": True,
        "selection_prior": None,
        "adopt": False,
    }
