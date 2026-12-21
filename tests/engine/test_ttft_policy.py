"""Reproducible selection under latency, drift and throughput perturbations."""
import copy

import pytest

from ironmule import evolution, moe_codegen
from ironmule import ttft_policy as ttft

PARENT = {"shape": [256, 64], "binary": "g1"}


def sample(plan, *, fast="triple", slow=False):
    first = 100. - 10 * plan[fast] - 4 * plan["packed"]
    delay = 1. if not slow else 1.7
    step = (10. - .5 * (plan["stripe"] == 8) - .3 * (plan["stripe"] == 32)) * delay
    return {"digest": "a" * 64, "pairs": 16 if plan["triple"] else 42, "triples": 16 * plan["triple"],
            "bursts": 4 * plan["burst"], "compact": 1104, "fallback": 0, "prefill": [first] * 10,
            "p95": [first * 1.25] * 10, "decode": [step] * 10, "elapsed": [first * 1.25 + 11 * step] * 10}


def run(*, fast="triple", slow=False, reject=False, trials=(), parent=PARENT):
    s = ttft.start(parent, trials)
    while (plan := evolution.next_plan(s)) is not None:
        z = sample(plan, fast=fast, slow=slow and plan[fast])
        if reject and plan["triple"]:
            z["digest"] = "b" * 64
        s["rows"].append({"plan": plan, "sample": z})
    return s


def test_repeated_finalist_retains_decode_gain_and_changes_with_measured_latency():
    for key in ("triple", "burst"):
        s = run(fast=key)
        best = evolution.winner(s)
        assert best[key] and best["stripe"] == 8 and best["packed"]
        assert sum(r["plan"] == best for r in s["rows"]) == 2
        assert s["rows"][-3]["plan"] == s["rows"][0]["plan"] == ttft.DEFAULT
        assert moe_codegen._plan(best) == best
        evolution.validate_screen(s, best, PARENT)
        h = [{"strategy": best}]
        follow = run(trials=h)
        assert evolution.winner(follow) != best
        promoted = dict(PARENT, strategy=best)
        next_gen = run(parent=promoted, trials=h)
        assert next_gen["baseline"] == best
        evolution.validate_screen(next_gen, evolution.winner(next_gen), promoted)
    assert not evolution.winner(run(slow=True))["triple"]
    assert not evolution.winner(run(reject=True))["triple"]


@pytest.mark.parametrize("defect", ["burst", "groups", "tail", "wall", "drift", "repeat", "substitution"])
def test_corrupt_latency_evidence_cannot_nominate(defect):
    s = run()
    best = copy.deepcopy(evolution.winner(s))
    rows = s["rows"]
    ref = rows[0]["sample"]
    if defect == "burst":
        ref["bursts"] = 4
    elif defect == "groups":
        ref["pairs"] = 43
    elif defect == "tail":
        ref["p95"][4] = ref["prefill"][4] - 1
    elif defect == "wall":
        ref["elapsed"][0] = float("nan")
    elif defect == "drift":
        rows[-3]["sample"]["digest"] = "c" * 64
    elif defect == "repeat":
        rows.pop()
    elif defect == "substitution":
        best["gather"] = True
    with pytest.raises(ValueError):
        evolution.validate_screen(s, best, PARENT)


def test_failed_optional_probe_cannot_seed_a_combination():
    screen = ttft.start(PARENT, [])
    while (p := evolution.next_plan(screen)) is not None:
        row = {"plan": p}
        if p["triple"]:
            row["error"] = "RuntimeError"
        else:
            row["sample"] = sample(p)
        screen["rows"].append(row)
    assert sum(r["plan"]["triple"] for r in screen["rows"]) == 1
    best = evolution.winner(screen)
    assert not best["triple"]
    evolution.validate_screen(screen, best, PARENT)


def _per_request(plan):
    from statistics import median

    z = sample(plan)
    groups = []
    for width in (2, 2, 4, 4, 8, 8, 16, 16, 16, 16):
        triple = plan["triple"] and width > 2
        step, size = (103., 3) if triple else (80., 2)
        groups.append([step * (1 + i // size) for i in range(width)])
    z.update(first_ms=groups, prefill=list(map(median, groups)),
             p95=list(map(max, groups)), elapsed=[max(g) + 100 for g in groups])
    return z


def test_pooled_latency_catches_inversion_hidden_by_mean_of_wave_medians():
    from statistics import mean

    a, b = (_per_request(dict(ttft.DEFAULT, triple=i)) for i in (0, 1))
    assert mean(b["prefill"]) < mean(a["prefill"])
    assert ttft.pooled(a) == (160., 560.)
    assert ttft.pooled(b) == (206., 515.)
    assert ttft._cost(b, a) > ttft._cost(a, a)


def test_pooled_screen_rejects_lost_samples_and_downgrade():
    screen = ttft.start(PARENT, [], protocol=ttft.POOLED)
    while (p := evolution.next_plan(screen)) is not None:
        screen["rows"].append({"plan": p, "sample": _per_request(p)})
    best = evolution.winner(screen)
    assert not best["triple"]
    evolution.validate_screen(screen, best, PARENT)
    for damage in ("lost", "changed", "downgrade"):
        copy_screen = copy.deepcopy(screen)
        if damage == "downgrade":
            copy_screen["protocol"] = ttft.PROTOCOL
        else:
            waves = copy_screen["rows"][4]["sample"]["first_ms"]
            if damage == "lost":
                waves[0].pop()
            else:
                waves[-1][-1] += 1
        with pytest.raises(ValueError):
            evolution.validate_screen(copy_screen, best, PARENT)
