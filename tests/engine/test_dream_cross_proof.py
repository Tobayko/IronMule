"""Schedules that differ even when each native row is correctly bound."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_cross_proof as cross
from lab.portable_gpu import dream_ready_calls as native


def _wave(arm="J", load="fit"):
    names = "ABCDEFGHIJKLMNOP"
    geometry = {
        "fit": (4, 55),
        "transfer": (4, 55),
        "width": (4, 26),
        "slot": (3, 26),
    }
    short, tail = geometry[load]
    ids = {
        k: [i + 1] * w
        for i, (k, w) in enumerate(
            zip(names, [26] * short + [55] * (7 - short) + [tail] * 9, strict=True)
        )
    }
    plan = "AB CD EF G HI JK LM NO P ABCDEFG"
    admissions = [10] * 7 + [450] * 9
    if load == "slot":
        plan = "AB DE FG C HI JK LM NO P ABCDEFG"
    elif load != "width" and arm in ("J", "T"):
        plan = (
            "AB CD EF GH" if arm == "J" else "AB CD EF G H"
        ) + " IJ KL MN OP ABCDEFGH"
        admissions = [10] * 7 + [350] + [450 if arm == "J" else 550] * 8
    groups = plan.split() + [names] * 4 + [names[len(plan.split()[-1]) :]]
    jobs = {
        k: {
            "batch": 0,
            "slot": i,
            "admit": admissions[i],
            "tokens": [],
            "ticks": [],
            "reason": "eos",
        }
        for i, k in enumerate(names)
    }
    calls = []
    for begin, group in enumerate(groups, 1):
        rows, picks = [], []
        for col, k in enumerate(group):
            j = jobs[k]
            s, t = j["slot"], len(j["tokens"])
            if t:
                rows.append([j["tokens"][-1], len(ids[k]) + t - 1, s, True])
            else:
                rows.extend(
                    [v, i, s, i == len(ids[k]) - 1] for i, v in enumerate(ids[k])
                )
            picks.append(0 if t == 5 else 20 + t + s)
            j["tokens"].append(picks[-1])
            tick = begin * 100 + 10 + col * 2
            j["ticks"].append(tick)
            j.setdefault("first", tick - 1)
            j["finished"] = tick + 1
        calls.append(
            [0, begin * 100, begin * 100 + 5, sha(encode(rows)), list(group), picks]
        )
    native.validate(calls, ids, jobs, 2000)
    return {
        "arm": arm,
        "load": load,
        "lead": 7,
        "full": True,
        "batches": 1,
        "arrival": list(("DAEBFCG" if load == "slot" else "EAFBGCD") + names[7:]),
        "clients": {k: {"prompt": len(ids[k])} for k in names},
        "jobs": jobs,
        "calls": calls,
    }


@pytest.mark.parametrize(
    ("arm", "load", "route", "first", "prefills", "pairs", "ns"),
    [
        ("A", "fit", "control", 7, 9, 7, 500),
        ("X", "transfer", "control", 7, 9, 7, 500),
        ("E", "fit", "staged", 7, 9, 7, 500),
        ("J", "transfer", "paired", 8, 8, 8, 400),
        ("T", "fit", "separate", 8, 9, 7, 500),
        ("J", "width", "incompatible", 7, 9, 7, 500),
        ("T", "slot", "nonadjacent", 7, 9, 7, 500),
    ],
)
def test_exact_route(arm, load, route, first, prefills, pairs, ns):
    assert cross.validate(_wave(arm, load)) == {
        "route": route,
        "first_decode": first,
        "prefill_calls": prefills,
        "pairs": pairs,
        "first_follower_ns": ns,
    }


@pytest.mark.parametrize(("actual", "claimed"), [("A", "T"), ("T", "J"), ("J", "E")])
def test_correct_native_execution_does_not_prove_intended_intervention(actual, claimed):
    wave = _wave(actual)
    wave["arm"] = claimed
    with pytest.raises(ValueError, match="native schedule"):
        cross.validate(wave)


@pytest.mark.parametrize(
    "change",
    [
        lambda w: w.update(full=False),
        lambda w: w.update(batches=2),
        lambda w: w.update(arm=""),
        lambda w: w.update(load="slot"),
        lambda w: w["arrival"].__setitem__(slice(7, 9), list("IH")),
        lambda w: w["arrival"].__setitem__(slice(1, 4), list("BFA")),
        lambda w: w["clients"]["P"].update(prompt=26),
        lambda w: w["jobs"]["P"].update(reason="length"),
        lambda w: w["jobs"]["C"]["tokens"].pop(),
        lambda w: w["jobs"]["A"].update(admit=150),
        lambda w: w["jobs"]["H"].update(admit=311),
        lambda w: w["jobs"]["H"].update(admit=401),
        lambda w: w["jobs"]["I"].update(admit=411),
        lambda w: w["jobs"]["P"].update(admit=550),
        lambda w: w["calls"][0][4].reverse(),
        lambda w: w["calls"][8][4].pop(),
        lambda w: w["calls"][-1][4].insert(0, "H"),
        lambda w: w["calls"].pop(),
    ],
)
def test_topology_drift_rejected(change):
    wave = _wave()
    change(wave)
    with pytest.raises(ValueError):
        cross.validate(wave)


def test_separate_delays_rest_until_both_singletons_deliver():
    wave = _wave("T")
    wave["jobs"]["I"]["admit"] = 450
    with pytest.raises(ValueError, match="admission"):
        cross.validate(wave)
