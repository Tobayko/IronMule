"""Separate retrospective policy diagnosis after a failed, censored build.

The earlier V667 trial stays incomplete. Reuse its exact fixed forecast for
the unchanged production program, separately naming the new compilation unit.
No positive control can confer serving or learning privileges here.
"""

from ironmule._experience_store import encode, sha

from . import dream_bind672_source as resolver
from . import dream_interaction668_replay as judge
from .dream_match import need
from .dream_pairs494_counters import get, same

plan, policy, cube = judge.plan, judge.policy, judge.cube
NAMES = {"657": "657", "665": "672"}
TRUST = {
    "intent672": "8db8f1da51478c612be323ba47cdd2b27063e75e072448236240528d8b9cc603",
    "resolved672": "5543481aaf36a935319eba3e04c6cbc7571477abb6cc000c053764c814a28156",
    "failure672": "f3ae48970a387c55c1be360911cbd0ef50209f102671cc75b30ea90525d96249",
}


def original(raw):
    need(
        sha(raw["plan672.md"]) == resolver.PLAN
        and all(sha(raw[k + ".json"]) == v for k, v in TRUST.items()),
        "unregistered study repair",
    )
    first = get(raw, "intent665")
    current = get(raw, "intent672")
    changed = get(raw, "resolved672")
    failed = get(raw, "failure672")["failure"]
    claim = changed["claim"]
    need(
        sha(raw["intent665.json"]) == plan.TARGETS["665"]
        and claim["source"] == first["source"] != current["source"] == claim["revised"]
        and changed["target"] == sha(encode(current))
        and failed["closed_without_binary"] is True
        and failed["inspection"] is None
        and failed["note"]["compiler"] == resolver.FAILED
        and sha(raw["stage665sa3.stderr"]) == resolver.FAILED
        and failed["failed_command_ns"] is None
        and failed["prefix_total_ns"] == sum(failed["prefix_ns"]) == 5788917770
        and {k for k in first["files"] if first["files"][k] != current["files"].get(k)}
        == {resolver.UNIT}
        and set(current["files"]) == set(first["files"]),
        "changed family after failure",
    )
    for item in ("forecast", "proof", "pre"):
        same(current[item], first[item])
    return failed


def pool(raw, t, study, decoded, order):
    if t == "657":
        return judge.verify_pool(raw, t, study, decoded, order)
    need(t == "672" and "review666.json" not in raw, "unobserved build")
    parent = get(raw, "origins665")
    note = get(raw, "review672")
    same(parent["population"][0], dict(zip(plan.MODES, plan.WEIGHTS, strict=True)))
    need(
        sha(encode(parent))
        == "adefa1a55a7b8699374c78ea9032071937f541be53b54789ccbbae4311fcdfb5"
        and note["registrations"] == sha(encode(get(raw, "linked672")))
        and note["pins"]["structure672.json"] == sha(raw["structure672.json"])
        and all(note[k] is False for k in ("grant", "service", "device")),
        "foreign diagnosis",
    )
    review = judge.scale.summary(
        study["study"], decoded, parent["charges"], parent["population"], order
    )
    same(note["inspection"], review)
    need("0" not in review["pool"], "control credited")
    return tuple(int(k) for k in review["pool"])


def simulate(raw, training, expected, clock, pids):
    # No alias for the V665 receipts. All timings and object IDs come from V672.
    target = get(raw, "intent672")
    order = tuple(target["forecast"]["order"])
    identity = plan.identify("665", target["forecast"])
    same(
        expected,
        {
            "identity": identity,
            "order": [int(i) for i in order],
            "digest": plan.TARGETS["665"],
        },
    )
    panel, decoded, values, costs, end = judge.read_unit(raw, "672", clock, pids)
    eligible = pool(raw, "672", panel, decoded, order)
    unit = cube.Cube(identity, plan.DOMAIN, values)
    models, held, fixed = training
    strategy = policy.Decision(identity, tuple(int(j) for j in order), fixed)
    observations = tuple(
        policy.Observation(y, panel["study"][str(i)]["code"], costs[i], i in eligible)
        for i, y in enumerate(values)
    )
    tests = {
        b: policy.race(
            w, strategy, models, observations, eligible, panel["compiled_ns"]
        )
        for b, w in policy.BUDGETS.items()
    }
    return dict(
        identity=identity,
        programs=[r.image for r in observations],
        values=values,
        aliases=panel["aliases"],
        build=panel["compiled_ns"],
        inspect=panel["inspect_ns"],
        costs=costs,
        pool=eligible,
        forecast=policy.forecast(unit, models, held),
        races=tests,
        **plan.STATUS,
    ), end


def replay(raw, expected, clock, repair):
    failure = original(raw)
    state, training = plan.freeze(raw)
    same(state, expected)
    attempts = set()
    a, start = judge.heldout(
        raw, "657", training, state["targets"]["657"], clock, attempts
    )
    need(start < get(raw, "lock665")["t"] < repair, "wrong build order")
    b, stop = simulate(raw, training, state["targets"]["665"], repair, attempts)
    forecasts = {"657": a, "665": b}
    need(len(attempts) == 16 - a["aliases"] - b["aliases"], "lost inspection")
    comparison = policy.combine(forecasts)
    return plan.wire(
        dict(
            input=sha(encode(state)),
            results=forecasts,
            observations=NAMES,
            comparison=comparison,
            failed_initial_attempt=failure,
            completed=stop,
            inspections=len(attempts),
            original_complete=False,
            post_failure=True,
            training_advantage=None,
            total_cost_with_failure=None,
            decision="pause",
            **plan.STATUS,
        )
    )
