"""Verify complete cost, code, measurements and immutable study decisions."""

from ironmule import trial_cube as cube
from ironmule._experience_store import encode, sha

from . import dream_interaction667_panel as plan
from . import dream_interaction667_search as policy
from . import dream_scale666_rank as scale
from . import dream_stripes658_limit as stripe
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

data = plan.data


def sources(t, order):
    need(
        type(order) is list
        and order
        and order == sorted(set(order))
        and set(order) <= set(data.ARMS),
        "invalid image order",
    )
    names = [
        k + t + ".json"
        for k in (
            "begin",
            "compiled",
            "linked",
            "lock",
            "beforeDis",
            "complete",
            "structure",
            "intent",
        )
    ]
    for j in data.ARMS:
        names.extend((f"member{t}{j}.json", f"declaration{t}{j}.z"))
        if j in order:
            names.extend(
                (
                    f"spent-asm{t}{j}.json",
                    f"run{t}{j}.json",
                    f"sass{t}{j}.monitor",
                    f"listing{t}{j}.z",
                )
            )
    return names


def check_run(raw, t, j, member, code, asm, clock, complete, pids):
    arg = "sass" + t + j
    monitor = raw[arg + ".monitor"]
    pid = data.monitor._monitor(monitor)
    result = get(raw, "run" + t + j)
    ticket = get(raw, "spent-asm" + t + j)
    step = result["step"]
    ns = step["elapsed_ns"]
    same(result["image"], member)
    same(result["ticket"], ticket)
    need(
        pid not in pids
        and ticket["source"] == code
        and ticket["proof"] == sha(encode(member))
        and complete["receipts"][j] == sha(raw["run" + t + j + ".json"])
        and result["seal"] == sha(encode(step))
        and step["tag"] == arg
        and step["monitor"] == sha(monitor)
        and step["stdout"] == sha(asm)
        and step["stderr"] == sha(b"")
        and type(step["status"]) is int
        and step["status"] == 0
        and not step["children"]
        and clock < ticket["start"] < result["end"] <= complete["end"]
        and type(ns) is int
        and 0 < ns <= min(data.CAP, result["end"] - ticket["start"]),
        "wrong inspection fee or receipt",
    )
    pids.add(pid)
    return ns, result["end"]


def read_unit(raw, t, earliest, pids):
    begin, compiled, linked, lock, fence, complete, study, intent = (
        get(raw, k + t)
        for k in (
            "begin",
            "compiled",
            "linked",
            "lock",
            "beforeDis",
            "complete",
            "structure",
            "intent",
        )
    )
    owner = study["source"]
    keys = [j for j in data.ARMS if owner[j] == j]
    build = study["compiled_ns"]
    source = begin["units"]["s"]
    same(begin["forecast"], intent["forecast"])
    same(source["geometry"], intent["proof"])
    same(linked["source"], owner)
    need(
        type(earliest) is int
        and earliest >= 0
        and begin["toolchain"] == data.TOOLCHAIN
        and begin["signed"] == intent["pre"]
        and source["source"] == intent["source"]
        and begin["forecast"]["selected"] == []
        and sha(encode(begin)) == compiled["draft"] == lock["draft"]
        and all(
            r[k] is False
            for r in (begin, linked, study, intent)
            for k in ("service", "device", "grant")
        )
        and type(build) is int
        and 0 < build == linked["ns"] == compiled["cost_ns"] <= data.FIXED
        and earliest
        < lock["t"]
        < linked["end"]
        == compiled["end"]
        < complete["start"]
        == fence["start"]
        and linked["end"] - lock["t"] >= build
        and sha(encode(linked)) == fence["proof"]
        and list(data.ARMS)
        == source["arms"]
        == sorted(owner)
        == sorted(study["study"])
        == sorted(linked["code"])
        and linked["order"] == fence["order"] == keys == sorted(complete["receipts"])
        and len(keys) == complete["count"] == 8 - study["aliases"]
        and len({linked["code"][k] for k in keys}) == len(keys),
        "invalid menu, build, or observation order",
    )
    clock = fence["start"]
    seen = {}
    values = []
    decoded = {}
    for j in data.ARMS:
        own = owner[j]
        need(own in keys and own <= j, "unknown earlier cell")
        same(source["entries"][j]["program"], begin["forecast"]["conditions"][j])
        meta = get(raw, "member" + t + j)
        asm = unpack(raw[f"listing{t}{own}.z"], 1 << 20)
        ptx = unpack(raw[f"declaration{t}{j}.z"], 1 << 20)
        code = data.image.listing(meta, asm)
        decoded[j] = code
        row = data.screen.screen(meta, code, ptx, study["control"])
        same(row, study["study"][j])
        need(
            meta["unit"] == j and row["code"] == linked["code"][j],
            "different executable",
        )
        if j == own:
            ns, clock = check_run(
                raw, t, j, meta, row["code"], asm, clock, complete, pids
            )
            seen[j] = ns
        else:
            same(row, study["study"][own])
        values.append(plan.vector(row, meta))
    need(sum(seen.values()) == study["inspect_ns"], "lost study cost")
    return (
        study,
        decoded,
        tuple(values),
        tuple(seen[owner[j]] for j in data.ARMS),
        complete["end"],
    )


def verify_pool(raw, t, study, decoded, order):
    origin = get(raw, "origins665")
    costs = origin["charges"]
    population = origin["population"]
    same(population[0], dict(zip(plan.MODES, plan.WEIGHTS, strict=True)))
    need(
        origin["stream"] == scale.CONTROL
        and sha(encode(origin))
        == "adefa1a55a7b8699374c78ea9032071937f541be53b54789ccbbae4311fcdfb5",
        "wrong base panel",
    )
    if t == "657":
        a = get(raw, "review658")
        same(a["incumbent"], costs)
        same(a["population"], population)
        models, pool = stripe.score(study["study"], decoded, costs, population, order)
        same(models, a["models"])
        same(pool, a["pool"])
        need(a["census"] == sha(raw["structure657.json"]), "different build")
    else:
        need(t == "665", "unregistered trial")
        a = get(raw, "review666")
        check = scale.summary(study["study"], decoded, costs, population, order)
        same(check, a["inspection"])
        pool = check["pool"]
        need("0" not in pool, "control advanced")
    need(all(a[k] is False for k in ("device", "service", "grant")), "unsafe decision")
    return tuple(int(k) for k in pool)


def heldout(raw, t, training, expected, clock, pids):
    need(
        t in plan.TARGETS and sha(raw["intent" + t + ".json"]) == plan.TARGETS[t],
        "replaced target",
    )
    intent = get(raw, "intent" + t)
    key = plan.identify(t, intent["forecast"])
    order = tuple(intent["forecast"]["order"])
    same(
        {"identity": key, "order": [int(j) for j in order], "digest": plan.TARGETS[t]},
        expected,
    )
    panel, decoded, values, costs, end = read_unit(raw, t, clock, pids)
    pool = verify_pool(raw, t, panel, decoded, order)
    unit = cube.Cube(key, plan.DOMAIN, values)
    models, sensitivity, fixed = training
    decision = policy.Decision(key, tuple(int(j) for j in order), fixed)
    observations = tuple(
        policy.Observation(y, panel["study"][str(i)]["code"], costs[i], i in pool)
        for i, y in enumerate(values)
    )
    tests = {
        b: policy.race(w, decision, models, observations, pool, panel["compiled_ns"])
        for b, w in policy.BUDGETS.items()
    }
    predictions = policy.forecast(unit, models, sensitivity)
    return dict(
        identity=key,
        programs=[r.image for r in observations],
        values=values,
        aliases=panel["aliases"],
        build=panel["compiled_ns"],
        inspect=panel["inspect_ns"],
        costs=costs,
        pool=pool,
        forecast=predictions,
        races=tests,
        **plan.STATUS,
    ), end


def evaluate(raw, expected, clock):
    state, training = plan.freeze(raw)
    same(state, expected)
    pids = set()
    results = {}
    for t, target in state["targets"].items():
        results[t], clock = heldout(raw, t, training, target, clock, pids)
    need(
        len(pids) == 16 - sum(r["aliases"] for r in results.values()), "omitted receipt"
    )
    return plan.wire(
        dict(
            input=sha(encode(state)),
            results=results,
            comparison=policy.combine(results),
            completed=clock,
            inspections=len(pids),
            **plan.STATUS,
        )
    )
