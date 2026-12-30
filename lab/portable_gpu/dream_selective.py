"""One causal follow-up to the failed 55/26 CPU transfer. No serving entry."""

from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.factual_gate import FactCase

from . import dream_native_study as native

need = native.need
DENY = native.trace.DENY
PRIOR = "0d82931fd8965d80546d008ba5012626eb6b5830db4c4f6036faaba76ad14144"
SEEDS = tuple(range(71010, 71020))
COUNTRIES = (
    ("Spain", "Madrid"),
    ("China", "Beijing"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("India", "New Delhi"),
    ("Austria", "Vienna"),
    ("Portugal", "Lisbon"),
    ("Poland", "Warsaw"),
)
ARMS = "AXSLB"
POLICY = {"S": (0, 1), "L": (1, 0), "B": (1, 1)}
WIDTHS = ("55", "26")
LIMIT_NS = 10_000_000_000


def tasks(seed):
    country, capital = COUNTRIES[SEEDS.index(seed)]
    case = FactCase(
        f"{seed}:capital",
        "facts",
        f"What is the capital city of {country}? Reply with the answer only.",
        capital,
        (
            f"The capital city of {country} is {capital}",
            f"The capital of {country} is {capital}",
            f"{capital} is the capital of {country}",
        ),
    )
    p = native.trace.prompts
    return (
        p._workload(seed)[1][-1][0],
        p.Task(case.key, case.prompt, case.expected, p.MAX_TOKENS, case),
    )


def schedule(reference=False):
    for i, seed in enumerate(SEEDS):
        forward = "".join(ARMS[(k + i) % 5] for k in (0, 1, 4, 2, 3))
        for lead in (i % 2, 1 - i % 2):
            if reference:
                yield seed, lead, "R"
            else:
                orders = (forward, forward[::-1])
                yield seed, lead, orders[(i // 2 + lead) % 2]
                yield seed, lead, orders[1 - (i // 2 + lead) % 2]


def route(plan, arm):
    bits = POLICY.get(arm, (0, 0))
    need(arm in (*ARMS, "R"), "unknown arm")
    return {
        key: {n: plan[key][n] * bits[i] for i, n in enumerate(WIDTHS)}
        for key in ("dispatch", "calls")
    }


def baseline(parent, lead):
    rows = [
        cell["arms"][arm]
        for cell in parent["report"]["cells"]
        if cell["lead"] == lead
        for arm in "AX"
    ]
    need(len(rows) == 24, "prior measurements")
    return {
        **{k: median(r["clock"][k] for r in rows) for k in native.grade.clocks.METRICS},
        **{
            "call" + w: median(r["first_call_ns"][i] for r in rows)
            for i, w in enumerate(WIDTHS)
        },
    }


def predict(base, effects, lead, arm):
    """Propagate only completed first calls, with a second model omitting propagation."""
    changes = {
        w: effects[w] * base["call" + w] * POLICY[arm][i] for i, w in enumerate(WIDTHS)
    }
    propagated = {}
    isolated = {}
    for i, w in enumerate(WIDTHS):
        propagated["call" + w] = 1 + changes[w] / base["call" + w]
        isolated["first" + w] = 1 + changes[w] / base["first" + w]
        propagated["first" + w] = (
            1 + (changes[w] if i == lead else sum(changes.values())) / base["first" + w]
        )
        propagated["done" + w] = 1 + sum(changes.values()) / base["done" + w]
    propagated["elapsed"] = 1 + sum(changes.values()) / base["elapsed"]
    return {"propagated": propagated, "own_only": isolated}


def propose(parent, proof):
    report = parent["report"]
    need(
        parent["receipts"] == proof["receipt"] == PRIOR
        and report["outcome"] == "reject"
        and parent["lessons"]["next_experiment"] == "one_shape_only"
        and all(
            sum(v.values()) == v["unchanged_correct"] + v["unchanged_wrong"]
            for v in proof["by_arm"].values()
        )
        and report["remaining"] == 0,
        "prior outcome",
    )
    calibration = report["calibration"]
    supported = [
        w
        for w in WIDTHS
        if calibration[w]["absolute_error"] < calibration[w]["no_change_error"]
        and calibration[w]["median"] < 1
    ]
    need(
        supported == ["26"]
        and supported == parent["lessons"]["call_signals_with_lower_error"],
        "no selective evidence",
    )
    effects = {w: calibration[w]["median"] - 1 if w in supported else 0 for w in WIDTHS}
    predictions = {
        str(i): {arm: predict(baseline(parent, i), effects, i, arm) for arm in POLICY}
        for i in (0, 1)
    }

    # Unsupported long calls have no estimated gain. Break ties in favor
    # of fewer changes. A previously rejected intervention is an ablation.
    def key(a):
        return (
            sum(predictions[i][a]["propagated"]["elapsed"] for i in ("0", "1")),
            sum(POLICY[a]),
            a,
        )

    ranking = sorted(POLICY, key=key)
    need(ranking[0] == "S", "contradictory candidate")
    return {
        "prior": PRIOR,
        "evidence": sha(encode(parent)),
        "reference": sha(encode(proof)),
        "dispatch": parent["plan"]["dispatch"],
        "calls": parent["plan"]["calls"],
        "rank": ranking,
        "effects": effects,
        "predictions": predictions,
        "prompts": {str(s): sha(encode([t.prompt for t in tasks(s)])) for s in SEEDS},
        "blocks": [list(x) for x in schedule()],
        "probes": 2,
        "slot_ns": LIMIT_NS,
        "sweeps": 1,
        "allow_filtering": False,
        **DENY,
    }
