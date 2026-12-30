"""Preregister matched program interventions and fit on the earlier corpus."""

from dataclasses import asdict
from fractions import Fraction

from ironmule import trial_cube as cube
from ironmule._experience_store import encode, sha

from . import dream_compact643_data as data
from .dream_match import need
from .dream_pairs494_counters import get, same

PLAN = "48f9bbead60b6ae81a1034ac0f85a67a1684c249a7ea3b45071e09e3cbbe243c"
TARGETS = {
    "657": "12302332cf45f6a7ffae6a35d5aaa4268db326cef1e57ee5670e24006a2a18d0",
    "665": "146d56cb2dd315f35a1c68efdc9b672e147f3bb3018df58810482290d137f24f",
}
TRAIN = ("610", "613", "614", "615", "628", "629")
NAMES = (
    "registers",
    "instructions",
    "length_pair",
    "length_single",
    "length_fold",
    "lead_pair",
    "lead_single",
    "lead_fold",
)
SCALES = (16, 512, 64, 64, 64, 16, 16, 16)
LIMITS = (118, 2760, 673, 673, 512, 24, 25, 28)
WEIGHTS = (4128, 3120, 8496)
MODES = ("pair", "single", "fold")
DOMAIN = sha(
    encode(["factorial", data.TOOLCHAIN, NAMES, SCALES, LIMITS, WEIGHTS, PLAN])
)
STATUS = {
    "eligible": False,
    "service": False,
    "device": False,
    "grant": False,
    "promote": False,
}


def wire(value):
    """Preserve exact rationals in archives instead of rounding tied scores."""
    if type(value) is Fraction:
        return [value.numerator, value.denominator]
    if type(value) in (tuple, list):
        return [wire(x) for x in value]
    if type(value) is dict:
        return {k: wire(x) for k, x in value.items()}
    need(type(value) in (int, bool, str, type(None)), "unsupported cell")
    return value


def vector(row, meta):
    need(
        row["code"] == meta["code"]
        and row["registers"] == meta["registers"]
        and all(row[k] is False for k in ("fully_checked", "eligible", "service"))
        and type(meta["bytes"]) is int
        and meta["bytes"] % 16 == 0
        and 0 < meta["bytes"] <= 65536
        and set(row["inherited"]) == set(MODES),
        "unsafe response",
    )
    paths = [row["inherited"][k] for k in MODES]
    need(
        all(type(p["timing"]) is dict and "lead" in p["timing"] for p in paths),
        "unresolved lead",
    )
    y = (
        meta["registers"],
        meta["bytes"] // 16,
        *(p["sites"] for p in paths),
        *(p["timing"]["lead"] for p in paths),
    )
    need(
        all(type(n) is int and 0 <= n <= 4096 for n in y) and min(y[:5]) > 0,
        "invalid response",
    )
    return y


def score(y, i):
    need(
        type(y) is tuple and len(y) == 8 and all(type(v) in (int, Fraction) for v in y),
        "invalid score",
    )
    debt = sum(
        Fraction(max(0, (v - b) if j < 5 else (b - v)), d)
        for j, (v, b, d) in enumerate(zip(y, LIMITS, SCALES, strict=True))
    )
    return debt, sum(w * n for w, n in zip(WEIGHTS, y[2:5], strict=True)), y[0], y[1], i


def axes(tag, i, row):
    """Prove that a bit has the same intervention in every matched pair."""
    x, y, z = i & 1, (i >> 1) & 1, (i >> 2) & 1
    if tag == "610":
        return row["projection"][2], int(row["late"]), int(row["generic"])
    if tag == "613":
        return (3, 6).index(row["second_mask"]), row["swap"] & 1, row["swap"] >> 1
    if tag == "614":
        width, parity = row["layout"][:2]
        return (9, 3).index(row["mask"]), parity, (2, 4).index(width)
    if tag == "615":
        start = y
        ids = [(start + d) % 4 for d in range(4)]
        ids.insert(4 if x else 1, 4)
        same(ids, row["issue"])
        return (
            int(row["issue"][-1] == 4),
            row["issue"][0],
            (2, 4).index(row["capacity"]),
        )
    if tag in ("628", "629"):
        return (
            int(row["multiply"]),
            int(row["mask"]),
            16 - row["bits"] if tag == "628" else int(row["fragment"]),
        )
    if tag == "657":
        s = row["shape"]
        return int(not s["first"]), (1, 8).index(s["depth"]), (8, 64).index(s["rows"])
    need(tag == "665" and row["candidate_count"] == 4100, "foreign unit")
    bits = [p["sites"] for p in row["codes"]]
    need(
        bits == [1, 2 - x, 2 - y, 1] and row["raw"] == bool(z), "wrong scale transform"
    )
    return 2 - bits[1], 2 - bits[2], int(row["raw"])


def identify(tag, forecast):
    conditions = forecast["conditions"]
    need(
        sorted(conditions) == sorted(forecast["order"]) == list(data.ARMS),
        "missing cell",
    )
    for j in data.ARMS:
        i = int(j)
        same(list(axes(tag, i, conditions[j])), [i & 1, (i >> 1) & 1, i >> 2])
    return sha(encode([tag, forecast, DOMAIN]))


def controls(raw):
    need(sha(raw["plan667.md"]) == PLAN, "changed forecast plan")
    targets = {}
    for tag, anchor in TARGETS.items():
        name = "intent" + tag
        need(sha(raw[name + ".json"]) == anchor, "replacement prediction")
        r = get(raw, name)
        identity = identify(tag, r["forecast"])
        need(
            all(r[k] is False for k in ("device", "service", "grant")),
            "non-probe intent",
        )
        targets[tag] = {
            "identity": identity,
            "order": [int(s) for s in r["forecast"]["order"]],
            "digest": anchor,
        }
    return targets


def history(raw):
    groups = data.panels(raw)
    need(
        tuple(p.name for p in groups) == tuple(str(k) for k in data.TAGS),
        "missing training study",
    )
    cubes = []
    diagnostics = {}
    for p in groups:
        t = p.name
        study = get(raw, "structure" + t)
        forecast = get(raw, "begin" + t)["forecast"]
        y = tuple(
            vector(study["study"][k], get(raw, "member" + t + k)) for k in data.ARMS
        )
        if t not in TRAIN:
            if t == "612":
                need(study["aliases"] == 4 and y[:4] == y[4:], "missing aliases")
                why = "four_image_aliases"
            else:
                r = forecast["conditions"]
                need(
                    t == "631"
                    and r["0"]["fragment"] is True
                    and not r["0"]["rows"]
                    and all(
                        not r[k]["fragment"] and r[k]["rows"] for k in data.ARMS[1:]
                    ),
                    "missing intervention",
                )
                why = "fragment_control"
            diagnostics[t] = {
                "rows": y,
                "reason": why,
                "passes": [row.passed for row in p.results],
            }
            continue
        need(study["aliases"] == 0 and len(p.results) == 8, "incomplete training cube")
        cubes.append(cube.Cube(identify(t, forecast), DOMAIN, y))
    need(len(cubes) == 6 and set(diagnostics) == {"612", "631"}, "training count")
    return tuple(cubes), diagnostics


def train(cubes):
    need(
        type(cubes) is tuple
        and len(cubes) == len(TRAIN)
        and all(c.domain == DOMAIN for c in cubes),
        "wrong prior",
    )
    models = {
        "mean": cube.control(DOMAIN, 8, False),
        "additive": cube.control(DOMAIN, 8, True),
        **{str(n): cube.fit(cubes[:n]) for n in (2, 4, 6)},
    }
    ranks = []
    for unit in cubes:
        order = sorted(range(8), key=lambda j: score(unit.rows[j], j))
        ranks.append([order.index(i) for i in range(8)])
    totals = tuple(sum(col) for col in zip(*ranks, strict=True))
    fixed = min(range(1, 8), key=totals.__getitem__)
    sensitivity = tuple(cube.fit(cubes[:i] + cubes[i + 1 :]) for i in range(6))
    return models, sensitivity, fixed, totals


def freeze(raw):
    targets = controls(raw)
    cubes, diagnostics = history(raw)
    models, sensitivity, fixed, ranks = train(cubes)
    need(
        not ({u.identity for u in cubes} & {x["identity"] for x in targets.values()}),
        "training leak",
    )
    state = wire(
        dict(
            corpus=data.PINS,
            domain=DOMAIN,
            plan=PLAN,
            targets=targets,
            metrics=NAMES,
            normalization=SCALES,
            limits=LIMITS,
            weights=WEIGHTS,
            diagnostics=diagnostics,
            training={
                t: {"unit": asdict(u), "slopes": u.slopes(), "effects": u.effects()}
                for t, u in zip(TRAIN, cubes, strict=True)
            },
            learners={k: asdict(m) for k, m in models.items()},
            omissions=[asdict(m) for m in sensitivity],
            fixed=fixed,
            total_rank=ranks,
            acquired=cube.OBSERVED,
            blind=cube.TARGETS,
            **STATUS,
        )
    )
    return state, (models, sensitivity, fixed)
