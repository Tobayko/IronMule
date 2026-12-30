"""One causal diagnostic for a prior failed prompt intervention, never a service policy."""

from math import log
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_delta_build as build
from . import dream_delta_check as check
from . import dream_delta_trace as trace
from . import dream_prompt_bound as bound

old, need = bound.plan, bound.need
p, DENY = old.p, old.DENY
PARENT = "5c12caa55cc6246422988ac32b3e97acf5affefba9ec292c58fed1288e1093e3"
SOURCE = "1beb0256ee0cb88efcd7a1e420b4671c34c52021b2e23580c5a35837ef72ad08"


def tasks():
    fresh = []
    for i, t in enumerate(old.tasks()):
        value = str(73621 + 127 * i)
        fresh.append(
            old.trace.prompts.Task(
                f"{240 + i}." + t.key.split(".", 1)[1],
                t.prompt.replace(t.expected, value),
                value,
                t.limit,
            )
        )
    retired = old.tasks() + old.prior.enrollment() + p.panel("repeat", range(1, 10))
    need(
        len({t.prompt for t in fresh} - {t.prompt for t in retired})
        == len({t.expected for t in fresh})
        == 30,
        "task leakage",
    )
    return fresh


def panel(index, width, direction):
    need(
        index in range(3) and direction in (0, 1) and width in old.WIDTHS,
        "unknown panel",
    )
    block = tasks()[10 * index : 10 * index + 10]
    return (
        block[:6]
        + (block[6:8] if width == 26 else block[8:])[:: -1 if direction else 1]
    )


def scope(*names):
    return {
        f: sha((p.ROOT / f).read_bytes())
        for f in ("dream_delta.py", *("dream_delta_" + k + ".py" for k in names))
    }


def record(db, kind):
    rows = list(db.entries(kind="delta." + kind))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "foreign delta history",
    )
    return rows[0] if rows else None


def save(db, stage, scope, payload, deps, files=None):
    files = files or {}
    row = record(db, stage)
    if row is None:
        db.append("delta." + stage, scope, payload, dependencies=deps, artifacts=files)
        row = record(db, stage)
    need(
        encode(row["scope"]) == encode(scope)
        and row["dependencies"] == deps
        and encode(row["payload"]) == encode(payload)
        and set(row["artifacts"]) == set(files)
        and all(db.read_artifact(row["id"], k) == v for k, v in files.items()),
        "changed " + stage,
    )
    return row["id"]


def prior():
    table = {}
    for w in bound.study.read("profile")["waves"]:
        durations = [
            sum(n[-1] for n in nodes if n[0] == "GATED_DELTA_NET")
            for nodes in w["profile"]
        ]
        table[w["index"], w["width"], w["direction"], w["arm"]] = sum(durations)
    return {
        str(w): median(
            log(table[i, w, d, "P"] / table[i, w, d, "R"])
            for i in range(3)
            for d in (0, 1)
        )
        for w in old.WIDTHS
    }


def design(db):
    parent = old.record(db, "bound")
    need(
        parent
        and sha(encode(parent["payload"])) == PARENT
        and parent["payload"]["next"] == "profile_gated_delta_net",
        "unverified diagnosis",
    )
    ref = old.record(db, "profile")
    need(
        ref
        and sha(db.read_artifact(ref["id"], "profile.json"))
        == bound.study.PINS["profile"],
        "missing profile",
    )
    return [parent["id"], ref["id"]], {
        "parent": PARENT,
        "stock_profile": bound.study.PINS["profile"],
        "prior": prior(),
        "schedule": [
            [i, w, d, a, p.identity(panel(i, w, d))]
            for i, w, d, a in old.schedule("profile")
        ],
        "forecast": {
            "joint_more_cpu_than_first": True,
            "cpu_dominates_joint": True,
            "expected_transfer_from": "prior_median_log_ratio",
        },
        "enrollment": p.identity(tasks()),
        "fit": 0,
        "holdout": [1, 2],
        "prior_gain": 0.5,
        "attempts": 1,
        "deadline_ns": 60_000_000_000,
        "build": {
            "binary": trace.BINARY,
            "source": SOURCE,
            "unit": build.UNIT,
            "objects": build.build.OBJ_HASH,
        },
        "trial": scope("build", "check", "worker", "trace"),
        "controls": old.scope("worker", "proof", "review"),
        **DENY,
    }


def calls(row):
    paired = row["arm"] == "P"
    need(
        row["arm"] in ("R", "P") and len(row["profile"]) == (1 if paired else 2),
        "profile count",
    )
    return [
        check.profile(
            nodes, row["width"], 2 if paired else 1, *row["calls"][3 + i][1:3]
        )
        for i, nodes in enumerate(row["profile"])
    ]


def targets(rows, index, design):
    sequence = [
        (i, w, d, a)
        for i, w, d, arms, _ in design["schedule"]
        if i == index
        for a in arms
    ]
    need(len(rows) == len(sequence) == 8, "panel size")
    spans = {}
    for row, cell in zip(rows, sequence, strict=True):
        need(
            tuple(row[k] for k in ("index", "width", "direction", "arm")) == cell,
            "arm drift",
        )
        spans[cell[1:]] = sum(x["span_ns"] for x in calls(row))
    return {
        str(w): [log(spans[w, d, "P"] / spans[w, d, "R"]) for d in (0, 1)]
        for w in old.WIDTHS
    }


def fit(rows, design):
    """Fit one shared gain. Give two pseudo-panels to the previous half-effect."""
    y = targets(rows, 0, design)
    h = design["prior"]
    need(
        design["fit"] == 0 and design["prior_gain"] == 0.5 and h == prior(),
        "prior drift",
    )
    norm = sum(v * v for v in h.values()) * 2
    cross = sum(sum(y[w]) * v for w, v in h.items())
    gain = max(0.0, min(1.0, (cross + norm) / (3 * norm))) if norm else 0.0
    return {
        "training": sha(encode(rows)),
        "gain": gain,
        "models": {
            "adaptive": {w: gain * t for w, t in h.items()},
            "unchanged": {w: 0.0 for w in h},
            "full": h,
            "half": {w: 0.5 * t for w, t in h.items()},
            "local": {w: median(vals) for w, vals in y.items()},
        },
        **DENY,
    }
