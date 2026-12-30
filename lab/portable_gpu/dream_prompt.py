"""One fixed-identity experiment following Dream's failed cohort transfer."""

from ironmule._experience_store import encode, sha

from . import dream_cross as prior
from . import dream_ready as p

need, trace = p.need, p.trace
DENY = prior.DENY
COST = "642c086e00573402a7e6e67f60d3b1b1a1bdb5fb4c984c7a3d87de06a7470676"
NATIVE = "987e62b49533b3f1ee2e75a20e6b6c71b473c210bdb31f1264a3c55a92b39016"
PROFILER = "8e6131e7cd76d417a373f52b641262779e522f009568459b473a72ba46c848b7"
STOCK = trace.build.LIBS["ggml-cpu"]
WIDTHS = (26, 55)


def tasks():
    rows = []
    for i in range(30):
        width = 55 if i % 10 >= 8 else 26
        base = p.task("repeat", i % 9 + 1, width, 5)
        value = str(51493 + 83 * i)
        rows.append(
            trace.prompts.Task(
                f"{i + 210}.{width}.5",
                base.prompt.replace(base.expected, value),
                value,
                p.LIMIT,
            )
        )
    retired = {t.prompt for t in prior.enrollment() + p.panel("repeat", range(1, 10))}
    need(
        len({t.prompt for t in rows} - retired)
        == len({t.expected for t in rows})
        == 30,
        "task leakage",
    )
    return rows


def panel(index, width, direction):
    need(index in range(3) and direction in (0, 1) and width in WIDTHS, "cell")
    items = tasks()[10 * index : 10 * index + 10]
    tail = items[6:8] if width == 26 else items[8:]
    return items[:6] + (tail[::-1] if direction else tail)


def schedule(mode):
    need(mode in ("stock", "profile"), "mode")
    for index in range(3):
        for direction in (0, 1):
            order = (index + direction) % 2
            for width in WIDTHS[:: -1 if order else 1]:
                # Stock controls bracket independent single and joint probes.
                arms = "ASJX" if mode == "stock" else "RP"
                if order ^ (width == 55):
                    arms = arms[::-1]
                yield index, width, direction, arms


def scope(*names):
    return {
        f: sha((p.ROOT / f).read_bytes())
        for f in ("dream_prompt.py", *("dream_prompt_" + k + ".py" for k in names))
    }


def record(db, kind):
    rows = list(db.entries(kind="prompt." + kind))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "local prompt history",
    )
    return rows[0] if rows else None


def design(db):
    cost = prior.record(db, "cost")
    (native,) = db.entries(kind="native.profile")
    need(
        cost
        and sha(encode(cost["payload"])) == COST
        and not native["imported"]
        and sha(encode(native["payload"])) == NATIVE,
        "unverified prior",
    )
    note = cost["payload"]
    need(
        note["next"] == "profile_cold_prompt_compute"
        and note["forecast_action"] == "abstain"
        and all(not r["same_jobs"] for r in note["observations"]),
        "no new contrast",
    )
    info = native["payload"]
    return [cost["id"], native["id"]], {
        "prior": [COST, NATIVE],
        "shapes": list(WIDTHS),
        "focus": ["MUL_MAT", "q4_K", info["k"], info["m"]],
        "prior_share": info["median_share"],
        "prior_log_effect": 0,
        "enrollment": p.identity(tasks()),
        "schedule": {
            k: [[i, w, d, a, p.identity(panel(i, w, d))] for i, w, d, a in schedule(k)]
            for k in ("stock", "profile")
        },
        "forecast": {
            "joint_delays_leader": True,
            "joint_finishes_prompts_earlier": True,
            "focus_is_largest": True,
            "focus_alone_insufficient": True,
        },
        "training_panel": 0,
        "holdout": [1, 2],
        "shrinkage": 0.5,
        "deadline_ns": 60_000_000_000,
        "attempts": 1,
        "trial": scope("worker", "profile", "forecast"),
        **DENY,
    }


def save(db, stage, scope, payload, deps, files=None):
    files = files or {}
    r = record(db, stage)
    if r is None:
        db.append("prompt." + stage, scope, payload, dependencies=deps, artifacts=files)
        r = record(db, stage)
    need(
        encode(r["scope"]) == encode(scope)
        and r["dependencies"] == deps
        and encode(r["payload"]) == encode(payload)
        and set(r["artifacts"]) == set(files)
        and all(db.read_artifact(r["id"], k) == v for k, v in files.items()),
        "changed " + stage,
    )
    return r["id"]
