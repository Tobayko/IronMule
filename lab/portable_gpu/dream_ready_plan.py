"""Regrade the enrollment and predeclare the only eligible loopback panel."""

from ironmule._experience_store import encode, sha

from . import dream_native_review as native
from . import dream_noise_http as sealed
from . import dream_ready as p

need = p.need
PIN = "6570e0a253409b2c8de322b620a113322271966093b4c690452a7a13612ee2d4"


def qualify(raw, plan, tok):
    need(
        encode(raw)
        == encode(
            {
                **native.header(raw, p.trace.build.LIBS["ggml-cpu"]),
                "answers": raw["answers"],
                "plan": sha(encode(plan)),
                "gate": raw["gate"],
            }
        ),
        "preflight header",
    )
    rows = iter(raw["answers"])

    def replay(t, key):
        row = next(rows, None)
        need(
            row and row[:2] == [t.key, key] and len(row) == 4, "qualification identity"
        )
        return row[2:]

    result = p.choose(tok, replay)
    need(
        len(raw["answers"]) == result["answers"]
        and encode(result) == encode(raw["gate"]),
        "qualification drift",
    )
    return result


def save(db, stage, scope, payload, deps, files):
    row = p.record(db, stage)
    if row is None:
        db.append("ready." + stage, scope, payload, dependencies=deps, artifacts=files)
        row = p.record(db, stage)
    need(
        encode(row["scope"]) == encode(scope)
        and row["dependencies"] == deps
        and encode(row["payload"]) == encode(payload)
        and set(row["artifacts"]) == set(files)
        and all(db.read_artifact(row["id"], k) == v for k, v in files.items()),
        "changed " + stage,
    )
    return row["id"]


def enroll(db, tok, *, restore=False):
    db.verify()
    anchor, plan = p.design(db)
    need(restore or p.record(db, "claim"), "missing preflight")
    raw = sealed.read("epyc-ready-preflight", PIN)
    gate = qualify(raw, plan, tok)
    claim = save(db, "claim", p.scope("probe", "collect"), plan, [anchor], {})
    receipt = save(
        db,
        "result",
        {"raw": PIN, "check": p.scope("plan")},
        gate,
        [claim],
        {"preflight.json": encode(raw) + b"\n"},
    )
    return receipt, gate


def tasks(family, load, reverse):
    need(load in ("pair", "all", "late"), "unknown panel")
    if load == "pair":
        items = [p.task(family, 9, 55, 5), p.task(family, 9, 26, 1)]
    else:
        items = p.panel(family, (5, 6, 7, 8))
    return items[::-1] if reverse else items


def schedule():
    # A and X omit per-call timing and row extraction. F clocks the same
    # grouped path. S omits pair sharing, retaining the group scheduler.
    for direction in (0, 1):
        for load in (
            ("pair", "all", "late") if not direction else ("late", "all", "pair")
        ):
            order = "AFSX" if (load == "late") == bool(direction) else "XSFA"
            yield load, direction, order, {"pair": 2, "all": 16, "late": 7}[load]


def proposal(gate):
    family = gate["selected"]
    need(
        family in p.FAMILIES
        and not gate["repeat"]
        and not any(gate[k] for k in p.DENY),
        "failed quality preflight",
    )
    holdout = tasks(family, "all", 0) + tasks(family, "pair", 0)
    need(
        len({x.prompt for x in holdout}) == 18
        and not {x.prompt for x in holdout}.intersection(
            x.prompt for f in p.FAMILIES for x in p.panel(f, (1, 2, 3, 4))
        ),
        "holdout overlap",
    )
    return {
        "preflight": PIN,
        "family": family,
        "reference": p.identity(holdout),
        "blocks": [list(x) for x in schedule()],
        "experiments": 1,
        "max_block_ns": 60_000_000_000,
        "release": "after_initial_fifo_and_first_native_entry",
        "extrapolate": False,
        "training_allowed": False,
        "forecast": {
            "late_increases_dispatch_to_admit": True,
            "split_delays_first55": True,
            "longer_answers_finish_later": True,
        },
        **p.DENY,
    }


def scope():
    return p.scope("plan", "transport", "http", "trial")
