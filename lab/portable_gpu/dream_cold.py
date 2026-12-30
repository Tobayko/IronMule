"""One fixed-budget cold confirmation after a single surviving shadow tile."""

from itertools import product
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_cold_build as build
from . import dream_cold_proof as proof

old, need = build.plan, build.need
p, DENY = old.p, old.DENY
STOCK = old.old.STOCK
BINS = {"A": STOCK, "X": STOCK, "C": proof.BINARY}


def tasks():
    fresh = []
    shadow = build.previous.shadow
    for i, t in enumerate(shadow.tasks()):
        value = str(36215 + 137 * i)
        fresh.append(
            old.old.trace.prompts.Task(
                f"{300 + i}." + t.key.split(".", 1)[1],
                t.prompt.replace(t.expected, value),
                value,
                t.limit,
            )
        )
    retired = (
        shadow.tasks()
        + old.tasks()
        + old.old.tasks()
        + old.old.prior.enrollment()
        + p.panel("repeat", range(1, 10))
    )
    need(
        len({t.prompt for t in fresh} - {t.prompt for t in retired})
        == len({t.expected for t in fresh})
        == 30,
        "task leakage",
    )
    return fresh


def panel(index, width, layout, direction):
    need(
        index in range(3)
        and direction in (0, 1)
        and width in old.old.WIDTHS
        and layout in ("S", "J"),
        "unknown panel",
    )
    block = tasks()[10 * index : 10 * index + 10]
    return (
        block[:6]
        + (block[6:8] if width == 26 else block[8:])[:: -1 if direction else 1]
    )


def schedule():
    # The third panel is reserved for state checks only.
    for w, a in product((26, 55), "SJ"):
        yield [2, w, a, 0], "ACX"
    for i, d in product((0, 1), repeat=2):
        rev = i ^ d
        for w in (55, 26) if rev else (26, 55):
            mirror = rev ^ (w == 55)
            for a in "JS" if mirror else "SJ":
                yield [i, w, a, d], "XCA" if mirror ^ (a == "S") else "ACX"


def shapes(w, a):
    return [(26, 2)] * 3 + ([(w, 2)] if a == "J" else [(w, 1)] * 2) + [(1, 8)] * 5


def scope(*names):
    return {
        f: sha((p.ROOT / f).read_bytes())
        for f in ("dream_cold.py", *("dream_cold_" + k + ".py" for k in names))
    }


def record(db, kind):
    rows = list(db.entries(kind="cold." + kind))
    need(len(rows) <= 1 and all(not row["imported"] for row in rows), "foreign history")
    return rows[0] if rows else None


def save(db, stage, scope, payload, deps, files=None):
    files = files or {}
    row = record(db, stage)
    if row is None:
        db.append("cold." + stage, scope, payload, dependencies=deps, artifacts=files)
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


def forecast(tile):
    # The older operator trace covers only the final pair. All three
    # preceding pairs are length 26. Hold decoding and other work fixed.
    table, _ = build.previous.make_table(build.previous.read("shadow"))
    pos = build.tiles.TILES.index(tile) + 1
    ratios = {
        k: median(v[pos] / v[0] for panel in rounds for v in panel)
        for k, rounds in table.items()
    }
    spans = {k: [] for k in table}
    for wave in old.bound.study.read("profile")["waves"]:
        shape = str(wave["width"]) + ("x2" if wave["arm"] == "P" else "x1")
        spans[shape].append(
            sum(
                n[-1]
                for nodes in wave["profile"]
                for n in nodes
                if n[0] == "GATED_DELTA_NET"
            )
        )
    savings = {k: (1 - ratios[k]) * median(v) for k, v in spans.items()}
    out = {}
    for w, a in product((26, 55), "SJ"):
        times = [
            r["elapsed"]
            for r in old.bound.study.read("stock")["waves"]
            if r["width"] == w and (r["arm"] == "J") == (a == "J")
        ]
        delta = 3 * savings["26x2"] + savings[str(w) + ("x1" if a == "S" else "x2")]
        out[str(w) + a] = 1 - delta / median(times)
    return {
        "shadow_ratios": ratios,
        "elapsed_ratio": out,
        "all_cells_faster": True,
        "allow_update": False,
    }


def design(db):
    parent, tile = build.select(db)
    return [parent], {
        "parent": build.PARENT,
        "build": {
            "tile": tile,
            "parent": build.PARENT,
            "source": proof.SOURCE,
            "binary": proof.BINARY,
            "objects": build.tiles.probe.build.OBJ_HASH,
            "unit": "ops.cpp",
        },
        "enrollment": p.identity(tasks()),
        "schedule": [
            [cell, order, p.identity(panel(*cell))] for cell, order in schedule()
        ],
        "trial": scope("build", "proof", "worker", "score"),
        "controls": old.old.scope("worker", "review", "forecast"),
        "forecast": forecast(tile),
        "deadline_ns": 60_000_000_000,
        "attempts": 1,
        "rank_change": False,
        **DENY,
    }
