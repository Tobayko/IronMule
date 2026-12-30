"""Recompute exact-output shadow coverage and blinded search from stored CPU calls."""

import argparse
import fcntl
import os
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_delta_search as search
from . import dream_delta_shadow as shadow
from . import dream_delta_study as first
from . import dream_prompt_review as audit

plan, p, need = shadow.plan, shadow.p, shadow.need
PINS = {
    "shadow": "4b7feed1b307b5fa4946a2f3083fa10a4ed8e170cc489ec6e5108d2632a54fbc",
    "timeline": "8abc686ece22623fd3d5c81b484e28ef6634cb6cec8cb5dae1a04c44f36581e2",
}


def read(name):
    return plan.old.prior.sealed.read("epyc-delta-" + name, PINS[name])


def checks(raw, events):
    need(len(raw["waves"]) == 24, "wave count")
    items = [("reference", raw["reference"])] + [
        (f"wave-{i:02}", w) for i, w in enumerate(raw["waves"], 1)
    ]
    items.append(("complete", {"raw": sha(encode(raw))}))
    last = 0
    for (name, t, pin), (key, value) in zip(events, items, strict=True):
        need(
            type(t) is int
            and last < t
            and key == name
            and sha(encode(value) + b"\n") == pin,
            "changed or reordered checkpoint",
        )
        last = t


def verify_jobs(raw, design, tok):
    expected = {
        **audit.library.header(raw, shadow.BINARY),
        "plan": sha(encode(design)),
        **{k: raw[k] for k in ("waves", "reference")},
    }
    need(
        encode(raw) == encode(expected)
        and p.identity(shadow.tasks()) == design["enrollment"],
        "header",
    )
    refs = {}
    for task, (key, digest, ids, reason, verdict) in zip(
        shadow.tasks(), raw["reference"], strict=True
    ):
        need(
            task.key == key
            and digest == sha(encode(p.render(tok, task)))
            and verdict == p.quality(tok, task, ids, reason) == "correct",
            "reference drift",
        )
        refs[key] = ids
    sequence = [
        (i, w, d, a, pin) for i, w, d, arms, pin in design["schedule"] for a in arms
    ]
    count = 0
    for wave, (i, w, d, a, pin) in zip(raw["waves"], sequence, strict=True):
        tasks = shadow.panel(i, w, d)
        ids = {t.key: p.render(tok, t) for t in tasks}
        need(
            p.identity(tasks) == pin
            and set(wave) == audit.FIELDS
            and encode([wave[k] for k in ("index", "width", "direction", "arm")])
            == encode([i, w, d, a]),
            "trial identity",
        )
        stats = audit.proof.validate(wave, ids, a == "P")
        need(wave["boundary"] < wave["calls"][3][1], "late call")
        layout = "J" if a == "P" else "S"
        jobs = audit.validate_wave(
            {**wave, "arm": layout, "calls": [], "profile": []},
            (i, w, d, layout),
            ids,
            refs,
            design,
        )
        need("errors" not in jobs, "changed response")
        count += stats["calls"]
    need(count == 228, "native calls")
    return {
        "calls": count,
        "references": len(refs),
        "answers": 8 * len(raw["waves"]),
        **plan.DENY,
    }


def make_table(raw):
    times = {}
    compared = 0
    for wave in raw["waves"]:
        i, w, d, a = (wave[k] for k in ("index", "width", "direction", "arm"))
        need(a in ("P", "R") and all(type(v) is int for v in (i, w, d)), "cell")
        streams = 2 if a == "P" else 1
        key = (f"{w}x{streams}", i, d)
        need(
            key not in times and len(wave["profile"]) == 3 - streams,
            "duplicate or incomplete",
        )
        costs = [0] * 7
        for j, nodes in enumerate(wave["profile"]):
            call = wave["calls"][3 + j]
            t, size = shadow.costs(nodes, w, streams, d)
            need(sum(t) <= 2 * (call[2] - call[1]), "impossible CPU time")
            compared += size
            costs = [x + y for x, y in zip(costs, t, strict=True)]
        times[key] = costs
    need(
        set(times) == set(product(search.SHAPES, range(3), range(2))), "shape coverage"
    )
    return {
        shape: [[times[shape, i, d] for d in (0, 1)] for i in range(3)]
        for shape in search.SHAPES
    }, compared


def evaluate(raw):
    table, compared = make_table(raw)
    curves = search.compare(table)

    def better(scores):
        own = scores["dream"]["totals"]
        return all(
            own["regret_ns"] * s["totals"]["cases"]
            < s["totals"]["regret_ns"] * own["cases"]
            for k, s in scores.items()
            if k != "dream"
        )

    wins = all(better(scores) for scores in curves.values())
    effects = {}
    for j, tile in enumerate(shadow.tiles.TILES, 1):
        ratios = [v[j] / v[0] for s in search.SHAPES for row in table[s] for v in row]
        effects[str(tile)] = {
            "wins": sum(x < 1 for x in ratios),
            "median_ratio": median(ratios),
            "worst_ratio": max(ratios),
        }
    survivors = [k for k, r in effects.items() if r["wins"] == 24]
    return {
        "table": table,
        "bytes_compared": compared,
        "effects": effects,
        "survivors": survivors,
        "search": curves,
        "forecast_supported": bool(survivors),
        "strict_search_advantage": wins,
        "next": "require_new_cold_validation"
        if survivors
        else "retire_fixed_tile_transfer",
        "shadow_only": True,
        "promote_predictor": False,
        "gpu_projection": False,
        **plan.DENY,
    }


def assess(design, tok):
    raw = read("shadow")
    timeline = read("timeline")
    checks(raw, timeline)
    jobs = verify_jobs(raw, design, tok)
    return raw, timeline, {"evidence": jobs, "decision": evaluate(raw)}


def review(model, store, *, restore=False):
    first.review(model, store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, design = shadow.design(db)
        need(restore or plan.record(db, "shadow_claim"), "unclaimed ablation")
        version = plan.scope("ablation", "search")
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            raw, timeline, result = assess(design, tok)
        need(
            version == plan.scope("ablation", "search")
            and shadow.design(db) == (parents, design),
            "source drift",
        )
        start = plan.save(db, "shadow_claim", design["trial"], design, parents)
        evidence = plan.save(
            db,
            "shadow",
            {"pins": PINS, "audit": version},
            result["evidence"],
            [start],
            {
                "timeline.json": encode(timeline) + b"\n",
                "shadow.json": encode(raw) + b"\n",
            },
        )
        plan.save(db, "ablation", version, result["decision"], [evidence, *parents])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    args = cli.parse_args()
    print(encode(review(args.model, args.store)).decode())
