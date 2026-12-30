"""Audit one complete 16-panel dispatch trial outside its execution worker.

Use predeclared clocks, slot assignments, controls and row ownership. An
identical dispatch with different labels is a repeated measurement, never a
second independent treatment. This study has no promotion path.
"""

from __future__ import annotations

from fractions import Fraction
from statistics import median

from . import dream_intervention as plan

d = plan.stock
old = plan.original
need = plan.need
integer = old.integer
CLOCKS = ("device", "wall")
CONTRASTS = (
    ("legacy", "narrow"),
    ("legacy", "pair"),
    ("narrow", "both"),
    ("pair", "both"),
    ("both", "native"),
)
SCOPE = ("joint52", "joint110", "held_out")


def _device(doc, meta, manifest, *, full=None):
    allocation = manifest["allocated_bytes"] + (0 if full is None else full.EXTRA)
    need(allocation <= plan.driver.MAX_ALLOC, "allocation limit")
    expected = {
        "uid": 65534,
        "gid": 65534,
        "start": old.FIRST,
        "seal": old.FINAL,
        "limits": {"CPU": 150, "CORE": 0, "FSIZE": 0, "NOFILE": 256, "NPROC": 64},
    }
    need(
        d.encode(doc["isolation"]) == d.encode(expected)
        and d.digest(d.encode(meta)) == plan.SYMBOLS,
        "unverified isolation or image",
    )
    device = doc["device"]
    a = device["attributes"]
    need(
        set(device) == {"attributes", "driver", "name", "total", "free_before"}
        and device["name"] == "NVIDIA RTX A6000"
        and integer(device["driver"]) >= 12080
        and 46 << 30 <= integer(device["total"]) <= 50 << 30
        and type(a) is list
        and len(a) == 6
        and a[:4] == [8, 6, 84, 32]
        and all(integer(v) > 0 for v in a)
        and a[4] >= 41248
        and a[5] >= 256,
        "unverified device",
    )
    free = [
        integer(device["free_before"]),
        integer(doc["free_ready"]),
        integer(doc["free_end"]),
    ]
    need(
        44 << 30 <= min(free) <= max(free) <= device["total"]
        and integer(doc["allocated_bytes"]) == allocation
        and abs(free[2] - free[1]) <= 128 << 20,
        "memory telemetry",
    )
    need(set(doc["modules"]) == set(meta), "module count")
    for kind, ref in meta.items():
        mod = doc["modules"][kind]
        need(
            set(mod)
            == {
                "threads",
                "shared",
                "constant",
                "local",
                "registers",
                "ptx",
                "sm",
                "active",
                "dynamic",
                "image",
                "symbol",
            }
            and mod["image"] == ref["image"]
            and mod["symbol"] == ref["name"]
            and integer(mod["dynamic"]) == ref["dynamic"]
            and integer(mod["registers"]) == ref["registers"]
            and integer(mod["threads"]) == 256
            and integer(mod["sm"]) == 86
            and 1 <= integer(mod["active"]) <= 6
            and integer(mod["constant"]) <= 65536
            and integer(mod["shared"]) + mod["dynamic"] <= 49152
            and integer(mod["local"]) == 0
            and integer(mod["ptx"]) < 200,
            "wrong function or spill",
        )


def replay(raw, nonce, manifest_raw, cubins, *, elapsed_ns):
    """Require the parent timing bound, immutable local inputs and a clean close.

    Structural replay cannot prove provenance by itself. A future device study
    must also authenticate its supervisor, worker and operating environment.
    """
    return _complete(raw, nonce, manifest_raw, cubins, elapsed_ns, None)


def replay_full(raw, nonce, manifest_raw, cubins, *, elapsed_ns):
    """Only the expanded protocol can provide full host projection evidence."""
    from . import dream_projection_oracle

    return _complete(
        raw, nonce, manifest_raw, cubins, elapsed_ns, dream_projection_oracle
    )


def _complete(raw, nonce, manifest_raw, cubins, elapsed_ns, full):
    doc = old.strict(raw)
    manifest = plan.read_plan(manifest_raw)
    fixed = {
        "schema": "ironmule.expert-windows/1",
        "nonce": old.sha(nonce),
        "manifest": plan.MANIFEST,
        "symbols": plan.SYMBOLS,
        "bootstrap": "16afa5d475898df8ab0156465207160d218a71570f766e8606bce9cb32919bb7",
        "steps": d.INNER,
        "rounds": d.ROUNDS,
        "step": "closed",
        "order": manifest["order"],
        "launches": plan.LAUNCHES,
        "service": False,
        "accepted": False,
        "g2": False,
    }
    extra = set()
    if full is not None:
        extra = {"projection"}
        fixed.update(
            schema=full.SCHEMA,
            projections=full.FULL,
            host_proof=full.EVIDENCE,
            launches=plan.LAUNCHES + full.CALLS,
        )
    need(
        type(doc) is dict
        and set(doc)
        == {
            *fixed,
            *extra,
            "isolation",
            "device",
            "free_ready",
            "free_end",
            "allocated_bytes",
            "wall_ns",
            "modules",
            "panels",
        }
        and d.encode({k: doc[k] for k in fixed}) == d.encode(fixed)
        and 0 < integer(doc["wall_ns"]) <= integer(elapsed_ns) <= 180 * 10**9,
        "unverified completion",
    )
    _device(doc, plan.images(cubins), manifest, full=full)
    if full is not None:
        need(
            type(doc["panels"]) is list and len(doc["panels"]) == len(d.LENGTHS),
            "incomplete panels",
        )
        for p, shape in zip(doc["panels"], manifest["panels"], strict=True):
            _suite(p, shape)
        full.confirm(doc)
    summary = summarize(doc["panels"], doc["wall_ns"], manifest)
    if full is not None:
        summary.update(
            schema="ironmule.expert-clock/2",
            projection_pairs=full.SIZE // 8,
            oracle_launches=full.CALLS,
            host_proof=full.EVIDENCE,
        )
    return summary


def _suite(record, shape):
    need(
        type(record) is dict
        and set(record) == {"i", "position", "warm", "reference", "windows"}
        and integer(record["i"]) == shape["i"]
        and record["position"] == "finished",
        "missing shape",
    )
    warm = record["warm"]
    need(
        type(warm) is list
        and len(warm) == len(plan.ARMS) + 1
        and type(warm[0]) is list
        and len(warm[0]) == 2,
        "no control",
    )
    first = old.sha(warm[0][1])
    oracle = old.sha(record["reference"])
    need(
        first != oracle and warm == [[a, first] for a in (*plan.ARMS, "routed")],
        "warmup identities differ",
    )
    return first, oracle


def observations(panels, wall_ns, manifest):
    """Check all warmups and windows. Return both clocks with both controls."""
    plan.verify(manifest)
    need(type(panels) is list and len(panels) == len(d.LENGTHS), "incomplete sweep")
    seen = set()
    spent = 0
    records = {}
    for i, (panel, shape) in enumerate(zip(panels, manifest["panels"], strict=True)):
        first, oracle = _suite(panel, shape)
        need(first not in seen and oracle not in seen, "reused shape")
        seen.update((first, oracle))
        schedule = list(plan.blocks(i))
        need(
            d.digest(d.encode(schedule)) == shape["sequence"]
            and type(panel["windows"]) is list,
            "randomized order changed",
        )
        for (r, arm, order), window in zip(schedule, panel["windows"], strict=True):
            need(
                type(window) is list
                and len(window) == 4
                and integer(window[0]) == r
                and window[1:3] == [arm, order]
                and type(window[3]) is list
                and len(window[3]) == 3,
                "wrong timing block",
            )
            pair = []
            for letter, row in zip(order, window[3], strict=True):
                need(type(row) is list and len(row) == 4, "invalid clock record")
                slot, ns, wall, digest = row
                need(
                    digest == first
                    and slot == (arm if letter == "B" else "routed")
                    and 0 < integer(ns) <= 1_000_000_000
                    and 0 < integer(wall)
                    and ns <= wall + 100_000,
                    "incorrect output, order or time",
                )
                spent += wall
                pair.append((ns, wall))
            # Preserve the order of the two independently sampled controls.
            b = pair.pop(order.index("B"))
            key = (i, arm, order)
            series = records.setdefault(key, [])
            need(len(series) == r, "duplicate or missing round")
            series.append((b, *pair))
    need(
        0 < spent <= integer(wall_ns)
        and len(records) == plan.CELLS
        and all(len(r) == d.ROUNDS for r in records.values()),
        "incomplete timing",
    )
    return records


def summarize(panels, wall_ns, manifest):
    """No clock or unfavorable order can be removed from a candidate."""
    records = observations(panels, wall_ns, manifest)
    scores = {}
    for arm in plan.dispatch.POLICIES:
        rows = []
        for i, n in enumerate(d.LENGTHS):
            for order in d.ORDERS:
                data = records[i, arm, order]
                for k, clock in enumerate(CLOCKS):
                    b, a, aa = zip(
                        *((b[k], a[k], aa[k]) for b, a, aa in data), strict=True
                    )
                    for index, baseline in enumerate((a, aa)):
                        rows.append(
                            dict(
                                i=i,
                                n=n,
                                clock=clock,
                                order=order,
                                control=index,
                                **old.comparison(b, baseline),
                            )
                        )
        scores[arm] = {
            "comparisons": rows,
            "all_checks": all(r["pass"] for r in rows),
            "groups": {
                g: sum(v["pass"] for v in rows if _scope(v["i"]) == g) for g in SCOPE
            },
        }
    return {
        "schema": "ironmule.expert-clock/1",
        "manifest": plan.MANIFEST,
        "observed_windows": plan.WINDOWS,
        "scores": scores,
        "contrasts": _contrasts(records, manifest["panels"]),
        "service": False,
        "g2": False,
        "accepted": False,
    }


def _scope(i):
    return SCOPE[0 if i < 4 else 1 if i < 8 else 2]


def _relative(data, clock):
    """Per-round descriptive cost ratios. Never used by the independent checks."""
    return [Fraction(2 * b[clock], a[clock] + aa[clock]) for b, a, aa in data]


def _difference(ratios, a, b):
    return [y - x for x, y in zip(ratios[a], ratios[b], strict=True)]


def _contrasts(records, panels):
    """Separate negative controls and block label-only gains.

    The difference of the two narrow effects estimates a factorial interaction
    on a linear scale. Keep it undefined if either pair switch made no change.
    No attribution of time to a particular instruction is attempted.
    """
    rows = []
    for panel in panels:
        i = panel["i"]
        policies = panel["policies"]
        for order in d.ORDERS:
            for j, name in enumerate(CLOCKS):
                ratios = {arm: _relative(records[i, arm, order], j) for arm in policies}

                changes = []
                for a, b in CONTRASTS:
                    same = policies[a]["alias"] == policies[b]["alias"]
                    delta = round(median(_difference(ratios, a, b)) * 1_000_000)
                    changes.append(
                        {
                            "from": a,
                            "to": b,
                            "effect_ppm": None if same else delta,
                            "repeat_ppm": delta if same else None,
                        }
                    )
                value = None
                if (
                    len(
                        {
                            policies[arm]["alias"]
                            for arm in ("legacy", "pair", "narrow", "both")
                        }
                    )
                    == 4
                ):
                    terms = [
                        y - x
                        for x, y in zip(
                            _difference(ratios, "legacy", "narrow"),
                            _difference(ratios, "pair", "both"),
                            strict=True,
                        )
                    ]
                    value = round(median(terms) * 1_000_000)
                rows.append(
                    {
                        "i": i,
                        "group": _scope(i),
                        "order": order,
                        "clock": name,
                        "interaction_ppm": value,
                        "changes": changes,
                    }
                )
    return rows
