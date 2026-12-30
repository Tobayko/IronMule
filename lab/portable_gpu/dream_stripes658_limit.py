"""Path bounds for a differential Q4_K layout experiment.

The earlier pass held the paired section fixed. Here it too has a
different address function. Account for its actual end and the following
relocated entries. Every mode has its own hard upper bound. These are
single-lane control-flow bounds, not elapsed times or instruction traces.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_stripes657_cuda as design
from . import dream_tensor630_paths as old
from .dream_match import need
from .dream_pairs494_counters import same

MODES = ("pair", "single", "fold")
LIMITS = {"pair": (673, 24, 2938), "single": (673, 25, 2935), "fold": (512, 28, 2279)}
KEYS = tuple("01234567")
STATUS = {"device": False, "service": False, "grant": False, "eligible": False}


def _entry(rows, other):
    fixed = rows[:41]
    need(
        len(fixed) == 41
        and old.FIRST == 40
        and {i: (p, op) for i, (p, op, _) in enumerate(fixed) if op in ("EXIT", "BRA")}
        == old.DISPATCH
        and fixed[40] == ("@!P0", "BRA", [hex(other * 16)])
        and all(0 <= old.target(v) < 40 for _, op, v in fixed[:40] if op == "BRA"),
        "changed guard",
    )
    # Only for the prefix DAG, the last branch is terminal in both directions.
    # Make the old parser's target sentinel explicit. No program is rewritten.
    check = fixed[:-1] + [("@!P0", "BRA", [hex(old.OTHER * 16)])]
    edges = old.dag(check, 0, 41, entry=True)
    need(old.paths.lengths(edges) == (17, 32), "different input graph")
    return edges


def _terminal(rows):
    exits = [i for i, (_, op, _) in enumerate(rows) if op == "EXIT"]
    need(exits and exits[-1] + 1 < len(rows), "missing terminal")
    end = exits[-1] + 1
    need(
        rows[end - 1] == ("", "EXIT", [""])
        and rows[end] == ("", "BRA", [hex(16 * end)])
        and all(op == "NOP" for _, op, _ in rows[end + 1 :]),
        "changed terminal",
    )
    return end


def measure(rows, loops):
    need(
        type(rows) is list
        and 64 < len(rows) <= 4096
        and set(loops) == set(MODES)
        and all(
            type(g) is tuple and len(g) == 3 and type(g[2]) is list and g[2]
            for g in rows
        ),
        "missing mode",
    )
    end = _terminal(rows)
    other = old.target(rows[40][2])
    need(
        41 < loops["pair"]["start"] < loops["pair"]["end"] < other - 1
        and rows[other - 1] == ("", "EXIT", [""])
        and other < loops["single"]["start"] < end,
        "unbounded pair",
    )
    entry = _entry(rows, other)
    forks = [i for i in range(other, loops["single"]["start"]) if rows[i][1] == "BRA"]
    need(len(forks) == 1, "unknown fork")
    cut = forks[0]
    fold = old.target(rows[cut][2])
    need(
        other < cut < loops["single"]["start"] < loops["single"]["end"] < fold - 1
        and fold < loops["fold"]["start"] < loops["fold"]["end"] < end - 1
        and rows[fold - 1] == ("", "EXIT", [""])
        and (rows[cut][0] or len(rows[cut][2]) == 2),
        "unknown compact route",
    )
    profile = {}
    for name, (i, j) in zip(
        MODES, ((41, other), (other, fold), (fold, end)), strict=True
    ):
        record = loops[name]
        a, b = record["start"], record["end"]
        need(
            i < a < b < j - 1
            and b - a + 1 == record["sites"]
            and all(
                k == cut
                or rows[k][1]
                not in (
                    "BRA",
                    "EXIT",
                    "BRX",
                    "CALL.REL.NOINC",
                    "BPT.TRAP",
                    "RET",
                    "NOP",
                )
                for k in range(i, a)
            )
            and all(
                rows[k][1]
                not in (
                    "BRA",
                    "EXIT",
                    "BRX",
                    "CALL.REL.NOINC",
                    "BPT.TRAP",
                    "RET",
                    "NOP",
                )
                for k in range(a, b - 1)
            ),
            "changed reduction graph",
        )
        need(
            rows[b - 1] == ("@P0", "CALL.REL.NOINC", [hex((b + 1) * 16)])
            and rows[b] == ("", "BRA", [hex(a * 16)]),
            "changed loop",
        )
        setup = a - i + (cut + 1 - other if name == "fold" else 0)
        profile[name] = old.paths.profile(
            entry, setup, record["sites"], 4, old.dag(rows, b + 1, j)
        )
    return {"costs": profile, "other": other, "fork": cut, "fold": fold, "end": end}


def weights(records):
    need(type(records) is list and len(records) == 246, "missing distribution")
    counts = []
    for group in records:
        w = group["widths"]
        need(
            type(w) is list
            and len(w) == 17
            and all(type(n) is int and n >= 0 for n in w),
            "wrong geometry",
        )
        counts.append([16 * sum(w[9:]), 8 * sum(w[5:9]), 8 * sum(w[1:5])])
    totals = []
    for low, high in ((0, 9), (0, 87), (87, 246)):
        totals.append(
            dict(
                zip(
                    MODES,
                    (sum(v) for v in zip(*counts[low:high], strict=True)),
                    strict=True,
                )
            )
        )
    same(
        totals,
        [
            {"pair": 4128, "single": 3120, "fold": 8496},
            {"pair": 18752, "single": 16912, "fold": 80640},
            {"pair": 55888, "single": 23696, "fold": 79072},
        ],
    )
    return totals


def inspect(rows, report, control, population):
    need(
        sha(encode(rows)) == report["physical_words"]
        and len(rows) * 16 <= 65536
        and report["preflight"] == (not report["resource_vetoes"])
        and all(report[k] is False for k in ("fully_checked", "service", "eligible")),
        "foreign verdict",
    )
    reasons = list(report["resource_vetoes"])
    if len(rows) * 16 > 44160:
        reasons.append("text")
    if report["registers"] > 118:
        reasons.append("pressure")
    loops = report["inherited"]
    for k in MODES:
        sites, wait, length = LIMITS[k]
        need(control[k]["max_path"] == length, "foreign reference bound")
        if loops[k]["sites"] > sites:
            reasons.append("longer_" + k)
        if not loops[k]["timing"] or loops[k]["timing"]["lead"] < wait:
            reasons.append("short_lead_" + k)
    info = None
    prices = None
    delta = None
    try:
        info = measure(rows, loops)
    except ValueError:
        reasons.append("unknown_path")
    else:
        costs = info["costs"]
        delta = {k: costs[k]["max_path"] - control[k]["max_path"] for k in MODES}
        for k in MODES:
            if (
                costs[k]["entry"] != control[k]["entry"]
                or delta[k] > 0
                or costs[k]["min_path"] > control[k]["min_path"]
            ):
                reasons.append("path_" + k)
        prices = [sum(row[k] * delta[k] for k in MODES) for row in population]
    return dict(
        stream=report["physical_words"],
        code=report["code"],
        registers=report["registers"],
        bytes=len(rows) * 16,
        shape=info,
        delta=delta,
        weighted=prices,
        reasons=sorted(set(reasons)),
        probe_only=not reasons,
        **STATUS,
    )


def score(panel, decoded, control, population, order=KEYS):
    need(
        type(order) is tuple
        and set(order) == set(panel) == set(decoded) == set(KEYS)
        and len(order) == 8,
        "incomplete registered comparison",
    )
    audits = {k: inspect(decoded[k], panel[k], control, population) for k in KEYS}
    rank = []
    for k, r in audits.items():
        if r["probe_only"]:
            p = r["weighted"]
            rank.append((p[0], p[2], r["registers"], r["bytes"], order.index(k), k))
    return audits, [v[-1] for v in sorted(rank)]


def feedback(rows, pool):
    need(set(rows) == set(KEYS), "missing compiler sample")
    matches = []
    for mask, factor in ((1, "position"), (2, "depth"), (4, "span")):
        for i in range(8):
            if mask & i:
                continue
            base, treat = str(i), str(i | mask)
            for name in MODES:
                first, second = (rows[k]["inherited"][name] for k in (base, treat))
                matches.append(
                    {
                        "factor": factor,
                        "mode": name,
                        "control": base,
                        "treatment": treat,
                        "sites": second["sites"] - first["sites"],
                        "binary_alias": rows[base]["code"] == rows[treat]["code"],
                        "register_diff": rows[treat]["registers"]
                        - rows[base]["registers"],
                    }
                )
    n = sum(v["registers"] <= 118 for v in rows.values())
    shorter = Counter(m["factor"] for m in matches if m["sites"] < 0)
    need(
        len(matches) == 36
        and design.Variant(2).wire()["shape"] == {"rows": 8, "depth": 8, "first": True},
        "wrong intervention",
    )
    return dict(
        contrasts=matches,
        shorter=dict(shorter),
        within=n,
        pressure_forecast=n >= 4,
        depth_forecast=shorter["depth"] >= 6,
        predicted_winner="2",
        ranking_confirmed=bool(pool) and pool[0] == "2",
        winner=pool[0] if pool else None,
        observed_unit="compiler_image",
        **STATUS,
    )
