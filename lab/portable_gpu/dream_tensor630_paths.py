"""Reconcile the ordinary path tax through every reachable completion.

This is an offline, single-lane control-flow bound. It is not a trace,
wall-clock measurement, estimate of cache service or permission to run.
"""

from ironmule import expert_issue_paths as paths
from ironmule._experience_store import encode, sha

from . import dream_tensor611_screen as screen
from . import dream_tensor616_full as parent
from .dream_match import need

FIRST = 40
OTHER = 1033
DEPTH = 4
OLD = "ed330930b4761ae64e05e2d09c0deedb4368c458b353d2945e3dc71bba0cb5d3"
DISPATCH = {
    8: ("@!P0", "EXIT"),
    12: ("@!P0", "BRA"),
    17: ("@P0", "BRA"),
    21: ("@!P0", "BRA"),
    25: ("@!P0", "BRA"),
    29: ("@!P0", "BRA"),
    30: ("", "BRA"),
    34: ("@P0", "BRA"),
    40: ("@!P0", "BRA"),
}


def target(terms):
    v = int(terms[-1], 16)
    need(v >= 0 and v % 16 == 0, "unaligned jump")
    return v // 16


def dag(code, lower, end, *, entry=False):
    """The zero-cost exit is separate from the final mandatory instruction."""
    edges = []
    need(
        0 <= lower < end <= len(code) and (not entry or (lower, end) == (0, FIRST + 1)),
        "empty or unbound branch",
    )
    for pc in range(lower, end):
        pred, op, args = code[pc]
        if entry and pc in (35, 36):
            need(code[pc] == ("", "BPT.TRAP", ["0x1"]), "lost failure path")
            edges.append(())
            continue
        need(
            op not in ("BRX", "CALL.REL.NOINC", "RET", "BPT.TRAP", "NOP"),
            "unknown edge",
        )
        successors = []
        if entry and pc == end - 1:
            need(op == "BRA" and target(args) == OTHER, "missing mode")
            successors.append(end)
        elif op == "EXIT":
            if not entry:
                successors.append(end)
            if pred:
                successors.append(pc + 1)
        elif op == "BRA":
            other = target(args)
            need(pc < other < end, "unbound or cyclic branch")
            successors.append(other)
            if pred or len(args) > 1:
                successors.append(pc + 1)
        else:
            if op == "BSSY":
                need(pc < target(args) < end, "invalid convergence")
            successors.append(pc + 1)
        edges.append(tuple(sorted({j - lower for j in successors})))
    if entry:
        # Keep only paths reaching the actual mode decision. A trap is
        # terminal, as is the unconditional branch to that trap at 30.
        allowed = {end}
        for pc in reversed(range(end)):
            if any(j in allowed for j in edges[pc]):
                allowed.add(pc)
        need(set(range(end + 1)) - allowed == {30, 35, 36}, "unknown failure paths")
        index = {p: i for i, p in enumerate(sorted(allowed))}
        return tuple(
            tuple(index[j] for j in edge if j in allowed)
            for p, edge in enumerate(edges)
            if p in allowed
        )
    return tuple(edges)


def models(rows, loops):
    need(
        {
            k: (pred, op)
            for k, (pred, op, _) in enumerate(rows[: FIRST + 1])
            if op in ("EXIT", "BRA")
        }
        == DISPATCH
        and rows[FIRST] == ("@!P0", "BRA", ["0x4090"])
        and rows[OTHER - 1] == ("", "EXIT", [""]),
        "different route",
    )
    entry = dag(rows, 0, FIRST + 1, entry=True)
    branches = [
        i for i in range(OTHER, loops["single"]["start"]) if rows[i][1] == "BRA"
    ]
    narrow = "fold" in loops
    need(
        len(branches) == int(narrow)
        and set(loops)
        == ({"single", "pair", "fold"} if narrow else {"single", "pair"}),
        "unmeasurable startup",
    )
    end = max(k for k, (_, op, _) in enumerate(rows) if op == "EXIT") + 1
    need(
        rows[end - 1] == ("", "EXIT", [""])
        and rows[end] == ("", "BRA", [hex(end * 16)])
        and all(o == "NOP" for _, o, _ in rows[end + 1 :]),
        "unknown terminal",
    )
    switch = branches[0] if narrow else OTHER - 1
    nextpc = target(rows[switch][2]) if narrow else end
    need(
        rows[nextpc - 1] == ("", "EXIT", [""]) and OTHER <= nextpc <= end,
        "split epilogue",
    )
    if narrow:
        need(
            (rows[switch][0] or len(rows[switch][2]) > 1)
            and nextpc < loops["fold"]["start"],
            "unconditional fold",
        )
    spans = {
        "pair": (FIRST + 1, OTHER),
        "single": (OTHER, nextpc),
        "fold": (nextpc, end),
    }
    result = {}
    for name, q in loops.items():
        i, j = spans[name]
        a, b = q["start"], q["end"]
        need(
            i < a < b < j - 1
            and b - a + 1 == q["sites"]
            and all(
                rows[k][1] not in ("CALL.REL.NOINC", "BRX", "BRA", "EXIT")
                or k == switch
                for k in range(i, a)
            )
            and rows[b - 1][1] == "CALL.REL.NOINC"
            and rows[b - 1][0]
            and target(rows[b - 1][2]) == b + 1
            and rows[b] == ("", "BRA", [hex(16 * a)])
            and all(
                rows[k][1] not in ("BRA", "BRX", "EXIT", "CALL.REL.NOINC")
                for k in range(a, b - 1)
            ),
            "changed reduction graph",
        )
        setup = a - i + (switch + 1 - OTHER if name == "fold" else 0)
        tail = dag(rows, b + 1, j)
        result[name] = paths.profile(entry, setup, q["sites"], DEPTH, tail)
    return result


def compare(original, control, decoded, prior):
    need(
        sha(encode(original)) == control["stream"] == OLD
        and sha(encode(decoded)) == prior["physical_words"] == parent.WORDS,
        "different reference",
    )
    first = models(original, control["loops"])
    second = models(decoded, prior["inherited"])
    need(
        first["pair"] == second["pair"]
        and second["single"]["max_path"] == first["single"]["max_path"] + 5
        and first["single"]["completion"] == second["single"]["completion"],
        "unconfirmed overhead",
    )
    return first | {"fold": second["fold"]}


def measure(rows, record, base):
    need(
        sha(encode(rows)) == record["physical_words"]
        and record["preflight"]
        == (
            not record["resource_vetoes"]
            and not record["unreviewed"]
            and record["registers"] <= 118
            and all(not q["refusals"] for q in record["inherited"].values())
        )
        and not any(record[k] for k in ("fully_checked", "eligible", "service")),
        "unrecognized screen",
    )
    refusal = list(record["resource_vetoes"])
    cost = models(rows, record["inherited"])
    delta = {k: p["max_path"] - base[k]["max_path"] for k, p in cost.items()}
    for k in sorted(cost):
        if (
            delta[k] > 0
            or (k == "pair" and cost[k] != base[k])
            or cost[k]["entry"] != base[k]["entry"]
        ):
            refusal.append("path_" + k)
    return {
        "code": record["code"],
        "length": cost,
        "delta": delta,
        "vetoes": refusal,
        "probe_only": not refusal,
        "service": False,
        "eligible": False,
    }


def rank(measures, records):
    need(set(measures) == set(records) == set("01234567"), "incomplete comparison")
    pool = []
    for k, v in measures.items():
        r = records[k]
        need(
            v["code"] == r["code"]
            and v["probe_only"] == (not v["vetoes"])
            and (not v["probe_only"] or r["preflight"]),
            "different preflight",
        )
        if v["probe_only"]:
            margin = min(
                q["timing"]["lead"] - screen.BASE[name][1]
                for name, q in r["inherited"].items()
            )
            need(margin >= 0 and max(v["delta"].values()) <= 0, "ineligible candidate")
            pool.append(
                (v["delta"]["single"], v["delta"]["fold"], -margin, r["registers"], k)
            )
    return [t[-1] for t in sorted(pool)]
