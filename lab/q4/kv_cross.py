"""Q4 session 20: what a decode step pays after the longest sequence's KV length crosses 256 cells (nsys SQLite export).

Session 13's traces: the step at the crossing rebuilds the graph (+5-7 ms), and every later step costs 0.5-1.3 ms more;
before the crossing the step also grows (16.5 -> 17.5 ms at 32 requests) although llama.cpp's padded KV length stays
at 256 there. This splits the steps of each wave by kernel name: early steps, the steps just before the crossing and
the steps after it, and prints the kernels whose time or count changes most. A step ends at the last of the run of
argmax kernels the engine's on-device sampling adds (as in graph_steps.py).

  python lab/q4/kv_cross.py k32.sqlite
"""
from __future__ import annotations

import collections
import sqlite3
import statistics
import sys


def steps(path: str) -> list[tuple[float, float, dict[str, tuple[int, float]]]]:
    """Per step: host gap before its first kernel (ms), kernel span (ms), {kernel name: (count, total ms)}."""
    db = sqlite3.connect(path)
    k = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                   "join StringIds s on k.shortName = s.id order by k.start").fetchall()
    ends = [i for i, r in enumerate(k)
            if r[2].startswith("argmax") and (i + 1 == len(k) or not k[i + 1][2].startswith("argmax"))]
    out = []
    for a, b in zip(ends, ends[1:]):
        seg = k[a + 1:b + 1]
        by: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0])
        for s, e, name in seg:
            by[name][0] += 1
            by[name][1] += (e - s) / 1e6
        out.append(((seg[0][0] - k[a][1]) / 1e6, (seg[-1][1] - seg[0][0]) / 1e6,
                    {n: (int(c), t) for n, (c, t) in by.items()}))
    return out


def waves(xs: list) -> list[list]:
    """Runs of at least 20 similar steps: kernel count within 15 % of the run's first step, span under 40 ms, no host
    gap of 30 ms. Decode waves; start-up probes alternate shapes and break up."""
    out, run = [], []
    count = lambda s: sum(c for c, _ in s[2].values())
    for s in xs:
        if run and abs(count(s) - count(run[0])) <= 0.15 * count(run[0]) and s[1] < 40 and s[0] < 30:
            run.append(s)
            continue
        if len(run) >= 20:
            out.append(run)
        run = [s] if s[1] < 40 else []
    if len(run) >= 20:
        out.append(run)
    return out


def table(groups: dict[str, list], top: int = 14) -> None:
    names = {n for g in groups.values() for s in g for n in s[2]}
    rows = []
    for n in names:
        ts = [statistics.mean(s[2].get(n, (0, 0.0))[1] for s in g) for g in groups.values()]
        cs = [statistics.mean(s[2].get(n, (0, 0.0))[0] for s in g) for g in groups.values()]
        rows.append((max(ts) - min(ts), n, ts, cs))
    keys = list(groups)
    print("    kernel" + "".join(f" | {k} ms (n)" for k in keys))
    for _, n, ts, cs in sorted(rows, reverse=True)[:top]:
        print(f"    {n[:60]:60s}" + "".join(f" | {t:7.3f} ({c:.0f})" for t, c in zip(ts, cs)))


def main(path: str) -> None:
    for w, run in enumerate(waves(steps(path))):
        span = [s[1] for s in run]
        best, cross = 0.0, None
        for i in range(6, len(run) - 7):  # the crossing (first step after it): the largest lasting rise of the span
            rise = statistics.mean(span[i + 1:i + 6]) - statistics.mean(span[i - 5:i])
            if rise > best:
                best, cross = rise, i
        print(f"wave {w}: {len(run)} steps, span ms {[round(x, 2) for x in span]}")
        print(f"  gap ms {[round(s[0], 2) for s in run]}")
        if cross is None or best < 0.2:
            print("  no lasting rise of the kernel span")
            continue
        print(f"  crossing at step {cross}: span +{best:.2f} ms")
        table({"early": run[1:5], "before": run[cross - 5:cross], "after": run[cross + 1:cross + 6]})


if __name__ == "__main__":
    main(sys.argv[1])
