"""The longest prompt pass of an nsys SQLite export (Q4 session 8): its span, the GPU's busy time, the idle gaps inside
it (with the kernels around the largest), and the CUDA runtime calls the host made from the end of the previous decode
step to the end of the pass, by name. Steps end at the last of a run of argmax kernels, as in lab/q4/step_kernels.py.

  python lab/q4/pass_api.py g8.sqlite
"""
from __future__ import annotations

import collections
import sqlite3
import sys


def main(path: str) -> None:
    db = sqlite3.connect(path)
    k = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                   "join StringIds s on k.shortName = s.id order by k.start").fetchall()
    rt = db.execute("select r.start, r.end, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r "
                    "join StringIds s on r.nameId = s.id order by r.start").fetchall()
    ends = [i for i, r in enumerate(k)
            if r[2].startswith("argmax") and (i + 1 == len(k) or not k[i + 1][2].startswith("argmax"))]
    segs = [(a, b) for a, b in zip(ends, ends[1:])]
    a, b = max(segs, key=lambda ab: k[ab[1]][1] - k[ab[0] + 1][0])
    seg = k[a + 1:b + 1]
    t_prev, t0, t1 = k[a][1], seg[0][0], seg[-1][1]
    busy = sum(e - s for s, e, _ in seg)
    gaps = [(seg[i + 1][0] - seg[i][1], i) for i in range(len(seg) - 1)]
    idle = [g for g in gaps if g[0] > 20_000]
    print(f"pass: {len(seg)} kernels, gap before {(t0 - t_prev) / 1e6:.2f} ms, span {(t1 - t0) / 1e6:.2f} ms, "
          f"busy {busy / 1e6:.2f} ms, idle gaps over 20 us: {len(idle)} totalling {sum(g for g, _ in idle) / 1e6:.2f} ms")
    for g, i in sorted(idle, reverse=True)[:12]:
        print(f"  idle {g / 1e6:7.3f} ms after #{i} {seg[i][2][:40]} before {seg[i + 1][2][:40]}")
    calls = [r for r in rt if t_prev <= r[0] <= t1]
    agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for s, e, name in calls:
        agg[name][0] += (e - s) / 1e6
        agg[name][1] += 1
    first = min((r[0] for r in calls), default=t_prev)
    print(f"runtime calls from the previous step's end to the pass's end: {len(calls)}, "
          f"first at +{(first - t_prev) / 1e6:.2f} ms; last kernel launched at "
          f"+{(max((r[1] for r in calls if 'aunch' in r[2]), default=t_prev) - t_prev) / 1e6:.2f} ms")
    for name, (ms, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {n:6d} {ms:9.2f} ms  {name[:60]}")


if __name__ == "__main__":
    main(sys.argv[1])
