"""Kernels per decode step from an nsys SQLite export (Q4 session 4): the steps are the runs of kernels that end in the
engine's on-device argmax; prints the median step's kernel count, span and busy time, and its kernels by name.

  python lab/q4/step_kernels.py k_q4f1.sqlite
"""
from __future__ import annotations

import collections
import sqlite3
import statistics
import sys


def main(path: str) -> None:
    db = sqlite3.connect(path)
    rows = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                      "join StringIds s on k.shortName = s.id order by k.start").fetchall()
    ends = [i for i, r in enumerate(rows) if r[2].startswith("argmax")]
    steps = []
    for a, b in zip(ends, ends[1:]):
        seg = rows[a + 1:b + 1]
        span = (seg[-1][1] - seg[0][0]) / 1e6
        if len(seg) > 300 and span < 50:  # a target step (draft calls and prompts excluded)
            steps.append(seg)
    if not steps:
        print("no decode steps found")
        return
    counts = sorted(len(s) for s in steps)
    mid = sorted(steps, key=len)[len(steps) // 2]
    spans = [(s[-1][1] - s[0][0]) / 1e6 for s in steps]
    print(f"steps {len(steps)}  kernels/step median {statistics.median(counts)} (min {counts[0]}, max {counts[-1]})  "
          f"span ms median {statistics.median(spans):.3f}")
    agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for start, end, name in mid:
        agg[name][0] += (end - start) / 1e3
        agg[name][1] += 1
    print(f"median step: {len(mid)} kernels, busy {sum(v[0] for v in agg.values()) / 1e3:.3f} ms")
    for name, (us, n) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"{n:5d} {us:9.1f} us  {name[:80]}")


if __name__ == "__main__":
    main(sys.argv[1])
