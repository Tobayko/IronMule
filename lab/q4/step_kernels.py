"""Kernels per decode step from an nsys SQLite export (Q4 session 4): the steps are the runs of kernels that end in the
engine's on-device argmax (one per output row; a step ends at the last of the run). Also the longest pass (a prompt
pass) by kernel. A benchmark's decode steps at one width share one kernel count, so the most frequent count
(among steps of at most 50 ms) is taken as the steady decode step; prints its span and its kernels by name.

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
    # a step ends at the last of its run of argmax kernels (one per output row)
    ends = [i for i, r in enumerate(rows)
            if r[2].startswith("argmax") and (i + 1 == len(rows) or not rows[i + 1][2].startswith("argmax"))]
    steps = []
    for a, b in zip(ends, ends[1:]):
        seg = rows[a + 1:b + 1]
        if len(seg) > 300 and (seg[-1][1] - seg[0][0]) / 1e6 < 50:
            steps.append(seg)
    if not steps:
        print("no decode steps found")
        return
    # the prompt pass: the longest segment between two steps' argmax runs
    segs = [rows[a + 1:b + 1] for a, b in zip(ends, ends[1:])]
    longest = max(segs, key=lambda seg: seg[-1][1] - seg[0][0])
    pagg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for start, end, name in longest:
        pagg[name][0] += (end - start) / 1e3
        pagg[name][1] += 1
    print(f"longest pass: {len(longest)} kernels, span ms {(longest[-1][1] - longest[0][0]) / 1e6:.1f}, "
          f"busy ms {sum(e - b for b, e, _ in longest) / 1e6:.1f}")
    for name, (us, n) in sorted(pagg.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"{n:6d} {us / 1e3:9.2f} ms  {name[:80]}")
    counts = collections.Counter(len(s) for s in steps)
    print("kernel counts (count: steps):", ", ".join(f"{n}: {c}" for n, c in counts.most_common(6)))
    mode = counts.most_common(1)[0][0]
    group = [s for s in steps if len(s) == mode]
    spans = [(s[-1][1] - s[0][0]) / 1e6 for s in group]
    busy = [sum(e - b for b, e, _ in s) / 1e6 for s in group]
    print(f"steady step: {mode} kernels, {len(group)} steps, span ms median {statistics.median(spans):.3f} "
          f"(min {min(spans):.3f}), busy ms median {statistics.median(busy):.3f}")
    agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for s in group:
        for start, end, name in s:
            agg[name][0] += (end - start) / 1e3 / len(group)
            agg[name][1] += 1 / len(group)
    for name, (us, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"{n:6.0f} {us:9.1f} us  {name[:80]}")


if __name__ == "__main__":
    main(sys.argv[1])
