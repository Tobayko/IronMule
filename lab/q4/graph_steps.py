"""Per decode step of an nsys SQLite export (Q4 session 4): kernels, the host gap before the step's first kernel, the
kernels' span, and how the step reached the GPU (CUDA graph launches, single kernel launches, time in stream syncs).
A step ends at the last of the run of argmax kernels the engine's on-device sampling adds (one per output row).

  python lab/q4/graph_steps.py k32.sqlite 30
"""
from __future__ import annotations

import bisect
import sqlite3
import sys


def main(path: str, last: int) -> None:
    db = sqlite3.connect(path)
    k = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                   "join StringIds s on k.shortName = s.id order by k.start").fetchall()
    rt = db.execute("select r.start, r.end, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r "
                    "join StringIds s on r.nameId = s.id order by r.start").fetchall()
    starts = [r[0] for r in rt]
    ends = [i for i, r in enumerate(k)
            if r[2].startswith("argmax") and (i + 1 == len(k) or not k[i + 1][2].startswith("argmax"))]
    print("kernels gap_ms span_ms graph_launches kernel_launches sync_ms")
    for a, b in list(zip(ends, ends[1:]))[-last:]:
        seg = k[a + 1:b + 1]
        t0, t1 = k[a][1], seg[-1][1]
        calls = rt[bisect.bisect_left(starts, t0):bisect.bisect_right(starts, t1)]
        graphs = sum(1 for r in calls if r[2].startswith("cudaGraphLaunch"))
        single = sum(1 for r in calls if r[2].startswith(("cudaLaunchKernel", "cuLaunchKernel")))
        sync = sum(r[1] - r[0] for r in calls if "Synchronize" in r[2]) / 1e6
        print(len(seg), round((seg[0][0] - t0) / 1e6, 3), round((t1 - seg[0][0]) / 1e6, 3), graphs, single,
              round(sync, 3))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)
