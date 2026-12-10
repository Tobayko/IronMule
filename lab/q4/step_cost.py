"""Q4 session 24: per-kernel cost of a decode step in two nsys exports (plain against MTP verify steps).

Steps end at the last of the run of argmax kernels (as in graph_steps.py); the target model's decode steps are those
with most kernels (draft calls excluded). Prints the mean step span and, per kernel name, the mean time and count a step in each export,
sorted by the difference.

  python lab/q4/step_cost.py plain.sqlite verify.sqlite
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kv_cross import steps  # noqa: E402


def profile(path: str) -> tuple[list, dict[str, tuple[float, float]]]:
    # the target model's decode steps: at least 60 % of the 90th percentile kernel count (the MTP draft calls, which
    # also end in argmax, have far fewer kernels) and a span under 40 ms (not a prompt pass)
    xs = steps(path)
    counts = sorted(sum(c for c, _ in s[2].values()) for s in xs)
    p90 = counts[int(0.9 * (len(counts) - 1))]
    run = [s for s in xs if sum(c for c, _ in s[2].values()) >= 0.6 * p90 and s[1] < 40]
    names = {n for s in run for n in s[2]}
    return run, {n: (statistics.mean(s[2].get(n, (0, 0.0))[1] for s in run),
                     statistics.mean(s[2].get(n, (0, 0.0))[0] for s in run)) for n in names}


def main(a: str, b: str) -> None:
    ra, pa = profile(a)
    rb, pb = profile(b)
    sa, sb = statistics.median(s[1] for s in ra), statistics.median(s[1] for s in rb)
    print(f"steps: {len(ra)} / {len(rb)}; median kernel span {sa:.2f} / {sb:.2f} ms ({sb / sa:.2f}x); "
          f"host gap {statistics.median(s[0] for s in ra):.2f} / {statistics.median(s[0] for s in rb):.2f} ms")
    rows = [(pb.get(n, (0, 0))[0] - pa.get(n, (0, 0))[0], n) for n in set(pa) | set(pb)]
    print("kernel | plain ms (n) | verify ms (n) | diff ms")
    for d, n in sorted(rows, reverse=True)[:25]:
        ta, ca = pa.get(n, (0.0, 0.0))
        tb, cb = pb.get(n, (0.0, 0.0))
        print(f"{n[:58]:58s} | {ta:6.3f} ({ca:4.0f}) | {tb:6.3f} ({cb:4.0f}) | {d:+.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
