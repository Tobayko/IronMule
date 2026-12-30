"""One stock reference, sanitizer, consuming comparison and isolated timing."""

import ctypes as C
import sys

from ironmule._experience_store import encode

from . import dream_expert110_worker as w
from .dream_match import need

CASES = ((11107, 2, 55), (11113, 2, 41), (11117, 2, 62), (11119, 2, 51), (11123, 2, 55))
MODES = {"stock": (0,), "checked": (1,), "exact": (5, 2, 3), "timed": (4,)}


def harvest(lib):
    buf = (C.c_int64 * (6 * 2 * 12 * 10))()
    need(lib.im110_close(buf) == 8, "incomplete expert execution")
    nodes = []
    for i in range(6):
        workers = []
        for j in range(2):
            start = (j * 6 + i) * 120
            line = []
            for pos in range(start, start + 120, 10):
                values = list(buf[pos : pos + 10])
                if any(values):
                    need(pos == start + len(line) * 10, "gapped record")
                    line.append(values)
            workers.append(line)
        nodes.append(workers)
    return nodes


if __name__ == "__main__":
    stage = sys.argv[2]
    print(encode(w.run(sys.argv[1], stage, CASES, MODES[stage], harvest)).decode())
