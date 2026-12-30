"""Consume complete pairs. Only the last eligible Q8_0 call can be replayed."""

import ctypes as C
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_expert112_worker as pair
from .dream_match import need

CASES = ((11401, 2, 55), (11411, 2, 48), (11413, 2, 61), (11419, 2, 39), (11423, 2, 64))
MODES = {"stock": (0,), "checked": (1,), "exact": (5, 2, 3), "timed": (4,)}


def probe(e, ids, test, lib, mode, receipt):
    reverse = CASES.index(test) % 2
    experts = 1 if mode == 1 else 3 if mode else 0
    data = []
    if lib:
        lib.im114_open.argtypes = [C.c_int] * 3
        lib.im114_open.restype = C.c_int
        lib.im114_end.argtypes = [C.POINTER(C.c_int64)]
        lib.im114_end.restype = C.c_int
        need(lib.im114_open(mode, test[2] * 2, reverse) == 0, "stale gate")

    def capture(library):
        buf = (C.c_int64 * 240)()
        need(library.im114_end(buf) == 4, "missing projection")
        for worker in (0, 1):
            start = worker * 120
            line = []
            for pos in range(start, start + 120, 10):
                values = list(buf[pos : pos + 10])
                if any(values):
                    need(pos == start + len(line) * 10, "gapped record")
                    line.append(values)
            data.append(line)
        return receipt(library)

    row = pair.probe(e, ids, test, lib, experts, capture)
    return {**row, "q4": experts, "dense": data}


if __name__ == "__main__":
    stage = sys.argv[2]
    with patch.object(pair.w, "probe", probe):
        report = pair.w.run(sys.argv[1], stage, CASES, MODES[stage], pair.trial.harvest)
    print(encode(report).decode())
