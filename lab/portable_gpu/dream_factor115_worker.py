"""One fixed two-factor study on a fresh pair, with no change to decode."""

import ctypes as C
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_expert112_worker as pair
from .dream_match import need

CASES = (
    (11501, 2, 55),
    (11507, 2, 47),
    (11513, 2, 64),
    (11519, 2, 42),
    (11527, 2, 53),
    (11533, 2, 55),
)
SLOTS = (
    ("10", "01", "11"),
    ("10", "11", "01"),
    ("01", "10", "11"),
    ("01", "11", "10"),
    ("11", "10", "01"),
    ("11", "01", "10"),
)
MODES = {
    "stock": (0,),
    "checked": (1,),
    "exact": (2, 3, 4, 5),
    "timed": (2, 3, 2, 2, 4, 2, 2, 5, 2, 5, 2, 2, 4, 2, 2, 3, 2, 2),
}


def probe(e, ids, test, lib, mode, receipt):
    mask = (
        SLOTS[CASES.index(test)][mode - 3]
        if mode >= 3
        else ("11" if mode == 1 else "00")
    )
    expert = (3 if mask[0] == "1" else 5) if mode >= 2 else mode
    head = (2 if mask[1] == "1" else 4) if mode >= 2 else mode
    data = []
    if lib:
        lib.im107_open.argtypes = [C.c_int, C.c_int]
        lib.im107_open.restype = C.c_int
        lib.im107_close.argtypes = [C.POINTER(C.c_int64)]
        lib.im107_close.restype = C.c_int
        need(lib.im107_open(head, 2) == 1, "stale head")

    def capture(library):
        # Called once, at prefill exit. Both prefill and decode have N=2.
        buf = (C.c_int64 * 48)()
        need(
            library.im107_close(buf) == 1 and not any(buf[8:]), "missing or extra head"
        )
        data.extend(buf[:8])
        return receipt(library)

    row = pair.probe(e, ids, test, lib, expert, capture)
    return {**row, "mask": mask, "q4": expert, "head": data}


if __name__ == "__main__":
    stage = sys.argv[2]
    with patch.object(pair.w, "probe", probe):
        report = pair.w.run(sys.argv[1], stage, CASES, MODES[stage], pair.trial.harvest)
    print(encode(report).decode())
