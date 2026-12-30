"""Chronological worker logs only in the prefill. Copy them out after decoding."""

import ctypes as C
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_expert112_worker as pair
from .dream_match import need

CASES = ((11311, 2, 55), (11317, 2, 47), (11321, 2, 59), (11327, 2, 64), (11329, 2, 43))
MODES = {
    "stock": (0,),
    "checked": (1,),
    "overhead": (5,) * 6,
    "profile": (5, 3, 5, 3, 5, 5),
}
FLAGS = (False, True, False, True, False, False)


class Record(C.Structure):
    _fields_ = (
        [("op", C.c_char_p), ("dtype", C.c_char_p)]
        + [(s, C.c_int64) for s in ("k", "m", "n", "tokens", "node", "fused", "nth")]
        + [("marks", C.c_int64 * 9)]
    )


def metadata(r):
    return [
        r.op.decode(),
        r.dtype.decode(),
        r.k,
        r.m,
        r.n,
        r.tokens,
        r.node,
        r.fused,
        r.nth,
    ]


def panel(binary, stage):
    enabled = iter(
        (FLAGS if stage == "overhead" else (stage != "stock",) * len(MODES[stage]))
        * len(CASES)
    )

    def probe(e, ids, test, lib, mode, receipt):
        active = next(enabled)
        planes = [C.POINTER(Record)(), C.POINTER(Record)()]
        count = []
        if active:
            lib.im113_open.argtypes = []
            lib.im113_open.restype = C.c_int
            lib.im113_end.argtypes = [C.POINTER(C.POINTER(Record))] * 2
            lib.im113_end.restype = C.c_int
            need(lib.im113_open() == 0, "overlap")

        def collect(library):
            if active:
                n = library.im113_end(*(C.byref(x) for x in planes))
                need(0 < n <= 1024 and all(planes), "incomplete graph")
                count.append(n)
            return receipt(library)

        row = pair.probe(e, ids, test, lib, mode, collect)
        graph = []
        if active:
            need(len(count) == 1, "missing prefill")
            for i in range(count[0]):
                a, b = (p[i] for p in planes)
                meta = metadata(a)
                need(meta == metadata(b), "worker disagreement")
                graph.append([meta, list(a.marks), list(b.marks)])
        return {**row, "graph": graph}

    with patch.object(pair.w, "probe", probe):
        report = pair.w.run(binary, stage, CASES, MODES[stage], pair.trial.harvest)
    need(next(enabled, None) is None, "incomplete schedule")
    return report


if __name__ == "__main__":
    print(encode(panel(sys.argv[1], sys.argv[2])).decode())
