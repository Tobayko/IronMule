"""One fixed transfer from the isolated kernel to two requests on the CPU excerpt."""

import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_expert110_worker as w
from . import dream_expert111_worker as trial
from .dream_match import need

CASES = ((11201, 2, 55), (11209, 2, 37), (11213, 2, 64), (11219, 2, 47), (11227, 2, 55))
MODES = {"stock": (0,), "checked": (1,), "timed": (5, 3, 5, 3, 5, 5)}
original = w.probe
clock = w.base.clock


def probe(e, ids, test, lib, mode, receipt):
    dispatch = e.run
    decode = e._decode_batch
    marks = {}
    calls = []

    def invoke(batch, outputs, **options):
        need(options.get("notify") is None, "unexpected early delivery")
        start = clock()
        result = decode(batch, outputs, **options)
        calls.append([start, clock()])
        return result

    def serve(jobs, **options):
        start = clock()
        result = dispatch(jobs, **options)
        stop = clock()
        marks.update(
            run=[start, stop],
            first=[j.first_ns for j in result],
            finish=[j.finished_ns for j in result],
        )
        return result

    with patch.object(e, "run", serve), patch.object(e, "_decode_batch", invoke):
        row = original(e, ids, test, lib, mode, receipt)
    need(
        len(calls) == 2
        and row["window"][0] <= calls[0][0] < calls[0][1] <= row["window"][1],
        "prefill timestamps",
    )
    return {**row, **marks, "decode": calls[1]}


if __name__ == "__main__":
    stage = sys.argv[2]
    with patch.object(w, "probe", probe):
        report = w.run(sys.argv[1], stage, CASES, MODES[stage], trial.harvest)
    print(encode(report).decode())
