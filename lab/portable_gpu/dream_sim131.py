"""Inject an artificial end-copy delay with no change in synthetic kernel time."""

import contextlib
import ctypes
from types import SimpleNamespace

from ironmule._experience_store import encode, sha

from . import dream_bias131 as bias
from . import dream_sim127 as sim
from .dream_match import need

DELAY = 5_000_000


class Clock:
    def __init__(self):
        self.now = 1
        self.pending = None

    def read(self):
        return self.now

    def ironmule125_begin(self, n, width, key):
        need(self.pending is None, "double arm")
        self.pending = bias.guard.synthetic(n, width, key.raw.hex(), self.index)[1]
        return 1

    def ironmule125_end(self, buf, count):
        need(len(self.pending) == 4 * count, "wrong packet bound")
        ctypes.memmove(buf, self.pending, len(self.pending))
        self.pending = None
        self.now += DELAY
        return 1


def trial(ref, label, inputs, step, scope, *, arm=None):
    need(scope["kind"] == "simulation", "only synthetic fixtures")
    role = bias.SCHEDULE[step]
    if arm is None:
        arm = role == "B"
    bound = bias.ticket(scope, label, ref, inputs, step)
    events, _ = sim.events_for(bound, label, ref)
    kill = set()
    for e in events:
        if e["cat"] == "kernel":
            a = e["args"]
            if not arm and "im125_snapshot" in e["name"]:
                kill.add(a["correlation"])
            if e["name"] == "other":
                a.update(grid=[1, 1, 1], block=[32, 1, 1])
    events = [e for e in events if e.get("args", {}).get("correlation") not in kill]
    data, sequence = bias.project(events)
    clock = Clock()
    clock.now += step * 10**10
    torch = SimpleNamespace(
        profiler=SimpleNamespace(record_function=contextlib.nullcontext)
    )
    wall = []
    frames = bytearray()
    for i in range(len(bias.trace.calls(ref))):
        clock.index = i
        with bias.region(
            torch, clock, bound, label, ref, i, arm, frames, wall, clock.read
        ):
            clock.now += 1_000_000
        clock.now += 1000
    return (
        role,
        {
            "observed": ref,
            "inputs": inputs.copy(),
            "wall": wall,
            "trace": data,
            "sequence": sequence,
        },
        bytes(frames),
    )


def exercise(reference):
    data = bias.wire.routes._reference(reference)["waves"]
    scope = sim.fixtures.simulation()
    comparisons = 0
    for label, ref in data.items():
        inputs = [
            sha(encode(["fixture", label, i, f]))
            for i, f in enumerate(ref["full_shapes"])
        ]
        artifacts = []
        pins = []
        for i in range(6):
            role, record, packets = trial(ref, label, inputs, i, scope)
            need(role == bias.SCHEDULE[i], "out of order")
            artifacts.append((encode(record), packets))
            pins.append(bias.seal(scope, label, i, *artifacts[-1]))
        result = bias.replay(scope, label, reference, inputs, artifacts, pins)
        need(
            result["kind"] == "simulation"
            and result["next"] == "pause"
            and not any(
                result[k]
                for k in (
                    "launch_authorized",
                    "performance_evidence",
                    "serving_authorized",
                    "graph_transfer",
                    "cause_confirmed",
                    "max_proposals",
                )
            ),
            "invalid claim",
        )
        for diff in result["differences"]:
            d = diff["delta_ns"]
            need(
                d["wall_ns"] == d["finish_ns"] == DELAY
                and d["matrix_ns"]
                == d["span_ns"]
                == d["other_ns"]
                == d["setup_ns"]
                == d["inner_ns"]
                == 0
                and d["witness_ns"] == -d["unassigned_ns"] == 78_000,
                "missed simulated overhead",
            )
            comparisons += 1
    need(comparisons == 304, "missing controls")
    return {
        "kind": "simulation",
        "protocol": bias.protocol(),
        "reference": sha(reference),
        "waves": len(data),
        "passes": len(data) * 6,
        "comparisons": comparisons,
        "injected_ns": DELAY,
        "detected": comparisons,
        "pitch": bias.guard.PITCH,
        "device_execution": False,
        "training_labels": 0,
        "next": "pause",
        "launch_authorized": False,
        "performance_evidence": False,
    }
