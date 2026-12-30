"""One disposable, externally supervised observer session. No library loader.

The supervisor owns the graph-free image and independently captured reference.
Its recorder provides an isolated marker plus the restricted V193 event export.
No production path calls this module.
"""

import ctypes
from time import monotonic_ns

from ironmule._experience_store import encode, sha

from . import dream_observe207 as check
from .dream_match import need

reader = check.reader


def bind(library):
    """Only for the already loaded, independently pinned diagnostic image."""
    begin, end = library.ironmule206_begin, library.ironmule206_end
    begin.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    begin.restype = end.restype = ctypes.c_int
    return begin, end


def collect(
    role, key, n, width, outputs, abi, recorder, run, synchronize, clock=monotonic_ns
):
    """Capture a single submitted call. The inline stores are part of top-k time."""
    need(role in reader.steps and check.frame.valid(key), "unexpected pass")
    size = check.geometry(
        n, width, outputs
    ) + 4 * check.dual.PROJECTIONS * check.dual.words(n, width)
    start = clock()
    synchronize()
    armed = role == "B"
    if armed:
        begin, end = abi
        nonce = ctypes.create_string_buffer(bytes.fromhex(key), 32)
        payload = ctypes.create_string_buffer(size)
        need(begin(n, width, outputs, nonce) == 1, "busy or unsupported observer")
    try:
        left = clock()
        with recorder.marker(reader.PREFIX + key):
            try:
                result = run()
            finally:
                # Close the device interval before the marker even on failure.
                synchronize()
        right = clock()
    finally:
        if armed:
            need(end(payload, size // 4) == 1, "failed observer close")
    stop = clock()
    packet = payload.raw if armed else b""
    if armed:
        check.compare(packet, n, width, outputs, key)
    check.output(result, outputs)
    raw = recorder.export()
    need(
        type(raw) is bytes
        and 0 < len(raw) < 64 << 20
        and all(type(t) is int for t in (start, left, right, stop))
        and 0 < start <= left < right <= stop < 2**63,
        "invalid recorder or clock",
    )
    return check.Capture(role, (start, left, right, stop), raw, packet, result)


class Session:
    """One-shot acquisition. The verifier still needs an independent final seal."""

    def __init__(self, reference, scope, label, index, inputs, oracle, library):
        anchor = scope.anchor(label, index, inputs, reference)
        self.ref = reader.cov.routes._reference(reference)["waves"][label]
        need(index < len(self.ref["full_shapes"]), "unknown marker")
        self.label, self.index = label, index
        shape = self.ref["full_shapes"][index]
        self.geometry = shape["prompt"], self.ref["width"], shape["logits"]
        check.geometry(*self.geometry)
        check.output(oracle, shape["logits"])
        need(not shape["decode"], "decode in prompt")
        self.binding = reader.edges.bias.device.evidence.fingerprints(
            anchor, label, self.ref, inputs
        )
        self.input = inputs[index]
        self.oracle = oracle
        self.build = scope.build
        self.abi = bind(library)
        self.records = []
        self.closed = False

    def submit(
        self,
        role,
        build,
        batch,
        positions,
        recorder,
        run,
        synchronize,
        *,
        clock=monotonic_ns,
    ):
        """One process and one pinned runtime. Every error consumes the session."""
        step = len(self.records)
        need(not self.closed and step < 6, "closed session")
        self.closed = True
        need(role == reader.steps[step] and build == self.build, "wrong order or image")
        need(
            reader.edges.bias.device.fingerprint(batch, positions) == self.input,
            "different native input",
        )
        bound = sha(encode([self.binding, step, role]))
        key = check.dual.ticket(bound, self.label, self.index, self.ref)
        item = collect(
            role,
            key,
            *self.geometry,
            self.abi,
            recorder,
            lambda: run(batch, positions),
            synchronize,
            clock,
        )
        need(item.logits == self.oracle, "changed output")
        if self.records:
            need(item.wall[0] >= self.records[-1].wall[-1], "overlapping acquisitions")
        self.records.append(item)
        self.closed = step == 5
        return item
