"""One private six-pass session with a route committed before the first launch.

No dynamic loader, provisioning, qualification or publication. The instrumented
post-launch snapshot shares a kernel with the V181 maps. No timings from this
object can be used to approve a performance change.
"""

import ctypes
from dataclasses import dataclass, field
from time import monotonic_ns

from ironmule._experience_store import encode, sha

from . import dream_collect207 as collector
from . import dream_witness251 as cut
from .dream_match import need

old = cut.old


@dataclass(frozen=True)
class PrivatePass:
    trace: old.Capture = field(repr=False)
    pages: bytes = field(repr=False)


def _geometry(reference, label, index):
    waves = old.reader.cov.routes._reference(reference)["waves"]
    need(
        type(label) is str
        and label in waves
        and type(index) is int
        and 0 <= index < len(waves[label]["full_shapes"]),
        "unknown call",
    )
    ref = waves[label]
    shape = ref["full_shapes"][index]
    geometry = (shape["prompt"], ref["width"], shape["logits"])
    need(not shape["decode"], "prompt only")
    cut.extent(*geometry)
    return geometry


def seal(reference, scope, label, index, inputs, oracle, route, records):
    """For the independent recorder. This digest is not a device attestation."""
    geometry = _geometry(reference, label, index)
    bound = cut.bind(scope, route, geometry[0])
    need(
        type(records) is tuple
        and len(records) == 6
        and all(
            type(rec) is PrivatePass
            and type(rec.trace) is old.Capture
            and type(rec.pages) is bytes
            and rec.trace.role == expected
            and len(rec.pages) == (cut.EXTRA if expected == "B" else 0)
            for rec, expected in zip(records, old.reader.steps, strict=True)
        ),
        "six complete records required",
    )
    tip = old.prepare(
        reference, bound, label, index, inputs, tuple(r.trace for r in records), oracle
    )[0]
    return sha(encode(["sealed250", tip, [sha(rec.pages) for rec in records]]))


def verify(
    profile,
    reference,
    scope,
    label,
    index,
    inputs,
    oracle,
    route,
    records,
    expected,
    book,
):
    """Independent in-worker replay. The seal must arrive out of band."""
    need(
        old.frame.valid(expected)
        and seal(reference, scope, label, index, inputs, oracle, route, records)
        == expected,
        "foreign seal",
    )
    geometry = _geometry(reference, label, index)
    bound = cut.bind(scope, route, geometry[0])
    args = (
        reference,
        bound,
        label,
        index,
        inputs,
        tuple(r.trace for r in records),
        oracle,
    )
    legacy_seal = old.prepare(*args)[0]
    legacy = old.verify(profile, *args, legacy_seal)
    results = []
    for rec in records:
        if rec.trace.role == "B":
            # The legacy verifier independently derived and checked both keys
            # from the input, ordinal, scope, role and original call geometry.
            key = rec.trace.packet[32:64].hex()
            results.append(
                cut.inspect(rec.trace.packet + rec.pages, *geometry, key, route, book)
            )
    need(
        len(results) == 2 and results[0] == results[1],
        "inconsistent operands or output",
    )
    return {
        "seal": expected,
        "chain": sha(encode(legacy)),
        "witness": results[0],
        "orders": [list(old.reader.steps[:3]), list(old.reader.steps[3:])],
        "training_labels": 0,
        "device_execution_attested": False,
        "service_qualified": False,
        "performance_evidence": False,
    }


class _Adapter:
    """Intercept the two extended writes inside the same disposable process."""

    def __init__(self, library, geometry, route):
        opened, closed = library.ironmule250_begin, library.ironmule250_end
        opened.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p]
        closed.argtypes = [ctypes.c_void_p, ctypes.c_int]
        opened.restype = closed.restype = ctypes.c_int
        coords = tuple(route.coordinates(geometry[0]))
        total = cut.extent(*geometry)
        self.pages = b""

        def begin(n, j, short, nonce):
            need(
                (n, j, short) == geometry and not self.pages,
                "wrong call or stale capture",
            )
            return opened(n, j, short, *coords, nonce)

        def end(dst, words):
            need(
                4 * words == total - cut.EXTRA and ctypes.sizeof(dst) == 4 * words,
                "allocation changed",
            )
            buf = ctypes.create_string_buffer(total)
            try:
                need(closed(buf, total // 4) == 1, "incomplete device close")
                ctypes.memmove(dst, buf, 4 * words)
                self.pages = buf[4 * words :]
                return 1
            finally:
                ctypes.memset(buf, 0, total)

        self.ironmule206_begin = begin
        self.ironmule206_end = end


class Session:
    """Only for an independently pinned, already loaded, isolated library."""

    def __init__(
        self, reference, scope, label, index, inputs, oracle, route, library, book
    ):
        self.geometry = _geometry(reference, label, index)
        bound = cut.bind(scope, route, self.geometry[0])
        need(type(book) is bytes and sha(book) == cut.CATALOG, "invalid catalog")
        self.adapter = _Adapter(library, self.geometry, route)
        self.base = collector.Session(
            reference, bound, label, index, inputs, oracle, self.adapter
        )
        self.book = book
        self.route = route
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
        need(not self.closed, "spent capture")
        self.closed = True
        try:
            trace = self.base.submit(
                role, build, batch, positions, recorder, run, synchronize, clock=clock
            )
            pages = self.adapter.pages
            if role == "B":
                cut.inspect(
                    trace.packet + pages,
                    *self.geometry,
                    trace.packet[32:64].hex(),
                    self.route,
                    self.book,
                )
            else:
                need(not pages, "observer data on control")
            self.closed = self.base.closed
            return PrivatePass(trace, pages)
        finally:
            self.adapter.pages = b""
