"""Controller for the fixed-width metadata experiment. No production imports."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns

from . import dream_factor_program as program

race, need = program.race, program.need
binding, host, d = race.binding, race.host, race.stock
SOURCE = "e73cee245ef42e68828b293107acf9a276dbd8098bffda17e115649b0f7ebc58"
PANELS = tuple(d.rank(range(16), ["factors", "all"]))
TIME_LIMIT = 240 * 10**9


def blocks(i, part):
    need(
        type(i) is int and i in PANELS and type(part) is int and part in (0, 1),
        "unknown clock block",
    )
    first, end = race.PARTS[part]
    tests = [(arm, order) for arm in range(1, 5) for order in d.ORDERS]
    for turn in range(first, end):
        for arm, order in d.rank(tests, ["q4-header", i, turn]):
            yield turn, arm, order


def schedule(i, part):
    order = bytearray(range(5))
    if part is not None:
        for _, k, letters in blocks(i, part):
            order.extend(k if c == "B" else 0 for c in letters)
    return bytes(order)


def build(root, checked):
    need(type(checked) is bool, "unknown build")
    code = program.source()
    need(d.digest(code) == SOURCE, "unexpected compiler input")
    path = root / "probe.cpp"
    with path.open("xb") as f:
        f.write(code)
    path.chmod(0o400)
    flags = host.FLAGS + (host.CHECKED if checked else ())
    args = [
        "/usr/bin/g++",
        *flags,
        "-DINDEPENDENT=0",
        "/probe.cpp",
        "-lcrypto",
        "-o",
        "/out/cpu",
    ]
    out = root / "build"
    need(host.invoke(args, {"/probe.cpp": path}, out) == b"", "compiler output")
    exe = out / "cpu"
    need(list(out.iterdir()) == [exe], "unexpected build")
    return exe, {
        "source": host.verified(path, None, SOURCE),
        "flags": args[1:],
        "binary": host.verified(exe),
    }


def inputs(spec, staged, contract, i, part, *, corrupt=False):
    """Fixed controls and variants get exactly the same legacy descriptors."""
    need(
        type(i) is int
        and i in PANELS
        and type(corrupt) is bool
        and (not corrupt or part is None),
        "wrong panel",
    )
    binding.verify(contract)
    y, dest, packets, _, _ = staged[i]
    n = d.LENGTHS[i]
    ranks = host.vectors.ranks(i, spec["histograms"][i] if i < 8 else None)
    data = packets["legacy"]
    need(data == binding.dispatch.prepare(ranks, "legacy"), "unexpected descriptors")
    if corrupt:
        data = data[:-4] + struct.pack("<I", 1)
    order = schedule(i, part)
    chunks = [struct.pack("<ii", n, len(order)), ranks, y, dest]
    for k in range(5):
        chunks.extend((bytes([k, 0]), data))
    return b"".join([*chunks, order])


class Session(race.Session):
    """Compile and run the numerical/control images in distinct sandboxes."""

    def __init__(self, root, gate, up, *, checked):
        host.host()
        need(os.sched_getaffinity(0) == {2}, "wrong host affinity")
        self.root = root
        self.checked = checked
        spec, records = binding.source.inputs()
        self.data = (spec, *binding.program(spec, records))
        self.weights = {"/gate": gate, "/up": up}
        self.image, self.build = build(root, checked)
        self.validate()

    def measure(self, i, part=None, *, corrupt=False):
        from . import dream_factor_host_review as review

        need((part is None) == self.checked, "mixed clock protocol")
        raw = inputs(*self.data, i, part, corrupt=corrupt)
        with TemporaryDirectory(dir=self.root) as loc:
            path = Path(loc) / "input"
            path.write_bytes(raw)
            path.chmod(0o400)
            pin = host.verified(path, len(raw), d.digest(raw))
            start = monotonic_ns()
            reply = host.invoke(
                ["/cpu"],
                {**self.weights, "/cpu": self.image, "/input": path},
                Path(loc) / "out",
                reject=corrupt,
            )
            elapsed = monotonic_ns() - start
            need(not any((Path(loc) / "out").iterdir()), "foreign output")
        if corrupt:
            return {"rejected": True, "panel": i, "input": pin}
        times = [list(row[-3:-1]) for row in race.REPLY.iter_unpack(reply)]
        row = review.fixed(i, part, pin)
        need(d.digest(schedule(i, part)) == row["order"], "changed order")
        need(
            review.transcript(row, times, elapsed) == reply, "wrong output or dispatch"
        )
        if part is not None:
            row.update(raw=d.digest(reply), windows=times, elapsed_ns=elapsed)
        return row
