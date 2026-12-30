"""Private CPU timing harness for the reversible Q4_K column experiment.

All generated code runs inside the existing projection sandbox. The worker
sees immutable tensors, one panel and the assigned order. It never sees the
correct answers. The parent checks every full output before accepting clocks.
"""

from __future__ import annotations

import struct
from pathlib import Path

from . import dream_projection_check as host
from . import dream_projection_oracle as oracle

stock, binding, need = host.stock, host.binding, host.need
ACTIONS = ("legacy", "narrow", "pair", "both", "reuse")
PARTS = ((0, 5), (5, 11))
REPLY = struct.Struct("<7I2Q32s")
TRAIN = tuple(stock.rank(range(8), ["cross-column", "train"]))
HELD = tuple(stock.rank(range(8, 16), ["cross-column", "holdout"]))


def blocks(i, part):
    need(
        type(i) is int and i in range(16) and type(part) is int and part in (0, 1),
        "unknown bracket",
    )
    first, end = PARTS[part]
    tests = [(arm, order) for arm in ACTIONS[1:] for order in stock.ORDERS]
    for r in range(first, end):
        for arm, order in stock.rank(tests, ["cross-column", i, r]):
            yield r, arm, order


def schedule(i, part):
    order = bytearray(range(len(ACTIONS)))
    if part is not None:
        for _, name, letters in blocks(i, part):
            order.extend(ACTIONS.index(name) if ch == "B" else 0 for ch in letters)
    return bytes(order)


def source():
    prefix = host.synth.source()
    need(
        stock.digest(prefix)
        == "34728b59c05e774bfaf24d626c50a4b8817609e4f43d713bac2ec92928e3c31e",
        "unknown projection source",
    )
    prefix, _, _ = prefix.rpartition(b"\nint main() {")
    need(prefix.endswith(b"#endif\n"), "lost kernel boundary")
    prefix = prefix.replace(
        b"static std::vector<float> compute(",
        b"[[maybe_unused]] static std::vector<float> compute(",
    )
    return prefix + Path(__file__).with_suffix(".cpp").read_bytes()


def compile_one(root, checked):
    need(type(checked) is bool, "unknown build")
    code = source()
    path = root / "probe.cpp"
    path.write_bytes(code)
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
        "source": host.verified(path),
        "flags": args[1:],
        "binary": host.verified(exe),
    }


def layout(raw, reuse):
    """List actual matrix calls in order, not names of redundant selectors."""
    need(type(raw) is bytes and type(reuse) is bool, "bad descriptor")
    actions = []
    for e, lo, hi, pad in binding.dispatch.TILE.iter_unpack(raw):
        if hi == lo:
            continue
        code = (pad & 8191) >> 8
        if not code:
            width = 4 if pad and hi - lo <= 4 else 8
            actions.append((e, lo, hi, width, -1))
        elif code <= 8:
            actions.append((e, lo, hi + code, 16, -1 if reuse else 0))
        elif not reuse:
            actions.append((e, lo - 8, hi, 16, 1))
    return tuple(actions)


def describe(ids, dest, packets, row):
    aliases, entries = {}, []
    for index, name in enumerate(ACTIONS):
        policy = "both" if name == "reuse" else name
        raw = packets[row["policies"][policy]["alias"]]
        binding.dispatch.audit(ids, dest, raw, policy)
        tasks = layout(raw, name == "reuse")
        owner = aliases.setdefault(tasks, index)
        tally = [
            sum(t[3] == 4 for t in tasks),
            sum(t[3] == 8 for t in tasks),
            sum(t[4] != -1 for t in tasks),
            sum(t[3:] == (16, -1) for t in tasks),
        ]
        need(
            not tally[2] % 2
            and sum(
                (hi - lo) * (2 if half == -1 else 1) for _, lo, hi, _, half in tasks
            )
            == 2 * len(ids),
            "bad coverage",
        )
        entries.append((owner, tally, raw))
    return entries


def make_inputs(spec, staged, contract, i, part, *, corrupt=False):
    """The new path has the exact same descriptors as the factorial treatment."""
    binding.verify(contract)
    need(type(i) is int and i in range(len(stock.LENGTHS)), "bad input index")
    need(type(corrupt) is bool and (part is None or not corrupt), "invalid fault")
    y, dest, packets, _, _ = staged[i]
    ranks = host.vectors.ranks(i, spec["histograms"][i] if i < 8 else None)
    entries = describe(ranks, dest, packets, contract["panels"][i])
    order = schedule(i, part)
    chunks = [struct.pack("<ii", stock.LENGTHS[i], len(order)), ranks, y, dest]
    for j, (alias, _, _) in enumerate(entries):
        raw = entries[alias][2]
        if corrupt and j == 4:
            need(alias == 4, "missing pair")
            fields = list(binding.dispatch.TILE.iter_unpack(raw))
            k = next(n for n, (_, _, _, v) in enumerate(fields) if (v & 8191) >> 8 > 8)
            e, _, hi, _ = fields[k]
            # A plausible empty descriptor leaves its first owner unmatched.
            fields[k] = (e, hi, hi, 0)
            raw = b"".join(binding.dispatch.TILE.pack(*item) for item in fields)
        chunks.extend((bytes([alias, int(alias == 4)]), raw))
    chunks.append(order)
    return b"".join(chunks), entries


def decode(raw, i, part, entries):
    order = schedule(i, part)
    need(type(raw) is bytes and len(raw) == REPLY.size * len(order), "short clocks")
    times = []
    for j, (record, label) in enumerate(
        zip(REPLY.iter_unpack(raw), order, strict=True)
    ):
        index, tag, alias, w4, w8, half, whole, wall, cpu, digest = record
        expect, tally, _ = entries[label]
        need(
            index == j
            and tag == label
            and alias == expect
            and tally == [w4, w8, half, whole]
            and digest.hex() == oracle.PANELS[i]
            and 0 < wall <= 30_000_000_000
            and 0 < cpu <= wall + 100_000,
            "changed arithmetic, ownership, order or clocks",
        )
        times.append([wall, cpu])
    return times


def run(root, image, weights, data, i, part, *, corrupt=False):
    """One bounded worker. The fresh root is for this exact input only."""
    from tempfile import TemporaryDirectory
    from time import monotonic_ns

    raw, entries = make_inputs(*data, i, part, corrupt=corrupt)
    with TemporaryDirectory(dir=root) as loc:
        path = Path(loc) / "input"
        path.write_bytes(raw)
        path.chmod(0o400)
        pin = host.verified(path, len(raw), stock.digest(raw))
        start = monotonic_ns()
        replies = host.invoke(
            ["/cpu"],
            {**weights, "/cpu": image, "/input": path},
            Path(loc) / "out",
            reject=corrupt,
        )
        elapsed = monotonic_ns() - start
        need(not any((Path(loc) / "out").iterdir()), "foreign output")
    if corrupt:
        return {"rejected": True, "panel": i, "input": pin}
    times = decode(replies, i, part, entries)
    need(sum(t[0] for t in times) <= elapsed < 240 * 10**9, "incomplete parent clock")
    row = {
        "panel": i,
        "part": part,
        "input": pin,
        "output": oracle.PANELS[i],
        "order": stock.digest(schedule(i, part)),
        "calls": len(times),
        "aliases": [e[0] for e in entries],
        "counts": [e[1] for e in entries],
    }
    if part is not None:
        row.update(windows=times, raw=stock.digest(replies), elapsed_ns=elapsed)
    return row


class Session:
    """Scoped controller. The peer reviewer must still verify the returned rows."""

    def __init__(self, root, gate, up, *, checked):
        import os

        host.host()
        need(os.sched_getaffinity(0) == {2}, "wrong host affinity")
        self.root = root
        self.checked = checked
        spec, records = binding.source.inputs()
        staged, contract = binding.program(spec, records)
        self.data = (spec, staged, contract)
        self.weights = {"/gate": gate, "/up": up}
        self.image, self.build = compile_one(root, checked)
        self.validate()

    def validate(self):
        for name, path in self.weights.items():
            host.verified(path, stock.BANK, self.data[2]["weights"][name[1:]])
        host.verified(self.image, None, self.build["binary"])

    def measure(self, i, part=None, *, corrupt=False):
        need((part is None) == self.checked, "mixed clock protocol")
        return run(
            self.root, self.image, self.weights, self.data, i, part, corrupt=corrupt
        )
