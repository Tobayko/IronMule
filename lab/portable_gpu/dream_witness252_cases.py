"""Private verification fixtures. Use existing data only, no request replay."""

import json
from dataclasses import dataclass, field
from struct import pack

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_witness251 as cut
from .dream_match import need

plan, oracle = cut.plan, cut.oracle


@dataclass(frozen=True)
class Case:
    tag: tuple
    route: cut.Route
    picks: bytes = field(repr=False)
    parts: tuple = field(repr=False)

    @property
    def n(self):
        return len(self.picks) // 8

    @property
    def key(self):
        return sha(encode(["local-layout250", list(self.tag), sha(self.picks)]))

    def menu(self):
        return (
            pack("<4i", self.n, *self.route.coordinates(self.n))
            + bytes.fromhex(self.key)
            + self.picks
            + b"".join(self.parts)
        )

    def reference(self, key):
        """Independent logical packing. There is no physical DS4 gather here."""
        n = self.n
        layer, row, rank = self.route.coordinates(n)
        pos = 8 * row + rank
        e = self.picks[pos]
        c = sorted(range(len(self.picks)), key=self.picks.__getitem__).index(pos)
        gate, up, down, x, glu, y, q4, q5 = self.parts
        need(
            tuple(map(len, self.parts))
            == (589824, 589824, 720896, 8192, 2048, 8192, 2304, 576),
            "operand length",
        )
        result = bytearray()
        for bit, body in enumerate(((x, glu, q4, up, gate), (glu, y, q5, down))):
            a, b, ds, weight = map(len, body[:4])
            slot = 2 * layer + bit
            words = 24 + sum(map(len, body)) // 4 + 4096
            result += pack(
                "<16I",
                0x494D00FA,
                1,
                slot,
                n,
                layer,
                row,
                rank,
                e,
                c,
                a // 4,
                b // 4,
                ds // 144,
                words,
                weight // 4,
                8,
                pos,
            )
            result += bytes.fromhex(key) + b"".join(body)
            result += pack(
                "<4096I", *(0x5A000000 + 65536 * slot + lane for lane in range(4096))
            )
        need(len(result) == cut.EXTRA, "extent disagreement")
        return bytes(result)


def _values(bank, x, reference):
    gate, up, down = bank
    q = oracle.quantize(x)
    g = oracle.project(oracle.decode(gate, 4), q)
    u = oracle.project(oracle.decode(up, 4), q)
    a = u * (g / (np.float32(1) + np.exp(-g.astype("<f8")).astype("<f4")))
    baseline = oracle.quantize(a[..., 0])
    alt = oracle.quantize(a[..., 1])
    out = oracle.project(oracle.decode(down, 5), alt)
    need(
        all(
            sha(v.tobytes()) == reference["stages"][i]
            for i, v in (
                (0, q[2]),
                (1, np.concatenate((g, u), axis=1)),
                (2, a[..., 0]),
                (3, baseline[2]),
                (8, a[..., 1]),
                (9, alt[2]),
                (10, out),
            )
        ),
        "reconstruction differs from V249",
    )
    change = np.any(
        baseline[1][..., 1].view("<u2") != alt[1][..., 1].view("<u2"), axis=1
    )
    return change, (x, a[..., 1], out[..., 1], q[2], alt[2])


def cases(model, folder, raw):
    ranks, proof = raw["ranks201.bin"], raw["source201.json"]
    selection = dict(plan.prior.cases(ranks, proof))
    records = json.loads(raw["expected248.json"])["records"]
    menu, rows, samples = plan.prepare(
        model, folder, ranks, proof, raw["directory.bin"]
    )
    need(encode(rows) + b"\n" == raw["panels246.json"], "different assignments")
    del menu
    old = json.loads((folder / "observe.json").read_bytes())
    examples = []
    for info, (bank, x, _), ref in zip(rows, samples, records, strict=True):
        tag = tuple(info["tag"])
        slots = info["slots"]
        if tag[0] == "decode":
            if 15 not in slots:
                continue
            observation = next(
                r
                for r in old
                if (r["seed"], r["wave"], r["step"]) == (tag[1], "2+14", 0)
            )
            ids, *_ = plan.private_frame(folder, observation, tag[1], tag[2])
            picks = ids.astype("u1").tobytes()
            i = slots.index(15)
            _, values = _values(bank, x, ref)
        else:
            if tag[1:] != (1, 1, 0, 1):
                continue
            picks = selection[tag]
            change, values = _values(bank, x, ref)
            need(change.sum() == 1 and info["expert"] == 205, "different intervention")
            i = int(change.argmax())
        row, rank = divmod(slots[i], 8)
        route = cut.Route(tag[-1], row, rank)
        need(picks[slots[i]] == info["expert"], "foreign route")
        examples.append(
            Case(tag, route, picks, tuple(bank) + tuple(v[i].tobytes() for v in values))
        )
    need([v.n for v in examples] == [110, 52, 2, 2], "incomplete fixtures")
    return examples


def exercise(profile, reference, case, book):
    """Simulated recorder and trace on the V77 geometry. No GPU execution."""
    from contextlib import contextmanager
    from dataclasses import replace
    from types import SimpleNamespace

    from . import dream_mirror207 as fixture
    from . import dream_witness252 as audit

    shape = fixture.cases.SHAPES[0]
    scope, label, index, inputs, legacy, oracle_bits = fixture.fixture(
        profile, reference, shape
    )
    need(case.n == 110 and case.tag[0] == "equal", "wrong diagnostic fixture")
    layers = [x[0] for x in fixture.cases.assignment(110, 8)[0]]
    layers[case.route.layer] = case.picks
    batch = SimpleNamespace(
        n_tokens=110,
        n_seq_id=[1] * 110,
        seq_id=[[i // 55] for i in range(110)],
        logits=[int(i % 55 == 54) for i in range(110)],
        token=list(range(110)),
        pos=[i % 55 for i in range(110)],
    )
    positions = [54, 109]
    inputs[index] = cut.old.reader.edges.bias.device.fingerprint(batch, positions)
    actions = []

    class Mock:
        def __init__(self):
            def begin(n, j, short, layer, row, rank, key):
                need(
                    (n, j, short) == (110, 8, 2)
                    and [layer, row, rank] == case.route.coordinates(n),
                    "wrong ABI",
                )
                self.key = key.raw.hex()
                actions.append("begin")
                return 1

            def end(buf, length):
                actions.append("end")
                first = fixture.cases.sim.fixtures.packet(
                    [(p, p) for p in layers], 110, 8, self.key
                )[1]
                data = (
                    first
                    + fixture.mirror(layers, 110, 8, 2, self.key)
                    + case.reference(self.key)
                )
                need(len(data) == length * 4, "different capacity")
                buf.raw = data
                self.last = buf
                return 1

            self.ironmule250_begin = begin
            self.ironmule250_end = end

        @contextmanager
        def marker(self, name):
            actions.append("enter")
            if self.item.role == "B":
                need(name == cut.old.reader.PREFIX + self.key, "changed nonce")
            self.name = name
            yield
            actions.append("exit")

        def export(self):
            events = json.loads(self.item.raw)
            events["traceEvents"][-1]["name"] = self.name
            actions.append("export")
            return encode(events)

    driver = Mock()
    session = audit.Session(
        reference, scope, label, index, inputs, oracle_bits, case.route, driver, book
    )

    def forward(data, ends):
        need(data is batch and ends is positions, "different batch")
        actions.append("submit")
        return oracle_bits

    records = []
    for item in legacy:
        actions.clear()
        driver.item = item
        rec = session.submit(
            item.role,
            scope.build,
            batch,
            positions,
            driver,
            forward,
            lambda: actions.append("sync"),
            clock=iter(item.wall).__next__,
        )
        expected = ["sync", "enter", "submit", "sync", "exit", "export"]
        if item.role == "B":
            expected.insert(1, "begin")
            expected.insert(-1, "end")
            need(not any(driver.last.raw), "private copy retained")
        need(actions == expected and not session.adapter.pages, "unexpected capture")
        records.append(rec)
    args = (reference, scope, label, index, inputs, oracle_bits, case.route)
    records = tuple(records)
    expected = audit.seal(*args, records)
    report = audit.verify(profile, *args, records, expected, book)
    need(
        report["witness"]["down_bit_differences"][1] == 0, "unexpected host arithmetic"
    )
    refused = []

    def reject(name, fn, reason):
        try:
            fn()
        except ValueError as exc:
            need(reason in str(exc), "unrelated rejection")
            refused.append(name)
        else:
            raise ValueError("missed " + name)

    def test(name, i, rec, reason, retain=False):
        changed = records[:i] + (rec,) + records[i + 1 :]

        def check():
            stamp = expected if retain else audit.seal(*args, changed)
            return audit.verify(profile, *args, changed, stamp, book)

        reject(name, check, reason)

    reject(
        "seventh",
        lambda: session.submit(
            "A", scope.build, batch, positions, driver, forward, lambda: None
        ),
        "spent",
    )
    a, b = records[1], records[3]
    test(
        "observer on control", 0, replace(records[0], pages=a.pages), "complete records"
    )
    test("crossed", 1, replace(a, pages=b.pages), "crossed page")
    test("stale seal", 1, replace(a, pages=b.pages), "foreign seal", True)
    test("truncation", 1, replace(a, pages=a.pages[:-1]), "complete records")

    def flip(data, i):
        return data[:i] + bytes([data[i] ^ 1]) + data[i + 1 :]

    start = 4 * cut.HEADER
    after = 4 * cut.WORDS[0]
    for name, i, reason in (
        ("wrong compact", 32, "crossed page"),
        ("wrong expert", 28, "crossed page"),
        ("stream or pass", after + 64, "crossed page"),
        ("missing lane", len(a.pages) - 1, "missing writer"),
        ("changed cut", after + start, "activation replaced"),
        ("up", start + 10240 + 2304, "foreign expert"),
        ("gate", start + 10240 + 2304 + 589824, "foreign expert"),
        ("down", after + start + 10240 + 576, "foreign expert"),
        ("one output bit", after + start + 2048, "inconsistent operands"),
    ):
        test(name, 1, replace(a, pages=flip(a.pages, i)), reason)
    for pos, segment in ((0, "Q4"), (after, "Q5")):
        for i, name in ((0, "DS4 scale"), (2, "DS4 sum"), (16, "signed Q8")):
            test(
                segment + " " + name,
                1,
                replace(a, pages=flip(a.pages, pos + start + 10240 + i)),
                name,
            )
    return {"simulation": True, "checks": refused, "verified": report}
