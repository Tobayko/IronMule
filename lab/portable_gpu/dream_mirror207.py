"""Offline adversarial fixtures. Never infer measured device events or outputs."""

from struct import pack

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_case194 as cases
from . import dream_observe207 as observer
from . import dream_support201 as archive
from .dream_match import need


def mirror(layers, n, width, outputs, key):
    need(
        len(layers) == 39 and all(len(v) == 8 * n for v in layers), "incomplete fixture"
    )
    data = bytearray()
    for i, block in enumerate(layers):
        data += pack("<8I", 0x494D00CE, i, n, width, outputs, 256, 8, 16 + 8 * n)
        data += bytes.fromhex(key)
        for t, expert in enumerate(block):
            data += pack(
                "<I",
                (21 << 26) | (i << 20) | ((t // 8) << 11) | ((t % 8) << 8) | expert,
            )
    return bytes(data)


def vectors(data, proof):
    """Fill unused test slots explicitly. There are only three real layers per excerpt."""
    items = archive.unpack(data, proof)
    buf = bytearray()
    expected = bytearray()
    for mode, (n, width) in archive.SHAPES.items():
        key = sha(encode(["scalar206", mode, sha(data)]))
        original = [p for k, rows in items.items() if k[0] == mode for p in rows]
        need(len(original) == 24, "missing excerpt")
        layers = original + [pair[0] for pair in cases.assignment(n, width)[0][24:]]
        buf += bytes.fromhex(key) + b"".join(layers)
        expected += mirror(layers, n, width, 2, key)
    return bytes(buf), bytes(expected)


def scalar(raw):
    offset = 0
    decoded = []
    for n, j in archive.SHAPES.values():
        size = observer.geometry(n, j, 2)
        block = raw[offset : offset + size]
        ids = observer.decode(block, n, j, 2, block[32:64].hex())
        decoded.append(sha(ids.tobytes()))
        offset += size
    need(offset == len(raw), "trailing receipt")
    return decoded


def fixture(profile, reference, shape):
    (scope, label, index, inputs, legacy), _ = cases.fixture(profile, reference, shape)
    ref = observer.reader.cov.routes._reference(reference)["waves"][label]
    n, j = shape[2:]
    outputs = ref["full_shapes"][index]["logits"]
    values = np.arange(outputs * observer.VOCAB, dtype="<f4").tobytes()
    layers = [p[0] for p in cases.assignment(n, j)[0]]
    records = []
    for rec in legacy:
        packet = rec.packet
        if packet:
            key = packet[32:64].hex()
            packet += mirror(layers, n, j, outputs, key)
        records.append(observer.Capture(rec.role, rec.wall, rec.raw, packet, values))
    return scope, label, index, inputs, tuple(records), values


def exercise(profile, reference, shape):
    args = fixture(profile, reference, shape)
    expected = observer.prepare(reference, *args)[0]
    result = observer.verify(profile, reference, *args, expected)
    reports = result["passes"]
    need(
        [v["role"] for v in reports] == list(observer.reader.steps)
        and [len(v["ranks"]) for v in reports] == [0, 39, 0, 39, 0, 0],
        "lost roles",
    )
    for record, item in zip(args[-2], reports, strict=True):
        events = observer.reader.json.loads(record.raw)["traceEvents"]
        ordered = [ev for ev in reversed(events) if ev["cat"] == "kernel"]
        original = [ev["dur"] * 1000 for ev in ordered if "topk_moe_cuda" in ev["name"]]
        counts = item["charges"]
        need(
            original
            == counts["stages_ns"]["selection"] + [counts["rest_ns"]["final_selection"]]
            and sum(
                ev["dur"] * 1000 for ev in ordered if "im181_snapshot" in ev["name"]
            )
            == counts["rest_ns"]["observer"],
            "lost or double-counted observer time",
        )
    need(
        len(result["deltas"]) == 4 and not result["device_execution_attested"],
        "comparison budget",
    )
    return {
        "simulation": True,
        "shape": list(shape),
        "proof": sha(encode(result)),
        "deltas": result["deltas"],
        "coverage": [len(v["links"]) for v in reports],
        "device_execution_attested": False,
        "service_qualified": False,
    }


def acquisition(profile, reference):
    """Test the raw session callbacks, using simulated launch and logit data."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from . import dream_collect207 as collector

    scope, label, index, inputs, legacy, oracle = fixture(
        profile, reference, cases.SHAPES[0]
    )
    rows = SimpleNamespace(
        n_tokens=110,
        n_seq_id=[1] * 110,
        seq_id=[[i // 55] for i in range(110)],
        logits=[int(i % 55 == 54) for i in range(110)],
        token=list(range(110)),
        pos=[i % 55 for i in range(110)],
    )
    positions = [54, 109]
    fingerprint = observer.reader.edges.bias.device.fingerprint
    inputs[index] = fingerprint(rows, positions)
    layers = [p[0] for p in cases.assignment(110, 8)[0]]
    actions = []

    class Driver:
        def __init__(self):
            def begin(n, j, short, nonce):
                need((n, j, short) == (110, 8, 2), "wrong ABI")
                self.key = nonce.raw.hex()
                actions.append("begin")
                return 1

            def end(buf, length):
                actions.append("end")
                data = cases.sim.fixtures.packet(
                    [(p, p) for p in layers], 110, 8, self.key
                )[1]
                data += mirror(layers, 110, 8, 2, self.key)
                need(len(data) == length * 4, "different output allocation")
                buf.raw = data
                return 1

            self.ironmule206_begin = begin
            self.ironmule206_end = end

        @contextmanager
        def marker(self, name):
            actions.append("enter")
            if self.item.role == "B":
                need(name == observer.reader.PREFIX + self.key, "different nonce")
            self.name = name
            yield
            actions.append("exit")

        def export(self):
            actions.append("export")
            events = observer.reader.json.loads(self.item.raw)
            events["traceEvents"][-1]["name"] = self.name
            return encode(events)

    driver = Driver()
    run = collector.Session(reference, scope, label, index, inputs, oracle, driver)

    def forward(batch, output):
        need(batch is rows and output is positions, "wrong submission")
        actions.append("call")
        return oracle

    frames = []
    for item in legacy:
        actions.clear()
        driver.item = item
        rec = run.submit(
            item.role,
            scope.build,
            rows,
            positions,
            driver,
            forward,
            lambda: actions.append("sync"),
            clock=iter(item.wall).__next__,
        )
        middle = ["enter", "call", "sync", "exit"]
        if item.role == "B":
            middle = ["begin", *middle, "end"]
        need(actions == ["sync", *middle, "export"], "unclean acquisition")
        frames.append(rec)
    need(run.closed, "reusable session")
    args = (scope, label, index, inputs, tuple(frames), oracle)
    seal = observer.prepare(reference, *args)[0]
    checked = observer.verify(profile, reference, *args, seal)
    for problem in ("late", "image", "input", "logits", "order"):
        attempt = collector.Session(
            reference, scope, label, index, inputs, oracle, driver
        )
        bad = SimpleNamespace(**vars(rows))
        if problem == "input":
            bad.token = rows.token[::-1]
        try:
            if problem == "late":
                attempt = run
            attempt.submit(
                "AA" if problem == "order" else "A",
                sha(b"foreign") if problem == "image" else scope.build,
                bad,
                positions,
                driver,
                lambda *_, problem=problem: (
                    bytes(len(oracle)) if problem == "logits" else oracle
                ),
                lambda: None,
                clock=iter(item.wall).__next__,
            )
        except ValueError as exc:
            need(
                str(exc).removeprefix("unverified CPU experiment (").removesuffix(")")
                == {
                    "late": "closed session",
                    "image": "wrong order or image",
                    "input": "different native input",
                    "logits": "changed output",
                    "order": "wrong order or image",
                }[problem]
                and attempt.closed,
                "wrong acquisition failure",
            )
        else:
            raise ValueError("unrejected fault")
    return {
        "role_count": len(frames),
        "sealed": seal,
        "proof": sha(encode(checked)),
        "simulation": True,
        "rejections": 5,
        "device_execution": False,
    }
