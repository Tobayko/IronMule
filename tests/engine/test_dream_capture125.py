"""Falsify the joint diagnostic with stale slots, aliases and competing traces."""

import contextlib
import ctypes
import os
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_device127 as device
from lab.portable_gpu import dream_sim127 as sim

trace = sim.trace
wire = sim.wire
evidence = sim.evidence
LABEL = "test-110"
SCOPE = sim.fixtures.simulation()


def reference():
    return {
        "prompt_sha256": sha(b"test"),
        "width": 8,
        "reference": [{"correct": True, "digest": sha(b"ok")}],
        "full_shapes": [{"prompt": 110, "decode": 0, "logits": 2} for _ in range(2)]
        + [{"prompt": 0, "decode": 16, "logits": 16}],
    }


@pytest.fixture(scope="module")
def joined():
    return sim.wave(LABEL, reference(), SCOPE)


def test_two_110s_are_not_interchangeable(joined):
    record, raw = joined
    rows = evidence.verify_wave(SCOPE, LABEL, reference(), record, raw)
    assert len(rows) == 2 and len({r["ticket"] for r in rows}) == 2
    assert rows[0]["slots"][1]["routing"] != rows[1]["slots"][1]["routing"]
    half = len(raw) // 2
    for invalid in (raw[half:] + raw[:half], raw[:half] * 2, raw[:-4], raw + b"more"):
        with pytest.raises(ValueError):
            evidence.verify_wave(SCOPE, LABEL, reference(), record, invalid)
    for k in ("kind", "challenge", "hardware", "binary"):
        scope = deepcopy(SCOPE)
        if k == "kind":
            scope[k] = "diagnostic"
        elif k == "hardware":
            scope[k]["device_sha256"] = sha(b"other")
        elif k == "binary":
            scope[k]["backend/CUDA"] = sha(b"other")
        else:
            scope[k] = sha(b"other")
        with pytest.raises(ValueError, match="marker"):
            evidence.verify_wave(scope, LABEL, reference(), record, raw)


def test_independent_map_reconstruction(joined):
    record, raw = joined
    a = np.frombuffer(raw, "<i4").reshape(78, -1)
    start = 16 + 4 * (110 + 256)
    for index in (1, 4, 8, 16, 19, start, start + 880, start + 1760):
        cells = a.copy()
        cells[12, index] = -1
        if index in (16, 19):
            cells[12, index] = 9999
        with pytest.raises(ValueError):
            evidence.verify_wave(SCOPE, LABEL, reference(), record, cells.tobytes())
    cells = a.copy()
    cells[3, -1] = cells[3, -2]
    with pytest.raises(ValueError, match="distinct"):
        evidence.verify_wave(SCOPE, LABEL, reference(), record, cells.tobytes())


def test_launch_and_response_faults(joined):
    record, raw = joined

    def changes(v):
        kernels = v["trace"]["kernels"]
        hosts = v["trace"]["runtime"]
        yield v["replay"], 0, sha(b"new")
        yield v["observed"]["reference"][0], "digest", sha(b"drift")
        yield kernels[1], 0, kernels[0][0] + 1
        yield kernels[1], 2, kernels[0][2]
        yield kernels[2], 3, 5
        yield kernels[1], 4, 6
        yield kernels[1], 5, kernels[3][5]
        yield kernels[0], 6, [256, 8, 1]
        yield kernels[0], 7, [32, 4, 1]
        yield kernels[-2], 5, kernels[1][5]
        yield hosts[1], 1, hosts[0][1]
        yield hosts[2], 3, 10
        yield hosts[1], 0, hosts[0][0]
        yield hosts[0], 1, kernels[0][0] + 1
        yield v["trace"], "runtime", hosts[:-1]
        yield v["trace"], "kernels", kernels[1:]
        yield v["trace"], "spans", {}

    for i in range(len(list(changes(record)))):
        copy = deepcopy(record)
        obj, key, val = list(changes(copy))[i]
        obj[key] = val
        with pytest.raises(ValueError):
            evidence.verify_wave(SCOPE, LABEL, reference(), copy, raw)


def test_legacy_or_graph_evidence_has_no_runtime_pair():
    with pytest.raises(ValueError, match="graph"):
        trace.project([{"cat": "cuda_driver", "name": "cuGraphLaunch_v10000"}])
    events, _ = sim.events_for(sha(b"test"), LABEL, reference())
    for remove in ("cuda_runtime", "user_annotation"):
        with pytest.raises(ValueError):
            projected = trace.project([e for e in events if e["cat"] != remove])
            trace.join(projected, b"", reference(), sha(b"test"), LABEL)
    with pytest.raises(ValueError, match="duplicate"):
        trace.project([*events, events[1]])
    with pytest.raises(ValueError, match="device"):
        events[2]["args"]["device"] = 1
        trace.project(events)


def test_no_self_issued_receipt_or_unbound_device(tmp_path):
    with pytest.raises(ValueError, match="unsafe"):
        device.collect(None, b"", SCOPE)
    with pytest.raises(ValueError, match="unknown"):
        evidence.check_scope(dict(SCOPE, performance_evidence=True))
    with pytest.raises(ValueError, match="reference"):
        evidence.build(SCOPE, b"{}", [])
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("scope.json", encode(SCOPE))
    path = tmp_path / "incomplete"
    path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="digest"):
        evidence.audit(path, sha(b"other"), SCOPE)
    with pytest.raises(ValueError, match="inventory"):
        evidence.audit(path, sha(buf.getvalue()), SCOPE)


def test_capture_controls_and_cleanup(monkeypatch):
    # Exercise the actual two-pass collector and both wrappers without importing a GPU runtime.
    ref = reference()
    ref["full_shapes"] = [{"prompt": 9, "decode": 0, "logits": 1}] + [
        {"prompt": 0, "decode": 1, "logits": 1} for _ in range(9)
    ]
    prompts = [list(range(9))]
    ref.update(prompt_sha256=sha(encode(prompts)), lengths=[9])

    class Fake:
        observer = None
        armed = False
        passes = 0
        fail = False

        def _clear(self):
            self.passes += 1

        def _decode_batch(self, *args):
            if self.fail and self.armed:
                raise RuntimeError("interrupted")

        def ironmule125_begin(self, n, w, key):
            assert not self.armed
            self.armed = True
            self.data = sim.fixtures.packet(n, w, key.raw.hex())[1]
            return 1

        def ironmule125_end(self, buf, length):
            assert self.armed and length * 4 == len(self.data)
            self.armed = False
            ctypes.memmove(buf, self.data, len(self.data))
            return 1

        def export_chrome_trace(self, path):
            bound = evidence.fingerprints(SCOPE, LABEL, ref, self.digests)
            events, _ = sim.events_for(bound, LABEL, ref)
            Path(path).write_bytes(encode({"traceEvents": events}))

    def run(engine, *args):
        engine.digests = []
        for i, shape in enumerate(ref["full_shapes"]):
            n = shape["prompt"] + shape["decode"]
            b = SimpleNamespace(
                n_tokens=n,
                n_seq_id=[1] * n,
                logits=[0] * (n - 1) + [1],
                seq_id=[[1]] * n,
                pos=list(range(i, i + n)),
                token=list(range(n)),
            )
            engine.digests.append(device.fingerprint(b, [n - 1]))
            engine._decode_batch(b, [n - 1])
            engine.observer(shape["decode"], shape["prompt"], None, 0)
        return ref["reference"]

    fake = Fake()
    torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: None),
        profiler=SimpleNamespace(record_function=contextlib.nullcontext),
    )
    monkeypatch.setattr(device.kernel, "_run", run)
    monkeypatch.setattr(
        device.kernel, "_profile", lambda torch: contextlib.nullcontext(fake)
    )

    def attempt():
        return device.record(
            torch,
            fake,
            fake,
            SimpleNamespace(apply_chat_template=lambda *a, **k: prompts[0]),
            [SimpleNamespace(prompt="fixture")],
            None,
            LABEL,
            SCOPE,
            ref,
        )

    native = fake._decode_batch
    record, raw = attempt()
    assert (
        len(evidence.verify_wave(SCOPE, LABEL, ref, record, raw)) == 1
        and fake.passes == 2
    )
    fake.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        attempt()
    assert fake._decode_batch == native and fake.observer is None and not fake.armed


def test_source_and_header_binding():
    with pytest.raises(ValueError, match="source"):
        wire.source.generate(b"foreign", wire.source.HEADER.read_bytes())
    assert sha(wire.source.HEADER.read_bytes()) == wire.source.PIN
    if tree := os.getenv("IRONMULE_TEST_MODERN_LLAMA_SOURCE"):
        assert sha(wire.source.sources(Path(tree))) == wire.UNIT


def test_native_identity_covers_positions_labels_and_outputs():
    b = SimpleNamespace(
        n_tokens=2,
        n_seq_id=[1, 1],
        logits=[0, 1],
        seq_id=[[1], [1]],
        pos=[0, 1],
        token=[55, 26],
    )
    good = device.fingerprint(b, [1])
    for key, other in (("seq_id", [[2], [2]]), ("pos", [1, 2]), ("token", [26, 55])):
        altered = deepcopy(b)
        setattr(altered, key, other)
        engine = SimpleNamespace(
            _decode_batch=lambda *_: pytest.fail("unexpected native execution")
        )
        native = engine._decode_batch
        with (
            pytest.raises(ValueError, match="input changed"),
            device.observe_inputs(engine, [good]),
        ):
            engine._decode_batch(altered, [1])
        assert engine._decode_batch is native
    with pytest.raises(ValueError, match="logit"):
        device.fingerprint(b, [0])
    b.n_seq_id[1] = 2
    with pytest.raises(ValueError, match="ambiguous"):
        device.fingerprint(b, [1])
