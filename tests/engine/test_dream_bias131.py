"""Protect the observer-off controls and the 256-wide expert view from false matches."""

import ctypes
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_backend129 as build
from lab.portable_gpu import dream_bias131 as bias
from lab.portable_gpu import dream_route130 as guard
from lab.portable_gpu import dream_sim131 as sim

SCOPE = sim.sim.fixtures.simulation()
LABEL = "two-identical-shapes"
INPUTS = [sha(b"one"), sha(b"two"), sha(b"decode")]
REF = {
    "prompt_sha256": sha(b"fixture"),
    "width": 8,
    "reference": [{"correct": True, "digest": sha(b"ok")}],
    "full_shapes": [{"prompt": 17, "logits": 1, "decode": 0} for _ in range(2)]
    + [{"prompt": 0, "logits": 16, "decode": 16}],
}


@pytest.fixture(scope="module")
def records():
    return [sim.trial(REF, LABEL, INPUTS, i, SCOPE) for i in range(6)]


def compare(records):
    return bias.compare(SCOPE, LABEL, REF, INPUTS, records)


def test_stage_pins_and_native_symbol_ownership(tmp_path):
    with pytest.raises(ValueError, match="build manifest"):
        build.check_inputs({"compile129.py": b"pass"})
    with pytest.raises(ValueError, match="duplicated"):
        build.verify_objects([tmp_path] * 150, ["1" * 64] * 150)
    with pytest.raises(ValueError, match="graph"):
        build.symbols(" U cudaGraphLaunch@libcudart.so.12")
    with pytest.raises(ValueError, match="link path"):
        build.dependencies("(RPATH) /tmp")
    with pytest.raises(ValueError, match="dependency"):
        build.dependencies("(NEEDED) Shared library: [foreign.so]")
    with pytest.raises(ValueError, match="dependency inventory"):
        build.libraries({})
    if guard.registry._mappings() is None:
        return
    # libc functions resolve on the handle but are not owned by this file.
    path = tmp_path / "foreign"
    path.write_bytes(b"fixture")
    fake = SimpleNamespace(ironmule125_begin=ctypes.CDLL(None).getpid)
    with pytest.raises(ValueError, match="foreign function"):
        guard.abi(fake, path, sha(path.read_bytes()))


def test_reject_unsafe_routing_env_even_when_empty():
    guard.environment(guard.REQUIRED)
    for k in (
        "LLAMA_MOE_CACHE_TRACE",
        "LLAMA_MOE_RANDOM_ROUTING",
        "IRONMULE_MOE_TRIAL",
        "GGML_CUDA_FORCE_MMQ",
        "LD_AUDIT",
        "LD_PRELOAD",
        "GGML_BACKEND_PATH",
    ):
        with pytest.raises(ValueError, match="override"):
            guard.environment({**guard.REQUIRED, k: ""})
    with pytest.raises(ValueError, match="setup"):
        guard.environment({**guard.REQUIRED, "GGML_CUDA_DISABLE_GRAPHS": "0"})


def test_same_picks_in_wrong_stride_are_foreign():
    key = sha(b"pitch")
    ref = {**REF, "full_shapes": REF["full_shapes"][:1]}
    host, full = guard.synthetic(17, 8, key)
    packed = guard.fixtures.packet(17, 8, key)[1]
    assert len(host) > len(full) == len(packed)
    assert guard.layout(full, ref) == 39
    for bad in (packed, full[:-4], full + b"\0" * 4):
        with pytest.raises(ValueError):
            guard.layout(bad, ref)
    assert [r["routing"] for r in guard.wire.unpack(packed, 17, 8, key)] == [
        r["routing"] for r in guard.wire.unpack(full, 17, 8, key)
    ]


def test_hidden_copy_delay_is_outside_the_marker_in_both_orders(records):
    result = compare(records)
    assert len(result["differences"]) == 8 and result["kind"] == "simulation"
    assert {(d["order"], d["control"]) for d in result["differences"]} == {
        (0, "A"),
        (0, "AA"),
        (1, "A"),
        (1, "AA"),
    }
    for d in result["differences"]:
        t = d["delta_ns"]
        assert t["finish_ns"] == t["wall_ns"] == 5_000_000
        assert t["matrix_ns"] == t["span_ns"] == t["inner_ns"] == 0
        assert t["unassigned_ns"] == -t["witness_ns"] == -78000
    assert result["next"] == "pause" and result["max_proposals"] == 0
    assert not any(
        result[k]
        for k in (
            "graph_transfer",
            "cause_confirmed",
            "performance_evidence",
            "serving_authorized",
            "launch_authorized",
        )
    )


def test_reject_missing_duplicate_or_contaminated_controls(records):
    hidden = sim.trial(REF, LABEL, INPUTS, 0, SCOPE, arm=True)
    for bad in (
        records[:-1],
        [*records, records[0]],
        records[3:] + records[:3],
        [records[4], *records[1:]],
        [hidden, *records[1:]],
        [(hidden[0], hidden[1], b""), *records[1:]],
    ):
        with pytest.raises(ValueError):
            compare(bad)
    with pytest.raises(ValueError, match="marker"):
        bias.compare({**SCOPE, "challenge": sha(b"other")}, LABEL, REF, INPUTS, records)


def test_reject_misleading_clock_sequence_or_other_work(records):
    for k in range(8):
        faulty = deepcopy(records)
        r = faulty[-1][1]
        if k == 0:
            r["wall"][0][1] = 1
        elif k == 1:
            r["wall"][1][3] -= 100
        elif k == 2:
            r["sequence"][-1] = sha(b"extra decode work")
        elif k == 3:
            r["inputs"][1] = sha(b"new")
        elif k == 4:
            r["observed"]["reference"][0]["digest"] = sha(b"changed")
        elif k == 5:
            r["trace"]["runtime"][0][3] += 1
        elif k == 6:
            r["trace"]["kernels"][1][0] = r["trace"]["kernels"][0][0] + 1
        else:
            r["trace"]["kernels"][4][4] += 1
        with pytest.raises(ValueError):
            compare(faulty)


def test_reject_different_but_individually_valid_picks(records):
    step = 3
    r = records[step]
    bound = bias.ticket(SCOPE, LABEL, REF, INPUTS, step)
    key = bias.wire.ticket(bound, LABEL, 0, REF)
    other = guard.synthetic(17, 8, key, offset=5)[1]
    packet = other + r[2][len(other) :]
    assert guard.layout(packet, REF) == 78
    with pytest.raises(ValueError, match="unstable"):
        compare([*records[:3], (r[0], r[1], packet), *records[4:]])


def test_clock_interruption_disarms_before_propagating():
    clock = sim.Clock()
    clock.index = 1
    torch = SimpleNamespace(
        profiler=SimpleNamespace(record_function=sim.contextlib.nullcontext)
    )
    frames = bytearray()
    wall = []
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        bias.region(
            torch, clock, sha(b"session"), LABEL, REF, 0, True, frames, wall, clock.read
        ),
    ):
        raise RuntimeError("interrupted")
    assert clock.pending is None and not frames and not wall


def test_external_receipts_bind_role_session_and_bytes(records, monkeypatch):
    def reference(data):
        assert data == b"synthetic"
        return {"waves": {LABEL: REF}}

    monkeypatch.setattr(guard.wire.routes, "_reference", reference)
    pairs = [(bias.encode(rec), raw) for _, rec, raw in records]
    pins = [bias.seal(SCOPE, LABEL, i, *p) for i, p in enumerate(pairs)]

    def replay(pairs, pins):
        return bias.replay(SCOPE, LABEL, b"synthetic", INPUTS, pairs, pins)

    assert replay(pairs, pins) == compare(records)
    for broken in (
        pairs[:-1],
        pairs[::-1],
        [(pairs[0][0] + b" ", b""), *pairs[1:]],
        [pairs[0], (pairs[1][0], pairs[1][1][:-1]), *pairs[2:]],
    ):
        with pytest.raises(ValueError):
            replay(broken, pins)
    with pytest.raises(ValueError, match="inventory"):
        replay(pairs, [pins[0]] * 6)
