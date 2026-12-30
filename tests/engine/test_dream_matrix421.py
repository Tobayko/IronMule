"""Faults in the offline replay must never become device evidence."""

import zlib
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_matrix420 as cross
from lab.portable_gpu import dream_matrix420_receipts as validation
from lab.portable_gpu import dream_matrix421_addresses as trace


@pytest.fixture
def alu(monkeypatch):
    # Limit the unit test to integer dataflow. Semantic faults in complete
    # instruction images are checked separately in the archived replay.
    monkeypatch.setattr(trace.memory, "shared_writes", lambda *_: {})
    return trace.Replay(SimpleNamespace(code=[]), {"y": False})


def test_pointer_carry_overflow_and_unknown_payload(alu):
    mask = alu.active
    lo = "c[0x0][0x160]"
    hi = "c[0x0][0x164]"
    alu.operation("IADD3", ["R6", "P3", lo, "0x1f0", "RZ"], mask)
    alu.operation("IADD3.X", ["R7", hi, "RZ", "RZ", "P3", "!PT"], mask)
    assert np.array_equal(alu.address("[R6.64+0x10]", mask), alu.roots[0] + 512)
    alu.operation("IMAD.WIDE.U32", ["R8", "SR_TID.X", "0x90", "R6"], mask)
    assert np.array_equal(
        alu.address("[R8.64]", mask), alu.roots[0] + 496 + 144 * (alu.lane % 32)
    )
    alu.put("R7", alu.empty, alu.lane % 2 == 0)
    alu.operation("IADD3", ["R7", "R7", "0x1", "RZ"], mask)
    with pytest.raises(ValueError, match="invalid global pointer"):
        alu.address("[R6.64]", mask)
    assert np.all(alu.address("[R6.64]", alu.lane % 2 == 1)[alu.lane % 2 == 1] >= 0)
    with pytest.raises(ValueError, match="invalid|unknown"):
        alu.guard("@!P6")
    with pytest.raises(ValueError, match="unverified"):
        alu.operation("STG", ["R4", "R5"], mask)


def test_unknown_cannot_be_cancelled_by_a_selector(alu):
    mask = alu.active
    alu.operation("SEL", ["R4", "RZ", "RZ", "P4"], mask)
    assert np.all(alu.word("R4") == trace.UNKNOWN)
    alu.operation(
        "LOP3.LUT", ["P1", "RZ", "SR_TID.X", "0x10", "RZ", "0xc0", "!PT"], mask
    )
    assert np.array_equal(alu.guard("@P1"), alu.lane % 32 >= 16)
    alu.operation("SEL", ["R4", "0xff", "RZ", "!P1"], mask)
    assert np.array_equal(alu.word("R4"), np.where(alu.lane % 32 < 16, 255, 0))
    with pytest.raises(ValueError, match="truth"):
        alu.operation("LOP3.LUT", ["R2", "RZ", "RZ", "RZ", "0x0", "!PT"], mask)


def test_descriptors_include_partial_empty_end_and_internal_tiles():
    cases = trace.cases()
    assert {(n, w) for n, w, *_ in cases} == set(product((8, 440, 488), range(9)))
    for n, w, left, x, y, e in cases:
        assert (
            0 <= left <= n - w and 0 <= x < n // 8 + 256 and 0 <= y < 8 and 0 <= e < 256
        )
    assert {r[4] for r in cases} == set(range(8))
    assert {0, 255} <= {r[5] for r in cases}


def test_launch_constraint_must_survive_compilation_once():
    block = b"\n.maxntid 256, 1, 1\n.minnctapersm 3\n"
    cross.launch(block, 3)
    for other in (
        block * 2,
        block + b".maxnreg 64",
        block + b".reqntid 256",
        block[:-3],
        block.replace(b"256", b"128"),
        block.replace(b" 3", b" 1"),
    ):
        with pytest.raises(ValueError):
            cross.launch(other, 3)


def test_undecidable_and_spilling_are_not_successes():
    parent = dict.fromkeys(cross.planner.METRICS, 9)
    target = {
        "prediction": {"extra_bank_rounds": 0, "max_registers": 80, "max_sites": 101}
    }
    observation = parent | {
        "registers": 80,
        "loop_sites": 100,
        "extra_bank_rounds": 0,
        "rejection": ["local_memory"],
    }
    row = cross.prediction(target, observation, parent)
    assert all(row["meets_prediction"].values()) and not row["static_only_consistent"]
    observation.update(extra_bank_rounds=None, rejection=[])
    row = cross.prediction(target, observation, parent)
    assert row["meets_prediction"]["extra_bank_rounds"] is None
    assert row["ttft_change_ns"] is None and not row["static_only_consistent"]


def test_transcript_rejects_replayed_process_duplicate_fields_and_detached_stdout():
    fields = {"child-pid": 50} | {
        k + "-namespace": j + 100 for j, k in enumerate(validation.oracle.evidence.NS)
    }
    monitor = encode(fields) + b'\n{"exit-code":0}\n'
    cmd = ["/usr/bin/test"]
    record = {
        "tag": "a",
        "monitor": sha(monitor),
        "stderr": sha(b""),
        "status": 0,
        "children": [],
        "elapsed_ns": 9,
        "argv": sha(encode(cmd)),
        "stdout": sha(b"ok"),
    }

    def load(a):
        return validation.Processes(
            {"monitors420.json": encode({"a": a.decode(), "b": a.decode()}) + b"\n"}
        )

    trial = load(monitor)
    assert trial.accept(record, "a", cmd, sha(b"ok")) == 9
    for changes, argv, out in (({}, cmd, b"ok"), ({"tag": "b"}, cmd, b"ok")):
        with pytest.raises(ValueError):
            trial.accept(record | changes, changes.get("tag", "a"), argv, sha(out))
    for command, output in ((cmd, b"other"), (cmd + ["more"], b"ok")):
        with pytest.raises(ValueError):
            load(monitor).accept(record, "a", command, sha(output))
    broken = monitor.replace(b"{", b'{"child-pid":50,', 1)
    with pytest.raises(ValueError):
        load(broken).accept(record | {"monitor": sha(broken)}, "a", cmd, sha(b"ok"))
    with pytest.raises(ValueError):
        trial.finish()


def test_compressed_headers_and_listing_are_bounded_and_single_member():
    for reader, limit in (
        (cross.review.plain, 256 << 10),
        (validation._bound, 1 << 20),
    ):
        blob = zlib.compress(b"X" * limit)
        assert len(reader(blob)) == limit
        for broken in (blob[:-2], blob + blob, zlib.compress(b"x" * (limit + 1))):
            with pytest.raises(ValueError):
                reader(broken)
