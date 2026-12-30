"""The CPU witness must bind every input, arm, pre-GLU bit and source."""

from dataclasses import replace
from struct import pack

import numpy as np
import pytest

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import sha
from lab.portable_gpu import dream_sparse599_cuda as cu
from lab.portable_gpu import dream_sparse600_host as host
from lab.portable_gpu import dream_sparse600_reference as oracle


def test_each_translation_uses_the_same_integer_and_floating_statements():
    data, plans = host.source()
    assert len(plans) == 8 and data.count(b"static void replay599_") == 8
    for p in warp.programs():
        code = cu.functions(p)
        inner = cu.lower.core(p)
        standalone = host.observe(p)
        assert inner in standalone and inner in code
        assert data.count(standalone.encode()) == 1
        assert plans[p.key] == {
            "source": sha(code.encode()),
            "host": sha(standalone.encode()),
            "shared": sha(inner.encode()),
        }
        assert code.count("__syncthreads();") == 2 and code.count("wait_group 0;") == 1
        assert standalone.count("consume(") == 9 * p.planes
        with pytest.raises(ValueError):
            cu.header(b"incomplete", p)


def test_packed_numerical_references_catch_reordered_columns_rounding_and_arm_loss():
    cases, answers, raw, doc = oracle.diagnostic()
    assert (len(cases), sum(c.width for c in cases)) == (12, 18)
    baseline = doc["forecast"]
    assert doc["synthetic"] and not any(doc[k] for k in ("service", "device", "grant"))
    assert sum(doc["split"]) > 0 and baseline["words"] == 147456
    # The first synthetic Q8 column is all -128, then all +127.
    # Every even and odd nibble in the first plane is 15. Evaluate
    # independent sequential binary32 additions with no per-block rounding change.
    for index, signed in enumerate((-128, 127)):
        gate = np.float32(0)
        up = np.float32(0)
        for k in range(64):
            gate = np.float32(gate + np.float32(63 * 15 * 32 * signed)) - np.float32(63)
            up = np.float32(
                up + np.float32((k % 2) * 63 * 15 * 32 * signed)
            ) - np.float32(63)
        a = np.frombuffer(answers[1], "<f4").reshape((2, 2, 512))[index]
        assert np.all(a[0] == gate) and np.all(a[1] == up)
    expected = b"".join(answer * 8 for answer in answers)
    assert oracle.verify(cases, answers, raw, baseline, expected) == 147456
    previous = pack("<4sI", b"PG93", len(cases)) + raw[12:]
    assert oracle.reframe(cases, previous) == raw
    with pytest.raises(ValueError):
        oracle.reframe(cases, previous + b"\0")
    for item in (expected[:-1], expected + b"\0", expected[::-1]):
        with pytest.raises(ValueError):
            oracle.verify(cases, answers, raw, baseline, item)
    for begin in (0, 1, 7, 8, 19, 84, 95):
        _, lo, end = baseline["offsets"][begin]
        for j in (lo, lo + 2048, end - 1):
            broken = expected[:j] + bytes([expected[j] ^ 1]) + expected[j + 1 :]
            with pytest.raises(ValueError):
                oracle.verify(cases, answers, raw, baseline, broken)
    for change in (
        {"mask": 127},
        {"count": 12.0},
        {"input": "0" * 64},
        {"offsets": baseline["offsets"][::-1]},
    ):
        with pytest.raises(ValueError):
            oracle.verify(cases, answers, raw, baseline | change, expected)
    swapped = cases[:1] + (replace(cases[1], labels=cases[1].labels[::-1]),) + cases[2:]
    with pytest.raises(ValueError):
        oracle.plan(swapped, answers, raw)
    for bad in (True, 0, 2.0, -1, 256):
        with pytest.raises(ValueError):
            oracle.order(bad)
