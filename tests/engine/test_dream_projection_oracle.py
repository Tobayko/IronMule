"""Audit host oracle coverage and detect a common-mode error before timing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from lab.portable_gpu import dream_projection_oracle as oracle

d = oracle.d


def test_new_reference_consumes_every_independent_projection_without_changing_the_abi():
    path = Path(oracle.__file__).parent / "results/q4k-host-projection-20261230.json"
    assert d.digest(path.read_bytes()) == oracle.EVIDENCE
    proof = json.loads(path.read_bytes())
    assert tuple(proof["panels"]) == oracle.PANELS
    assert proof["values_per_policy"] * 4 == oracle.SIZE == 42_926_080
    cursor = 0
    calls = 0
    for i, n in enumerate(d.LENGTHS):
        count = 0
        for offset, slots in oracle.chunks(i):
            assert slots in (8, 16) and offset == cursor
            assert offset % 256 == 0
            count += slots
            cursor += 4096 * slots
            calls += 1
        assert count == n * 8
    assert cursor == oracle.SIZE and calls == oracle.CALLS == 658
    assert 349_985_280 + oracle.EXTRA == 392_985_088 < oracle.driver.MAX_ALLOC
    assert calls + oracle.plan.LAUNCHES == 43_026
    for i in (-1, 16, True):
        with pytest.raises(ValueError):
            list(oracle.chunks(i))


def test_a_shared_error_outside_the_old_partial_witness_is_detected():
    i = 8
    values = struct.pack("<4f", 0.0, -1.0, 0.25, 2.0) * (d.LENGTHS[i] * 8 * 128)
    changed = values[:-4] + struct.pack("<I", 0x40000001)
    assert oracle.source.witness(changed, (0, 1)) == oracle.source.witness(
        values, (0, 1)
    )

    class Simulated:
        def run(self, fn, dst, size, *, timed):
            assert (fn, dst, size, timed) == (1, 2, len(values), False)
            return 0, values

        def validate(self, full):
            assert not full

    calls = [(1, 2, len(values))]
    good = oracle.independent(Simulated(), calls, i, values, {})
    assert good == [i, oracle.PANELS[i], 1, d.digest(values)]
    item = {}
    with pytest.raises(ValueError, match="bit mismatch"):
        oracle.independent(Simulated(), calls, i, changed, item)
    assert item["fault"]["words"] == 1
    assert item["fault"]["first"] == len(values) // 4 - 1
    for bad in ([], 2 * calls, [(1, 2, len(values) - 1)]):
        with pytest.raises(ValueError):
            oracle.independent(Simulated(), bad, i, values, {})


def test_parent_binds_census_counts_output_order_and_warm_hashes():
    doc = {
        "schema": oracle.SCHEMA,
        "projections": oracle.FULL,
        "host_proof": oracle.EVIDENCE,
        "panels": [],
        "projection": [],
    }
    for i, (n, digest) in enumerate(zip(d.LENGTHS, oracle.PANELS, strict=True)):
        value = d.digest(str(i).encode())
        doc["panels"].append({"warm": [["routed", value]]})
        doc["projection"].append([i, digest, (n + 1) // 2, value])
    oracle.confirm(doc)
    for field in ("host_proof", "projections", "schema"):
        with pytest.raises(ValueError):
            oracle.confirm({**doc, field: "ab" * 32})
    for field, value in enumerate((True, "not an input", 0, "ba" * 32)):
        bad = json.loads(json.dumps(doc))
        bad["projection"][1][field] = value
        with pytest.raises(ValueError):
            oracle.confirm(bad)


def test_rehearsal_binds_all_modules_and_rejects_before_timing():
    root = Path(oracle.__file__).parent
    data = (root / "results/q4k-full-oracle-20261230.json").read_bytes()
    assert (
        d.digest(data)
        == "946b851fa7563ca478e2890a53ee2445f8986d01925e1951f29762c77e438c77"
    )
    doc = json.loads(data)
    assert doc["manifest"] == oracle.plan.MANIFEST
    assert doc["proof"] == oracle.EVIDENCE
    assert doc["projection_digest"] == oracle.FULL
    assert doc["oracle_calls"] == oracle.CALLS
    assert doc["projection_pairs"] == oracle.SIZE // 8
    for name, digest in doc["sources"].items():
        assert name.startswith("dream_") and Path(name).name == name
        assert d.digest((root / name).read_bytes()) == digest
    attempts = doc["attempts"]
    assert [r["case"] for r in attempts] == ["none", "shared", "sentinel", "rounding"]
    assert len({r["receipt"] for r in attempts}) == len(attempts)
    results = [r["validation"] for r in attempts]
    for row in [doc, *results]:
        assert row["simulation_only"] is True
        assert all(row[k] is False for k in ("gpu", "accepted", "service", "g2"))
    clean = results[0]
    assert clean["interfaces"] == 770
    assert clean["calls"] == oracle.plan.LAUNCHES + oracle.CALLS
    assert clean["windows"] == oracle.plan.WINDOWS
    assert clean["corruptions"] == 31
    assert [r["calls"] for r in results[1:]] == [34, 0, 0]
    assert all(r["timed"] == 0 for r in results[1:])
