"""Exercise the extra J=8 numerical and graph proof on the existing journal path."""
from __future__ import annotations

import copy
import struct
from uuid import UUID

import numpy as np
import pytest

from ironmule._experience_store import sha
from ironmule.experience import Memory
from lab.portable_gpu import layout_check, layout_lab, layout_oracle, short_oracle


def test_short_fixtures_cover_every_scattered_slot_and_last_column():
    tables = short_oracle.cases()
    expected = short_oracle.expected(tables)
    assert expected.shape == (3, 496, 512)
    assert np.isfinite(expected).all()
    assert len({np.count_nonzero(t[:, 2] - t[:, 1]) for t in tables}) == len(tables)
    assert {0, 1, 8} <= set((tables[:, :, 2] - tables[:, :, 1]).ravel())
    for table in tables:
        assert table[-1][0] == 255 and table[-1][1] < table[-1][2] == 496
    malformed = tables.copy()
    malformed[0, -1, 2] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        short_oracle.expected(malformed)
    assert short_oracle.inputs(layout_lab._service_workers())["fixture_sha256"] == sha(tables.tobytes())


def _blobs(reference, slots):
    host = reference.astype("<f4")
    output = np.empty_like(host)
    for i in range(len(host)):
        output[i, (37 * np.arange(slots) + 97*i) % slots] = host[i]
    return {"host.f32": host.tobytes(), "device.f32": output.tobytes()}


def _reading(bits, blobs, *, short):
    columns = short_oracle.COLUMNS if short else 405
    shared = short_oracle.SHARED if short else 42048
    width = 1 << (bits[-1] - 2)
    grid = [((columns + width - 1) // width) * width * 8, 1] + [1, 32, 8, 1, shared]
    stock = [columns, 8, 1, 32, 8, 1, shared]
    digests = {name: sha(blob) for name, blob in blobs.items()}
    counter = "short_counts" if short else "layout_counts"
    launches = 1 + 8 + layout_oracle.REPEATS
    periods = []
    for order in layout_oracle.ORDERS:
        arms = []
        for name in order:
            rows = [{"launch": list(grid if name == "B" else stock), "us": [9.5]*layout_oracle.REPEATS}
                    for _ in range(3)]
            arm = {"name": name, "outputs": digests, "timings": rows}
            if name == "B":
                arm[counter] = [[n, n+1, n+1, n+9, n+launches] for n in range(0, 3*launches, launches)]
            arms.append(arm)
        periods.append(arms)
    return {"build": {"nvcc": "12.8.93", "binaries": {"stock": "a"*64, "candidate": "b"*64}}, "periods": periods}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    memory = Memory(tmp_path / "experience")
    hardware = {"cc": "8.6", "device_sha256": "d"*64, "driver": "fixture", "gpu": "fixture", "vram_mib": 24000}
    base = {"hardware": hardware}
    parent = memory.append("cuda.test.parent", base, {})
    routes = {"train": [], "holdout": []}
    candidate = b"dual layout"
    layout = {"bits": [0, 1, 2], "short_bits": [0, 1, 4], "sha256": sha(candidate), "parent": parent,
              "routing": "c"*64}
    calls = []
    reference = np.zeros((3, layout_oracle.SLOTS, 512), dtype=np.float64)
    short_reference = short_oracle.expected(short_oracle.cases())
    stock = b"stock header"
    regular_blobs = _blobs(reference, layout_oracle.SLOTS)
    short_blobs = _blobs(short_reference, short_oracle.SLOTS)

    def generate(source, bits, *, short_bits):
        assert (source, bits, short_bits) == (stock, (0, 1, 2), (0, 1, 4))
        return candidate

    def regular(work, tables, headers, header, workers, device, bits, *, instrumented):
        assert header == candidate and device and instrumented
        calls.append("regular")
        return {**_reading(bits, regular_blobs, short=False), "hardware": hardware}, regular_blobs

    def short(work, headers, header, workers, device, bits):
        assert header == candidate and device == hardware and bits == (0, 1, 4)
        calls.append("short")
        return _reading(bits, short_blobs, short=True), short_blobs

    monkeypatch.setattr(layout_check.layout_policy, "select", lambda *a, **k: layout)
    monkeypatch.setattr(layout_check.layout_codegen, "generate", generate)
    monkeypatch.setattr(layout_lab, "_headers", lambda *_: {layout_lab.TARGET: stock})
    monkeypatch.setattr(layout_lab, "_experiment", regular)
    monkeypatch.setattr(layout_oracle, "cases", lambda *_: ([], np.empty((0,), dtype="<i4")))
    monkeypatch.setattr(layout_oracle, "expected", lambda *_: reference)
    monkeypatch.setattr(short_oracle, "expected", lambda *_: short_reference)
    monkeypatch.setattr(short_oracle, "experiment", short)
    args = memory, tmp_path, base, parent, routes
    publish = layout_check.prepare(*args)
    assert not list(memory.entries(kind=layout_check.KIND, scope=base))
    receipt = publish()
    assert layout_check.require(*args) == receipt
    assert calls == ["regular", "short"]
    archive = {"scope": {"hardware": hardware, "strategy": {"layout": layout}}, "screen": {"routes": routes},
               "layout_test": receipt}
    return memory, base, archive


def test_dual_receipt_keeps_original_artifact_names_and_checks_both_oracles(isolated):
    memory, base, archive = isolated
    layout_check.check_receipt(archive)
    layout_check.verify(memory, base, archive)
    check = archive["layout_test"]
    assert check["summary"]["layout_launches_per_candidate"] == check["summary"]["short"]["short_launches_per_candidate"]
    assert check["summary"]["short"]["device_values_per_arm"] == 761856
    assert set(check["outputs"]) == {"host.f32", "device.f32"}
    assert all(len(memory.read_artifact(check["event"], name)) == (3*2384*512*4 + short_oracle.FRAME)
               for name in check["outputs"])


@pytest.mark.parametrize("problem", ["missing", "grid", "order", "capture", "reset", "digest", "compiler", "worker"])
def test_dual_receipt_rejects_short_tampering(isolated, problem):
    _, _, archive = isolated
    check = archive["layout_test"]
    short = check["measurements"]["short"]
    candidate = short["periods"][0][1]
    if problem == "missing":
        del check["measurements"]["short"]
    elif problem == "grid":
        candidate["timings"][0]["launch"][:2] = [318, 8]
    elif problem == "order":
        short["periods"].reverse()
    elif problem == "capture":
        candidate["short_counts"][0][2] += 1
    elif problem == "reset":
        candidate["short_counts"][0][0] = 50
    elif problem == "digest":
        candidate["outputs"] = dict(candidate["outputs"], **{"device.f32": "f"*64})
    elif problem == "compiler":
        short["build"]["nvcc"] = "12.9.93"
    else:
        check["inputs"]["short"]["candidate_worker_sha256"] = "f"*64
    with pytest.raises(ValueError):
        layout_check.check_receipt(archive)


@pytest.mark.parametrize("arm", ["host.f32", "device.f32"])
def test_journal_regrades_short_values_even_if_all_output_digests_are_replaced(isolated, arm):
    memory, base, archive = isolated
    check = archive["layout_test"]
    blobs = {name: memory.read_artifact(check["event"], name) for name in check["outputs"]}
    blobs[arm] = blobs[arm][:-4] + struct.pack("<f", float("nan"))
    outputs = {name: sha(blob) for name, blob in blobs.items()}
    measurements = copy.deepcopy(check["measurements"])
    for result in (measurements, measurements["short"]):
        for period in result["periods"]:
            for row in period:
                row["outputs"] = outputs
    payload = {"inputs": check["inputs"], "measurements": measurements}
    event = memory.append(layout_check.KIND, base, payload, artifacts=blobs,
                          dependencies=[check["inputs"]["layout"]["parent"]])
    archive["layout_test"] = dict(check, **payload, outputs=outputs, event=event)
    layout_check.check_receipt(archive)
    with pytest.raises(ValueError, match="short MMQ (packed arithmetic|device value)"):
        layout_check.verify(memory, base, archive)


def test_native_short_frame_rejects_wrong_device_or_trailing_bytes():
    uuid = UUID(int=1)
    hardware = {"device_sha256": sha(f"GPU-{uuid}".encode())}
    row_size = 2*short_oracle.SLOTS*short_oracle.ROWS*4 + (7 + layout_oracle.REPEATS)*4
    raw = uuid.bytes + bytes(3*row_size)
    timings, blobs = short_oracle._parse(raw, hardware)
    assert len(timings) == 3 and all(len(blob) == short_oracle.FRAME for blob in blobs.values())
    for invalid, match in ((bytes(16) + raw[16:], "different short MMQ device"),
                           (raw[:-1], "truncated native result"), (raw + b"\x00", "unexpected short MMQ")):
        with pytest.raises(ValueError, match=match):
            short_oracle._parse(invalid, hardware)
