"""Simulated J16 timing and archive tests. No CUDA execution or performance evidence."""
import os
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import profile_pair_panel as trial

SPEC = {"arms": {arm: {"binary": arm} for arm in trial.ARMS}}
UID = uuid.UUID(int=22)
CARD = {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "cpu": "test", "driver": "test",
        "vram_mib": 49140, "device_sha256": sha(("GPU-" + str(UID)).encode())}


def _rows():
    rows = []
    for i, (block, _, arm, key) in enumerate(trial._schedule()):
        base = {"A": 10, "AA": 9, "B": 8}[arm] + i / 100
        rows.append({"block": block, "mode": trial.MODE, "arm": arm, "binary": key, "output": "test",
                     "timings": [{"launch": list(trial.GRID), "us": [base + offset] * 41}
                                 for offset in range(3)]})
    return rows


@pytest.mark.parametrize("defect", [
    "short", "extra", "mode", "binary", "digest", "replay", "order", "block", "shape", "tile", "count", "time",
])
def test_bad_proof_never_enters_a_score(defect):
    rows = _rows()
    last = rows[-1]
    if defect == "short":
        rows.pop()
    elif defect == "extra":
        rows.append(last)
    elif defect == "mode":
        last["mode"] = "fixed-k"
    elif defect == "binary":
        last["binary"] = trial.MODE
    elif defect == "digest":
        last["output"] = "other"
    elif defect == "replay":
        last["timings"] = rows[2]["timings"]
    elif defect == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif defect == "block":
        rows[0]["block"] = False
    elif defect == "shape":
        last["timings"][2]["launch"][-1] = 40992
    elif defect == "tile":
        last["timings"][0]["launch"][0] = 405.0
    elif defect == "count":
        last["timings"][1]["us"].pop()
    else:
        last["timings"][2]["us"][40] = float("nan")
    with pytest.raises(ValueError):
        trial.score(298, rows, SPEC, "test")


def test_the_faster_of_both_controls_must_lose_every_cell():
    rows = _rows()
    assert [r["arm"] for r in rows] == ["A", "B", "AA", "B", "A", "AA"] * 3
    summary = trial.rank({298: trial.score(298, rows, SPEC, "test")})
    assert summary["isolated_pick"] == "fixed-pair"
    assert summary["summary"][trial.MODE]["wins"] == trial.CELLS == 18
    assert summary["serving_authorized"] is summary["g2"] is False
    rows[-3]["timings"][2]["us"] = list(rows[-1]["timings"][2]["us"])
    result = trial.rank({298: trial.score(298, rows, SPEC, "test")})
    assert result["isolated_pick"] is None
    assert result["summary"][trial.MODE]["wins"] == 17
    assert result["summary"][trial.MODE]["ties"] == 1


def test_frame_uuid_geometry_scalar_and_length_must_match(monkeypatch):
    # Tiny payloads isolate the framing checks. The integration test uses complete arrays.
    monkeypatch.setattr(trial, "SIZE", 4)
    shape = struct.pack("<7I41f", *trial.GRID, *([2.5] * 41))
    frame = UID.bytes + (b"host" + shape + b"test") * 3
    card, oracle = CARD["device_sha256"], sha(b"host" * 3)
    times, host, values = trial.parse(frame, card, oracle)
    assert len(times) == 3 and host == b"host" * 3 and values == b"test" * 3
    for bad in (frame[:-1], frame + b"x", bytes(16) + frame[16:], frame.replace(b"host", b"fail"),
                frame[:20] + struct.pack("<I", 406) + frame[24:]):
        with pytest.raises(ValueError):
            trial.parse(bad, card, oracle)


def test_standalone_worker_checks_inputs_before_hardware(tmp_path):
    # Simulate the minimal wire payload without site packages or the checkout.
    for name in ("profile_pair_panel.py", "profile_panel_worker.py"):
        shutil.copyfile(Path(trial.__file__).with_name(name), tmp_path / name)
    (tmp_path / "panel.json").write_bytes(b"bad")
    result = subprocess.run([sys.executable, "-B", "-S", "profile_pair_panel.py", "0" * 64],
                            cwd=tmp_path, env={}, capture_output=True, timeout=10, check=False)
    assert result.returncode and b"changed input" in result.stderr
    assert not (tmp_path / "panel.zip").exists()


@pytest.mark.parametrize("wrong_scatter", [False, True])
def test_regrade_all_floats_even_when_the_arms_agree(tmp_path, monkeypatch, wrong_scatter):
    location = os.getenv("IRONMULE_TEST_PAIR_PANEL")
    if not location:
        pytest.skip("requires the offline J16 fixture bundle")
    base = Path(location)
    for name in ("panel.json", "stock", "fixed-pair", "298.bin"):
        shutil.copyfile(base / name, tmp_path / name)
    pin = sha((base / "panel.json").read_bytes())
    host = (base / "298.host").read_bytes()
    scalar = np.frombuffer(host, "<f4").reshape(3, 2384, 512)
    scattered = np.empty_like(scalar)
    for i in range(3):
        scattered[i, (37 * np.arange(2384) + 97 * i) % 2384] = scalar[i]
    calls = []

    def synthetic(argv, **options):
        name = argv[0].name
        assert options["input"] == (base / "298.bin").read_bytes()
        assert name in trial.ARMS and argv[1] == "--device"
        calls.append(name)
        data = bytearray(UID.bytes)
        for i in range(3):
            time = (12 if name == trial.MODE else 10) + len(calls) * .001 + i * .0001
            data += scalar[i].tobytes() + struct.pack("<7I41f", *trial.GRID, *([time] * 41))
            data += (scalar[i] if wrong_scatter else scattered[i]).tobytes()
        return SimpleNamespace(stdout=bytes(data))

    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as mocks:
        mocks.setattr(trial.frames, "hardware", lambda: CARD)
        mocks.setattr(trial.subprocess, "run", synthetic)
        trial.run(pin)
    assert calls == ["stock", trial.MODE, "stock", trial.MODE, "stock", "stock"] * 3
    assert (tmp_path / "298.host").read_bytes() == host
    archive = tmp_path / "panel.zip"
    digest = sha(archive.read_bytes())
    if wrong_scatter:
        with pytest.raises(ValueError, match="incorrect GPU result or destination"):
            trial.verify(archive, digest, tmp_path, spec_digest=pin)
    else:
        proof = trial.verify(archive, digest, tmp_path, spec_digest=pin)
        assert proof["summary"][trial.MODE]["losses"] == 18 and proof["isolated_pick"] is None
        assert proof["hardware"] == CARD and proof["receipt"] == digest
        with pytest.raises(ValueError, match="unbound"):
            trial.verify(archive, "0" * 64, tmp_path, spec_digest=pin)
