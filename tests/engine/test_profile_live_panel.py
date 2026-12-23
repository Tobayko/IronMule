"""Synthetic graph witness checks. The production worker is never executed."""

from __future__ import annotations

import struct
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from ironmule._experience_store import sha
from lab.portable_gpu import profile_live_build as build
from lab.portable_gpu import profile_live_panel as p
from lab.portable_gpu import profile_live_review as r

UID = uuid.UUID(int=42)
DEVICE = sha(("GPU-" + str(UID)).encode())
STUDY = sha(b"synthetic version test")
SESSION = sha(b"synthetic receipt")
SPEC = {
    "fixtures": {"1": {"input": sha(b"fixture")}},
    "arms": {k: {"binary": sha(k.encode())} for k in ("stock", "live-y")},
}
SIZE = 8 * 512 * 4


def native(index):
    """Emit the fixed C++ byte layout independently of the Python parser."""
    step = list(p.schedule())[index]
    nonce = p._nonce(SESSION, 1, step, SPEC)
    candidate = step[-1] == "live-y"
    raw = bytearray(UID.bytes)
    for case in range(3):
        value = 10 if candidate else 20
        if index == 17 and case == 2:
            value = 9
        raw += b"H" * SIZE
        raw += struct.pack(
            "<7I41f", 257, 8, 1, 32, 8, 1, 40992, case + 3 * index + 1, *([value] * 40)
        )
        raw += b"D" * SIZE
        raw += struct.pack(
            "<6I",
            0x4A385731,
            0x4C495645 if candidate else 0x53544F43,
            case,
            2 if candidate else 0,
            8,
            41,
        )
        raw += nonce
    return bytes(raw), nonce


def parse(raw, key, nonce):
    return p._parse(raw, 1, DEVICE, sha(b"H" * (3 * SIZE)), key, nonce)


@pytest.mark.parametrize("index", [0, 1])
def test_native_witness_every_field_required_for_both_roles(index):
    raw, nonce = native(index)
    key = p.ARMS[index]
    timings, body = parse(raw, key, nonce)
    assert len(timings) == 3 and body == b"D" * (SIZE * 3)
    with pytest.raises(ValueError, match="graph witness"):
        parse(raw, p.ARMS[1 - index], nonce)
    for case in range(3):
        for offset in (0, 4, 8, 12, 16, 20, 24, 55):
            pos = 16 + (case + 1) * (2 * SIZE + 192) + case * 56 + offset
            changed = bytearray(raw)
            changed[pos] ^= 1
            with pytest.raises(ValueError, match="graph witness"):
                parse(bytes(changed), key, nonce)
    with pytest.raises(ValueError, match="identity"):
        parse(bytes(16) + raw[16:], key, nonce)
    with pytest.raises(ValueError, match="incomplete"):
        parse(raw[:-1], key, nonce)
    with pytest.raises(ValueError, match="graph witness"):
        parse(raw, key, bytes(32))


def test_the_last_second_control_alone_vetoes_the_candidate():
    records = []
    steps = list(p.schedule())
    assert len(steps) == 18
    assert len({p._nonce(SESSION, 1, step, SPEC) for step in steps}) == 18
    for i, step in enumerate(steps):
        raw, nonce = native(i)
        key = step[-1]
        timing, output = parse(raw, key, nonce)
        clock = b"".join(p.common._timing(t) for t in timing)
        records.append(
            p._entry(step, SPEC["arms"][key]["binary"], clock, raw[16:], nonce)
        )

    def grade(rows, session=SESSION):
        return p._grade(1, rows, SPEC, b"H" * (SIZE * 3), output, set(), session)

    cells = grade(records)
    assert len(cells) == 18 and all(cell["gain"] > 0 for cell in cells[:-1])
    assert cells[-1]["B"] < cells[-1]["A"] and cells[-1]["B"] > cells[-1]["AA"]
    veto = p.summary([{"gain": 0.1}] * 180 + cells)
    assert veto["isolated_pick"] is None and veto["losses"] == 1
    assert veto["serving_authorized"] is veto["g2"] is False
    with pytest.raises(ValueError, match="incomplete"):
        grade(records[:-1])
    with pytest.raises(ValueError, match="changed witness"):
        grade(records, sha(b"other session"))
    rows = records.copy()
    rows[-1], rows[-2] = rows[-2], rows[-1]
    with pytest.raises(ValueError, match="changed witness"):
        grade(rows)
    records[-1]["witnesses"][2] = records[-3]["witnesses"][2]
    with pytest.raises(ValueError, match="changed witness"):
        grade(records)


def test_all_wins_only_nominate_live_y_and_old_build_isolation():
    cells = [{"gain": 1e-10} for _ in range(198)]
    result = p.summary(cells)
    assert result["isolated_pick"] == "live-y"
    assert result["serving_authorized"] is result["g2"] is False
    assert p.common._summary(cells)["isolated_pick"] == "bounded-y"
    cells[-1]["gain"] = 0
    assert p.summary(cells)["isolated_pick"] is None
    with pytest.raises(ValueError, match="incomplete"):
        p.summary(cells[1:])
    assert sha(Path(p.common.__file__).read_bytes()) == p.COMMON
    assert sha(Path(build.__file__).read_bytes()) == p.GENERATOR
    with pytest.raises(ValueError, match="arm"):
        build.program("bounded-y")


def test_study_binding_survives_reused_random_challenge():
    fixed = "a" * 64
    step = next(p.schedule())

    def nonce(study, device):
        head = p._header(r.PIN, study, fixed, {"device_sha256": device})
        return p._nonce(sha(p.encode(head)), 1, step, SPEC)

    assert (
        len(
            {
                nonce(STUDY, DEVICE),
                nonce(sha(b"another study"), DEVICE),
                nonce(STUDY, sha(b"another gpu")),
            }
        )
        == 3
    )


def test_supervisor_does_not_fork_or_share_a_device_record(tmp_path, monkeypatch):
    def bound(path, pin, study, challenge, device):
        assert (path, pin, study, device) == (tmp_path, r.PIN, STUDY, DEVICE)
        assert len(challenge) == 64

    monkeypatch.setattr(p, "bound", bound)
    review = r.Review(tmp_path, study=STUDY, device=DEVICE)
    begin, pins = review.begin(tmp_path)
    assert pins[:2] == (r.PIN, STUDY)
    with pytest.raises(FileExistsError):
        review.begin(tmp_path)
    with pytest.raises(ValueError, match="overlapping"):
        review.capture(begin, pins[2])
    other = r.Review(tmp_path, study=STUDY, device=sha(b"new hardware"))
    with pytest.raises(ValueError, match="provenance"):
        other.capture(begin, sha(b"result"))

    def capture(i):
        try:
            return review.capture(begin, sha(bytes([i])))
        except ValueError as ex:
            assert "stale" in str(ex)
            return None

    with ThreadPoolExecutor(2) as pool:
        ids = [k for k in pool.map(capture, (1, 2)) if k]
    assert len(ids) == 1
    assert [row["id"] for row in review.memory.entries()] == [begin, ids[0]]
    with pytest.raises(ValueError, match="stale"):
        review.replay(ids[0], tmp_path, tmp_path)
