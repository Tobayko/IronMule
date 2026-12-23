"""Synthetic framing failures only. Never invoke CUDA or qualify service."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from lab.portable_gpu import profile_y_panel as y


def _mock_row(n):
    """Build the frame from the C++ layout without using the worker encoder."""
    size = 8 * n * 512 * 4
    host = b"H" * (3 * size)
    output = b"D" * (3 * size)
    spec = {"arms": {"stock": {"binary": "0" * 64}, "bounded-y": {"binary": "1" * 64}}}
    records = []
    for block in range(3):
        for order in (["A", "B", "AA"], ["B", "A", "AA"]):
            for arm in order:
                raw = b""
                clock = b""
                for case in range(3):
                    # Only the last case in the last block loses, to AA alone.
                    med = {"A": 20, "B": 10, "AA": 12}[arm]
                    if block == 2 and order[0] == "B" and arm == "B" and case == 2:
                        med = 13
                    arr = [0.1 + (len(records) * 3 + case) / 100] + [med] * 40
                    timing = struct.pack("<7I41f", 256 + n, 8, 1, 32, 8, 1, 40992, *arr)
                    clock += timing
                    raw += b"H" * size + timing + b"D" * size
                binary = ("1" if arm == "B" else "0") * 64
                prefix = json.dumps(
                    ["s" * 64, block, order, arm, binary], separators=(",", ":")
                ).encode()
                records.append(
                    {
                        "block": block,
                        "order": order.copy(),
                        "arm": arm,
                        "binary": ("1" if arm == "B" else "0") * 64,
                        "clocks": clock.hex(),
                        "frame_sha256": hashlib.sha256(prefix + raw).hexdigest(),
                    }
                )
    return records, spec, host, output


def test_replay_needs_second_control_even_on_final_29_row_case():
    seen = set()
    cells = y._grade(29, *_mock_row(29), seen, "s" * 64)
    assert len(cells) == 18 and len(seen) == 54
    assert all(c["gain"] > 0 for c in cells[:-1])
    last = cells[-1]
    assert (last["block"], last["order"], last["case"]) == (2, ("B", "A", "AA"), 2)
    assert last["gain"] == 1 - 13 / 12 and last["B"] < last["A"]
    with pytest.raises(ValueError, match="reused"):
        y._grade(29, *_mock_row(29), seen, "s" * 64)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "extra",
        "swap",
        "block",
        "order",
        "arm",
        "binary",
        "host",
        "device",
        "clock",
        "foreign",
        "digest",
        "truncated",
        "padded",
        "duplicate",
        "nan",
        "infinite",
        "zero",
        "grid",
    ],
)
def test_corrupt_last_frame_fails_closed(damage):
    records, spec, host, device = _mock_row(1)
    row = records[-1]
    if damage == "missing":
        records.pop()
    elif damage == "extra":
        records.append(row)
    elif damage == "swap":
        records[-3], records[-2] = records[-2], records[-3]
    elif damage == "block":
        row["block"] = 2.0
    elif damage == "order":
        row["order"].reverse()
    elif damage == "arm":
        row["arm"] = "A"
    elif damage == "binary":
        row["binary"] = "1" * 64
    elif damage == "host":
        host = host[:-1] + b"X"
    elif damage == "device":
        device = device[:-1] + b"X"
    elif damage == "foreign":
        row["serving_authorized"] = True
    elif damage == "digest":
        row["frame_sha256"] = "f" * 64
    else:
        raw = bytearray.fromhex(row["clocks"])
        if damage == "truncated":
            raw.pop()
        elif damage == "padded":
            raw.append(0)
        elif damage == "duplicate":
            raw[384:] = raw[:192]
        elif damage == "grid":
            raw[384] ^= 1
        else:
            struct.pack_into(
                "<f",
                raw,
                len(raw) - 4,
                {"clock": 1, "infinite": float("inf"), "zero": 0, "nan": float("nan")}[
                    damage
                ],
            )
        row["clocks"] = raw.hex()
    with pytest.raises(ValueError):
        y._grade(1, records, spec, host, device, set(), "s" * 64)


@pytest.mark.parametrize("gain", [-1e-10, 0.0, 1e-10])
def test_one_missing_win_never_advances_and_perfect_panel_only_nominates(gain):
    cells = [{"gain": 0.2} for _ in range(197)]
    with pytest.raises(ValueError, match="incomplete"):
        y._summary(cells)
    result = y._summary(cells + [{"gain": gain}])
    assert result["isolated_pick"] == ("bounded-y" if gain > 0 else None)
    assert result["serving_authorized"] is result["g2"] is False
    assert result["wins"] == 197 + (gain > 0)
    assert result["ties"] == (gain == 0)
    assert result["losses"] == (gain < 0)


def test_tails_reported_even_when_candidate_median_is_faster():
    frames = b"".join(
        struct.pack("<7I41f", 285, 8, 1, 32, 8, 1, 40992, *range(1 + i, 42 + i))
        for i in range(3)
    )
    assert y._decode(frames, 29, set())[0] == (21, 37 / 5 - 1, 39)
    cells = []
    for n in y.ROWS:
        for block in range(3):
            for case in range(3):
                for order in y.ORDERS:
                    cells.append(
                        {
                            "rows": n,
                            "block": block,
                            "case": case,
                            "order": order,
                            "gain": 0.25,
                            "B": 2 if order[0] == "B" else 1,
                            "spread": {"A": 0.1, "B": 0.3, "AA": 0.2},
                            "p95": {"A": 3, "B": 4, "AA": 5},
                        }
                    )
    cells[-1]["p95"]["B"] = 6
    result = y._diagnostics(cells)
    assert result["wider_than_both"] == 198
    assert result["p95_losses_among_wins"] == 1
    assert len(result["paired_relative_changes"]) == 99
    assert all(c["change"] == 1 for c in result["paired_relative_changes"])
    cells[-1]["order"] = cells[-2]["order"]
    with pytest.raises(ValueError, match="duplicate"):
        y._diagnostics(cells)


@pytest.mark.parametrize(
    "field,value",
    [
        ("gpu", "NVIDIA A40"),
        ("cc", "8.9"),
        ("vram_mib", 44000),
        ("cpu", ""),
        ("driver", False),
        ("device_sha256", "e" * 64),
    ],
)
def test_wrong_card_fails_before_launch(field, value):
    card = {
        "gpu": "NVIDIA RTX A6000",
        "cc": "8.6",
        "cpu": "CPU",
        "driver": "test",
        "vram_mib": 48000,
        "device_sha256": "d" * 64,
    }
    assert y._card(card, "d" * 64) == card
    with pytest.raises(ValueError, match="device"):
        y._card({**card, field: value}, "d" * 64)


@pytest.mark.parametrize("key", ["", "0" * 64, "d" * 64, "p" * 64, y.BUILD, "a" * 64])
def test_missing_or_aliased_supervisor_challenge_is_rejected_before_io(key, tmp_path):
    with pytest.raises(ValueError, match="external pins"):
        y._bound(tmp_path, "a" * 64, key, "d" * 64)
    assert not list(Path(tmp_path).iterdir())


def test_relabelled_session_cannot_accept_even_intact_frames():
    with pytest.raises(ValueError, match="changed frame"):
        y._grade(1, *_mock_row(1), set(), "z" * 64)
