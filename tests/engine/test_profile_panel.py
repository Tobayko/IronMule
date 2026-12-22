"""Integrity checks for the profile-directed short MMQ experiment."""

import hashlib
import struct
import uuid

import numpy as np
import pytest

from lab.portable_gpu import profile_panel as panel
from lab.portable_gpu import profile_panel_worker as remote


@pytest.mark.parametrize("n", panel.LENGTHS)
def test_complete_expert_coverage_and_no_duplicate_scatter(n):
    count = n * 8
    for i, pattern in enumerate(panel.cases(n)):
        owners = np.zeros(count, dtype=int)
        for expert, start, end, pad in pattern:
            assert (
                not pad
                and 0 <= expert < 256
                and 0 <= start <= end <= count
                and end - start <= 8
            )
            owners[start:end] += 1
        assert np.all(owners == 1)
        assert sorted((37 * k + 97 * i) % count for k in range(count)) == list(
            range(count)
        )
    assert struct.unpack_from("<I", panel.payload(n)) == (n,)


def observations():
    arms = {k: {"binary": k} for k in panel.ARMS}
    rows = [
        {
            "mode": mode,
            "arm": arm,
            "binary": mode if arm == "B" else "stock",
            "output": "same",
            "timings": [
                {
                    "launch": [318, 8, 1, 32, 8, 1, 40992],
                    "us": [9 if arm == "B" else 10] * 41,
                }
                for _ in range(3)
            ],
        }
        for mode in remote.MODES
        for order in remote.ORDERS
        for arm in order
    ]
    return rows, {"arms": arms}


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda rows: rows[1].update(binary="stock"),
        lambda rows: rows[2].update(arm="B"),
        lambda rows: rows[-1].update(output="wrong"),
        lambda rows: rows[-1]["timings"][2]["us"].pop(),
        lambda rows: rows[8]["timings"][1]["us"].__setitem__(1, float("nan")),
        lambda rows: rows[6]["timings"][1]["launch"].__setitem__(0, 366),
        lambda rows: rows.pop(),
    ],
)
def test_corrupt_evidence_cannot_enter_ranking(corrupt):
    rows, spec = observations()
    corrupt(rows)
    with pytest.raises(ValueError):
        panel.score(62, rows, spec, "same")


def test_all_patterns_both_controls_required_even_for_a_single_regression():
    rows, spec = observations()
    results = {}
    for n in panel.LENGTHS:
        for record in rows:
            for timing in record["timings"]:
                timing["launch"][0] = 256 + n
        results[n] = panel.score(n, rows, spec, "same")
    assert panel.rank(results)["isolated_pick"] is None
    rows[5]["timings"][-1]["us"] = [8.9] * 41
    results[n] = panel.score(n, rows, spec, "same")
    assert panel.rank(results)["isolated_pick"] == remote.MODES[1]
    rows[11]["timings"][-1]["us"] = [9] * 41
    results[n] = panel.score(n, rows, spec, "same")
    assert panel.rank(results)["isolated_pick"] is None
    results.pop(110)
    with pytest.raises(ValueError):
        panel.rank(results)


def test_device_identity_launch_and_frame_boundaries():
    uid = uuid.uuid4()
    tag = hashlib.sha256(("GPU-" + str(uid)).encode()).hexdigest()
    data = bytes(26 * 8 * 512 * 4)
    host_hash = remote.sha(3 * data)
    launch = struct.pack("<7I41f", 282, 8, 1, 32, 8, 1, 40992, *([1.5] * 41))
    frame = uid.bytes + 3 * (data + launch + data)
    assert remote.parse(frame, 26, tag, host_hash)[1] == data * 3
    for raw, device in (
        (frame, "wrong"),
        (frame[:-1], tag),
        (frame + b"!", tag),
        (frame.replace(launch, bytes(len(launch))), tag),
    ):
        with pytest.raises(ValueError):
            remote.parse(raw, 26, device, host_hash)
