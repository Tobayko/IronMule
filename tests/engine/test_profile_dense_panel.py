"""Dense decode protocol tests use synthetic timings and cannot authorize service."""
import io
import json
import struct
import uuid
import zipfile
from copy import deepcopy

import pytest

from lab.portable_gpu import profile_dense_panel as panel

UID = uuid.UUID(int=42)


def _card():
    return dict(gpu="NVIDIA RTX A6000", cc="8.6", cpu="test", driver="test", vram_mib=48000,
                device_sha256=panel.sha(("GPU-" + str(UID)).encode()))


def _spec():
    return dict(trace=panel.TRACE, descriptors=panel.DESCRIPTORS, dimensions=[2048, 8192], compilation="5" * 64,
                arms={k: panel.sha(k.encode()) for k in ("stock", *panel.MODES)},
                reference={k: panel.sha(k.encode()) for k in panel.CASES})


def _receipt(spec):
    records = []
    for step in panel.schedule():
        _, width, seed, mode, _, arm = step
        name = mode if arm == "B" else "stock"
        timing = {"stock": 10., "warp-owner": 9., "aligned-pair": 9.9}[name]
        records.append(dict(step=step, launch=list(panel.LAUNCH), us=[timing] * 41,
                            binary=spec["arms"][name], output=spec["reference"][f"{width}-{seed}"]))
    return dict(build="3" * 64, hardware=_card(), records=records, serving_authorized=False)


def test_dual_order_cell_count_and_stronger_control():
    spec = _spec()
    receipt = _receipt(spec)
    result = panel.score(receipt, spec)
    assert len(receipt["records"]) == 324
    assert result["isolated_pick"] == "warp-owner"
    assert result["serving_authorized"] is result["g2"] is False
    for mode in panel.MODES:
        assert result["summary"][mode]["wins"] == 54
        assert len(result["comparisons"][mode]) == 54
        for width in panel.WIDTHS:
            assert sum(c["width"] == width for c in result["comparisons"][mode]) == 18
    assert not result["summary"]["aligned-pair"]["eligible"]  # under 2% despite winning all cells
    control = next(r for r in receipt["records"] if r["step"][-1] == "AA" and r["step"][3] == "warp-owner")
    control["us"] = [9.] * 41
    assert panel.score(receipt, spec)["isolated_pick"] is None
    control["us"] = [8.] * 41
    result = panel.score(receipt, spec)
    assert result["summary"]["warp-owner"]["losses"] == 1
    assert result["isolated_pick"] is None


@pytest.mark.parametrize("damage", ["missing", "extra", "swapped", "duplicate", "changed_executable", "changed_seed",
                                    "width", "grid", "bad_time", "missing_time", "nonfinite", "wrong_output", "permission"])
def test_dense_regrade_rejects_malformed_measurements(damage):
    spec = _spec()
    receipt = _receipt(spec)
    rows = receipt["records"]
    if damage == "missing":
        rows.pop()
    elif damage == "extra":
        rows.append(rows[0])
    elif damage == "swapped":
        rows[1], rows[2] = rows[2], rows[1]
    elif damage == "duplicate":
        rows[-1] = deepcopy(rows[2])
    elif damage == "changed_executable":
        rows[1]["binary"] = spec["arms"]["stock"]
    elif damage == "changed_seed":
        rows[1]["step"][2] = False
    elif damage == "width":
        rows[0]["step"][1] = 4
    elif damage == "grid":
        rows[0]["launch"][0] = 8192
    elif damage == "bad_time":
        rows[0]["us"][-1] = True
    elif damage == "missing_time":
        rows[0]["us"].pop()
    elif damage == "nonfinite":
        rows[0]["us"][1] = float("nan")
    elif damage == "wrong_output":
        for row in rows:
            row["output"] = "0" * 64
    else:
        receipt["serving_authorized"] = True
    with pytest.raises(ValueError):
        panel.score(receipt, spec)


def test_dense_device_id_geometry_and_cpu_fingerprint():
    expected = struct.pack("<f", .25) * (2 * panel.ROWS)
    card = _card()
    frame = panel.FRAME.pack(UID.bytes, *panel.LAUNCH, *([12.] * 41)) + expected
    assert panel.parse(frame, card, 2, panel.sha(expected)) == (panel.LAUNCH, [12.] * 41, expected)
    for wrong in (frame[:-1], frame + b"\0", bytes(16) + frame[16:], frame[:-4] + bytes(4)):
        with pytest.raises(ValueError):
            panel.parse(wrong, card, 2, panel.sha(expected))
    with pytest.raises(ValueError):
        panel.parse(frame, card, 3, panel.sha(expected))


def test_dense_receipt_anchored_to_the_independent_reference(tmp_path):
    from lab.portable_gpu import profile_dense_oracle

    spec = _spec()
    output = {}
    for w in panel.WIDTHS:
        for seed in panel.SEEDS:
            key = f"{w}-{seed}"
            output[key] = profile_dense_oracle.expected(w, seed).tobytes()
            spec["reference"][key] = panel.sha(output[key])
    manifest = tmp_path / "manifest"
    archive = tmp_path / "archive"

    def replay():
        raw = json.dumps(spec).encode()
        manifest.write_bytes(raw)
        receipt = _receipt(spec)
        receipt["build"] = panel.sha(raw)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("receipt.json", json.dumps(receipt))
            for k, data in output.items():
                z.writestr(k + ".f32", data)
        archive.write_bytes(buffer.getvalue())
        return panel.verify(archive, panel.sha(buffer.getvalue()), manifest, panel.sha(raw))

    assert replay()["isolated_pick"] == "warp-owner"
    # Digest, all timing arms and bytes agree with each other, but not with the independent oracle.
    output["2-0"] = bytes(len(output["2-0"]))
    spec["reference"]["2-0"] = panel.sha(output["2-0"])
    with pytest.raises(ValueError):
        replay()
