"""Synthetic CPU replay and isolation checks. Never open a GPU or invoke nvcc."""
import json
import subprocess
from pathlib import Path

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import width_oracle as oracle


@pytest.fixture
def probe(tmp_path, monkeypatch):
    folder = tmp_path / "probe"
    folder.mkdir()
    sources = {"control": b"synthetic control", "candidate": b"synthetic candidate"}
    metadata = {"widths": [8], "sources": {name: sha(src) for name, src in sources.items()}}
    files = {f"{name}.cu": src for name, src in sources.items()}
    files["proposal.json"] = encode(metadata) + b"\n"
    for name, src in files.items():
        (folder / name).write_bytes(src)
    monkeypatch.setattr(oracle, "_PINS", {name: sha(src) for name, src in files.items()})
    return folder


@pytest.fixture
def raw(probe):
    periods = []
    for order, speed in [(("A", "B", "AA"), 8.), (("B", "A", "AA"), 9.)]:
        period = []
        for width in (1, 2, 4, 8, 16):
            # The faster control changes between periods. All non-target widths lose.
            times = {"A": 10., "B": speed if width == 8 else 15., "AA": 9. if speed == 8. else 11.}
            arms = [{"name": name, "microseconds": [10000.] * 20 + [times[name]] * 21} for name in order]
            period.append({"rows": width, "arms": arms})
        periods.append(period)
    return {"protocol": "width-oracle.v1", "proposal": json.loads((probe / "proposal.json").read_bytes()),
            "hardware": {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "device_sha256": "f" * 64, "cpu": "test",
                         "driver": "560.30.01", "vram_mib": 49140, "arch": "x86_64"},
            "binary": {"candidate": "a" * 64, "control": "b" * 64},
            "oracle": {key: {"matched": 816, "rejected_batches": 288} for key in ("control", "candidate")},
            "periods": periods}


def sealed(raw):
    return {**raw, "evidence_sha256": sha(encode(raw)), "summary": oracle._summarize(raw)}


def test_only_eight_rows_count_and_neither_order_can_compensate(raw):
    result = oracle.verify(sealed(raw), hardware=raw["hardware"])
    assert result["approved"] is True
    assert result["gains"] == pytest.approx([1 / 9, 1 / 10])
    assert not result["performance_evidence"] and not result["serving_authorized"]
    for period in result["comparisons"]:
        assert [row["rows"] for row in period] == [1, 2, 4, 8, 16]
        assert [row["relative_gain"] > 0 for row in period] == [False, False, False, True, False]
    # Tie the secondary control while still beating A.
    raw["periods"][0][3]["arms"][1]["microseconds"] = [9.] * 41
    assert oracle.verify(sealed(raw))["approved"] is False
    raw["periods"][0][3]["arms"][1]["microseconds"] = [8.] * 41
    raw["periods"][1][3]["arms"][0]["microseconds"] = [10.1] * 41
    assert oracle.verify(sealed(raw))["approved"] is False


@pytest.mark.parametrize("damage", [
    lambda d: d["periods"].pop(),
    lambda d: d["periods"][1].pop(1),
    lambda d: d["periods"][1][0].update(rows=True),
    lambda d: d["periods"][0][4].update(rows=8),
    lambda d: d["periods"][0][3]["arms"].pop(),
    lambda d: d["periods"][1][3]["arms"].reverse(),
    lambda d: d["periods"][0][3]["arms"][2].update(name="A"),
    lambda d: d["periods"][0][3]["arms"][0]["microseconds"].pop(),
    lambda d: d["periods"][1][1]["arms"][2]["microseconds"].__setitem__(3, True),
    lambda d: d["periods"][1][1]["arms"][2]["microseconds"].__setitem__(3, 0),
    lambda d: d["oracle"]["control"].update(matched=815),
    lambda d: d["oracle"]["candidate"].update(rejected_batches=287),
    lambda d: d["hardware"].update(gpu="NVIDIA RTX 6000 Ada Generation"),
    lambda d: d["hardware"].update(device_sha256="GPU-raw"),
    lambda d: d["hardware"].update(uuid="GPU-raw"),
    lambda d: d["hardware"].update(cc="8.9"),
    lambda d: d["hardware"].update(vram_mib=24576),
    lambda d: d["binary"].update(candidate=d["binary"]["control"]),
    lambda d: d["proposal"].update(widths=[4, 8]),
    lambda d: d.update(serving_authorized=True),
])
def test_bad_structure_refused_even_after_rehash(raw, damage):
    correct_summary = oracle._summarize(raw)
    damage(raw)
    with pytest.raises(ValueError):
        oracle.verify({**raw, "evidence_sha256": sha(encode(raw)), "summary": correct_summary})


def test_corrupt_median_device_swap_and_nonfinite_samples(raw):
    data = sealed(raw)
    with pytest.raises(ValueError, match="hardware mismatch"):
        oracle.verify(data, hardware={**raw["hardware"], "device_sha256": "c" * 64})
    data["summary"]["comparisons"][0][3]["median_us"]["B"] = 1.
    with pytest.raises(ValueError, match="changed width summary"):
        oracle.verify(data)
    data = sealed(raw)
    data["periods"][0][0]["arms"][0]["microseconds"][0] += 1  # Same median, wrong raw hash.
    with pytest.raises(ValueError, match="changed width evidence"):
        oracle.verify(data)
    data["periods"][0][0]["arms"][0]["microseconds"][0] = float("nan")
    with pytest.raises(ValueError):
        oracle.verify(data)


@pytest.mark.parametrize("name", ["candidate.cu", "control.cu", "proposal.json"])
def test_inputs_are_pinned_before_launch(probe, raw, name, monkeypatch):
    monkeypatch.setattr(oracle, "_isolated", lambda _: pytest.fail("launched with changed input"))
    path = probe / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="probe files"):
        oracle.run(probe, probe / "out.json")


def test_isolated_worker_publishes_only_anonymous_results_once(probe, monkeypatch, raw):
    monkeypatch.setenv("RUNPOD_API_KEY", "synthetic")
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", "invalid")
    output = probe / "out.json"

    class Worker:
        def __init__(self, cmd, *, env, cwd, stdin, stdout, start_new_session):
            assert "RUNPOD_API_KEY" not in env and "NVCC_PREPEND_FLAGS" not in env
            assert Path(cmd[-1]) == probe and start_new_session is True
            assert Path(cwd).is_dir() and cwd == env["HOME"] == env["TMPDIR"]
            self.work = Path(cwd)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def wait(self, timeout):
            assert timeout == 360
            (self.work / "raw.json").write_bytes(encode(raw))
            return 0

    monkeypatch.setattr(oracle.subprocess, "Popen", Worker)
    summary = oracle.run(probe, output)
    assert summary == oracle.read(output, hardware=raw["hardware"])
    assert raw["hardware"]["device_sha256"] not in str(summary)
    with pytest.raises(FileExistsError):
        oracle.run(probe, output)
    output.write_bytes(b'{"summary":{},' + output.read_bytes()[1:])
    with pytest.raises(ValueError, match="noncanonical"):
        oracle.read(output)
    killed = []

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("synthetic", 360)

    monkeypatch.setattr(Worker, "wait", timeout)
    monkeypatch.setattr(Worker, "pid", 123, raising=False)
    monkeypatch.setattr(oracle.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    with pytest.raises(subprocess.TimeoutExpired):
        oracle.run(probe, probe / "second.json")
    assert killed == [(123, oracle.signal.SIGKILL)]
    assert not (probe / "second.json").exists()
