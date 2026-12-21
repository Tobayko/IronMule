"""Portable hardware inventory and experiment hints can be tested without a GPU."""

import json
from pathlib import Path

import pytest

from ironmule import experience_profile as profiles
from ironmule.experience import Memory


def test_local_inventory_is_json_and_survives_restart(tmp_path):
    machine = profiles.discover()
    assert machine["ram_bytes"] == profiles.hw.installed_memory_bytes()
    assert machine["usable_ram_bytes"] == profiles.ggml_engine.memory_bytes()[1]
    assert machine["usable_cores"] == profiles.pilot.usable_cores()
    assert json.loads(json.dumps(machine, allow_nan=False)) == machine
    memory = Memory(tmp_path)
    key = profiles.observe(memory, machine)
    assert profiles.observe(memory, machine) == key
    assert profiles.nearest(Memory(tmp_path), machine) == [
        {"id": key, "profile": machine, "score": 1, "imported": False, "exact": True, "advice_only": True}
    ]


@pytest.mark.parametrize(("raw", "expected"), [
    ("flags : sse avx2 fma avx512f\nflags : sse avx2 fma private", ["avx2", "fma", "sse"]),
    ("Features : asimd sve sve2 i8mm", ["asimd", "i8mm", "sve", "sve2"]),
    ("isa : rv64imafdcv_zfh_zvfh", ["rvv", "zfh", "zvfh"]),
])
def test_only_common_cpu_features_survive(monkeypatch, raw, expected):
    raw = "model name : Example CPU @ 2GHz\nSerial : private\n" + raw
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: raw)
    assert profiles._cpu() == ("Example CPU", expected)


@pytest.fixture
def cuda_profile(monkeypatch, tmp_path):
    # SMI reports cards in physical order. Only the second one is visible here.
    cuda = {"name": "NVIDIA L40S", "uuid": "b" * 32, "cc": "89"}
    listed = {"provider": "cuda", "name": "CUDA0", "description": cuda["name"],
              "driver": 13020, "runtime": 12080, "total_memory": 47 << 30,
              "free_memory": 7 << 30, "pci": "private", "uuid": cuda["uuid"]}
    compiler = str(tmp_path / "private" / "nvcc")
    output = {"c++": "c++ (GCC) 14.2.0\nprivate build information",
              compiler: "release 12.8, V12.8.93\nprivate paths",
              "nvidia-smi": f"GPU-{'a' * 32}, 8192, 490.01\nGPU-{cuda['uuid']}, 48128, 580.10.1"}
    monkeypatch.setattr(profiles, "_cpu", lambda: ("CPU", ["avx", "avx2"]))
    monkeypatch.setattr(profiles, "_output", lambda cmd, *_: output[cmd])
    monkeypatch.setattr(profiles, "ggml_devices", lambda: [listed])
    monkeypatch.setattr(profiles.kernel_gen, "_visible_cuda_devices", lambda: [cuda])
    monkeypatch.setattr(profiles.kernel_gen, "cuda_compiler_for", lambda _: compiler)
    monkeypatch.setattr(profiles.hw, "installed_memory_bytes", lambda: 64 << 30)
    monkeypatch.setattr(profiles.ggml_engine, "memory_bytes", lambda: (5 << 30, 16 << 30))
    monkeypatch.setattr(profiles.pilot, "usable_cores", lambda: 4)
    monkeypatch.setattr(profiles.os, "cpu_count", lambda: 16)
    return profiles.discover()


def test_compilers_driver_and_limits_without_paths_or_device_ids(cuda_profile, monkeypatch):
    p = cuda_profile
    assert p["ram_bytes"] == 64 << 30 and p["usable_ram_bytes"] == 16 << 30
    assert p["cpu_logical"] == 16 and p["usable_cores"] == 4
    assert p["compiler"] == "gcc 14.2.0" and p["nvcc"] == "12.8.93"
    assert p["gpus"] == [{"provider": "cuda", "name": "NVIDIA L40S", "cc": "89",
                          "memory_bytes": 47 << 30, "peak_bandwidth_gb_s": 864.0,
                          "driver": 13020, "runtime": 12080, "driver_version": "580.10.1"}]
    assert not any(text in json.dumps(p) for text in ("private", "uuid", "b" * 32, "free_memory"))
    monkeypatch.setattr(profiles, "ggml_devices", lambda: ())
    card, = profiles.discover()["gpus"]
    assert card == dict(p["gpus"][0], driver=None, runtime=None)
    monkeypatch.setattr(profiles, "_output", lambda *_: "")
    card, = profiles.discover()["gpus"]
    assert card["memory_bytes"] is None and card["driver_version"] is None
    monkeypatch.setattr(profiles.kernel_gen, "_visible_cuda_devices", list)
    assert profiles.discover()["gpus"] == []


def test_rank_hardware_changes_without_activating_or_recording_advice(cuda_profile, tmp_path):
    memory = Memory(tmp_path)
    p = cuda_profile
    gpu, = p["gpus"]
    drift = profiles.observe(memory, dict(p, gpus=[dict(gpu, driver=12020)]))
    small = profiles.observe(memory, dict(p, usable_cores=2, isa=["avx"], usable_ram_bytes=8 << 30,
                                          gpus=[dict(gpu, name="Unknown", cc="75", memory_bytes=8 << 30,
                                                     peak_bandwidth_gb_s=None)]))
    profiles.observe(memory, dict(p, arch="other"))
    profiles.observe(memory, dict(p, gpus=[]))
    profiles.observe(memory, dict(p, gpus=[dict(gpu, provider="other")]))
    before = memory.verify()
    near, far = profiles.nearest(memory, p)
    assert near["id"] == drift and far["id"] == small
    assert 1 > near["score"] > far["score"] > 0
    assert near["advice_only"] and far["advice_only"] and not near["exact"]
    assert memory.verify() == before


def test_reject_private_and_malformed_records(cuda_profile, tmp_path):
    memory = Memory(tmp_path)
    p = cuda_profile
    gpu, = p["gpus"]
    invalid = [dict(p, hostname="private"), dict(p, schema=True), dict(p, ram_bytes=0),
               dict(p, isa=["avx", {}]), dict(p, compiler=str(tmp_path)), dict(p, gpus=[dict(gpu, pci="private")])]
    for bad in invalid:
        with pytest.raises(ValueError, match="profile"):
            profiles.observe(memory, bad)
        # The generic journal can hold future schemas. Never treat them as hints.
        memory.append("hardware", {"arch": p["arch"], "providers": ["cuda"]}, bad)
    assert profiles.nearest(memory, p) == []
