"""Contract tests for synthesized width-dependent CUDA reductions."""
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from ironmule import reduction_policy
from ironmule import reduction_synthesis as synth
from lab.portable_gpu import cuda_check

SMALL = (128, 4)
LARGE = (512, 128)
SPLIT = [[2, *SMALL, 8], [16, *LARGE, 4]]


def _grid(cost):
    return [{"threads": t, "parts": p, "rows": width, "us": cost((t, p), width)}
            for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]


def _crossing(arm, width):
    return 10.0 if arm == (SMALL if width <= 2 else LARGE) else 30.0


def test_width_schedule_tracks_crossing_costs_and_collapses_identical_neighbors():
    grid = _grid(_crossing)
    assert synth.plan([grid]) == SPLIT
    # Stable against input ordering and a lone anomalous run.
    assert synth.plan([list(reversed(grid)), _grid(lambda *_: 20.0), grid]) == SPLIT
    assert synth.plan([_grid(lambda *_: 30.0)]) == [[16, *SMALL, 8]]


def test_lone_small_improvement_does_not_create_new_width_segments():
    def cost(arm, width):
        if arm == SMALL:
            return 10.0
        if arm == LARGE:
            return 9.99 if width == 16 else 10.5
        return 30.0

    assert synth.plan([_grid(cost)]) == [[16, *SMALL, 8]]


@pytest.mark.parametrize("damage", ["empty", "missing", "duplicate", "nan", "bool", "width"])
def test_plan_rejects_bad_calibration(damage):
    grid = _grid(_crossing)
    if damage == "empty":
        grids = []
    else:
        if damage == "missing":
            grid.pop()
        elif damage == "duplicate":
            grid[-1] = grid[0].copy()
        elif damage == "nan":
            grid[-1]["us"] = float("nan")
        elif damage == "bool":
            grid[-1]["us"] = True
        else:
            grid[-1]["rows"] = 3
        grids = [grid]
    with pytest.raises(ValueError):
        synth.plan(grids)


@pytest.mark.parametrize("program", [
    [], [[8, *SMALL, 8]], [[16, *SMALL, 8], [2, *LARGE, 4]],
    [[3, *SMALL, 8], [16, *LARGE, 4]], [[2, *SMALL, 8], [16, *SMALL, 8]],
    [[2, *SMALL, 8], [2, *LARGE, 4], [16, *SMALL, 8]],
    [[16, 129, 4, 8]], [[16, 128, 5, 8]], [[16, *LARGE, 5]], [[True, *LARGE, 4]],
    [[16, *LARGE, 4, "injection"]],
])
@pytest.mark.parametrize("emit", ["device", "source"])
def test_emitters_reject_corrupt_or_unbounded_programs(emit, program):
    with pytest.raises(ValueError):
        getattr(synth, emit)(program)


def test_device_generation_is_deterministic_and_changes_the_work():
    device = synth.device(SPLIT)
    assert type(device) is bytes and b"__global__" in device
    assert device == synth.device([row.copy() for row in SPLIT])
    assert device != synth.device([[16, *SMALL, 8]])
    assert device != synth.device([[2, *SMALL, 8], [16, 512, 64, 8]])

    source = synth.source(SPLIT)
    assert type(source) is bytes
    assert source == synth.source([row.copy() for row in SPLIT])
    assert b"static bool im_compact_run(" in source
    assert b"static bool im_compact_start(" in source
    assert b"ironmule_reduce_measure" not in source
    # Changing a dispatch threshold must alter an executable comparison, not device math.
    shifted = [[4, *SMALL, 8], [16, *LARGE, 4]]
    assert synth.device(shifted) == device
    assert synth.source(shifted) != source
    for upper in (2, 16):
        assert re.search(rb"rows\s*<=\s*" + str(upper).encode() + rb"\b", source)


@pytest.mark.parametrize("arch", [80, 86, 89, 90, 120])
def test_device_kernel_assembles_for_requested_sm_without_running_gpu_code(tmp_path, arch):
    if not os.environ.get("IRONMULE_NVRTC_ROOT"):
        pytest.skip("set IRONMULE_NVRTC_ROOT for the optional CUDA compilation test")
    harness = Path(__file__).resolve().parents[2] / "lab/portable_gpu/cuda_check.py"
    source = tmp_path / "device.cu"
    ptx = tmp_path / "device.ptx"
    cubin = tmp_path / "device.cubin"
    source.write_bytes(synth.device(SPLIT))
    target = [] if arch == 86 else ["--arch", str(arch)]
    done = subprocess.run([sys.executable, harness, str(source), *target, "--ptx", str(ptx), "--cubin", str(cubin)],
                          capture_output=True, text=True, timeout=90, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"SM{arch} CUDA check passed" in done.stdout
    assembly = ptx.read_bytes()
    assert re.findall(rb"^\.target (\w+)", assembly, re.MULTILINE) == [f"sm_{arch}".encode()]
    assert set(re.findall(rb"\.entry\s+(\w+)", assembly)) == {
        b"im_synth_128_4", b"im_synth_512_128", b"im_compact_finish"}
    binary = cubin.read_bytes()
    assert binary.startswith(b"\x7fELF\x02\x01\x01")
    assert int.from_bytes(binary[18:20], "little") == 190
    assert f"for 'sm_{arch}'" in done.stderr
    if arch == 120:
        assert binary[7:9] == bytes([65, 8]) and binary[48:50] == bytes([2, arch])
    else:
        assert binary[7:9] == bytes([51, 7]) and binary[48] == arch


def test_cuda_architecture_must_be_allowlisted_before_loading_tools(monkeypatch):
    monkeypatch.setattr(cuda_check, "_toolkit", lambda: pytest.fail("invalid target reached the toolkit"))
    for arch in (True, 86., "86", 87, "80 --extra"):
        with pytest.raises(ValueError, match="unsupported"):
            cuda_check.compile_ptx(b"", "probe.cu", arch=arch)
    with pytest.raises(SystemExit) as exc:
        cuda_check.main(["-", "--arch", "87"])
    assert exc.value.code == 2
    for wrong in (b"", b".target sm_89", b".target sm_86a", b".target sm_86\n.target sm_86"):
        with pytest.raises(ValueError, match="PTX target"):
            cuda_check.assemble(wrong, arch=86)


@pytest.mark.parametrize(("arch", "abi", "flags"), [(86, (51, 7), 120 << 16 | 86), (120, (65, 8), 0x06007802)])
def test_cubin_checks_machine_and_actual_sm_despite_conflicting_high_flags(arch, abi, flags):
    binary = bytearray(64)
    binary[:7] = b"\x7fELF\x02\x01\x01"
    binary[7:9] = bytes(abi)
    struct.pack_into("<H", binary, 18, 190)
    struct.pack_into("<I", binary, 48, flags)
    cuda_check._check_cubin(binary, arch)
    with pytest.raises(ValueError, match="CUDA ELF"):
        cuda_check._check_cubin(binary, 86 if arch == 120 else 120)
    fields = [0, 4, 5, 6, 7, 8, 18, 48]
    if arch == 120:
        fields.append(49)
    for index in fields:
        broken = binary.copy()
        broken[index] ^= 1
        with pytest.raises(ValueError, match="CUDA ELF"):
            cuda_check._check_cubin(broken, arch)
    with pytest.raises(ValueError, match="CUDA ELF"):
        cuda_check._check_cubin(binary[:63], arch)


def test_assembler_must_confirm_every_reported_target(monkeypatch, tmp_path):
    monkeypatch.setattr(cuda_check, "_toolkit", lambda: tmp_path)
    entry = "Compiling entry function 'x' for 'sm_86'"
    for report in ("", entry + "\nCompiling entry function 'y' for 'sm_89'"):
        result = subprocess.CompletedProcess([], 0, stderr=report)
        monkeypatch.setattr(subprocess, "run", lambda *a, response=result, **kw: response)
        with pytest.raises(RuntimeError, match="ptxas did not confirm"):
            cuda_check.assemble(b".target sm_86")
