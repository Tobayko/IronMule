"""Simulated waves, real generator and host ABI. No GPU measurements."""

from __future__ import annotations

import ctypes
import subprocess
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_moe_codegen import tree  # noqa: F401
from test_profile_front import (  # noqa: F401
    _candidate,
    _cases,
    _search,
    archive,
    split,
    study,
)

from ironmule import moe_codegen as code
from ironmule import ttft_policy
from ironmule._experience_store import encode
from ironmule_product import ggml_bridge
from lab.portable_gpu import (
    generation_build,
    paired_watch,
    profile_scalar,
    trial_worker,
)


def _plan(rows):
    return dict(ttft_policy.DEFAULT, stripe=8, packed=1, burst=1, rows=rows)


@pytest.mark.parametrize("rows", [1, 4])
def test_counter_is_explicit_and_undo_recognizes_only_the_exact_source(tree, rows):  # noqa: F811
    plan = _plan(rows)
    path = tree / code.TARGET / "mmvq.cu"
    plain = code.patch(tree, plan)
    assert b"im_scalar_calls" not in path.read_bytes()
    version = code.patch(tree, plan, scalar=True)
    source = path.read_bytes()
    assert (
        version["mmq.cu"] == plain["mmq.cu"] and version["mmvq.cu"] != plain["mmvq.cu"]
    )
    assert (code._SCALAR_COUNT % rows).encode() in source
    assert (code._SCALAR_COUNTER % rows).encode() in source
    assert b"im_striped_calls" not in source
    for invalid in [
        None,
        "screen",
        _plan(2),
        dict(plan, burst=0),
        dict(plan, rows=True),
        dict(plan, graph=1),
        dict(plan, packed=0),
        dict(plan, stripe=32),
    ]:
        with pytest.raises(ValueError):
            code.patch(tree, invalid, scalar=True)
        assert path.read_bytes() == source
    path.write_bytes(source.replace(b"1ULL);", b"2ULL);"))
    with pytest.raises(ValueError, match="unexpected modified"):
        code.patch(tree, None)
    path.write_bytes(source)
    assert code.patch(tree, plan) == plain
    assert code.patch(tree, plan, scalar=True) == version
    assert code.patch(tree, None) == code.PINS


def _host_image(tmp_path, rows):
    # Compile the exact generated counting expression and reader against CPU
    # stand-ins for CUDA intrinsics. No GPU or inference timings.
    native = tmp_path / "bin"
    native.mkdir()
    target = native / "libggml-cuda.so"
    body = (
        """
#include <cstdint>
#include <cstring>
#define __device__
constexpr int cudaSuccess=0;
int cudaMemcpyFromSymbol(void* dst,const void* src,unsigned long n) { std::memcpy(dst,src,n);return 0; }
void atomicAdd(unsigned long long *v,unsigned long long n) {*v+=n;}
struct dim { unsigned x,y,z; };
"""
        + code._SCALAR_COUNTER % rows
        + code._ATTEST % encode(_plan(rows)).decode()
        + """
extern "C" void grid(unsigned ncols_dst,unsigned nrows_x,unsigned z,unsigned block,unsigned thread) {
"""
        + f"    constexpr unsigned c_rows_per_block={rows};"
        + """
    dim gridDim{8,8,z},blockDim{32,ncols_dst,1},blockIdx{0,block,0},threadIdx{thread,0,0};
"""
        + code._SCALAR_COUNT % rows
        + """
}
extern "C" void set_bin(unsigned i,unsigned long long n) { if(i<9) im_scalar_calls[i]=n; }
"""
    )
    subprocess.run(
        [
            "c++",
            "-x",
            "c++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Werror",
            "-o",
            str(target),
            "-",
        ],
        input=body,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(target))
    lib.grid.argtypes = [ctypes.c_uint] * 5
    lib.grid.restype = None
    lib.set_bin.argtypes = [ctypes.c_uint, ctypes.c_ulonglong]
    lib.set_bin.restype = None
    return lib


@pytest.mark.parametrize("rows", [1, 4])
def test_real_reader_recognizes_only_the_expected_abi_and_exact_grid(
    rows, tmp_path, monkeypatch
):
    lib = _host_image(tmp_path, rows)
    plan = _plan(rows)
    exports = generation_build.strategy_exports(tmp_path, plan, None, scalar=True)
    assert exports == ["ironmule_scalar_mmvq_calls", "ironmule_strategy_json"]
    for stale, expected in [
        (plan, False),
        (_plan(4 // rows), True),
        (_plan(2), True),
        (None, False),
    ]:
        with pytest.raises(ValueError):
            generation_build.strategy_exports(tmp_path, stale, None, scalar=expected)
    engine = SimpleNamespace(
        summary=lambda: {"steps": 0, "speculation": None, "prefill_batch": {}}
    )
    monkeypatch.delenv("IRONMULE_MOE_SCALAR_ROWS", raising=False)
    assert ggml_bridge._scalar_counter(engine, plan) is None
    monkeypatch.setenv("IRONMULE_MOE_SCALAR_ROWS", str(rows))
    monkeypatch.setenv("IRONMULE_PROFILE_PREFIX", ttft_policy.PREFIX)
    for image, mapped in ((lib, False), (None, True)):
        monkeypatch.setattr(
            ggml_bridge, "_cuda_image", lambda _, i=image, m=mapped: (i, m)
        )
        with pytest.raises(ValueError):
            ggml_bridge._scalar_counter(engine, plan)
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (lib, True))
    read = ggml_bridge._scalar_counter(engine, plan)
    bridge = object.__new__(ggml_bridge.GgmlBridge)
    bridge._engine = engine
    bridge._agent = None
    bridge._scalar_counter = read
    before = bridge.counters()["prefill_batch"]["scalar_mmvq"]
    assert before["calls"] == [0] * 9
    for ncols in range(2, 9):
        for block in (0, 1):
            for thread in (0, 1):
                lib.grid(ncols, 8 * rows + 1, 2, block, thread)
                lib.grid(ncols, 8 * rows, 1, block, thread)
    assert bridge.counters()["prefill_batch"]["scalar_mmvq"] == {
        "rows": rows,
        "stripe": 8,
        "calls": [0, 0] + [1] * 7,
    }
    assert before["calls"] == [0] * 9
    for fault in (0, 1, 9, 16, 2):
        lib.grid(fault, 16 * rows + 1, 2, 0, 0)
        with pytest.raises(ValueError):
            read()
        lib.set_bin(0, 0)
    for invalid in (0, 2**63):
        lib.set_bin(2, invalid)
        with pytest.raises(ValueError):
            read()
    lib.set_bin(2, 1)
    monkeypatch.setenv("IRONMULE_MOE_SCALAR_ROWS", str(4 // rows))
    with pytest.raises(ValueError):
        ggml_bridge._scalar_counter(engine, _plan(4 // rows))


@pytest.mark.parametrize("rows", [1, 4])
def test_only_the_frozen_challenger_is_assigned_a_counter(
    split,  # noqa: F811
    monkeypatch,
    tmp_path,
    rows,
):
    data = _search(split[0], rows)
    key = "IRONMULE_MOE_SCALAR_ROWS"
    monkeypatch.setenv(key, "invalid")
    monkeypatch.setenv("IRONMULE_PROFILE_FRONT", "stale")
    monkeypatch.setenv("IRONMULE_MOE_LOAD", "stale")
    verified = []

    @contextmanager
    def launch(*args, candidate, overrides, **kwargs):
        env = trial_worker._environment(candidate)
        assert key not in env and "IRONMULE_PROFILE_FRONT" not in env
        assert "IRONMULE_MOE_LOAD" not in env
        yield overrides

    monkeypatch.setattr(trial_worker, "worker", launch)

    def verify(path, binary, *, mixed_plan=generation_build._NO_CHECK):
        verified.append((binary, mixed_plan))
        return tmp_path

    monkeypatch.setattr(generation_build, "_verified", verify)
    for role, compact in [("champion", False), ("champion", True), ("scope", True)]:
        scope = data[role]
        actual = {
            "native": {
                k: scope["binary"][v] for k, v in generation_build.NATIVE.items()
            }
        }
        if role == "scope":
            actual["strategy"] = scope["strategy"]
        monkeypatch.setattr(trial_worker, "snapshot", lambda _, a=actual: a)
        with generation_build.worker(
            tmp_path, scope, tmp_path, tmp_path, candidate=compact, timeout=1
        ) as env:
            assert env.get(key) == (str(rows) if role == "scope" else None)
            assert env["IRONMULE_MOE_LOAD"] == "pinned-gguf-v1"
    for i, subject in enumerate(["champion", "champion", "scope"]):
        source = data[subject]
        assert verified[2 * i] == (source["binary"], source.get("strategy"))
        assert verified[2 * i + 1] == (source["binary"], generation_build._NO_CHECK)
    assert len(verified) == 6


@pytest.mark.parametrize("index", [0, 1])
def test_no_cross_wave_borrowing_or_unassigned_control_counts(split, index):  # noqa: F811
    data = _search(split[0], 1)
    assert paired_watch.judge(data)["passed"]
    assert (
        profile_scalar.audit(data)
        == [[[0, 0, 0, 0, 39, 0, 0, 0, 0], [0, 0, 78, 0, 0, 0, 0, 0, 0]]] * 2
    )
    for fault in (
        "rows",
        "stripe",
        "extra",
        "missing",
        "final",
        "zero",
        "reset",
        "short",
        "cross",
        "A",
        "AA",
        "bins",
        "reserved",
        "high",
        "bool",
        "order",
        "shortcopy",
    ):
        bad = deepcopy(data)
        arm = _candidate(bad, index)
        a, b = [
            w["worker"]["prefill"]["scalar_mmvq"]
            for w in arm["result"]["quality_waves"]
        ]
        if fault in ("A", "AA"):
            other = next(
                item for item in bad["rounds"][index]["arms"] if item["name"] == fault
            )
            other["before"]["prefill"]["scalar_mmvq"] = deepcopy(a)
        elif fault == "rows":
            a["rows"] = True
        elif fault == "stripe":
            a["stripe"] = 32
        elif fault == "extra":
            a["extra"] = 0
        elif fault == "missing":
            arm["before"]["prefill"].pop("scalar_mmvq")
        elif fault == "final":
            arm["after"]["prefill"]["scalar_mmvq"]["calls"][2] += 1
        elif fault == "zero":
            a["calls"][4] = 0
        elif fault == "reset":
            b["calls"][4] = 38
        elif fault == "short":
            b["calls"][2] = 0
        elif fault == "cross":
            b["calls"][5] = 1
        elif fault == "bins":
            a["calls"].append(0)
        elif fault == "reserved":
            a["calls"][1] = 1
        elif fault == "high":
            a["calls"][4] = 2**63
        elif fault == "bool":
            a["calls"][4] = True
        elif fault == "order":
            bad["rounds"][index]["arms"].pop()
        else:
            arm["result"]["copy_waves"][-1]["worker"]["prefill"]["scalar_mmvq"][
                "calls"
            ][4] = 39
        with pytest.raises(ValueError):
            profile_scalar.audit(bad)
