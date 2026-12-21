"""Falsify route reconstruction, independent arithmetic and MMQ evidence guards."""
from __future__ import annotations

import copy
import itertools
import os
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab as lab
from lab.portable_gpu import layout_oracle as oracle
from lab.portable_gpu.route_fixture import reconstruct


def _forward(counts):
    # Use the upstream seam loop, independent of the inverse solver.
    assert len(counts) == 256 and sum(counts) == 2384
    table = [[0, 0, 0, 0] for _ in range(405)]
    start = 0
    for expert, count in enumerate(counts):
        low, high = start, start + min(16, count)
        while high > ((low + 15) // 16) * 16:
            table[(low + 15) // 16] = [expert, low, high, 0]
            low, high = high, min(high+16, start+count)
        table[149 + expert] = [expert, low, high, 0]
        start += count
    return table


def _labels(table):
    return [e if high > low else None for e, low, high, _ in table]


def test_exact_cover_inverting_empty_ragged_and_full_expert_tiles():
    counts = [0, 1, 298, 256, 2, 17] + [10]*181 + [0]*69
    labels = _labels(_forward(counts))
    table = reconstruct(labels)
    ends = [0, *(row[2] for row in table[149:])]
    inferred = [b-a for a, b in itertools.pairwise(ends)]
    assert max(inferred) <= 298 and min(inferred) >= 0
    assert _forward(inferred) == table and _labels(table) == labels
    for invalid in ([None]*405, [True, *labels[1:]], labels[:-1], [0]*149 + [None]*256,
                    [*labels[:149], 255, *labels[150:]], [1, 2, 1, *labels[3:]]):
        with pytest.raises(ValueError):
            reconstruct(invalid)


def test_source_pin_covers_nested_includes_before_compiling(tmp_path):
    src = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not src:
        pytest.skip("pinned llama.cpp headers required")
    headers = lab._headers(Path(src))
    for name, body in headers.items():
        p = tmp_path / "ggml" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    (tmp_path / "ggml/src/ggml-cuda/mmq-load-tiles.cuh").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="inventory"):
        lab._headers(tmp_path)


def test_isolated_environment_and_timeout_cleanup(monkeypatch, tmp_path):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/untrusted")
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", "unexpected")
    script = "import os;print(os.getenv('LD_LIBRARY_PATH'),os.getenv('NVCC_PREPEND_FLAGS'))"
    assert lab._run([sys.executable, "-c", script], tmp_path, device=True) == b"None None\n"
    # An exited compiler may leave a descendant holding stdout. Model the
    # reaped leader explicitly to avoid orphaning a child on minimal CI hosts.
    child = MagicMock()
    child.__enter__.return_value = child
    child.poll.return_value = 0
    child.returncode = 0
    child.communicate.side_effect = subprocess.TimeoutExpired("compiler", 1)
    kill = MagicMock()
    monkeypatch.setattr(lab.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(os, "killpg", kill)
    with pytest.raises(subprocess.TimeoutExpired):
        lab._run(["compiler"], tmp_path, timeout=1)
    kill.assert_called_once_with(child.pid, lab.signal.SIGKILL)
    child.wait.assert_called_once_with()


def _periods():
    return [[{"name": name, "outputs": {"device.f32": "1"*64},
              "timings": [{"launch": [*((3240, 1) if name == "B" else (405, 8)), 1, 32, 8, 1, 42048],
                           "us": [value]*41} for _ in range(3)]}
             for name, value in zip(order, values, strict=True)]
            for order, values in zip(oracle.ORDERS, ((10., 8., 9.), (12., 11., 10.)), strict=True)]


def test_dispatch_requires_measured_changed_grid_and_faster_control_in_both_orders():
    data = _periods()
    result = oracle.comparisons(data, (0, 1, 2), {"device.f32": "1"*64}, True)
    assert result["serving_authorized"] is False
    for period, gain in zip(result["comparisons"], (1/9, -.2), strict=True):
        assert len(period) == 3 and all(item["relative_gain"] == pytest.approx(gain) for item in period)
    for key, value in (("launch", [405, 8, 1, 32, 8, 1, 42048]), ("launch", [3240, True, 1, 32, 8, 1, 42048]),
                       ("us", [1.]*40), ("us", [1.]*40 + [True]), ("us", [1.]*40 + [np.nan])):
        bad = copy.deepcopy(data)
        bad[1][0]["timings"][1][key] = value
        with pytest.raises(ValueError):
            oracle.comparisons(bad, (0, 1, 2), {"device.f32": "1"*64}, True)
    data[1][0]["outputs"]["device.f32"] = "2"*64
    with pytest.raises(ValueError, match="digest"):
        oracle.comparisons(data, (0, 1, 2), {"device.f32": "1"*64}, True)
    with pytest.raises(ValueError):
        oracle.comparisons(data[:1], (0, 1, 2), {"device.f32": "1"*64}, True)
    with pytest.raises(ValueError, match="offline"):
        oracle.comparisons([data[0][:2]], (0, 1, 2), {"device.f32": "1"*64}, False)


def test_identity_truncation_and_scattered_interior_output_corruption():
    uid = uuid.uuid4()
    hw = {"device_sha256": sha(("GPU-" + str(uid)).encode())}
    with pytest.raises(ValueError, match="different device"):
        oracle.parse(bytes(16), hw)
    with pytest.raises(ValueError, match="truncated"):
        oracle.parse(uid.bytes, hw)
    reference = np.arange(3*2384*512, dtype="<f4").reshape(3, 2384, 512)
    device = np.empty_like(reference)
    for i in range(3):
        device[i, (37*np.arange(2384) + 97*i) % 2384] = reference[i]
    blobs = {"host.f32": reference.tobytes(), "device.f32": device.tobytes()}
    oracle.check_numerics(blobs, reference, True)
    for bad in (-1., np.nan):
        device[1, 97, 25] = bad
        blobs["device.f32"] = device.tobytes()
        with pytest.raises(ValueError):
            oracle.check_numerics(blobs, reference, True)
    with pytest.raises(ValueError):
        oracle.check_numerics(blobs, reference, False)


def test_native_launch_guards_and_mapping_on_host(tmp_path):
    """Compile the actual injected host and device clauses with CPU block coordinates."""
    import shutil

    from ironmule import expert_layout

    compiler = shutil.which("c++")
    tree = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not compiler or not tree:
        pytest.skip("requires pinned llama.cpp and a host compiler")
    stock = (Path(tree) / "ggml" / lab.TARGET).read_bytes()
    chunks = ["""
#include <cassert>
#include <vector>
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
};
constexpr int GGML_CUDA_CC_AMPERE_GA10X = 860, GGML_TYPE_Q4_K = 12;
struct Params { bool ids_dst; int ntj; };
"""]
    # The second expression has a ragged strip on the observed launch.
    for n, bits in enumerate(((0, 1, 2), (1, 4, 5))):
        source = expert_layout.generate(stock, bits).decode()
        host = source[source.index("        dim3 im_grid"):source.index("        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<im_grid")]
        device = source[source.index("        int jt = blockIdx.x;"):].split("#endif // defined(GGML_USE_HIP)", 1)[0]
        chunks.append("""
namespace unit_NUMBER {
template<bool has_fusion, int type, int J>
dim3 grid(int cc, int nti, Params args) {
    const int ntzw = 1;
    const dim3 block_nums_xy_tiling(args.ntj, nti, ntzw);
    HOST_BODY
    return im_grid;
}
template<bool has_fusion, int type, int J>
void map(dim3 gridDim, dim3 blockIdx, bool ids_dst, dim3 ntj, std::vector<int> & count) {
    DEVICE_BODY
    assert(it >= 0 && it < 8 && jt >= 0 && jt < int(ntj.z));
    if (gridDim.x == ntj.z) assert(it == int(blockIdx.y) && jt == int(blockIdx.x));
    ++count[it*ntj.z+jt];
}
void run() {
    for (int cc : {800, 860, 890}) {
        for (bool moe : {true, false}) {
            for (int width : {1, 405, 4096, 4097}) {
                const Params args {moe, width};
                auto launch = grid<true,12,16>(cc,8,args);
                const bool change = cc == 860 && moe && width <= 4096;
                assert(launch.z == 1 && launch.y == (change ? 1 : 8));
                assert(launch.x == (change ? ((width+STRIP-1)/STRIP)*STRIP*8 : width));
                std::vector<int> count(8*width);
                for (unsigned y=0; y<launch.y; ++y)
                    for (unsigned x=0; x<launch.x; ++x)
                        map<true,12,16>(launch,{x,y},moe,{0,0,unsigned(width)},count);
                for (int visits : count) assert(visits == 1);
                assert((grid<false,12,16>(cc,8,args).y == 8));
                assert((grid<true,13,16>(cc,8,args).y == 8));
                assert((grid<true,12,24>(cc,8,args).y == 8));
                assert((grid<true,12,16>(cc,7,args).y == 7));
            }
        }
    }
}
}
""".replace("NUMBER", str(n)).replace("HOST_BODY", host).replace("DEVICE_BODY", device)
           .replace("STRIP", str(1 if n == 0 else 8)))
    chunks.append("int main() { unit_0::run(); unit_1::run(); }")
    src, exe = tmp_path / "guard.cpp", tmp_path / "guard"
    src.write_text("\n".join(chunks))
    subprocess.run([compiler, "-std=c++17", str(src), "-o", str(exe)], timeout=20, check=True)
    subprocess.run([str(exe)], timeout=10, check=True)
