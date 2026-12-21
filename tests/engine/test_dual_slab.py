"""Check the generated activation slabs and their private build binding."""

import os
import shutil
import subprocess
import sys

import pytest
from test_layout_codegen import BITS, original, tree  # noqa: F401

from ironmule import layout_codegen as code
from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab

SHORT = (0, 1, 4)


def test_dual_pins_are_opt_in_and_disjoint(original):  # noqa: F811
    stock = original[0][layout_lab.TARGET]
    assert code.DUAL_DIGESTS.keys() == code.SHORT_DIGESTS.keys()
    pins = set(code.DUAL_DIGESTS.values())
    assert len(pins) == len(code.SHORT_DIGESTS)
    assert pins.isdisjoint([*code.DIGESTS.values(), *code.SHORT_DIGESTS.values()])
    for (bits, short), pin in code.DUAL_DIGESTS.items():
        legacy = code.generate(stock, bits, short_bits=short)
        dual = code.generate(stock, bits, short_bits=short, dual=True)
        assert sha(legacy) == code.SHORT_DIGESTS[bits, short]
        assert sha(dual) == pin == code.digest(bits, short_bits=short, dual=True)
        assert b"dual_slab" not in legacy
        assert dual.count(code._INCREMENT) == legacy.count(code._INCREMENT) == 1
        assert dual.count(b"atomicAdd(&im_short_mmq_launches") == 1
    for invalid in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match="dual activation slabs"):
            code.digest(BITS, short_bits=SHORT, dual=invalid)
    with pytest.raises(ValueError, match="dual activation slabs"):
        code.generate(stock, BITS, dual=True)


def test_exact_guard_and_staging_preserve_the_two_dot_products(original, tmp_path):  # noqa: F811
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host compiler required")
    stock = original[0][layout_lab.TARGET]
    generated = code.generate(stock, BITS, short_bits=SHORT, dual=True).decode()
    guard = generated.split("        if constexpr (has_fusion && !fallback && type == GGML_TYPE_Q4_K &&", 1)[1]
    guard = guard.split("                const int dual_shared", 1)[0]
    assert "prec_src1 == GGML_PREC_Q8 && (J == 8 || J == 16)" in guard
    assert "cc == GGML_CUDA_CC_AMPERE_GA10X && args.ids_dst && im_grid.x != args.ntj" in guard
    assert "args.nrows_x == 512 && args.ncols_x == 2048" in guard
    assert generated.count("<<<im_grid, block_dims, dual_shared, stream>>>") == 1

    # Execute the generated staging code with one host thread and the same
    # 128/256-step pointer arithmetic. A dummy dot verifies the slab contents
    # and makes both order and synchronization count observable.
    staging = generated.split("    if constexpr (dual_slab) {", 1)[1].split("\n    if (fixup) {", 1)[0]
    source = r"""
#include <array>
#include <cassert>

template<bool dual_slab>
std::array<int, 16> compare() {
    constexpr int J = 8, MMQ_TILE_Y_K = 36, MMQ_TILE_NE_K = 128;
    constexpr int warp_size = 1, nwarps = 1, qk = 256, blocks_per_iter = 1;
    constexpr int kb0_start = 0, kb0_stop = 8, ncols_y = 10, ne_block = 128, sz = 36;
    constexpr int y_slab = J*MMQ_TILE_Y_K;
    int data[3*y_slab] = {};
    int * tile_y = data;
    int * tile_y_second = data + y_slab;
    int * tile_x = data + (dual_slab ? 2 : 1)*y_slab;
    int activations[16*ncols_y*sz];
    for (unsigned i = 0; i < sizeof(activations)/sizeof(int); ++i) activations[i] = i;
    const int * y = activations;
    int x = 0, x_gate = 0, offset_x = 0, tile_x_i_max = 0, stride_row_x = 0;
    struct { int x = 0, y = 0; } threadIdx;
    std::array<int, 16> sum = {};
    int reads = 0, barriers = 0;
    auto __syncthreads = [&] { ++barriers; };
    auto load_tiles = [](int, int, int * dst, int depth, int, int) { dst[0] = 100000 + depth; };
    auto vec_dot = [&](const int * weight, const int * activation, auto & out, int k) {
        assert(weight[0] == 100000 + reads/2);
        assert(k == (reads % 2)*128);
        assert(barriers == (dual_slab ? (reads/2)*2 + 1 : reads*2 + 1));
        for (int i = 0; i < J*MMQ_TILE_Y_K; ++i) assert(activation[i] == reads*ncols_y*sz + i);
        out[reads++] = activation[0] + weight[0];
    };
    if constexpr (dual_slab) {
""" + staging + r"""
    assert(reads == 16 && barriers == (dual_slab ? 16 : 32));
    return sum;
}

int main() { assert(compare<true>() == compare<false>()); }
"""
    unit, executable = tmp_path / "staging.cpp", tmp_path / "staging"
    unit.write_text(source)
    subprocess.run([compiler, "-std=c++17", "-O2", str(unit), "-o", str(executable)], check=True, timeout=20)
    subprocess.run([str(executable)], check=True, timeout=10)


def test_interrupted_dual_template_is_recovered_by_its_own_pin(tree, original):  # noqa: F811
    target = tree / code.TARGET
    cmd = """
import os
import sys
from pathlib import Path
from ironmule import layout_codegen as c
from lab.portable_gpu import layout_lab
tree = Path(sys.argv[1])
with c.specialize(tree, layout_lab._headers(tree), (0, 1, 2), short_bits=(0, 1, 4), dual=True):
    os._exit(23)
"""
    run = subprocess.run([sys.executable, "-c", cmd, os.fspath(tree)], check=False, timeout=15)
    assert run.returncode == 23
    binding = code.digest(BITS, short_bits=SHORT, dual=True)
    assert binding in target.read_text()
    assert sha((target.parent / "ironmule-q4" / "mmq.cuh").read_bytes()) == binding
    code.recover(tree)
    assert target.read_bytes() == original[1]
    assert target.stat().st_mode & 0o777 == 0o644
    assert list(target.parent.iterdir()) == [target]
