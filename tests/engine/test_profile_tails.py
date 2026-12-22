"""Contract of the isolated SM86 sparse-tail generator. No GPU is required."""

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab, profile_panel
from lab.portable_gpu import profile_tails as tails


@pytest.mark.parametrize("factor", (2, 4))
@pytest.mark.parametrize("n", profile_panel.LENGTHS)
def test_complete_work_assignment_before_and_after_empty_experts(n, factor):
    blocks = n + 256 // factor
    assert tails.grid(n, factor) == [blocks, 8, 1, 32, 8, 1, 40992]
    groups = [tails.columns(n, factor, x) for x in range(blocks)]
    assert groups[:n] == [(x,) for x in range(n)]
    assert sorted(j for group in groups for j in group) == list(range(n + 256))
    assert all(len(group) == factor for group in groups[n:])
    # All combinations of live and empty experts must be legal, even when
    # every preceding member is empty and the only live expert is the last.
    for pattern in range(1 << factor):
        active = {n + i for i in range(256) if pattern >> (i // (256 // factor)) & 1}
        selected = [j for group in groups[n:] for j in group if j in active]
        assert sorted(selected) == sorted(active)
    for table in profile_panel.cases(n):
        actual = np.full(8 * n, -1, dtype=int)
        for group in groups:
            for j in group:
                expert, start, end, _ = table[j]
                if start == end:
                    continue
                assert not np.any(actual[start:end] != -1)
                actual[start:end] = expert
        assert np.all(actual >= 0)
        for expert, start, end, _ in table:
            assert np.all(actual[start:end] == expert)


@pytest.mark.parametrize("bad", [True, False, 2.0, 0, 1, 3, 8, "2", "2\n#error"])
def test_unapproved_group_or_geometry_refused(bad):
    with pytest.raises(ValueError):
        tails.grid(62, bad)
    with pytest.raises(ValueError):
        tails.worker(bad)
    with pytest.raises(ValueError):
        tails.grid(bad, 2)
    with pytest.raises(ValueError):
        tails.columns(26, 4, 90)
    with pytest.raises(ValueError):
        tails.generate(b"edited header", 2)


def test_wrong_mangled_name_or_unrelated_code_change_rejected():
    symbol = ".text._Z11im_tail_mmqILi2EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"
    original = {"routed": "stock", "other": "untouched"}
    good = {**original, symbol: "tail"}
    assert tails._target(good, original, 2) == "tail"
    for other in (
        original,
        {**good, "other": "edited"},
        {**good, "extra": "code"},
        {**original, symbol + "x": "tail"},
        {"routed": "stock", symbol: "tail"},
    ):
        with pytest.raises(ValueError):
            tails._target(other, original, 2)
    with pytest.raises(ValueError):
        tails._target(good, original, 4)


@pytest.mark.parametrize(
    "factor,digest",
    [
        (2, "22c887832e71253dd959460c197df4ca6b60212c669ced1d972ea95ab38b92e8"),
        (4, "c0d5579f310bb503d425d5f3c9cba8ef6fb228f658707cc0b4e9ce72fa076bfb"),
    ],
)
def test_stock_kernel_preserved_and_live_tail_barrier(factor, digest):
    source = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not source:
        pytest.skip("pinned llama.cpp 0.3.38 source not configured")
    path = Path(source) / "ggml" / layout_lab.TARGET
    stock = path.read_bytes()
    out = tails.generate(stock, factor)
    assert sha(out) == digest and path.read_bytes() == stock
    assert out.startswith(stock.split(b"struct mmq_args {")[0])
    assert out.endswith(
        stock[
            stock.index(
                b"        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling"
            ) :
        ]
    )
    assert b"if (tile.col_low == tile.col_high) continue;" in out
    assert b"if (i + 1 < count) __syncthreads();" in out
    assert b"&& args.ntj == args.ncols_dst / 8 + 256" in out
    assert b"args.nchannels_x == 256" in out
    assert b"cc == 860" in out and b"args.fusion.glu_op == GGML_GLU_OP_SWIGLU" in out
    for n in profile_panel.LENGTHS:
        assert f"args.ncols_dst == {8 * n}".encode() in out
    with pytest.raises(ValueError):
        tails.generate(out, factor)


@pytest.mark.parametrize("n", profile_panel.LENGTHS)
def test_route_frame_is_three_little_endian_permutations(n):
    plain = profile_panel.payload(n)
    assert tails.payload(n) == plain
    routed = tails.payload(n, route_ids=True)
    assert routed[: len(plain)] == plain
    slots = n * 8
    ids = np.frombuffer(routed[len(plain) :], "<u4").reshape(3, slots)
    for i, row in enumerate(ids):
        assert np.array_equal(np.sort(row), np.arange(slots))
        assert np.array_equal(row, (37 * np.arange(slots) + 97 * i) % slots)
    assert tails.worker() == profile_panel.worker()
    with pytest.raises(ValueError):
        tails.worker(2, route_ids=1)


@pytest.mark.parametrize("name", tails.ARMS)
def test_native_worker_rejects_bad_permutations_before_output(name):
    """Opt-in, freshly built, trusted local host workers only."""
    root = os.environ.get("IRONMULE_TEST_MMQ_TAIL_BUILD")
    if not root:
        pytest.skip("routed MMQ CPU workers not configured")
    root = Path(root)
    n = 26
    plain = profile_panel.payload(n)
    valid = tails.payload(n, route_ids=True)
    slots = 8 * n

    def change(index, value):
        out = bytearray(valid)
        struct.pack_into("<I", out, len(plain) + 4 * index, value)
        return out

    def host(payload):
        return subprocess.run(
            [root / name, "--host"],
            input=payload,
            check=False,
            capture_output=True,
            timeout=30,
            env={"CUDA_VISIBLE_DEVICES": "-1", "LC_ALL": "C"},
        )

    for bad in (
        plain,
        valid[:-1],
        valid + b"!",
        change(0, 37),
        change(slots, 0xFFFFFFFF),
        change(2 * slots + 1, slots),
        change(3 * slots - 1, 194),
    ):
        run = host(bad)
        assert run.returncode == 2 and not run.stdout and b"Invalid MMQ" in run.stderr
    # The reference is in logical order even when the destination map changes.
    ids = [(j + i) % slots for i in (3, 0, 1) for j in range(slots)]
    run = host(plain + struct.pack(f"<{3 * slots}I", *ids))
    assert run.returncode == 0 and run.stdout == (root / "26.host").read_bytes()
