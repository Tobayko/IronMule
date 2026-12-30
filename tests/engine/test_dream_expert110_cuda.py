"""Static contracts only, no device execution or deployment."""

import pytest

from lab.portable_gpu import dream_expert110_cuda as gen


def test_foreign_diagnosis_is_not_a_source():
    with pytest.raises(ValueError, match="V109"):
        gen.generate(b"", b'{"hardware":"RTX A6000"}\n', "async")
    with pytest.raises(ValueError, match="unknown arm"):
        gen._loop("stock")


def test_exact_guard_leaves_all_other_activations_on_stock():
    dispatch = gen._dispatch()
    assert dispatch.startswith("#ifdef IRONMULE_V110_OFFLINE\n")
    assert dispatch.endswith("#endif\n")
    assert dispatch.count("args.ncols_dst ==") == 1
    assert "args.ncols_dst == 880 && args.ntj == 366" in dispatch
    assert "block_dims, 41248, stream" in dispatch
    assert gen.routes._EXTRA in dispatch
    for term in (
        "J == 8",
        "!fallback",
        "has_fusion",
        "GGML_TYPE_Q4_K",
        "GGML_PREC_Q8",
        "cc == 860",
        "nbytes_shared == 40992",
        "args.ncols_x == 2048",
        "args.nrows_x == 512",
        "args.ids_dst && args.tile_spec",
        "args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0",
    ):
        assert term in dispatch


def test_one_group_all_warps_wait_before_consuming_both_halves():
    async_loop = gen._loop("async")
    masked = gen._loop("masked")
    for body in (async_loop, masked):
        assert body.count("__syncthreads();") == 2
        assert body.count("vec_dot(") == 2
        assert "int * target = tile_y + 4 * v;" in body
        assert "valid ? 4 * col : 0" in body
        first, reads, last = body.split("__syncthreads();")
        assert "load_tiles(" in first
        assert reads.splitlines()[1:3] == [
            "        vec_dot(tile_x, tile_y, sum, 0);",
            "        vec_dot(tile_x, tile_y + 288, sum, MMQ_TILE_NE_K);",
        ]
        assert last.strip() == "}"
    assert "cp.async" not in masked
    assert "make_int4(0,0,0,0)" in masked
    order = [
        "cp.async.cg",
        "cp.async.commit_group",
        "load_tiles(",
        "cp.async.wait_group 0",
        "__syncthreads",
    ]
    positions = [async_loop.index(word) for word in order]
    assert positions == sorted(positions)
    assert async_loop.count("cp.async.") == 3
    assert async_loop.index("cp.async.commit_group") > async_loop.index("\n        }\n")


def test_both_shared_slabs_and_last_source_vector():
    # Exhaustively check widths at the end of the compact 880-slot input.
    assert gen.SHARED == 40992 + 4 * (576 - 512)
    assert gen.bounded.footprint()["highest_index"] == 287
    for width in range(1, 9):
        for depth in range(8):
            consumed = set()
            for v in range(144):
                part, column = divmod(v, 72)
                live = column < 9 * width
                address = (
                    (2 * depth + part) * 880 * 36
                    + (880 - width) * 36
                    + (4 * column if live else 0)
                )
                assert address % 4 == 0 and 0 <= address <= 16 * 880 * 36 - 4
                assert 8 <= 8 + 4 * v <= 584 - 4
                if live:
                    consumed.add(address)
            assert consumed == {
                (2 * depth + half) * 880 * 36 + slot * 36 + 4 * vector
                for half in (0, 1)
                for slot in range(880 - width, 880)
                for vector in range(9)
            }


def test_native_inventory_rejects_replaced_controls_and_aliases():
    stock = {"routed": "original", **{str(k): str(k) for k in range(127)}}
    trial = {**stock, gen.SYMBOL: "new"}
    assert gen.inspect(stock, trial) == "new"
    for damaged in (
        stock,
        {**trial, "routed": "edit"},
        {**trial, gen.SYMBOL: "original"},
        {**trial, "extra": "entry"},
    ):
        with pytest.raises(ValueError):
            gen.inspect(stock, damaged)


def test_fusion_reads_both_weight_halves_and_emits_half_the_rows():
    for mode in gen.ARMS:
        loop = gen._loop(mode)
        assert "I == 128 && I/2 == 64" in loop
        assert "blocks_per_iter == 1" in loop
        assert loop.count("load_tiles(x, x_gate, tile_x,") == 1
    assert "has_fusion" in gen._dispatch()
