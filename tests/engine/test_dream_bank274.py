"""Mechanism-specific falsifiers for the packed MMQ intervention."""

import zlib

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_bank274 as search
from lab.portable_gpu import dream_bank275 as cuda
from lab.portable_gpu import dream_bank277 as change
from lab.portable_gpu import dream_bank278 as inputs
from lab.portable_gpu import dream_bank280 as machine
from lab.portable_gpu import dream_bank281 as audit


def test_fused_writers_and_matrix_lane_providers_have_a_common_bijection():
    plan = search.lower()
    assert len({tuple(p) for _, p in search.matrix_maps()}) == 168
    assert plan["xor_by_row"] == list(range(8))
    assert search.conflicts([23] * 32) == 1
    assert search.conflicts(32 * i for i in range(32)) == 32
    # In a packed row each address holds one low and one high nibble vector.
    for arm in search.ARMS[1:]:
        layout = search.layout(arm)
        stride = layout["row_stride"]

        def index(r, j, stride=stride, layout=layout):
            return stride * r + 4 * (
                j ^ (plan["xor_by_row"][r % 8] if layout["permuted"] else 0)
            )

        q = {index(r, j) + k for r in range(128) for j in range(8) for k in range(4)}
        dm = {
            layout["coefficient_base"]
            + (
                search.coefficient(plan["coefficient_order"], r, g)
                if layout["separate"]
                else stride * r + g
            )
            for r in range(128)
            for g in range(8)
        }
        assert len(q) == 4096 and len(dm) == 1024 and not q & dm
        assert max(q | dm) + search.HEADER < layout["shared_bytes"] // 4
        for warp in range(8):
            for pair in range(4):
                providers = [
                    index(16 * warp + t % 16, 2 * pair + t // 16) for t in range(32)
                ]
                for base in range(0, 32, 8):
                    assert {
                        v % 32
                        for i in providers[base : base + 8]
                        for v in range(i, i + 4)
                    } == set(range(32))
    with pytest.raises(ValueError, match="different search"):
        cuda.addresses("permuted", {**plan, "xor_masks": [0, 1, 2]})


def test_same_lane_elimination_cannot_combine_different_rows_or_columns():
    for side in ("row", "column"):
        factor = change.factors(side)
        for t in range(32):
            for l, k in enumerate(factor["use"]):
                direct = (t // 4 + 8 * (l // 2), 2 * (t % 4) + l % 2)
                assert (
                    change.dependence(side, t, factor["read"][k])
                    == direct[side == "column"]
                )
    with pytest.raises(ValueError, match="observation"):
        change.propose(zlib.compress(b"bar.sync cvt.f32.f16 bar.sync"), b"x")


def test_unknown_lengths_cover_every_tail_without_token_or_expert_swaps():
    widths = []
    experts = set()
    for i in range(inputs.REAL, inputs.CASES):
        ids, hot, x = inputs.artificial(i)
        row = inputs.choose(i, ids, hot)
        assert np.isfinite(x).all() and len(ids) == 8 * len(x)
        assert len(set(row["dst"])) == row["width"]
        assert all(ids[d] == hot for d in row["dst"])
        widths.append(row["width"])
        experts.add(hot)
    assert widths == list(range(1, 9)) * 3 and {0, 255} <= experts
    with pytest.raises(ValueError):
        inputs.choose(48, b"\0" * 16, 0)
    with pytest.raises(ValueError):
        inputs.choose(0, bytes(range(16)), 0)


def test_machine_listing_must_preserve_bytes_positions_and_architecture():
    data = bytes(range(16))
    info = {"code": sha(data), "bytes": len(data)}
    fixture = (
        machine.HEAD
        + "\n /*0000*/   NOP;  /* 0x0706050403020100 */\n /* 0x0f0e0d0c0b0a0908 */\n"
    ).encode()
    assert machine.parse(fixture, info) == [("", "NOP", [""])]
    for before, after in [(b"0000", b"0010"), (b"SM86", b"SM89"), (b"0f0e", b"0e0f")]:
        with pytest.raises(ValueError):
            machine.parse(fixture.replace(before, after), info)
    with pytest.raises(ValueError):
        machine.body([("", "BRA", ["0x0"])])


def test_shared_global_copy_is_not_an_atomic_reduction():
    arm = "packed"
    copy = b"cp.async.cg.shared.global X, Y, 16, dead;"
    # Isolate the opcode recognizer from the sealed code identity check.
    fragment = (
        b".entry "
        + cuda.symbol(arm)[6:].encode()
        + b"() "
        + copy * 5
        + b"cp.async.commit_group;cp.async.wait_group 0;"
        + b"ld.global " * 9
        + b"st.shared " * 5
        + b"bar.sync;"
        + b"ldmatrix. " * 4
        + b"mma.sync. " * 8
        + b"ld.shared " * 48
        + b"fma. " * 64
        + b"cvt.f32.f16 " * 128
        + b"bar.sync;"
        + b"ld.shared " * 6
        + b"st.global " * 6
        + b"fma. " * 2
    )
    assert audit.ptx(fragment, arm) == 128
    for extra in (
        b"red.global.add.u32",
        b"red.shared.max.u32",
        b"atom.global.add",
        b"trap;",
        b"ld.local.u64",
    ):
        with pytest.raises(ValueError, match="PTX scope"):
            audit.ptx(fragment + b" @p " + extra, arm)
    with pytest.raises(ValueError, match="async order"):
        audit.ptx(fragment.replace(b"wait_group 0", b"wait_group 1"), arm)
