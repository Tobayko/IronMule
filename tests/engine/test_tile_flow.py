"""Distinguish footprint, rotation, prefetch and reuse after the last read."""

import pytest

from ironmule import tile_flow as f


def test_controls_preserve_demand_and_isolate_the_extra_fence():
    for width in (8, 16):
        data = f.verify_width(width)
        assert (
            not data["device_execution"]
            and not data["adopt"]
            and data["elapsed_ns"] is None
        )
        assert [row["from_global"] for row in data["nonempty"]] == [
            18 * i for i in range(1, width + 1)
        ]
        rows = data["controlled_states"]
        for panel in (rows[:5], rows[5:]):
            direct, reserve, rotate, ahead, merged = (row["plan"] for row in panel)
            assert direct["timeline"] == reserve["timeline"]
            assert (
                reserve["used_bytes"]
                == direct["allocation_bytes"]
                < reserve["allocation_bytes"]
            )
            assert (
                rotate["allocation_bytes"]
                == reserve["allocation_bytes"]
                == merged["used_bytes"]
            )
            assert [
                v["timeline"]["potential_overlap"]
                for v in (direct, reserve, rotate, ahead, merged)
            ] == [0, 0, 0, 7, 7]
            assert [
                v["timeline"]["barriers"]
                for v in (direct, reserve, rotate, ahead, merged)
            ] == [16, 16, 16, 16, 8]
            steps = ahead["timeline"]["steps"]
            assert [
                s
                for i, s in enumerate(steps)
                if not (i and s[0] == "barrier" and steps[i - 1][0] == "consume")
            ] == merged["timeline"]["steps"]
            assert merged["timeline"]["actual_overlap_ns"] is None


def test_partial_stripes_and_no_speculative_pointer_when_entire_stripe_is_dead():
    for live in (1, 7, 8, 9, 15, 16):
        sends = list(f.right_copies(16, live))
        reads = list(f.right_operands(16))
        good = f.bind_right(16, live, sends, reads)
        assert good["filled"] == (16 - live) * 18 and good["words_per_warp"] == 1152
        if live <= 8:
            assert all(s[4:] == (0, False) for s in sends[144:])
        if live != 16:
            i = next(i for i, s in enumerate(sends) if not s[-1] and s[0])
            sends[i] = (*sends[i][:4], live * 36, False)
            with pytest.raises(ValueError, match="source"):
                f.bind_right(16, live, sends, reads)


def test_second_stripe_cannot_read_the_first_or_omit_a_provider():
    def bad(copies, reads):
        with pytest.raises(ValueError):
            f.bind_right(16, 11, copies, reads)

    copies = list(f.right_copies(16, 11))
    reads = list(f.right_operands(16))
    for role in ("B", "scale0", "scale1"):
        i = next(
            i
            for i, item in enumerate(reads)
            if item[0] == role and item[1] == 1 and item[3] == 31
        )
        record = reads[i]
        for offset in (-288, 1, -1):
            bad(
                copies,
                reads[:i] + [(*record[:-1], record[-1] + offset)] + reads[i + 1 :],
            )
        bad(copies, reads[:i] + reads[i + 1 :])
    bad(copies[:-1], reads)
    bad(copies + [copies[0]], reads)
    bad(copies, reads + [reads[-1]])
    with pytest.raises(ValueError):
        list(f.right_copies(True, 1))
    with pytest.raises(ValueError):
        list(f.right_copies(8, 0))


def test_all_mma_rows_use_the_same_four_pairs_of_columns():
    # ggml tile<16,8,int>, I-major. The fifth lane starts a new row
    # at column zero. Mixing I and J would cross a panel at lane 16.
    for width in (8, 16):
        for role, stripe, step, lane, ptr in f.right_operands(width):
            if role == "B":
                continue
            base = (0, 2, 4, 6) * 8
            col = base[lane] + 8 * stripe + int(role[-1])
            half = 0 if step < 4 else 1
            assert divmod(ptr, 36) == (width * half + col, step % 4)
