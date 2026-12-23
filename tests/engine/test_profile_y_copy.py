"""Offline geometry, nomination and rollback checks. No target execution."""

from __future__ import annotations

import pytest

from lab.portable_gpu import profile_y_copy as y


def test_all_mma_operands_survive_both_partial_warp_copies():
    info = y.footprint()
    assert info == {
        "highest_index": 287,
        "scale_words": 32,
        "data_words": 256,
        "previous_words": 512,
        "retained_words": 288,
        "x_word_offset": 520,
    }
    # Independent reference, enumerated from the eight 36-word activation blocks.
    within = {36 * j + k for j in range(8) for k in range(36)}
    assert within == {
        i + base
        for base in (0, 256)
        for i in range(256)
        if base + i < info["retained_words"]
    }
    assert max(within) + 8 < info["x_word_offset"]
    for rows in y.profile_feedback.ROWS:
        for active in range(1, 9):
            # The last partial tile still reads all eight input columns.
            start = 8 * rows - active
            for half in range(16):
                offset = (half * 8 * rows + start) * 36
                end = offset + info["retained_words"]
                before = range(offset, offset + info["previous_words"])
                assert all(offset + i in before and offset + i < end for i in within)
                assert end - 1 == (half * 8 * rows + start + 8) * 36 - 1


@pytest.mark.parametrize("data", [b"", b"untrusted", bytearray(b"other"), "text"])
def test_unpinned_header_never_rewritten(data):
    with pytest.raises(ValueError, match="unexpected J8 parent"):
        y.specialize(data)


def test_graph_capture_only_changes_expected_device_symbol():
    old = y.profile_fixed.worker(y.profile_fixed.MODE)
    assert old.count(b"im_fixed_mmq<8>") == 1
    assert y.worker() == old.replace(b"im_fixed_mmq<8>", b"im_bounded_mmq<8>")


@pytest.mark.parametrize(
    "change", ["prior", "alias", "extra", "missing", "routed", "unrelated", "same"]
)
def test_only_one_distinct_device_section_may_change(change):
    original = {"routed": y.STOCK, "unused": "other"}
    previous = {**original, y.profile_fixed.SYMBOL: y.PREVIOUS}
    candidate = {**original, y.SYMBOL: "experiment"}
    assert y._target(original, previous, candidate) == "experiment"
    if change == "prior":
        previous[y.profile_fixed.SYMBOL] = "fake"
    if change == "alias":
        candidate[y.SYMBOL] = y.PREVIOUS
    if change == "extra":
        candidate["new"] = "unknown"
    if change == "missing":
        del candidate["unused"]
    if change == "routed":
        candidate["routed"] = "fake"
    if change == "unrelated":
        candidate["unused"] = "fake"
    if change == "same":
        candidate[y.SYMBOL] = y.STOCK
    with pytest.raises(ValueError):
        y._target(original, previous, candidate)


@pytest.mark.parametrize(
    "mutation",
    [
        "authority",
        "grid",
        "g2",
        "protocol",
        "blocks",
        "other-order",
        "single",
        "investigation",
    ],
)
def test_only_recurrent_diagnostic_may_reach_compiler(tmp_path, monkeypatch, mutation):
    obs = {
        "kind": y.profile_feedback.KIND,
        "serving_authorized": False,
        "g2": False,
        "cells": 198,
        "qualification_required": True,
        "scope": {"build": y.profile_trial.PREFIX_BUILD, "receipt": "e" * 64},
        "next_investigation": "compare-launch-orders",
        "targets": [
            {
                "rows": 29,
                "blocks": 2,
                "failures": [
                    {"reversed_order_gain": 0.1},
                    {"reversed_order_gain": 0.15},
                ],
            },
            {"rows": 35, "blocks": 1, "failures": [{"reversed_order_gain": 0.2}]},
        ],
    }
    assert y._plan(obs)["diagnostic_first"] == [29, 35]
    if mutation == "authority":
        obs["serving_authorized"] = True
    if mutation == "grid":
        obs["cells"] = 180
    if mutation == "g2":
        obs["g2"] = True
    if mutation == "protocol":
        obs["scope"]["build"] = "c" * 64
    if mutation == "blocks":
        obs["targets"][0]["blocks"] = 1
    if mutation == "other-order":
        obs["targets"][1]["failures"][0]["reversed_order_gain"] = 0
    if mutation == "single":
        obs["targets"].pop()
    if mutation == "investigation":
        obs["next_investigation"] = "isolate-failed-cells"

    def replay(*args, restart):
        assert restart is True
        return obs

    monkeypatch.setattr(y.profile_feedback, "replay", replay)
    monkeypatch.setattr(
        y.layout_lab, "_headers", lambda *a: pytest.fail("reached build")
    )
    with pytest.raises(ValueError):
        y.build(None, None, None, None, None, tmp_path / "attempt")
    assert not (tmp_path / "attempt").exists()


def test_private_clone_preserves_all_original_source_line_numbers(monkeypatch):
    # Model the generic helper and a line-sensitive consumer before fixed J8.
    # Moving the clone directly after the helper changed 42 stock text sections.
    helper = (
        "template <ggml_type type, int J, bool fallback, bool fixup, "
        "ggml_prec prec_src1, bool has_fusion>\n"
        "void mul_mat_q_process_tile() {\n"
        "    for (int kb0 = kb0_start; kb0 < 8; ++kb0) {\n"
        + (y._COPY + "\n        __syncthreads();\n        __syncthreads();\n") * 2
        + "    }\n}\n"
    )
    original = helper + "void existing_kernel() {\n    NO_DEVICE_CODE;\n}\n"
    parent = (original + y.profile_fixed._KERNEL + "im_fixed_mmq<8>();\n").encode()
    monkeypatch.setattr(y, "PARENT", y.sha(parent))
    child = y.specialize(parent).decode()
    assert child.startswith(original)
    clone, wrapper = child[len(original) :].split("template<int J>\n")
    guarded = "                if (l < J * MMQ_TILE_Y_K) { tile_y[l] = by0[l]; }"
    assert clone.count(guarded) == 2
    assert clone.count("__syncthreads();") == 4
    assert (
        clone.replace(y._PRIVATE, "mul_mat_q_process_tile")
        .replace(y._GUARD, "")
        .replace(guarded, y._COPY)
        == helper + "\n"
    )
    assert wrapper.count("im_process_bounded_y<GGML_TYPE_Q4_K, J,") == 1
    assert "mul_mat_q_process_tile" not in wrapper
    assert wrapper.count("im_bounded_mmq") == 2


def test_last_tile_uses_pinned_service_allocator_not_worker_slack(
    tmp_path, monkeypatch
):
    src = tmp_path / "ggml/src/ggml-cuda/mmq.cu"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="allocator"):
        y._padding(tmp_path)
    monkeypatch.setattr(y, "ALLOCATOR", y.sha(b"fixture"))
    observed = y._padding(tmp_path)
    assert observed["available_bytes"] == 2 * 1024
    assert observed["required_bytes"] == 7 * 36 * 4
    src.write_bytes(b"fixture\n")
    with pytest.raises(ValueError, match="allocator"):
        y._padding(tmp_path)


@pytest.mark.parametrize("offset", [0, 952, 968, 996, 1032, 1040, 1068, None])
def test_native_image_must_be_inside_the_only_target_record(monkeypatch, offset):
    import struct

    stub = bytes(952)
    monkeypatch.setattr(y, "_CUDA_STUB", y.sha(stub))
    code = b"arm-1234"
    raw = bytearray(stub + bytes(169))
    struct.pack_into("<IHHQ", raw, 952, 0xBA55ED50, 1, 16, len(raw) - 968)
    struct.pack_into("<HHIQ", raw, 968, 2, 257, 64, len(code))
    struct.pack_into("<I", raw, 996, 86)
    raw[1032:1040] = code
    struct.pack_into("<HHIQ", raw, 1040, 1, 257, 80, 1)
    struct.pack_into("<I", raw, 1068, 86)
    assert y._embedded(bytes(raw), code) == y.sha(code)
    if offset is None:
        raw = raw[:-1]
    else:
        raw[offset] ^= 1
    with pytest.raises(ValueError):
        y._embedded(bytes(raw), code)
    with pytest.raises(ValueError):
        y._embedded(bytes(raw) + code, code)
