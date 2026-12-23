"""Diagnostic and generation checks only. The C++ instrument replaces the GPU copy."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from ironmule._experience_store import encode, sha
from lab.portable_gpu import profile_live_y as live


def series():
    return {"A": [2] * 41, "AA": [4] * 41, "B": [1] * 41}


def test_ordered_streaks_do_not_pair_control_samples_or_count_ties():
    samples = series()
    samples["AA"][0] = 100
    samples["B"] = [5, 4, 3, 10, 7] + [4] * 35 + [6]
    assert live._trace(samples) == {
        "medians": {"A": 2, "AA": 4, "B": 4},
        "above_both": 4,
        "longest": 2,
        "spans": [[1, 1], [4, 5], [41, 41]],
    }
    assert live._trace(series())["spans"] == []


@pytest.mark.parametrize("bad", [[1] * 40, [1] * 42, [True] * 41, [float("nan")] * 41])
def test_bad_samples_cannot_support_a_hypothesis(bad):
    with pytest.raises(ValueError, match="timing series"):
        live._trace({**series(), "AA": bad})


@pytest.mark.parametrize(
    "bad", [[256, 0, 8, 0], [1, -1, 7, 0], [1, 0, 9, 0], [1, 1, 7, 0]]
)
def test_tile_bounds_and_holes(bad):
    with pytest.raises(ValueError, match="bounds|coverage"):
        live._tiles(1, [bad] + [[0, 0, 0, 0]] * 256)


def test_diagnostic_preserves_weakest_control_and_never_admits(monkeypatch):
    # Synthetic label/median binding only, never passed to the live archive reader.
    rows = live.profile_feedback.ROWS
    monkeypatch.setattr(live.profile_panel, "LENGTHS", rows)
    records, groups = {}, []
    for n in rows:
        records[str(n)] = []
        group = []
        for block, order, arm, _ in live.profile_repeat._schedule():
            times = []
            for case in range(3):
                loss = order[0] == "B" and (n, block, case) in {
                    (29, 0, 1),
                    (29, 1, 2),
                    (35, 2, 1),
                }
                b = 5 if loss else 1
                samples = series()
                samples["B"] = [b] * 41
                times.append({"us": samples[arm]})
                if arm == "AA":
                    group.append(
                        {
                            "rows": n,
                            "block": block,
                            "order": list(order),
                            "case": case,
                            "A": 2,
                            "B": b,
                            "AA": 4,
                            "gain": 1 - b / 2,
                        }
                    )
            records[str(n)].append(
                {"block": block, "mode": "fixed-k", "arm": arm, "timings": times}
            )
        groups.append(group)
    advice = live.profile_feedback._diagnose(
        {n: {"fixed-k": cells} for n, cells in zip(rows, groups, strict=True)}
    )
    advice.update(
        cells_sha256=sha(encode(groups)),
        kind=live.profile_feedback.KIND,
        scope={
            "build": live.profile_feedback.profile_trial.PREFIX_BUILD,
            "receipt": "a" * 64,
        },
        g2=False,
        serving_authorized=False,
        qualification_required=True,
    )
    with pytest.raises(ValueError, match="cross-shape"):
        live._diagnose(records, {**advice, "next_investigation": "repeat-same-case"})
    result = live._diagnose(records, advice)
    assert len(result["cells"]) == 198
    assert [r["longest"] for r in result["losses"]] == [41] * 3
    assert result["serving_authorized"] is result["g2"] is False
    assert result["device_measurements"] == 0
    with pytest.raises(ValueError, match="feedback mismatch"):
        live._diagnose(records, {**advice, "cells_sha256": "0" * 64})
    opposite = records["29"][1]["timings"][1]["us"]
    opposite[0] = 5
    with pytest.raises(ValueError, match="slow series"):
        live._diagnose(records, advice)
    opposite[0] = 1
    # Worse than A but faster than AA remains a loss. A streak cannot hide it.
    records["29"][3]["timings"][1]["us"] = [3] * 41
    with pytest.raises(ValueError, match="slow series"):
        live._diagnose(records, advice)


def test_archive_replaced_after_restart_never_reaches_compiler(monkeypatch, tmp_path):
    path = tmp_path / "receipt.zip"
    path.write_bytes(b"replacement")
    digest = sha(b"verified")

    def replay(*args, restart):
        assert restart is True
        return {"scope": {"receipt": digest}}

    monkeypatch.setattr(live.profile_feedback, "replay", replay)
    with pytest.raises(ValueError, match="receipt drift"):
        live.build(path, digest, None, None, None, tmp_path / "build")
    assert not (tmp_path / "build").exists()


def test_only_checked_clone_and_aligned_launch():
    with pytest.raises(ValueError, match="parent"):
        live.specialize(b"edited")
    gate = live._dispatch()
    alignment = "                    args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0 &&\n"
    assert gate.count(alignment) == 1
    assert (
        gate.replace(alignment, "").replace("im_live_mmq", "im_fixed_mmq")
        == live.profile_fixed._launch()
    )
    assert (
        live.worker().replace(b"im_live_mmq<8>", b"im_bounded_mmq<8>")
        == live.profile_y_copy.worker()
    )


def test_generated_address_expressions_cover_exactly_the_live_vectors(
    tmp_path, monkeypatch
):
    # Compile the actual per-thread expressions for the CPU, replacing only
    # inline assembly and the GPU address intrinsic with checked host operations.
    compiler = shutil.which("c++")
    tree = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not compiler or not tree:
        pytest.skip("requires a C++ compiler and the pinned GGML source tree")
    monkeypatch.setattr(live.profile_panel, "LENGTHS", live.profile_feedback.ROWS)
    stock = live.layout_lab._headers(Path(tree))[live.layout_lab.TARGET]
    parent = live.profile_y_copy.specialize(live.profile_fixed.generate(stock))
    header = live.specialize(parent).decode()
    assert header.count(live._ASYNC) == 2
    assert header.count(live._WAIT + "\n" + live._BARRIER) == 2
    assert header.count(live._LOAD + "\n" + live._WAIT) == 1
    bases = [
        s.strip()
        for s in header.split("void im_process_live_y(")[1]
        .split("\n}\n")[0]
        .splitlines()
        if "const int * by0 =" in s
    ]
    assert len(bases) == 2
    inst = live._ASYNC
    inst = (
        inst[: inst.index("asm volatile")]
        + """
                assert(valid == (v / 9 < tile_y_j_sup));
                assert(src == by0 + (valid ? v * 4 : 0));
                assert(src >= by0 && src + 4 <= by0 + tile_y_j_sup * 36);
                assert(reinterpret_cast<uintptr_t>(src) % 16 == 0);
                assert(addr == 8 + v * 4 && addr % 4 == 0);
                for (int j = 0; j < 4; ++j) {
                    assert(smem[addr+j] == -1);
                    smem[addr+j] = valid ? src[j] : 0;
                }
            }
    """
    )
    code = r"""
#include <cassert>
#include <cstdint>
#include <vector>
struct block_q8_1_mmq { int words[36]; };
int main() {
    constexpr int warp_size=32, sz=36, qk=256, ne_block=128;
    for (int n : {ROWS}) {
        const int ncols_y=8*n;
        std::vector<int> data(16*ncols_y*36);
        for (int i=0; i<(int)data.size(); ++i) data[i]=i+1;
        for (int tile_y_j_sup=1; tile_y_j_sup<=8; ++tile_y_j_sup) {
            for (int col : {0, 1, ncols_y-tile_y_j_sup}) {
                const int* y=data.data()+col*sz;
                for (int half=0; half<16; ++half) {
                    int kb0=half/2;
                    const int* by0;
                    if (half%2 == 0) { FIRST } else { SECOND }
                    assert(by0 == data.data() + (half*ncols_y+col)*36);
                    alignas(16) int smem[521];
                    for (int& x : smem) x = -1;
                    int* tile_y=smem+8;
                    auto __cvta_generic_to_shared = [&](int* addr) {return addr-smem;};
                    for (int i=0; i<256; ++i) {
                        struct { int x,y; } threadIdx = {i%32, i/32};
                        STAGE
                    }
                    for (int i=0; i<521; ++i) {
                        int expected = -1;
                        if (i>=8 && i<296)
                            expected=(i-8)/36 < tile_y_j_sup ? by0[i-8] : 0;
                        assert(smem[i]==expected);
                    }
                }
            }
        }
    }
}
"""
    code = code.replace("ROWS", ",".join(map(str, live.profile_feedback.ROWS))).replace(
        "STAGE", inst
    )
    for mark, base in zip(("FIRST", "SECOND"), bases, strict=True):
        code = code.replace(mark, base.replace("const int * by0 =", "by0 ="))
    executable = tmp_path / "addresses"
    subprocess.run(
        [compiler, "-std=c++17", "-x", "c++", "-", "-o", str(executable)],
        input=code.encode(),
        check=True,
        timeout=30,
    )
    subprocess.run([str(executable)], check=True, timeout=15)
