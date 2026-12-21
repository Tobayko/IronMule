"""The generated launch must cover each fused output tile once, including ragged edges."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ironmule import expert_layout as layout
from lab.portable_gpu import layout_dream


def test_emitted_coordinates_match_the_host_search_and_cover_every_tile(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("a host C++ compiler is needed to execute the generated expressions")
    source = ["#include <cstdio>", "struct uint3{unsigned x,y,z;};", "uint3 blockIdx;", "#define __global__"]
    for index, bits in enumerate(layout.GRAMMAR):
        source.append(layout.device_check(bits).decode().replace("im_layout", f"im_layout{index}"))
    source.append("int main() { unsigned buf[32768];")
    checks = []
    for index, bits in enumerate(layout.GRAMMAR):
        for columns in (1, 15, 16, 405, 4095, 4096):
            expected = []
            for item in layout.coordinates(columns, bits):
                expected.append(0xFFFFFFFF if item is None else item[0] * columns + item[1])
            assert sorted(x for x in expected if x != 0xFFFFFFFF) == list(range(8 * columns))
            # Compare a complete aligned or ragged launch, including every skipped padding block.
            source.append(f"""
for (unsigned x=0; x<{len(expected)}; ++x) {{
    blockIdx.x=x; buf[x]=~0u; im_layout{index}(buf, uint3{{0,0,{columns}}});
}}
std::fwrite(buf,sizeof(unsigned),{len(expected)},stdout);
""")
            checks.extend(expected)
    source.append("}")
    unit, exe = tmp_path / "host.cpp", tmp_path / "check"
    unit.write_text("\n".join(source))
    subprocess.run([compiler, "-std=c++17", str(unit), "-o", str(exe)], timeout=30, check=True)
    import array

    received = array.array("I")
    received.frombytes(subprocess.check_output([str(exe)], timeout=15))
    assert received == array.array("I", checks)


def test_trace_search_requires_independent_validation_and_disallows_bad_routing():
    train = [[8, list(range(16))]]
    with pytest.raises(ValueError, match="overlapping"):
        layout.search(train, train)
    for bad in ([], [[7, [1]]], [[8, [None]]], [[8, [True]]], [[8, [256]]], [[8, list(range(4097))]]):
        with pytest.raises(ValueError):
            layout.search(train, bad)
    with pytest.raises(ValueError):
        layout.device_check((0, 1, True))
    result = layout.search(train, [[8, [1] * 16]])
    assert not result["emit"] and not result["serving_authorized"]


def test_emit_patch_only_against_pinned_header_without_mutating_sources(tmp_path):
    tree = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not tree:
        pytest.skip("set IRONMULE_TEST_MODERN_LLAMA_SOURCE to the pinned llama.cpp source tree")
    header = Path(tree) / "ggml/src/ggml-cuda/mmq.cuh"
    stock = header.read_bytes()
    with pytest.raises(ValueError, match="unexpected"):
        layout.generate(stock + b"\n", (0, 1, 2))
    assert layout.generate(stock, None) == stock
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"train": [[8, list(range(16))]], "holdout": [[8, list(range(26))]]}))
    dest = tmp_path / "result"
    result = layout_dream.run(Path(tree), evidence, dest)
    assert result["emit"] and result["serving_authorized"] is False
    assert header.read_bytes() == stock
    body = layout.generate(stock, tuple(result["bits"]))
    assert hashlib.sha256(body).hexdigest() == result["proposed_sha256"]
    assert stock.split(b"    // Stream-K adds")[1] == body.split(b"    // Stream-K adds")[1]
    assert b"has_fusion && type == GGML_TYPE_Q4_K && J == 16" in body
    assert b"GGML_CUDA_CC_AMPERE_GA10X && args.ids_dst && nti == 8" in body
    assert (dest / "proposal.patch").stat().st_size
