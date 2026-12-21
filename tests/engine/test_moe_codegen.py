import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ironmule import moe_codegen as moe

PLAN = {"tile": 24, "stripe": 8, "rows": 4, "graph": 1, "packed": 0, "ordered": 1}


@pytest.fixture
def tree(tmp_path):
    source = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not source:
        pytest.skip("set IRONMULE_TEST_MODERN_LLAMA_SOURCE to the pinned llama.cpp source tree")
    target = tmp_path / moe.TARGET
    target.mkdir(parents=True)
    for name in moe.PINS:
        shutil.copyfile(Path(source) / moe.TARGET / name, target / name)
    return tmp_path


def test_screen_hardcoded_and_stock_restoration(tree):
    assert moe.patch(tree, None) == moe.PINS
    mmq, mmvq = (tree / moe.TARGET / name for name in moe.PINS)
    assert not list(mmq.parent.glob("*.stock"))
    screen = moe.patch(tree, "screen")
    assert moe.patch(tree, "screen") == screen
    assert "ironmule_strategy_json" not in mmq.read_text()
    assert "IRONMULE_MOE_TILE" in mmq.read_text()
    assert "IRONMULE_MOE_STRIPE" in mmvq.read_text()
    assert "IRONMULE_MOE_ROWS" in mmvq.read_text()

    first = moe.patch(tree, PLAN)
    assert moe.patch(tree, PLAN) == first
    emitted = mmq.read_text()
    assert 'return R"im({"graph":1,"ordered":1,"packed":0,"rows":4,"stripe":8,"tile":24})im";' in emitted
    assert 'ne12 >= 25' in emitted and 'const int tile = 24;' in emitted
    assert 'IRONMULE_MOE_TILE' not in emitted

    emitted = mmvq.read_text()
    assert "mul_mat_vec_q_moe_launch<type, 4, true>" in emitted
    assert "const int stripe = 8;" in emitted
    assert "blockIdx.z*gridDim.x" in emitted
    assert "blockIdx.y == gridDim.y - 1" in emitted
    assert "uint32_t(row0 + i) < nrows_x" in emitted
    assert "IRONMULE_MOE_ROWS" not in emitted
    assert "IRONMULE_MOE_STRIPE" not in emitted

    assert moe.patch(tree, None) == moe.PINS
    assert [moe._sha(path.read_bytes()) for path in (mmq, mmvq)] == list(moe.PINS.values())


def test_interrupted_multi_file_transition_can_be_restored(tree):
    first = moe.patch(tree, PLAN)
    mmq = tree / moe.TARGET / "mmq.cu"
    old_mmq = mmq.read_bytes()
    second = moe.patch(tree, "screen")
    assert first != second
    mmq.write_bytes(old_mmq)
    assert moe.patch(tree, None) == moe.PINS


@pytest.mark.parametrize("damage", ["backup", "working"])
def test_unrecognized_source_fails_before_touching_other_file(tree, damage):
    moe.patch(tree, PLAN)
    mmq = tree / moe.TARGET / "mmq.cu"
    mmvq = tree / moe.TARGET / "mmvq.cu"
    before = mmq.read_bytes()
    file = mmvq if damage == "working" else mmvq.with_suffix(".cu.ironmule-moe.stock")
    file.write_bytes(file.read_bytes() + b"\n// unrecognized change\n")
    with pytest.raises(ValueError, match="unexpected"):
        moe.patch(tree, None)
    assert mmq.read_bytes() == before


@pytest.mark.parametrize("plan", [dict(PLAN, tile=17), dict(PLAN, stripe=True), dict(PLAN, rows=0),
                                 dict(PLAN, unauthorized=0), dict(PLAN, graph=2), "bad"])
def test_rejects_unbounded_parameters_without_reading_tree(tmp_path, plan):
    with pytest.raises(ValueError):
        moe.patch(tmp_path, plan)


@pytest.mark.parametrize("rows", moe.ROWS)
@pytest.mark.parametrize("stripe", moe.STRIPES)
def test_stripe_indexing_preserves_each_logical_row_and_expert_slot(rows, stripe):
    nrows = 513
    nchannels = 9  # eight routed slots and the fused shared expert
    nblocks = (nrows + rows - 1) // rows
    grid_x = min(nblocks, stripe) if stripe else nblocks
    grid_z = (nblocks + grid_x - 1) // grid_x
    indices = [
        (y, (x + z * grid_x) * rows + offset)
        for z in range(grid_z)
        for y in range(nchannels)
        for x in range(grid_x)
        for offset in range(rows)
        if (x + z * grid_x) * rows + offset < nrows
    ]
    assert sorted(indices) == [(y, row) for y in range(nchannels) for row in range(nrows)]


def test_cpp_setting_parser_and_attestation(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler not available")
    option = moe._option("rows", None, moe.ROWS, 2, "    ")
    source = tmp_path / "variant.cpp"
    source.write_text(moe._ENV_HELPER + moe._ATTEST % '{"rows":4}' + f"""
int main() {{
    {option}
    std::printf("%d %s", rows, ironmule_strategy_json());
}}
""")
    binary = tmp_path / "variant"
    subprocess.run([compiler, "-std=c++17", "-Werror", str(source), "-o", str(binary)], check=True)
    for configured, expected in (("4", "4"), ("", "2"), ("3", "2"), ("1+1", "2")):
        result = subprocess.check_output([binary], env={**os.environ, "IRONMULE_MOE_ROWS": configured}, text=True)
        assert result == expected + ' {"rows":4}'
