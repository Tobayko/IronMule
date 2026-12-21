"""Verify the exact device instrumentation, private inclusion and rollback boundary."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ironmule import expert_layout
from ironmule import layout_codegen as code
from lab.portable_gpu import layout_lab

BITS = (0, 1, 2)


@pytest.fixture(scope="module")
def original():
    src = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not src:
        pytest.skip("pinned llama.cpp source required")
    root = Path(src)
    return layout_lab._headers(root), (root / code.TARGET).read_bytes()


@pytest.fixture
def tree(original, tmp_path):
    headers, unit = original
    for name, body in headers.items():
        file = tmp_path / "ggml" / name
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        file.write_bytes(body)
    target = tmp_path / code.TARGET
    target.parent.mkdir(mode=0o755)
    target.write_bytes(unit)
    target.chmod(0o644)
    return tmp_path


def test_independent_header_pins_and_bit_types():
    assert set(code.DIGESTS) == set(expert_layout.GRAMMAR)
    assert len(set(code.DIGESTS.values())) == 20
    for bits in (None, [0, 1, 2], (False, 1, 2), (0, 1., 2), (1, 1, 2), (0, 1, 6), (3, 1, 0), ("0", 1, 2)):
        with pytest.raises(ValueError):
            code.digest(bits)


def test_regenerate_every_pinned_variant_and_reject_changed_source(original):
    stock = original[0][layout_lab.TARGET]
    for bits in expert_layout.GRAMMAR:
        body = code.generate(stock, bits)
        assert hashlib.sha256(body).hexdigest() == code.digest(bits)
        assert body.count(b"atomicAdd(&im_layout_launches") == 1
        assert body.replace(code._INCREMENT, b"").replace(code._COUNTER, b"") == expert_layout.generate(stock, bits)
    with pytest.raises(ValueError, match="upstream"):
        code.generate(stock + b" ", BITS)


def test_injected_cpp_once_per_remapped_grid_and_readback_errors(original, tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host compiler required")
    body = code.generate(original[0][layout_lab.TARGET], BITS).decode()
    counters = body[body.index("static __device__ unsigned long long im_layout_launches"):].split(
        "// The mul_mat_q kernel implements", 1)[0]
    branch = body[body.index("        int jt = blockIdx.x;"):].split("#endif // defined(GGML_USE_HIP)", 1)[0]
    # CPU execution of the emitted predicates. Device execution is checked separately.
    source = """
#include <cassert>
#define __device__
struct triple {unsigned x, y, z;};
constexpr int GGML_TYPE_Q4_K = 12, cudaSuccess = 0;
bool fail = false;
int cudaMemcpyFromSymbol(void * out, unsigned long long n, unsigned long len) {
    assert(len == sizeof(n));
    *static_cast<unsigned long long *>(out) = n;
    return fail;
}
void atomicAdd(unsigned long long * p, unsigned long long n) { *p += n; }
""" + counters + """
template<bool has_fusion, int type, int J>
void invoke(bool ids_dst, triple gridDim, triple blockIdx, triple threadIdx) {
    const triple ntj = {0, 0, 405};
""" + branch + """
}
int main() {
    constexpr triple zero{}, changed{3240, 1, 1};
    invoke<false,12,16>(true, changed, zero, zero);
    invoke<true,13,16>(true, changed, zero, zero);
    invoke<true,12,24>(true, changed, zero, zero);
    invoke<true,12,16>(false, changed, zero, zero);
    invoke<true,12,16>(true, {405,8,1}, zero, zero);
    assert(ironmule_layout_calls() == 0);
    for (unsigned i = 0; i < 3; i++) {
        for (unsigned b = 0; b < 3240; b++)
            for (unsigned t = 0; t < 256; t++)
                invoke<true,12,16>(true, changed, {b,0,0}, {t%32,t/32,0});
        invoke<true,12,16>(true, {3240,1,2}, {0,0,1}, zero);
        assert(ironmule_layout_calls() == i+1);
    }
    fail = true;
    assert(ironmule_layout_calls() < 0);
    fail = false;
    im_layout_launches = 1ULL << 63;
    assert(ironmule_layout_calls() < 0);
}
"""
    src, exe = tmp_path / "counter.cpp", tmp_path / "counter"
    src.write_text(source)
    subprocess.run([compiler, "-std=c++17", str(src), "-o", str(exe)], check=True, timeout=20)
    subprocess.run([str(exe)], check=True, timeout=10)


def _stock(tree, original):
    target = tree / code.TARGET
    assert target.read_bytes() == original[1]
    assert target.stat().st_mode & 0o777 == 0o644
    assert list(target.parent.iterdir()) == [target]
    assert layout_lab._headers(tree) == original[0]


def test_only_q4_k_instance_switches_and_cancellation_restores(tree, original):
    target = tree / code.TARGET
    folder = target.parent / "ironmule-q4"
    with pytest.raises(KeyboardInterrupt), code.specialize(tree, original[0], BITS) as name:
        assert name == code.digest(BITS)
        assert f'return "{name}"' in target.read_text()
        assert '#include "ironmule-q4/mmq.cuh"' in target.read_text()
        assert layout_lab._headers(tree) == original[0]
        assert hashlib.sha256((folder / "mmq.cuh").read_bytes()).hexdigest() == name
        for helper in ("mmq-vec-dot.cuh", "mmq-load-tiles.cuh"):
            assert (folder / helper).read_bytes() == original[0]["src/ggml-cuda/" + helper]
        with pytest.raises(BlockingIOError):
            code.recover(tree)
        raise KeyboardInterrupt
    _stock(tree, original)


def _interrupt(tree):
    # A separate process dies after the switch, bypassing Python finally blocks.
    script = """
import os, sys
from pathlib import Path
from ironmule import layout_codegen
from lab.portable_gpu import layout_lab
tree = Path(sys.argv[1])
with layout_codegen.specialize(tree, layout_lab._headers(tree), (1, 4, 5)):
    os._exit(23)
"""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", script, str(tree)], cwd=root, timeout=30, check=False)
    assert result.returncode == 23


def test_recover_interrupted_dense_and_padded_switches(tree, original):
    _interrupt(tree)
    code.recover(tree)
    _stock(tree, original)
    with code.specialize(tree, original[0], BITS):
        pass
    code.recover(tree)
    _stock(tree, original)


def test_rollback_does_not_need_new_disk_allocation(tree, original, monkeypatch):
    with code.specialize(tree, original[0], BITS):
        def full(*args, **kwargs):
            raise OSError("no space left")
        monkeypatch.setattr(code, "_copy", full)
    _stock(tree, original)


def test_unrelated_file_preserved_and_template_restored_even_on_cleanup_error(tree, original):
    target = tree / code.TARGET
    unrecognized = target.parent / "ironmule-q4" / "unexpected.txt"
    with pytest.raises(ValueError, match="private layout header"), code.specialize(tree, original[0], BITS):
        unrecognized.write_bytes(b"preserve")
    assert target.read_bytes() == original[1]
    assert unrecognized.read_bytes() == b"preserve"
    with pytest.raises(ValueError):
        code.recover(tree)


def test_unknown_headers_symlinks_and_unowned_directories_never_authorize_a_write(tree, original):
    target = tree / code.TARGET
    headers = original[0].copy()
    headers[layout_lab.TARGET] += b" "
    with pytest.raises(ValueError, match="inputs"), code.specialize(tree, headers, BITS):
        pytest.fail("unexpected specialization")
    _stock(tree, original)
    header = tree / "ggml" / layout_lab.TARGET
    header.write_bytes(headers[layout_lab.TARGET])
    with pytest.raises(ValueError, match="inventory"):
        code.recover(tree)
    header.write_bytes(original[0][layout_lab.TARGET])
    private = target.parent / "ironmule-q4"
    private.symlink_to(header.parent)
    with pytest.raises(ValueError, match="unowned"):
        code.recover(tree)
    assert private.is_symlink()
    private.unlink()
    saved = tree / "saved.cu"
    target.rename(saved)
    target.symlink_to(saved)
    with pytest.raises(ValueError, match="unsafe"):
        code.recover(tree)
    assert target.is_symlink() and saved.read_bytes() == original[1]


def test_recovery_refuses_tampered_header_or_rollback_without_deleting_evidence(tree, original):
    _interrupt(tree)
    target = tree / code.TARGET
    before = target.read_bytes()
    folder = target.parent / "ironmule-q4"
    for path in (folder / "mmq.cuh", folder / ".rollback", target, target.parent / ".ironmule-q4.binding"):
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(ValueError):
            code.recover(tree)
        assert path.read_bytes() == data + b" "
        path.write_bytes(data)
        assert target.read_bytes() == before
    code.recover(tree)
    _stock(tree, original)
