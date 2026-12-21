"""Verify the frozen eight-row trial, including host control flow without a GPU."""
import hashlib
import shutil
import subprocess

import pytest

from ironmule import reduce_codegen as codegen
from lab.portable_gpu import reduce_oracle, width_probe

PARENT = (256, 64)


def _trial():
    return codegen.generate([PARENT], default=PARENT, width8=True)


def test_parent_and_unrestricted_sources_keep_their_original_identities():
    assert hashlib.sha256(codegen.generate()).hexdigest() == (
        "ba865f39f2e1e94c6e6d2e285ea182ef4e84cabcf5102171aeafefb961a91b7d")
    control = codegen.generate([PARENT], default=PARENT, width8=False)
    assert hashlib.sha256(control).hexdigest() == (
        "e6ae015e5c47ea03608d1a0181037db3b87ad60e48875a0d7cc791d7a4c03455")
    assert _trial() == codegen.generate([[256, 64]], default=[256, 64], width8=True)


@pytest.mark.parametrize("changes", [
    {"variants": None}, {"variants": []}, {"variants": [PARENT, PARENT]},
    {"variants": [PARENT, (256, 128)]}, {"variants": [(256, 128)]}, {"variants": [(256., 64)]},
    {"default": (256, 128)}, {"max_rows": 7}, {"width8": 1}, {"width8": "false"},
])
def test_reject_any_nonisolated_trial(changes):
    with pytest.raises(ValueError):
        codegen.generate(**({"variants": [PARENT], "default": PARENT, "width8": True} | changes))


def test_instrument_preserves_probe_kernels_dispatch_and_both_scratch_bounds(tmp_path, monkeypatch):
    for path, name in [(codegen.TARGET, "PIN"), (codegen.BUILD, "CMAKE_PIN")]:
        target = tmp_path / path
        target.parent.mkdir(parents=True)
        target.write_bytes(b"upstream")
        monkeypatch.setattr(codegen, name, hashlib.sha256(b"upstream").hexdigest())
    digest = codegen.instrument(tmp_path, [PARENT], default=PARENT, width8=True)
    trial = _trial()
    assert digest == hashlib.sha256(trial).hexdigest()
    assert (tmp_path / codegen.TARGET).read_bytes() == b"upstream" + trial
    probe = width_probe._unit([256, 128], [8])
    assert trial[:trial.index(b"#include <atomic>")].rstrip() in probe
    dispatch = trial[trial.index(b"static bool im_probe_selected"):trial.index(b"    if (use_probe)")]
    assert dispatch in probe and b"partial, im_parts, out" in dispatch
    assert b"constexpr size_t count = 32 * 128;" in trial
    assert b"(int32_t *)(work.data + count)" in trial
    reduce_oracle.instrument(tmp_path)
    source = (tmp_path / codegen.TARGET).read_bytes()
    assert source.index(b"static constexpr int im_parts = 128;") < source.index(b"size_t(rows)*im_parts*sizeof(im_key)")


def test_host_dispatch_and_counter_across_threads_and_failed_batches(tmp_path):
    """Run only the generated host policy with checked stand-ins for CUDA calls."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("host policy simulation requires g++")
    trial = _trial().decode()
    host = trial[trial.index("#include <atomic>"):trial.rindex('extern "C"')]
    launch = "im_compact_finish<<<rows, 32, 0, stream>>>"
    assert host.count(launch) == 1
    host = host.replace(launch, "im_compact_finish")
    unit = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <thread>
using im_key = unsigned long long;
using cudaStream_t = void *;
constexpr int cudaSuccess = 0, cudaMemcpyDeviceToHost = 1;
#define CUDA_CHECK(x) assert((x) == cudaSuccess)
static int cudaGetLastError() { return 0; }
static int cudaStreamSynchronize(cudaStream_t) { return 0; }
static int cudaMemcpyAsync(void *d, const void *s, size_t n, int, cudaStream_t) {
    std::memcpy(d, s, n);
    return 0;
}
static bool im_compact_start(int threads, int parts, const float *src, int rows, int, im_key *scratch, cudaStream_t) {
    assert(threads == 256 && parts == (rows == 8 ? 128 : 64));
    *scratch = parts;
    return src != nullptr;
}
static void im_compact_finish(im_key *scratch, int parts, int32_t *) {
    assert(*scratch == unsigned(parts));
}
""" + host + r"""
static void worker() {
    assert(ironmule_reduce_set(0, 0) == 0);
    assert(ironmule_reduce_set(256, 64) == 0);
    assert(ironmule_reduce_set(256, 128) == -1);
    im_key scratch;
    float src = 0;
    int32_t out[32]{}, tokens[32];
    for (int rows = 1; rows <= 32; ++rows)
        assert(im_compact_run(&src, rows, 1, &scratch, out, tokens, nullptr));
    assert(!im_compact_run(nullptr, 8, 1, &scratch, out, tokens, nullptr));
    out[7] = -1;
    assert(!im_compact_run(&src, 8, 1, &scratch, out, tokens, nullptr));
    for (int i = 0; i < 8; ++i) assert(tokens[i] == -1);
}
int main() {
    assert(ironmule_width8_calls() == 0);
    worker();
    assert(ironmule_width8_calls() == 1);
    std::thread a(worker), b(worker);
    a.join();
    b.join();
    assert(ironmule_width8_calls() == 3);
}
"""
    target = tmp_path / "host"
    subprocess.run([compiler, "-std=c++17", "-pthread", "-x", "c++", "-", "-o", target],
                   input=unit, text=True, check=True, cwd=tmp_path, timeout=30)
    subprocess.run([target], cwd=tmp_path, check=True, timeout=5)
