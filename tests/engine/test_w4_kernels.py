"""W4 cache identity and corruption recovery."""
import pytest

from ironmule import w4_kernels as wk


def test_w4_cache_verifies_artifacts_and_device_binding(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.delenv("IRONMULE_MQ1", raising=False)
    gguf = tmp_path / "small.gguf"
    gguf.write_bytes(b"model")
    identity = {"cc": "90", "driver": "fixture", "nvcc": "toolkit", "devices": [{"uuid": "first"}]}
    calls = []
    monkeypatch.setattr(wk, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(wk, "compute_capability", lambda: "90")
    monkeypatch.setattr(wk, "fingerprint", lambda: dict(identity))
    def build(out, _arch):
        path = out / "binary"
        path.write_bytes(b"compiled for " + identity["devices"][0]["uuid"].encode())
        return path
    def tune(*args, **kwargs):
        calls.append(1)
        return {"entries": [{"type": 12, "N": 32, "K": 256, "B": 8, "variant": 1, "ksplit": 1}]}
    monkeypatch.setattr(wk, "build", build)
    monkeypatch.setattr(wk, "tune", tune)
    def ensure():
        return wk.ensure(str(gguf), tmp_path / "cache")
    with ThreadPoolExecutor(2) as workers:
        first, second = list(workers.map(lambda _: ensure(), range(2)))
    assert first == second and len(calls) == 1
    first[1].write_text("damaged")
    assert ensure() == first and len(calls) == 2
    first[0].write_bytes(b"damaged")
    assert ensure() == first and len(calls) == 3
    identity["devices"] = [{"uuid": "new"}]
    ensure_without_mq1 = ensure()
    assert ensure_without_mq1 != first and len(calls) == 4
    monkeypatch.setenv("IRONMULE_MQ1", "1")
    assert ensure() != ensure_without_mq1 and len(calls) == 5
    monkeypatch.setattr(wk, "tune", lambda *a, **k: {"entries": []})
    identity["devices"] = [{"uuid": "unqualified"}]
    assert ensure() is None
    monkeypatch.setattr(wk, "tune", lambda *a, **k: 1 / 0)
    assert ensure() is None


class FakeCuda:
    """The native tuning ABI with a zero matrix and scripted timings, independent of CUDA."""
    def __init__(self, monkeypatch, lanes, sample):
        import numpy as np

        self.lanes, self.sample = lanes, sample
        self.open = None
        self.uploads, self.calls = [], []
        monkeypatch.setattr(wk, "_lib", lambda _: self)
        monkeypatch.setattr(wk, "fingerprint", lambda: {})
        monkeypatch.setattr(wk, "q4k_tensors", lambda _, kind: {
            (1024, 64): {"data": np.zeros(64 * 4 * (144 if kind == "Q4_K" else 210), dtype=np.uint8)}})
        monkeypatch.delenv("IRONMULE_MQ1", raising=False)

    def im_w4_l2_bytes(self):
        return 0

    def im_w4_variant_count(self):
        return len(self.lanes)

    def im_w4_variant(self, index, out):
        code, tiles, mq1 = self.lanes[index]
        out[:] = code, 4, 1, tiles, mq1, 0

    def im_w4_prepare(self, handle, code, mq1, raw, wbytes, n, k, x, max_b, copies):
        assert self.open is None and (n, k, copies) == (64, 1024, 8)
        self.open = (code, mq1)
        self.uploads.append(self.open)
        handle._obj.value = len(self.uploads)
        return 0

    def im_w4_measure(self, handle, variant, b, split, reps, us, y):
        import ctypes

        code, tiles, mq1 = self.lanes[variant]
        assert handle.value == len(self.uploads) and self.open == (code, mq1)
        assert tiles == (b + 7) // 8
        self.calls.append((variant, b, split))
        out = (ctypes.c_float * (b * 64)).from_address(y)
        ctypes.memset(y, 0, ctypes.sizeof(out))
        us._obj.value, rc = self.sample(variant, split, out)
        return rc

    def im_w4_release(self, handle):
        assert self.open and handle.value == len(self.uploads)
        self.open = None


def test_reuse_one_upload_per_matrix_and_tune_all_tile_counts(monkeypatch):
    layouts = [(kind, t, 0) for kind in (12, 14) for t in range(1, 5)] + [(12, 3, 1)]
    cuda = FakeCuda(monkeypatch, layouts, lambda variant, split, y: (2.0 / split, 0))
    result = wk.tune("fake", None)
    assert cuda.uploads == [(12, 0), (14, 0)] and cuda.open is None
    assert {s for _, _, s in cuda.calls} == {1, 2}
    assert len(result["entries"]) == 10
    lines = [list(map(int, row.split())) for row in wk.table_lines(result).splitlines()]
    assert len(lines) == 64
    for code, n, k, b, variant, split in lines:
        assert layouts[variant] == (code, (b + 7) // 8, 0)
        assert split == 2

    monkeypatch.setenv("IRONMULE_MQ1", "1")
    wk.tune("fake", None, tokens=(24,), kinds=("Q4_K",))
    assert cuda.uploads[-2:] == [(12, 0), (12, 1)]
    assert [s for v, _, s in cuda.calls if v == 8] == [1, 1, 1]


def test_w4_rechecks_three_finalists_and_drops_bad_repeats(monkeypatch):
    timings = [iter(samples) for samples in ((0.1, 5., 6.), (0.2, 0.1), (2., 2.2, 2.1), (3.,))]

    def read(variant, split, y):
        us = next(timings[variant])
        if variant == 1 and us == 0.1:
            y[0] = 1.0  # changed answer on recheck
        return us, 0

    cuda = FakeCuda(monkeypatch, [(12, 1, 0)] * 4, read)
    result = wk.tune("fake", None, tokens=(8,), ksplits=(1,), kinds=("Q4_K",))
    assert [v for v, _, _ in cuda.calls] == [0, 1, 2, 3, 2, 1, 0, 0, 2]
    winner, = result["entries"]
    assert winner["variant"] == 2 and winner["us"] == 2.1


def test_w4_failed_trials_are_strict_json_and_cannot_win(monkeypatch):
    import json

    def read(variant, split, y):
        if variant == 4:
            y[-1] = float("nan")  # outside the float64 reference prefix
        return [(0, 2), (float("nan"), 0), (0, 0), (float("inf"), 0), (0.02, 0), (4.0, 0)][variant]

    cuda = FakeCuda(monkeypatch, [(12, 3, 0)] * 6, read)
    result = wk.tune("fake", None, tokens=(24,), ksplits=(1,), kinds=("Q4_K",), max_ref_rows=2)
    json.dumps(result, allow_nan=False)
    assert result["measured"][0]["rc"] == 2 and result["measured"][0]["rel_err"] is None
    assert result["entries"][0]["variant"] == 5
    assert len(cuda.calls) == 8
    cuda.sample = lambda *_: (0, 10)
    failed = wk.tune("fake", None, tokens=(24,), ksplits=(1,), kinds=("Q4_K",))
    assert not failed["entries"] and not wk.table_lines(failed).strip()


def test_w4_always_releases_the_native_matrix(monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    cuda = FakeCuda(monkeypatch, [(12, 1, 0)], interrupt)
    with pytest.raises(KeyboardInterrupt):
        wk.tune("fake", None)
    assert cuda.open is None


def test_w4_rotation_scales_to_l2_and_accounts_for_staging_memory():
    l2 = 40 * 1024**2
    small = 5120 * 1024 * 144 // 256
    assert wk._copies(l2, small, small) == 18  # eight copies of Qwen3's projection would fit in L2
    assert wk._copies(l2, 1024, 1024) == 32
    assert wk._copies(0, small, small) == 8
    assert wk._copies(l2, 750_000_000, 800_000_000) == 1


def test_w4_blocked_reference_matches_full_dequantization():
    import numpy as np

    rng = np.random.default_rng(42)
    n, k = 267, 512
    x = rng.standard_normal((8, k)).astype(np.float32)
    for kind, bs in (("Q4_K", 144), ("Q6_K", 210)):
        raw = rng.integers(0, 256, (n * (k // 256), bs), dtype=np.uint8)
        if kind == "Q4_K":
            raw[:, :4] = [0, 60, 0, 60]  # fp16 1.0 scales
        else:
            raw[:, -2:] = [0, 60]
        expected = x.astype(np.float64) @ wk.dequant(raw, kind, n, k).T
        np.testing.assert_allclose(wk._reference(raw.ravel(), kind, n, k, x), expected, atol=1e-10)


@pytest.mark.parametrize("kind,code", [("Q4_K", wk.TYPE_Q4_K), ("Q6_K", wk.TYPE_Q6_K)])
@pytest.mark.parametrize("width", [1, 8, 17, 24, 25, 32])
def test_half_only_preparation_is_measured_before_selection(monkeypatch, kind, code, width):
    layouts = [(code, (width + 7) // 8, 0)] * 2
    cuda = FakeCuda(monkeypatch, layouts, lambda variant, split, y: (2.0 - variant, 0))
    describe = cuda.im_w4_variant

    def variant_metadata(i, out):
        describe(i, out)
        out[5] = i  # second variant only consumes the rounded half activations

    monkeypatch.setattr(cuda, "im_w4_variant", variant_metadata)
    result = wk.tune("fake", None, tokens=(width,), ksplits=(1,), kinds=(kind,))
    assert result["entries"][0]["half_only"] is True
    assert [v for v, _, _ in cuda.calls].count(1) == 3
    dispatch = [list(map(int, row.split())) for row in wk.table_lines(result).splitlines()]
    assert dispatch == [[code, 64, 1024, b, 1, 1] for b in range((width - 1) // 8 * 8 + 1, width + 1)]

    def corrupt(variant, split, y):
        y[0] = variant
        return 2.0 - variant, 0

    cuda.sample = corrupt
    result = wk.tune("fake", None, tokens=(width,), ksplits=(1,), kinds=(kind,))
    assert result["entries"][0]["half_only"] is False
    assert result["entries"][0]["variant"] == 0


def test_native_activation_reuse_and_shared_memory_without_cuda(tmp_path):
    """Compile the two host-only definitions from the CUDA file. No driver, nvcc or fake device required."""
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    source = wk.SOURCE.read_text()
    cache = source[source.index("struct Prepared {"):source.index("Prepared prepared[16]")]
    sizes = source[source.index("template <int KS, int NT, int DQ>\nstruct XCfg"):source.index("// grid (row tiles")]
    test = """
        #include <cassert>
        using cudaStream_t = void *;
    """ + sizes + cache + """
        int main() {
            static_assert(XCfg<2, 4, 1>::SB == 0);
            static_assert(XCfg<2, 4, 0>::SMEM - XCfg<2, 4, 1>::SMEM == 8192);
            float x;
            int node, buffer;
            Prepared full{&node, 7, &x, 29, 5120, 32, nullptr, &buffer, true};
            Prepared light = full;
            light.sums = false;
            assert(full.covers(full) && full.covers(light) && light.covers(light));
            assert(!light.covers(full));
            Prepared grouped = light;
            grouped.grouped = true;
            assert(grouped.covers(grouped));
            assert(!light.covers(grouped) && !grouped.covers(light) && !full.covers(grouped));
            light.epoch++;
            assert(!full.covers(light));
            light.epoch--;
            light.buf = &node;
            assert(!full.covers(light));
            full.node = nullptr;
            assert(!full.covers(full));  // tuning must measure all activation preparation
        }
    """
    binary = tmp_path / "w4-preparation"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", str(binary)], input=test, text=True,
                   check=True, timeout=30)
    subprocess.run([str(binary)], check=True, timeout=5)


def test_native_wide_x_fragments_without_cuda(tmp_path):
    """Check all lanes of both W4R x layouts with real offset and fragment code, including padded token rows."""
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    source = wk.SOURCE.read_text()
    offset = source[source.index("template <bool GROUPED>"):source.index("template <bool SUMS, bool GROUPED")]
    load = source[source.index("template <bool GROUPED, int NT>"):source.index("// v9 (Q4_K")]
    test = """
        #include <cassert>
        #include <cstddef>
        #include <cstdint>
        #include <cstring>
        #include <vector>
        #define __host__
        #define __device__
        #define __forceinline__ inline
        using half = uint16_t;  // test only copies the bit patterns
        struct uint4 { half v[8]; };
        uint4 __ldg(const uint4 *p) {
            uint4 v;
            std::memcpy(&v, p, sizeof(v));
            return v;
        }
    """ + offset + load + """
        template <bool GROUPED, int NT>
        void check(int B, int K) {
            constexpr int rows = NT * 8;
            std::vector<half> packed(rows * K);
            auto value = [&](int n, int k) { return half(n < B ? 1 + (n * 479 + k) % 65534 : 0); };
            for (int n = 0; n < rows; ++n)
                for (int k = 0; k < K; ++k)
                    packed.at(x_offset<GROUPED>(n, k / 32, k % 32, rows, K)) = value(n, k);
            for (int grp = 0; grp < K / 32; ++grp)
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane / 4, c = lane % 4;
                    uint4 xv[NT];
                    load_q4_x<GROUPED>(packed.data(), K, grp / 8, grp % 8, g, c, xv);
                    for (int nt = 0; nt < NT; ++nt) {
                        if (GROUPED)
                            assert(x_offset<true>(8 * nt + g, grp, c * 8, rows, K) ==
                                   (grp * NT + nt) * 256 + lane * 8);
                        for (int i = 0; i < 8; ++i)
                            assert(xv[nt].v[i] == value(nt * 8 + g, grp * 32 + c * 8 + i));
                    }
                }
        }
        int main() {
            for (int K : {256, 5120, 8192, 25600}) {
                check<false, 1>(1, K);
                check<false, 2>(15, K);
                for (int B : {17, 23, 24}) {
                    check<false, 3>(B, K);
                    check<true, 3>(B, K);
                }
                for (int B : {25, 31, 32}) {
                    check<false, 4>(B, K);
                    check<true, 4>(B, K);
                }
            }
        }
    """
    binary = tmp_path / "w4-fragments"
    subprocess.run([compiler, "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(binary)], input=test, text=True,
                   check=True, timeout=30)
    subprocess.run([str(binary)], check=True, timeout=5)
