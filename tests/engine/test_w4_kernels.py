"""W4R (ironmule/w4_kernels.py): which token counts the measured widths cover; cache identity and corruption recovery."""
from ironmule import w4_kernels as wk


def test_the_measured_widths_cover_every_tile_count_up_to_32_tokens():
    # a token count is served by the measurement of its tile count (8 tokens a tile); 17-24 tokens are three tiles
    assert {-(-t // 8) for t in wk.TOKENS if t > 1} == {1, 2, 3, 4}


def test_every_token_count_from_1_to_32_gets_a_table_line():
    entries = [{"type": wk.TYPE_Q4_K, "N": 25600, "K": 5120, "B": b, "variant": 7, "ksplit": 1} for b in wk.TOKENS]
    lines = wk.table_lines({"entries": entries}).split()
    served = sorted(int(lines[i + 3]) for i in range(0, len(lines), 6))
    assert served == list(range(1, 33))
    without_24 = [e for e in entries if e["B"] != 24]  # the tuner before the fix
    lines = wk.table_lines({"entries": without_24}).split()
    assert not {int(lines[i + 3]) for i in range(0, len(lines), 6)} & set(range(17, 25))



def test_w4_cache_verifies_artifacts_and_device_binding(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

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
    assert ensure() != first and len(calls) == 4
    monkeypatch.setattr(wk, "tune", lambda *a, **k: {"entries": []})
    identity["devices"] = [{"uuid": "unqualified"}]
    assert ensure() is None
    monkeypatch.setattr(wk, "tune", lambda *a, **k: 1 / 0)
    assert ensure() is None


def test_w4_native_errors_and_bad_measurements_survive_strict_json(tmp_path, monkeypatch):
    import ctypes
    import json

    import numpy as np

    class Kernel:
        def im_w4_bench(self, vid, raw, nbytes, rows, k, data, batch, split, copies, reps, timing, output):
            if vid == 0:
                return 10  # Native allocator failure. No output or timing exists.
            ctypes.cast(timing, ctypes.POINTER(ctypes.c_double))[0] = (float("nan") if vid == 2 else 12.25)
            dest = np.ctypeslib.as_array(ctypes.cast(output, ctypes.POINTER(ctypes.c_float)), shape=(batch * rows,))
            dest.fill(float("nan") if vid == 1 else 1.0 if vid == 3 else 0.0)
            return 0

    monkeypatch.setattr(wk, "_lib", lambda _: Kernel())
    monkeypatch.setattr(wk, "variants", lambda _: [{"id": i, "type": 12, "nt": 1} for i in range(5)])
    monkeypatch.setattr(wk, "q4k_tensors", lambda gguf, kind: {(256, 16): {"data": np.zeros(16 * 144, np.uint8)}})
    monkeypatch.setattr(wk, "fingerprint", dict)
    result = wk.tune("fixture", tmp_path / "kernel.so", tokens=[1], ksplits=[1], kinds=["Q4_K"], log=lambda *a, **k: None)
    parsed = json.loads(json.dumps(result, allow_nan=False))
    assert [(r["variant"], r["rejection"]) for r in parsed["measured"]] == [
        (0, "native_error"), (1, "nonfinite_output_error"), (2, "invalid_timing"), (3, "output_error_bound"), (4, None)]
    assert parsed["measured"][0]["rc"] == 10 and parsed["measured"][0]["rel_err"] is None
    assert [r["variant"] for r in parsed["entries"]] == [4]
    from lab.w4bw.tables import best
    assert [r["variant"] for r in best(parsed["measured"], lambda row: True)] == [4]


def test_w4_receipt_serialization_failure_leaves_no_partial_generation(tmp_path, monkeypatch):
    import pytest

    gguf = tmp_path / "model"
    gguf.write_bytes(b"model")
    cache = tmp_path / "cache"
    monkeypatch.setattr(wk, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(wk, "compute_capability", lambda: "80")
    monkeypatch.setattr(wk, "fingerprint", lambda: {"driver": "d", "nvcc": "toolkit", "devices": ["GPU"]})
    def build(work, arch):
        path = work / "compiled.so"
        path.write_bytes(b"binary")
        return path
    entries = [{"type": 12, "N": 16, "K": 256, "B": 1, "variant": 4, "ksplit": 1}]
    monkeypatch.setattr(wk, "build", build)
    monkeypatch.setattr(wk, "tune", lambda *a, **k: {"entries": entries, "diagnostic": float("inf")})
    with pytest.raises(ValueError, match="JSON"):
        wk.ensure(str(gguf), cache)
    assert not list(cache.rglob("kernel.so")) and not list(cache.rglob("dispatch.table"))
    monkeypatch.setattr(wk, "tune", lambda *a, **k: {"entries": entries})
    lib, table = wk.ensure(str(gguf), cache)
    assert lib.is_file() and table.is_file() and table.with_name("measurement.json").is_file()


def test_a8_rows_cover_each_range_the_library_keys_on():
    # native/kernels/w4mma.cu a8_range: <= 1024, <= 4096, more
    assert [wk.a8_range(b) for b in (1, 1024, 1025, 4096, 4097)] == [0, 0, 1, 1, 2]
    assert sorted({wk.a8_range(b) for b in wk.A8_ROWS}) == [0, 1, 2]


def test_a8_choices_reach_the_table_and_a_failed_measurement_chooses_cublas(tmp_path, monkeypatch):
    import ctypes
    import json

    import numpy as np

    K, N, rows = 256, 2048, 4
    raw = np.zeros(N * (K // 256) * 144, np.uint8)
    seen = []

    class Kernel:
        def im_a8_bench(self, w, nbytes, n, k, x, bx, b, f16, rounds, reps, a8_ms, cublas_ms, out):
            seen.append((n, k, bx, b, f16))
            if b == 2048 and f16:
                return 10  # native allocator failure: no output, no timing
            ctypes.cast(a8_ms, ctypes.POINTER(ctypes.c_double))[0] = 1.0 if b == 512 else 0.99
            ctypes.cast(cublas_ms, ctypes.POINTER(ctypes.c_double))[0] = 1.0 if b != 512 else 2.0
            dest = np.ctypeslib.as_array(ctypes.cast(out, ctypes.POINTER(ctypes.c_float)), shape=(bx * n,))
            dest.fill(1.0 if b == 6144 and f16 else 0.0)  # the weights are zero: 1.0 everywhere is a wrong answer
            return 0

    monkeypatch.setattr(wk, "_a8_lib", lambda _: Kernel())
    monkeypatch.setattr(wk, "q4k_tensors", lambda gguf, kind: {
        (K, N): {"data": raw}, (K, 1024): {"data": raw[:1024 * 144]}})  # k, v: too narrow, left to cuBLAS
    result = wk.tune_a8("fixture", tmp_path / "kernel.so", check_rows=rows, log=lambda *a, **k: None)
    parsed = json.loads(json.dumps(result, allow_nan=False))
    assert {s[0] for s in seen} == {N} and {s[2] for s in seen} == {rows}
    got = {(r["B"], r["f16"]): (r["a8"], r["rejection"]) for r in parsed["measured"]}
    assert got == {(512, 0): (True, None), (512, 1): (True, None),  # 2x faster
                   (2048, 0): (False, None), (2048, 1): (False, "native_error"),  # 1 % is inside the 3 % margin
                   (6144, 0): (False, None), (6144, 1): (False, "output_error_bound")}
    lines = wk.table_lines({"entries": [], "a8": parsed}).split("\n")
    assert sorted(line for line in lines if line) == sorted(
        f"{wk.TYPE_A8} {N} {K} {wk.a8_range(b)} {f16} {int(a8)}" for (b, f16), (a8, _) in got.items())


def test_a8_tuning_runs_only_when_asked_and_has_its_own_cache_entry(tmp_path, monkeypatch):
    gguf = tmp_path / "model"
    gguf.write_bytes(b"model")
    cache = tmp_path / "cache"
    monkeypatch.setattr(wk, "nvcc_path", lambda: "nvcc")
    monkeypatch.setattr(wk, "compute_capability", lambda: "89")
    monkeypatch.setattr(wk, "fingerprint", lambda: {"driver": "d", "nvcc": "toolkit", "devices": ["GPU"]})

    def build(work, arch):
        path = work / "compiled.so"
        path.write_bytes(b"binary")
        return path

    entries = [{"type": 12, "N": 16, "K": 256, "B": 1, "variant": 4, "ksplit": 1}]
    a8_calls = []
    monkeypatch.setattr(wk, "build", build)
    monkeypatch.setattr(wk, "tune", lambda *a, **k: {"entries": entries})
    monkeypatch.setattr(wk, "tune_a8", lambda *a, **k: a8_calls.append(1) or {"measured": [
        {"N": 25600, "K": 5120, "B": 512, "range": 0, "f16": 1, "a8": True}]})
    monkeypatch.delenv("IRONMULE_A8", raising=False)
    plain = wk.ensure(str(gguf), cache)
    assert not a8_calls and f"{wk.TYPE_A8} " not in plain[1].read_text()
    monkeypatch.setenv("IRONMULE_A8", "1")
    tuned = wk.ensure(str(gguf), cache)
    assert a8_calls == [1] and tuned[1] != plain[1]
    assert f"{wk.TYPE_A8} 25600 5120 0 1 1" in tuned[1].read_text().splitlines()
    assert wk.ensure(str(gguf), cache) == tuned and a8_calls == [1]  # reused, not measured again
    monkeypatch.setenv("IRONMULE_A8", "0")
    assert wk.ensure(str(gguf), cache) == plain
