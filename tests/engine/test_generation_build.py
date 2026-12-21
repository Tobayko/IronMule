import os
import shutil
import subprocess
import sys
from contextlib import contextmanager

import pytest

from lab.portable_gpu import generation_build as images


@pytest.fixture
def native(tmp_path):
    if not shutil.which("cc") or not shutil.which("readelf"):
        pytest.skip("requires a local C toolchain")
    build = tmp_path / "build"
    out = build / "bin"
    out.mkdir(parents=True)
    (out / "libllama.so").symlink_to("libllama.so.1")
    (out / "libggml-base.so").symlink_to("libggml-base.so.1")
    compiler = ["cc", "-x", "c", "-", "-shared", "-fPIC"]

    def compile_base(value):
        destination = out / "libggml-base.so.1"
        destination.unlink(missing_ok=True)
        subprocess.run(compiler + ["-Wl,-soname,libggml-base.so.1", "-o", str(destination)],
                       input=f"int value(void) {{ return {value}; }}", text=True, check=True)

    def compile_llama(*args):
        subprocess.run(compiler + ["-Wl,-soname,libllama.so.1", "-L", str(out), "-lggml-base",
                                   "-Wl,-rpath," + str(out), "-o", str(out / "libllama.so.1"), *args],
                       input="extern int value(void); int answer(void) { return value(); }",
                       text=True, check=True)

    def binary():
        return {p.name: images._digest(p) for p in out.glob("lib*.so")}

    compile_base(42)
    compile_llama()
    return build, binary, compile_base, compile_llama


def test_frozen_generations_isolate_relinks_and_aliases(tmp_path, native):
    build, binary, compile_base, _ = native
    state = tmp_path / "state"
    first_binary = binary()
    first = images.freeze(state, build, first_binary)
    assert images.freeze(state, build, first_binary) == first
    compile_base(51)
    second_binary = binary()
    second = images.freeze(state, build, second_binary)
    assert first != second
    for image, value in ((first, 42), (second, 51)):
        directory = image / "bin"
        assert os.readlink(directory / "libllama.so.1") == "libllama.so"
        assert os.readlink(directory / "libggml-base.so.1") == "libggml-base.so"
        actual = subprocess.check_output(
            [sys.executable, "-c", "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).answer())",
             str(directory / "libllama.so")], env={**os.environ, "LD_LIBRARY_PATH": str(directory)}, text=True)
        assert int(actual) == value
    alias = first / "bin/libggml-base.so.1"
    alias.unlink()
    alias.symlink_to(build / "bin/libggml-base.so.1")
    with pytest.raises(ValueError, match="frozen native alias changed"):
        images.freeze(state, build, first_binary)


def test_refuses_missing_or_foreign_dependency_and_legacy_rpath(tmp_path, native):
    build, binary, _, compile_llama = native
    state = tmp_path / "state"
    with pytest.raises(ValueError, match="missing native ELF dependency|unexpected source"):
        images.freeze(state, build, {"libllama.so": binary()["libllama.so"]})
    bad = build / "bin/libllama.so.9"
    bad.symlink_to(tmp_path / "other.so")
    with pytest.raises(ValueError, match="escapes its bin directory"):
        images.freeze(state, build, binary())
    bad.unlink()
    compile_llama("-Wl,--disable-new-dtags")
    with pytest.raises(ValueError, match="unsafe ELF search path"):
        images.freeze(state, build, binary())
    assert [entry.name for entry in (state / "builds").iterdir()] == [".freeze.lock"]


def test_worker_uses_scope_specific_process_environment(tmp_path, native, monkeypatch):
    build, binary, _, _ = native
    state = tmp_path / "state"
    digests = binary()
    frozen = images.freeze(state, build, digests)
    monkeypatch.setattr(images, "NATIVE", {"llama": "libllama.so", "ggml": "libggml-base.so"})
    actual = {"llama": digests["libllama.so"], "ggml": digests["libggml-base.so"]}
    snapshot = {"native": actual}
    monkeypatch.setattr(images.trial_worker, "snapshot", lambda _: snapshot)
    captured = []

    @contextmanager
    def launch(model, root, **kwargs):
        captured.append(kwargs)
        yield "http://127.0.0.1:8000"

    monkeypatch.setattr(images.trial_worker, "worker", launch)
    scope = {"binary": digests, "runtime": {"group_equal_prompts": True}}
    monkeypatch.setenv("LD_LIBRARY_PATH", "/mutable")
    for candidate in (False, True):
        with images.worker(state, scope, tmp_path / "model", tmp_path, candidate=candidate, timeout=1) as url:
            assert url.endswith(":8000")
        options = captured[-1]
        assert options["candidate"] is candidate
        assert options["overrides"] == {"LD_LIBRARY_PATH": str(frozen / "bin"),
                                        "LLAMA_CPP_LIB_PATH": str(frozen / "bin"),
                                        "GGML_BACKEND_PATH": None,
                                        "IRONMULE_TRIAL_GROUP_PREFILL": str(int(candidate)),
                                        "IRONMULE_GGML_PREFILL_BATCH": str(int(candidate)),
                                        **dict.fromkeys(images.trial_worker.STRATEGY_ENV.values())}
    assert os.environ["LD_LIBRARY_PATH"] == "/mutable"
    from ironmule import arrival_policy, layout_policy, mixed_policy, wave_policy

    runtime = dict(scope["runtime"], arrival_policy=arrival_policy.DRAIN, wave_policy=wave_policy.VERSION,
                   stream_dispatch=arrival_policy.NATIVE_FIRST, mixed_lead=mixed_policy.SPLIT,
                   mixed_cuda=layout_policy.SHORT_CUDA, prefill_rendezvous="first-long-v1")
    for candidate in (False, True):
        with images.worker(state, dict(scope, runtime=runtime), tmp_path / "model", tmp_path,
                           candidate=candidate, timeout=1):
            flags = captured[-1]["overrides"]
            assert ("IRONMULE_MOE_PAIR" in flags) is candidate
            assert "IRONMULE_MOE_DISPATCH" not in flags
            if candidate:
                assert flags["IRONMULE_MOE_PAIR"] == "first-long-v1"

    strategy = {"tile": 48, "stripe": 32, "rows": 4, "graph": 1, "packed": 0, "ordered": 1}
    with (pytest.raises(ValueError, match="worker strategy differs"),
          images.worker(state, dict(scope, strategy=strategy), tmp_path / "model", tmp_path, candidate=True, timeout=1)):
        pytest.fail("worker without strategy escaped")
    snapshot["strategy"] = strategy
    with images.worker(state, dict(scope, strategy=strategy), tmp_path / "model", tmp_path, candidate=True, timeout=1):
        assert {k: v for k, v in captured[-1]["overrides"].items() if k in images.trial_worker.STRATEGY_ENV.values() and v is not None} == {
            "GGML_CUDA_GRAPH_OPT": "1", "IRONMULE_MOE_PACKED": "0", "IRONMULE_MOE_ORDERED": "1",
        }
    del snapshot["strategy"]
    actual["llama"] = "0" * 64
    with (pytest.raises(ValueError, match="worker loaded libraries"),
          images.worker(state, scope, tmp_path / "model", tmp_path, candidate=True, timeout=1)):
        pytest.fail("unverified worker escaped")


def test_strategy_linkage_rejects_stale_specializations_and_hidden_exports(tmp_path, native):
    import json

    build = native[0]
    target = build / "bin/libggml-cuda.so"
    layout = {"sha256": "d"*64}
    plan = {"stripe": 8, "layout": layout}
    header = 'const char *ironmule_layout_sha256(void) {return "' + layout["sha256"] + '";}'
    counter = "long long ironmule_layout_calls(void) {return 0;}"
    raw = json.dumps(plan, sort_keys=True, separators=(",", ":")).replace('"', '\\"')
    marker = 'const char *ironmule_strategy_json(void) {return "' + raw + '";}'

    def link(code):
        subprocess.run(["cc", "-x", "c", "-", "-shared", "-fPIC", "-o", str(target)],
                       input=code, text=True, check=True)

    link(header + counter)
    with pytest.raises(ValueError, match="exports"):
        images.strategy_exports(build, "screen", layout)
    policy = json.dumps('ironmule.columns.v1="screen"')
    width = ('int ironmule_width_stripe(int n) {return n;} int ironmule_striped_calls(void) {return 1;}'
             f'const char *ironmule_mmvq_policy(void) {{return {policy};}}')
    link(header + counter + width)
    assert len(images.strategy_exports(build, "screen", layout)) == 5
    for old in (None, "screen", plan):
        with pytest.raises(ValueError, match="exports"):
            images.strategy_exports(build, old, layout if old == plan else None)
    link(header + "static " + counter + marker)
    with pytest.raises(ValueError, match="exports"):
        images.strategy_exports(build, plan, layout)
    link(header + counter + marker)
    assert len(images.strategy_exports(build, plan, layout)) == 3
    for stale, info in ((dict(plan, stripe=32), layout), (plan, {"sha256": "e"*64})):
        with pytest.raises(ValueError, match="marker"):
            images.strategy_exports(build, stale, info)
    link("int other(void) {return 0;}")
    assert images.strategy_exports(build, None, None) == []
