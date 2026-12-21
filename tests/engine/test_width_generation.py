"""Attest the new private image without giving a historical pass new authority."""
import os
import shutil
from pathlib import Path

import pytest

from ironmule import modern_argmax, reduce_codegen as codegen
from ironmule._experience_store import sha
from lab.portable_gpu import cuda_dream, generation_history, generations, paired_watch, reduction_build, width_watch


def test_binding_and_journal_source_remain_specific_to_one_study(monkeypatch):
    monkeypatch.setattr(cuda_dream, "_scope", lambda _: {"runtime": {"group_equal_prompts": True}})
    monkeypatch.delenv("IRONMULE_WIDTH8", raising=False)
    initial = generations.binding(None)
    monkeypatch.setenv("IRONMULE_WIDTH8", "unmeasured")
    with pytest.raises(ValueError):
        generations.binding(None)
    monkeypatch.setenv("IRONMULE_WIDTH8", width_watch.VERSION)
    adaptive = generations.binding(None)
    assert adaptive["runtime"]["generation_code"] != initial["runtime"]["generation_code"]
    shape = [256, 64]
    control = generation_history._specialized(initial, shape, {})
    parent = generation_history._specialized(adaptive, shape, {})
    assert parent["generated_sha256"] == control["generated_sha256"]
    monkeypatch.delenv("IRONMULE_WIDTH8")
    plan = {"graph": 0, "packed": 0}
    monkeypatch.setattr(generation_history.evolution, "validate", lambda p: p == plan)
    monkeypatch.setattr(paired_watch, "_scope", lambda _: None)
    candidate = generation_history._specialized(adaptive, shape, {}, plan)
    assert candidate["generated_sha256"] == sha(codegen.generate([shape], default=shape, width8=True))
    assert candidate["generated_sha256"] != parent["generated_sha256"]
    paired_watch._specialization(candidate)
    for changed in (dict(candidate, generated_sha256=parent["generated_sha256"]),
                    dict(candidate, runtime=initial["runtime"]), dict(candidate, shape=[256, 128]),
                    dict(candidate, runtime={"group_equal_prompts": True, "width8": True})):
        with pytest.raises(ValueError):
            paired_watch._specialization(changed)


def test_restorable_cuda_build_rejects_a_modified_kernel(tmp_path):
    if not (tree := os.getenv("IRONMULE_TEST_MODERN_LLAMA_SOURCE")):
        pytest.skip("pinned GGML tree not available")
    for path in [codegen.TARGET, codegen.BUILD, *(Path("src") / name for name in modern_argmax._SOURCE)]:
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(Path(tree) / path, tmp_path / path)
    prepare = reduction_build._prepare
    shape = (256, 64)
    with pytest.raises(ValueError):
        reduction_build._generated(None, width8=True)
    full = prepare(tmp_path, None)
    control = prepare(tmp_path, shape)
    candidate = prepare(tmp_path, shape, width8=True)
    assert candidate == codegen.generate([shape], default=shape, width8=True)
    assert prepare(tmp_path, shape) == control and prepare(tmp_path, None) == full
    assert prepare(tmp_path, shape, width8=True) == candidate
    path = tmp_path / codegen.TARGET
    path.write_bytes(path.read_bytes().replace(b"return rows == 8;", b"return rows == 4;"))
    with pytest.raises(ValueError, match="unexpected generated"):
        prepare(tmp_path, None)
