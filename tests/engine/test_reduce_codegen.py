"""Generated compact reductions stay bounded, pinned and fail closed."""

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from ironmule import reduce_codegen as codegen


def test_finite_schedule_and_deterministic_subset_includes_default():
    variants = codegen.schedules()
    assert variants == [(t, p) for t in (128, 256, 512) for p in (4, 8, 16, 32, 64, 128)]
    source = codegen.generate([(512, 16), (128, 4), (512, 16)]).decode()
    assert source == codegen.generate([(128, 4), (512, 16)]).decode()
    for t, p in ((128, 4), (256, 32), (512, 16)):
        assert source.count(f'im_compact_partial<{t}, {p}>') == 1
    assert 'im_compact_partial<128, 8>' not in source
    assert 'if (!threads && !parts) { threads = 256; parts = 32; }' in source
    assert codegen.generate() == codegen.generate(list(reversed(variants)))


@pytest.mark.parametrize('variant', [(True, 4), (128, True), (64, 4), (128, 3), (0, 0), (256.0, 32)])
def test_rejects_out_of_range_or_non_integer_specializations(variant):
    with pytest.raises(ValueError):
        codegen.generate([variant])


def test_generated_code_keeps_full_logits_fallback_and_stable_ties():
    source = codegen.generate([]).decode()
    assert 'if ((bits & 0x7fffffffu) >= 0x7f800000u) return ~0ull' in source
    assert 'if ((bits & 0x7fffffffu) == 0) bits = 0' in source
    assert '(im_key(rank) << 32) | (~i)' in source
    assert 'tokens[j] = -1' in source
    assert 'return false;' in source
    assert 'if (!im_compact_start(threads, parts, nullptr' in source
    assert 'CUDA_CHECK(cudaStreamSynchronize(stream))' in source


def test_rejects_wrong_pins_without_mutating_private_tree(tmp_path, monkeypatch):
    target, build = tmp_path / codegen.TARGET, tmp_path / codegen.BUILD
    target.parent.mkdir(parents=True)
    build.parent.mkdir(parents=True)
    target.write_bytes(b'cuda source')
    build.write_bytes(b'cmake source')
    monkeypatch.setattr(codegen, 'PIN', hashlib.sha256(b'cuda source').hexdigest())
    monkeypatch.setattr(codegen, 'CMAKE_PIN', hashlib.sha256(b'other').hexdigest())
    with pytest.raises(ValueError, match='unexpected upstream'):
        codegen.instrument(tmp_path)
    assert target.read_bytes() == b'cuda source' and build.read_bytes() == b'cmake source'


def test_instruments_only_isolated_tree_and_rejects_second_transform(tmp_path, monkeypatch):
    target, build = tmp_path / codegen.TARGET, tmp_path / codegen.BUILD
    target.parent.mkdir(parents=True)
    build.parent.mkdir(parents=True)
    target.write_bytes(b'cuda source')
    build.write_bytes(b'cmake source')
    monkeypatch.setattr(codegen, 'PIN', hashlib.sha256(b'cuda source').hexdigest())
    monkeypatch.setattr(codegen, 'CMAKE_PIN', hashlib.sha256(b'cmake source').hexdigest())
    generated = codegen.generate([(128, 4)])
    assert codegen.instrument(tmp_path, [(128, 4)]) == hashlib.sha256(generated).hexdigest()
    assert target.read_bytes() == b'cuda source' + generated
    assert build.read_bytes() == b'cmake source\ntarget_link_libraries(llama PRIVATE ggml-cuda)\n'
    with pytest.raises(ValueError, match='unexpected upstream'):
        codegen.instrument(tmp_path)
    assert target.read_bytes() == b'cuda source' + generated


def test_optional_pinned_source_is_copied_before_instrumentation(tmp_path):
    tree = os.environ.get('IRONMULE_TEST_MODERN_LLAMA_SOURCE')
    if not tree:
        pytest.skip('set IRONMULE_TEST_MODERN_LLAMA_SOURCE to the pinned llama.cpp tree')
    for relative in (codegen.TARGET, codegen.BUILD):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(tree) / relative, dest)
    originals = {p: (Path(tree) / p).read_bytes() for p in (codegen.TARGET, codegen.BUILD)}
    codegen.instrument(tmp_path, [(128, 4)])
    assert (tmp_path / codegen.TARGET).read_bytes().startswith(originals[codegen.TARGET])
    assert all((Path(tree) / p).read_bytes() == originals[p] for p in originals)


def test_explicit_default_initializes_and_resets_decode_threads():
    source = codegen.generate([(128, 16)], default=(128, 16), max_rows=64).decode()
    assert "static thread_local int im_threads = 128, im_parts = 16;" in source
    assert "if (!threads && !parts) { threads = 128; parts = 16; }" in source
    assert "rows > 64" in source and "constexpr size_t count = 64 * 128;" in source
    assert "im_compact_partial<256, 32>" not in source
    with pytest.raises(ValueError, match="invalid reduction shape"):
        codegen.generate([], default=(128, 3))
