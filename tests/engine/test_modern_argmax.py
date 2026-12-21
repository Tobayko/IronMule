"""Contract checks for the pinned modern AM1 transform."""

import os
import shutil
from pathlib import Path

import pytest

from ironmule.modern_argmax import instrument


def test_rejects_unpinned_context_without_writing_either_file(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cpp = src / "llama-context.cpp"
    header = src / "llama-context.h"
    cpp.write_text("// different source\n")
    header.write_text("// different header\n")
    with pytest.raises(ValueError, match="wrong modern llama context revision"):
        instrument(tmp_path)
    assert cpp.read_text() == "// different source\n"
    assert header.read_text() == "// different header\n"


def test_pinned_modern_context_keeps_stock_copy_and_per_row_status(tmp_path):
    tree = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not tree:
        pytest.skip("set IRONMULE_TEST_MODERN_LLAMA_SOURCE to the pinned llama.cpp tree")
    src = tmp_path / "src"
    src.mkdir()
    for name in ("llama-context.cpp", "llama-context.h"):
        shutil.copyfile(Path(tree) / "src" / name, src / name)

    instrument(tmp_path)
    cpp = (src / "llama-context.cpp").read_text()
    header = (src / "llama-context.h").read_text()
    assert "ironmule_argmax_only_version() { return 2; }" in cpp
    assert "static thread_local bool ironmule_argmax_only = false;" in cpp
    assert "int32_t ironmule_argmax_token(int32_t i);" in header

    reduce_at = cpp.index("compact = ironmule_reduce_cuda")
    copy_at = cpp.index("ggml_backend_tensor_get_async(backend_res, t_logits, logits_out", reduce_at)
    assert "if (!compact)" in cpp[reduce_at:copy_at]
    assert "std::fill(first, last, -1);" in cpp[reduce_at:copy_at]
    assert "std::swap(ironmule_tokens[i0], ironmule_tokens[i1]);" in cpp
    for signature in ("llama_context::decode(const llama_batch_ext", "llama_context::output_reserve("):
        start = cpp.index(signature)
        assert "ironmule_tokens_ready = false;" in cpp[start:cpp.index(";", cpp.index(
            "ironmule_tokens_ready = false;", start)) + 1]

    with pytest.raises(ValueError, match="wrong modern llama context revision"):
        instrument(tmp_path)
    assert (src / "llama-context.cpp").read_text() == cpp
    assert (src / "llama-context.h").read_text() == header
