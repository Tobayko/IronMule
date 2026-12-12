"""AM1 v2 upgrade and native decode. Set IRONMULE_AM1_TEST_GGUF to a local Llama GGUF for the CPU test."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.mark.parametrize("cached", [False, True])
def test_am1_applies_to_fresh_and_cached_v1_builds_once(tmp_path, monkeypatch, cached):
    from tools import build_ggml

    marker = tmp_path / ".ironmule-am1"
    if cached:
        marker.write_text("applied\n")
    patches = []
    monkeypatch.setattr(build_ggml, "run", lambda command: patches.append(Path(command[-1]).name))
    for _ in range(2):
        assert build_ggml.patch(tmp_path, ["am1"]) == ["am1"]
    expected = ["llama-context-v2.cpp.diff", "llama-context.h.diff"]
    assert patches == (expected if cached else ["llama-context.cpp.diff", *expected])


@pytest.mark.integration
def test_native_mixed_microbatches_permutation_and_callbacks(monkeypatch):
    """Two sequences of 300 tokens cross the 512-token physical batch in split-KV mode."""
    model = os.environ.get("IRONMULE_AM1_TEST_GGUF")
    if not model:
        pytest.skip("set IRONMULE_AM1_TEST_GGUF and the GGML build's two exported paths")
    from ironmule import ggml_argmax, ggml_engine

    monkeypatch.setattr(ggml_engine, "GPU_LAYERS", "0")
    monkeypatch.setattr(ggml_engine, "PILOT", False)
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    engine = ggml_engine.GgmlEngine(model, threads=1, seqs=2, seq_ctx=1024, kv_unified=False)
    try:
        am = ggml_argmax.load(engine.L)
        assert am is not None and am.subscribe is not None
        indices = [5, 119, 294, 299, 303, 501, 579, 599]
        batch = engine._batch_for(600)
        for i in range(600):
            batch.token[i], batch.pos[i] = 5 + i % 64, i % 300
            batch.n_seq_id[i], batch.seq_id[i][0], batch.logits[i] = 1, i // 300, int(i in indices)

        def full_rows():
            engine._clear()
            assert engine.L.llama_decode(engine.ctx, batch) == 0
            assert all(am.token(engine.ctx, i) == -1 for i in indices)
            return {i: int(logits(i).argmax()) for i in indices}

        def logits(i):
            ptr = engine.L.llama_get_logits_ith(engine.ctx, i)
            return engine.np.ctypeslib.as_array(ptr, shape=(engine.n_vocab,))

        reference = full_rows()
        for mixed in (False, True):
            notifications = []

            def receive(row, token, mixed=mixed, notifications=notifications):
                notifications.append((row, token))
                if mixed:
                    am.enable(0)  # Return full logits for the next physical batch.

            engine._clear()
            assert am.decode(engine.L.llama_decode, engine.ctx, batch, receive) == 0
            # Compact callbacks use original input positions, in physical execution order.
            order = [5, 119, 303, 501] + ([] if mixed else [294, 299, 579, 599])
            assert notifications == [(i, reference[i]) for i in order]
            assert am.token(engine.ctx, 0) == am.token(engine.ctx, 600) == -1
            for i in indices:
                token = am.token(engine.ctx, i)
                if i in order:
                    assert token == reference[i]
                else:
                    assert token == -1 and logits(i).argmax() == reference[i]
                    logits(i)[0] = 0.0  # An integer first logit must never become a token marker.
                    assert am.token(engine.ctx, i) == -1
            assert am.token(engine.ctx, -1) == (-1 if mixed else reference[599])
        assert full_rows() == reference

        # Neither the mode nor a subscription may cross threads.
        unexpected = []
        callback = ggml_argmax._Callback(lambda i, token: unexpected.append((i, token)))
        am.subscribe(callback)
        am.enable(1)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert pool.submit(full_rows).result() == reference
                engine._clear()
                assert pool.submit(am.decode, engine.L.llama_decode, engine.ctx, batch, None).result() == 0
                assert not unexpected
        finally:
            am.enable(0)
            am.subscribe(ggml_argmax._Callback())
    finally:
        engine.close()
