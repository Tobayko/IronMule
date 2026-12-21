import ctypes
from types import SimpleNamespace

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_memory import qwen35_memory


@pytest.mark.parametrize("enabled", [False, True])
def test_flash_attention_uses_the_context_abi(enabled):
    class ModernContext(ctypes.Structure):
        _fields_ = [("flash_attn_type", ctypes.c_int)]

    modern = ModernContext(-1)
    legacy = SimpleNamespace(flash_attn=None)
    lib = SimpleNamespace(LLAMA_FLASH_ATTN_TYPE_ENABLED=1, LLAMA_FLASH_ATTN_TYPE_DISABLED=0)
    ge._attention_params(lib, modern, enabled)
    ge._attention_params(lib, legacy, enabled)
    assert modern.flash_attn_type == int(enabled)
    assert legacy.flash_attn is enabled


def test_recurrent_detection_preserves_legacy_bindings():
    assert not ge._recurrent_model(SimpleNamespace(), None)
    model = object()
    assert ge._recurrent_model(SimpleNamespace(llama_model_is_hybrid=lambda ptr: ptr is model), model)


def test_qwen35_memory_accounts_for_state_and_attention():
    geometry = dict(inner=4096, state=128, groups=16, conv=4)
    state_bytes = 4 * (3 * (4096 + 2 * 16 * 128) + 128 * 4096)
    assert qwen35_memory(40, 1024, 513, **geometry) == 40 * (1024 * 768 + state_bytes)


def test_completed_recurrent_streams_do_not_receive_bos_placeholders():
    from tests.engine.test_ggml_engine import _streams_engine

    engine, calls, _ = _streams_engine()
    engine.recurrent, engine.prefix_reuse = True, False
    jobs = [ge.Job([11, 12], 6), ge.Job([13, 14], 2), ge.Job([15, 16], 6)]
    engine.run(jobs)
    assert [len(job.tokens) for job in jobs] == [6, 2, 6]
    assert all(t != 1 for call in calls for t, _, _ in call)


def test_recurrent_trial_limits_equal_prompts_to_adjacent_pairs(monkeypatch):
    engine = ge.GgmlEngine.__new__(ge.GgmlEngine)
    engine.recurrent = True
    engine.seq_ctx = 1024
    fresh = [(seq, ge.Job([1] * length, 8), 0)
             for seq, length in [(0, 33), (1, 33), (2, 33), (3, 33), (4, 33), (6, 33), (7, 32)]]

    def partition():
        return [[item[0] for item in group] for group in engine._prefill_groups(fresh)]

    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    assert partition() == [[0, 1], [2, 3], [4], [6], [7]]
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL")
    assert partition() == [[0, 1, 2, 3, 4], [6], [7]]
