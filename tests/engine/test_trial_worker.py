import io
import json

import pytest

from lab.portable_gpu import trial_worker


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_snapshot_requires_qualified_live_telemetry(monkeypatch):
    state = {'ready': True, 'ggml': {'gate': {'passes': True}, 'gguf_sha256': 'a' * 64,
             'gpu_layers': 0, 'settings': {}, 'trial': {'argmax_on_device': False, 'compact': 0, 'fallback': 2}}}
    monkeypatch.setattr(trial_worker, 'urlopen', lambda *a, **k: Response(json.dumps(state).encode()))
    assert trial_worker.snapshot('http://127.0.0.1:1')['fallback'] == 2
    state['ggml']['gate']['passes'] = False
    with pytest.raises(RuntimeError):
        trial_worker.snapshot('http://127.0.0.1:1')
    state['ggml']['gate']['passes'] = True
    state['ggml']['trial'].pop('compact')
    with pytest.raises(RuntimeError):
        trial_worker.snapshot('http://127.0.0.1:1')


def test_environment_selects_arm_and_strips_credentials(monkeypatch):
    monkeypatch.setenv('TEST_API_KEY', 'secret')
    monkeypatch.setenv('LLAMA_CPP_LIB_PATH', '/tmp/lib')
    monkeypatch.setenv('IRONMULE_MOE_UNRECOGNIZED', 'some value')
    for key in trial_worker.STRATEGY_ENV.values():
        monkeypatch.setenv(key, '1')
    env = trial_worker._environment(True)
    assert env['IRONMULE_ARGMAX'] == '1' and env['LLAMA_CPP_LIB_PATH'] == '/tmp/lib'
    assert 'TEST_API_KEY' not in env
    assert not set(trial_worker.STRATEGY_ENV.values()) & env.keys()
    assert 'IRONMULE_MOE_UNRECOGNIZED' not in env
    assert trial_worker._environment(False)['IRONMULE_ARGMAX'] == '0'


def test_grouped_experiment_cannot_change_controls_or_leak_from_parent(monkeypatch):
    monkeypatch.setenv('IRONMULE_GGML_PREFILL_BATCH', '1')
    monkeypatch.setenv('IRONMULE_TRIAL_GROUP_PREFILL', '0')
    assert trial_worker._environment(True)['IRONMULE_GGML_PREFILL_BATCH'] == '0'
    monkeypatch.setenv('IRONMULE_TRIAL_GROUP_PREFILL', '1')
    assert trial_worker._environment(True)['IRONMULE_GGML_PREFILL_BATCH'] == '1'
    assert trial_worker._environment(False)['IRONMULE_GGML_PREFILL_BATCH'] == '0'
