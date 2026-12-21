import json
from types import SimpleNamespace

import pytest

from lab.portable_gpu import strategy_search as search


def test_build_restores_source_after_failure(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(search.moe_codegen, 'patch', lambda tree, plan: seen.append(plan))
    def fail(*args):
        raise RuntimeError('build failed')
    monkeypatch.setattr(search.reduction_build, 'build', fail)
    with pytest.raises(RuntimeError):
        search.build(tmp_path, tmp_path, [256, 32], 2, tmp_path / 'log', plan='screen')
    assert seen == ['screen', None]


def test_search_records_errors_and_confirmation(monkeypatch, tmp_path):
    import ironmule

    plans = [{'tile': 16, 'stripe': 1}, {'tile': 32, 'stripe': 1}]
    evolution = SimpleNamespace(start=lambda champion, trials: {'rows': []},
                                next_plan=lambda screen: plans[len(screen['rows'])] if len(screen['rows']) < 2 else None)
    monkeypatch.setattr(ironmule, 'evolution', evolution, raising=False)
    builds = []
    monkeypatch.setattr(search, 'build', lambda *a, **k: builds.append((a, k)))
    def run(args, folder, plan, label):
        if plan == plans[1]:
            raise TimeoutError()
        return {'digest': 'a' * 64}
    monkeypatch.setattr(search, '_probe', run)
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path / 'build', jobs=2)
    history = SimpleNamespace(champion={'shape': [256, 32]}, trials=[])
    result = search.search(args, tmp_path, history)
    assert builds[0][1]['plan'] == 'screen'
    assert result['rows'][1]['error'] == 'TimeoutError'
    assert json.loads((tmp_path / 'screen.json').read_text()) == result
    assert search.confirm(args, tmp_path, plans[0], result) == {'digest': 'a' * 64}
    result['rows'][0]['sample']['digest'] = 'b' * 64
    with pytest.raises(ValueError):
        search.confirm(args, tmp_path, plans[0], result)


def test_probe_pins_build_and_caps_timeout(monkeypatch, tmp_path):
    seen = {}
    class Process:
        pid = 12345
        returncode = 0
        def __init__(self, command, **kwargs):
            seen.update(command=command, **kwargs)
        def communicate(self, timeout):
            seen['timeout'] = timeout
            return b'{"digest":"abc"}', None
        def poll(self):
            return 0
    monkeypatch.setattr(search.subprocess, 'Popen', Process)
    monkeypatch.setattr(search.os, 'killpg', lambda *args: None)
    monkeypatch.setenv('SERVICE_API_KEY', 'private')
    monkeypatch.setenv('GGML_BACKEND_PATH', '/wrong')
    monkeypatch.setenv('GGML_CUDA_GRAPH_OPT', '1')
    args = SimpleNamespace(bindings=tmp_path / 'bindings', build=tmp_path / 'build',
                           model=tmp_path / 'model.gguf', timeout=300)
    result = search._probe(args, tmp_path, {'tile': 32, 'stripe': 1, 'rows': 2, 'graph': 0}, 'p')
    assert result == {'digest': 'abc'} and seen['timeout'] == 120
    assert seen['env']['LLAMA_CPP_LIB_PATH'] == str(args.build / 'bin')
    assert seen['env']['IRONMULE_MOE_TILE'] == '32'
    assert 'SERVICE_API_KEY' not in seen['env']
    assert 'GGML_BACKEND_PATH' not in seen['env']
    assert seen['env']['GGML_CUDA_GRAPH_OPT'] == '0'
    assert seen['start_new_session'] is True
