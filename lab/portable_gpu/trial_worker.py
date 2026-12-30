"""Bounded local production service for matched trial arms."""
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

from ironmule_product.state import ProductStore

STRATEGY_ENV = {'graph': 'GGML_CUDA_GRAPH_OPT', 'packed': 'IRONMULE_MOE_PACKED', 'ordered': 'IRONMULE_MOE_ORDERED',
                'burst': 'IRONMULE_MOE_BURST', 'triple': 'IRONMULE_MOE_TRIPLE', 'gather': 'IRONMULE_MOE_GATHER',
                'short': 'IRONMULE_MOE_SHORT', 'lead': 'IRONMULE_MOE_LEAD'}


def snapshot(url):
    with urlopen(url + '/health', timeout=10) as response:
        data = json.load(response)
    ggml = data.get('ggml') or {}
    trial = ggml.get('trial') or {}
    digest = ggml.get('gguf_sha256')
    layers = ggml.get('gpu_layers')
    if (data.get('ready') is not True or (ggml.get('gate') or {}).get('passes') is not True
            or type(digest) is not str or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
            or type(layers) is not int or layers < 0 or type(trial.get('argmax_on_device')) is not bool
            or any(type(trial.get(k)) is not int or trial[k] < 0 for k in ('compact', 'fallback'))):
        raise RuntimeError('unqualified or incomplete worker telemetry')
    settings = ggml.get('settings')
    if type(settings) is not dict:
        raise RuntimeError('missing worker settings')
    strategy = {}
    schedule = data.get('schedule') or {}
    if 'arrivals' in schedule:
        strategy['arrivals'] = schedule['arrivals']
    if 'strategy' in ggml:
        from ironmule.evolution import validate

        validate(ggml['strategy'])
        strategy['strategy'] = ggml['strategy']
        if 'gather' in ggml['strategy']:
            strategy['admission'] = {'limit_ms': schedule.get('strategy_gather_ms'),
                                     'waits': schedule.get('strategy_waits'), 'joins': schedule.get('strategy_joins')}
    return {'gguf_sha256': digest, 'gpu_layers': layers, 'settings': settings,
            'native': ggml.get('trial_native'), 'gate': ggml['gate'],
            'prefill': ggml.get('prefill_batch'), 'streams': ggml.get('stream_qualification'),
            'requests': {k: data.get(k + '_requests') for k in ('completed', 'failed', 'cancelled')},
            **strategy,
            **{k: trial[k] for k in ('argmax_on_device', 'compact', 'fallback')}}


def after_wave(url, count, deadline):
    """Allow the server to finish accounting for the last completed stream."""
    end = min(deadline, time.monotonic() + .5)
    while True:
        state = snapshot(url)
        requests = state["requests"]
        if requests["failed"] or requests["cancelled"] or requests["completed"] > count:
            raise ValueError("competing or failed requests during trial")
        # The final stream can complete just before the scheduler retires
        # the group and publishes its arrival observations.
        covered = state.get("arrivals", {}).get("covered", count)
        if type(covered) is not int or not 0 <= covered <= count:
            raise ValueError("unexpected FIFO completion count")
        if requests["completed"] == count and covered == count:
            return state
        if time.monotonic() >= end:
            raise TimeoutError("missing HTTP wave completions")
        time.sleep(.005)


def _environment(candidate):
    # Preserve build and runtime configuration, never inherit cloud or service credentials.
    deny = ('TOKEN', 'SECRET', 'PASSWORD', 'CREDENTIAL', 'API_KEY', 'PRIVATE_KEY', 'ACCESS_KEY', 'AUTH')
    keep = {'PATH', 'HOME', 'LANG', 'TMPDIR', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
            'CUDA_HOME', 'LLAMA_CPP_LIB_PATH', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'}
    env = {k: v for k, v in os.environ.items()
           if (k in keep or k.startswith(('IRONMULE_', 'GGML_')))
           and not k.startswith('IRONMULE_MOE_') and k != STRATEGY_ENV['graph']
           and not any(word in k.upper() for word in deny)}
    env['IRONMULE_ARGMAX'] = '1' if candidate else '0'
    grouped = candidate and env.get('IRONMULE_TRIAL_GROUP_PREFILL') == '1'
    env['IRONMULE_GGML_PREFILL_BATCH'] = '1' if grouped else '0'
    env['IRONMULE_W4'] = '0'
    for key in ('IRONMULE_KG_LIB', 'IRONMULE_GGML_COMPACT_PROPOSAL', 'IRONMULE_PROFILE_WAKE',
                'IRONMULE_PROFILE_BEFORE', 'IRONMULE_PROFILE_PREFIX', 'IRONMULE_PROFILE_FRONT',
                'IRONMULE_PROFILE_LIVE', 'IRONMULE_PROFILE_LIVE_STUDY', 'IRONMULE_PROFILE_LIVE_TIP',
                'IRONMULE_LIVE_PREFLIGHT'):
        env.pop(key, None)
    return env


@contextmanager
def worker(model: Path, root: Path, *, candidate: bool, timeout: float, overrides=None):
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    model, root = Path(model).resolve(strict=True), Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    ProductStore(root / 'state').setup('server', only_if_missing=True)
    index = 0
    while (root / f'server-{index}.log').exists():
        index += 1
    log = root / f'server-{index}.log'
    command = [sys.executable, '-u', '-m', 'ironmule_cli', 'serve', '--state-dir', str(root / 'state'),
               '--engine', 'ggml', '--gguf', str(model), '--host', '127.0.0.1', '--port', '0',
               '--no-thinking', '--agent', 'off', '--speculate', 'off', '--learning', 'off',
               '--schedule', 'reference', '--knobs', 'reference']
    deadline = time.monotonic() + timeout
    env = _environment(candidate)
    for key, value in (overrides or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    with log.open('x') as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
    try:
        with log.open() as inp:
            while time.monotonic() < deadline:
                pos = inp.tell()
                line = inp.readline()
                if not line.endswith('\n'):
                    inp.seek(pos)
                    if proc.poll() is not None:
                        raise RuntimeError(f'worker exited before ready; see {log}')
                    time.sleep(.1)
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item.get('service') == 'ironmule' and item.get('host') == '127.0.0.1' and item.get('ready') is True:
                    port = item.get('port')
                    if type(port) is not int or not 0 < port < 65536:
                        raise RuntimeError('invalid worker port')
                    url = f'http://127.0.0.1:{port}'
                    state = snapshot(url)
                    from ironmule.ggml_engine import file_sha256
                    digest = file_sha256(str(model))
                    if state['gguf_sha256'] != digest:
                        raise RuntimeError('worker loaded wrong model')
                    yield url
                    return
        raise TimeoutError(f'worker startup deadline exceeded; see {log}')
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
