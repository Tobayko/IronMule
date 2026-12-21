import json

import pytest

from ironmule import dream, reduce_codegen, reduction_policy as policy


def grid():
    return [{'threads': t, 'parts': p, 'rows': w, 'us': (260 / t + p / 128) * w}
            for t, p in policy.ARMS for w in policy.WIDTHS]


@pytest.mark.skipif(dream._lib() is None, reason='Rust planner unavailable')
def test_fresh_trials_replay_and_champion_baseline():
    first = policy.next_trial([grid(), grid()], [], None)
    assert first['training_rows'] == 180 and first['shape'] != list(reduce_codegen.DEFAULT)
    failed = {'shape': first['shape'], 'passed': False, 'seconds': 1., 'status': 'veto'}
    second = policy.next_trial([grid()], [failed], None)
    assert second['shape'] != first['shape']
    assert second['replay']['%dx%d' % tuple(first['shape'])]['failures'] == 1
    assert second['predictions'] != first['predictions']
    won = {'shape': second['shape'], 'passed': True, 'seconds': 1., 'status': 'passed', 'log_ratio': -.1}
    third = policy.next_trial([grid()], [failed, won], second['shape'])
    assert third['shape'] not in (first['shape'], second['shape'])
    assert third['predictions']['%dx%d' % tuple(second['shape'])] == 0
    json.dumps(third, allow_nan=False)


@pytest.mark.skipif(dream._lib() is None, reason='Rust planner unavailable')
def test_exhaustion_and_invalid_history():
    records = [{'shape': list(s), 'passed': False, 'seconds': 1., 'status': 'error'} for s in policy.ARMS]
    assert policy.next_trial([grid()], records, None)['shape'] is None
    with pytest.raises(ValueError):
        policy.next_trial([grid()], [records[0], records[0]], None)
    with pytest.raises(ValueError):
        policy.next_trial([grid()], [{'shape': list(policy.ARMS[0]), 'passed': True,
                                     'status': 'passed', 'seconds': 1, 'log_ratio': float('nan')}], None)
