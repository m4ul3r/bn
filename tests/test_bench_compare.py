from __future__ import annotations

import runpy
from pathlib import Path

import pytest

compare = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench' / 'compare.py'))['compare']


def _run(*rows):
    return {'summary': {'model': 'demo'}, 'rows': [
        {'id': task, 'kind': 'annotate', 'found': found, 'calls': calls}
        for task, found, calls in rows]}


def test_pair_by_id_and_measure_only_shared_successes():
    a = _run(('a', True, 8), ('b', False, 50), ('c', True, 20), ('d', True, 6), ('e', False, 9))
    b = _run(('c', False, 2), ('b', True, 3), ('a', True, 5), ('e', False, 1))
    b['rows'][-1]['provider_error'] = 'interrupted'
    report = compare(a, b)
    assert report['paired'] == 3
    assert report['outcomes'] == {'both_pass': ['a'], 'gain': ['b'], 'loss': ['c'], 'both_fail': []}
    assert report['excluded'] == {'d': 'missing candidate', 'e': 'interrupted'}
    metrics = report['candidate_minus_baseline_on_success']
    assert metrics['calls'] == {'pairs': 1, 'median_delta': -3}
    assert metrics['seconds'] == {'pairs': 0, 'median_delta': None}


def test_unstarted_tasks_are_neither_gains_nor_losses():
    a = _run(('rename', False, 0), ('comment', True, 2))
    b = _run(('rename', True, 3), ('comment', False, 0))
    a['rows'][0].update(seconds=None, tokens=0)
    b['rows'][1].update(seconds=None, tokens=0)
    report = compare(a, b)
    assert report['paired'] == 0
    assert report['excluded'] == {'rename': 'interrupted', 'comment': 'interrupted'}


@pytest.mark.parametrize('metrics', [
    {'seconds': 0, 'calls': 0, 'tokens': 0},
    {'seconds': None, 'calls': 1, 'tokens': 0},
    {'seconds': None, 'calls': 0, 'tokens': 25},
    {'calls': 0, 'tokens': 0},
    {'seconds': None, 'calls': 0},
    {'seconds': None, 'tokens': 0},
    {'calls': 0},
])
def test_misses_without_the_full_unstarted_signature_still_count(metrics):
    miss = _run()
    miss['rows'].append({'id': 'rename', 'kind': 'annotate', 'found': False, **metrics})
    success = _run(('rename', True, 2))
    assert compare(miss, success)['outcomes']['gain'] == ['rename']
    assert compare(success, miss)['outcomes']['loss'] == ['rename']


def test_no_comparable_outcomes_and_duplicate_identity():
    a = _run(('a', True, 1))
    b = _run(('a', None, 3))
    assert compare(a, b)['paired'] == 0
    b['rows'] *= 2
    with pytest.raises(ValueError, match='duplicate task'):
        compare(a, b)
