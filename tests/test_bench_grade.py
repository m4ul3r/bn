from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path


def test_grade_excludes_interrupted_outcomes_but_counts_spend(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'bench' / 'run.py'
    bench = runpy.run_path(str(script))['main']
    monkeypatch.setitem(bench.__globals__, 'HERE', tmp_path)
    monkeypatch.setattr(sys, 'argv', [str(script), '--grade', str(tmp_path)])
    cases = {'refusal': ['flagged for possible cybersecurity risk'],
             'interrupted': ['quota exhausted'], 'recovered': ['retry', None], 'miss': [None]}
    (tmp_path / 'tasks.json').write_text(json.dumps([{'id': name} for name in cases]))
    for name, errors in cases.items():
        run = tmp_path / name
        run.mkdir()
        (run / 'truth.json').write_text(json.dumps({'ranges': {'demo': [100, 200]}}))
        if name != 'miss':
            (run / 'report.json').write_text(json.dumps({
                'candidates': [{'function_start': '0x64', 'rank': 1}]}))
        (run / 'agent.log').write_text('\n'.join(json.dumps({
            'type': 'turn_end', 'message': {'role': 'assistant', 'errorMessage': error,
                                          'usage': {'totalTokens': 10, 'cost': {'total': 0.1}}}}
        ) for error in errors))
    bench()
    result = json.loads((tmp_path / 'results.json').read_text())
    summary = result['summary']
    assert (summary['attempted'], summary['tasks'], summary['found'], summary['rank1']) == (4, 2, 1, 1)
    assert (summary['refused'], summary['provider_errors']) == (1, 1)
    assert (summary['tokens'], summary['dollars']) == (50, 0.5)
    assert [row['found'] for row in result['rows']] == [None, None, True, False]
