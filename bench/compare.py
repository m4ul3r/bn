"""Compare two bench/run.py results files by task, not by aggregate totals.

    uv run python bench/compare.py baseline/results.json candidate/results.json

Efficiency uses only paired successes: failing fast is not an improvement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any


def _index(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in result['rows']:
        key = row['id']
        if key in rows:
            raise ValueError(f'duplicate task: {key}')
        rows[key] = row
    return rows


def _unstarted(row: dict[str, Any]) -> bool:
    # Legacy graders marked prepared tasks as misses. Missing metrics alone
    # don't establish that a run never started.
    return (row['found'] is False and 'seconds' in row and row['seconds'] is None
            and row.get('calls') == 0 and row.get('tokens') == 0)


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    left, right = _index(baseline), _index(candidate)
    outcomes: dict[str, list[str]] = {name: [] for name in ('both_pass', 'gain', 'loss', 'both_fail')}
    excluded = {}
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            excluded[key] = 'missing baseline' if key not in left else 'missing candidate'
            continue
        pair = left[key], right[key]
        if left[key]['kind'] != right[key]['kind']:
            raise ValueError(f'task kind changed: {key}')
        if any(r.get('refused') or r.get('provider_error') or r['found'] is None
               or _unstarted(r) for r in pair):
            excluded[key] = 'interrupted'
            continue
        a, b = (r['found'] for r in pair)
        if not isinstance(a, bool) or not isinstance(b, bool):
            raise ValueError(f'invalid outcome: {key}')
        if a == b:
            outcome = 'both_pass' if a else 'both_fail'
        else:
            outcome = 'gain' if b else 'loss'
        outcomes[outcome].append(key)

    metrics = {}
    for field in ('calls', 'seconds', 'tokens', 'dollars'):
        deltas = [right[k][field] - left[k][field] for k in outcomes['both_pass']
                  if left[k].get(field) is not None and right[k].get(field) is not None]
        metrics[field] = {'pairs': len(deltas), 'median_delta': median(deltas) if deltas else None}
    return {'models': [result['summary'].get('model') for result in (baseline, candidate)],
            'paired': sum(map(len, outcomes.values())), 'outcomes': outcomes,
            'excluded': excluded, 'candidate_minus_baseline_on_success': metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    try:
        report = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if not report['paired']:
        parser.exit(2, 'no comparable task outcomes\n')


if __name__ == '__main__':
    main()
