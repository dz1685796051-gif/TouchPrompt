"""Check the public derived tables and reproduce the three headline paired intervals."""
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRIC = 'Cam_P2S_untouched_mm'


def rows(name):
    with (ROOT / (name + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def indexed(records, fields):
    result = {tuple(r[k] for k in fields): r for r in records}
    if len(result) != len(records):
        raise ValueError('Duplicate keys: ' + ', '.join(fields))
    return result


def main():
    manifest = json.loads((ROOT / 'experiment_manifest.json').read_text())
    ds = ('synthetic', 'real')
    groups = {d: sorted(r['group'] for r in manifest['groups'] if r['split'] == 'validation' and r['domain'] == d) for d in ds}
    assert all(len(g) == 7 for g in groups.values())
    cond = manifest['conditions']; budgets = [str(n) for n in manifest['budgets']]
    arms = [f'G{i}' for i in range(7)] + [f'H{i}' for i in range(5)]
    fields = ('group', 'condition', 'n', 'method')
    scores = indexed(rows('geometry_baselines') + rows('hybrid_comparison'), fields)
    times = indexed(rows('runtime'), fields)
    assert len(scores) == 4200 and scores.keys() == times.keys()
    for group, c, n in product(sum(groups.values(), []), cond, budgets):
        block = [scores[group, c, n, arm] for arm in arms]
        assert len({r['contact_set_id'] for r in block}) == 1 and all(r['status'] == 'ok' and r['actual_n'] == n for r in block)
        for r in block:
            assert r['contact_set_id'] == times[group, c, n, r['method']]['contact_set_id']
        if n == '0':
            np.testing.assert_allclose([float(r[METRIC]) for r in block], float(block[0][METRIC]), rtol=0, atol=1e-7)
    summary = rows('local_adapter_contribution')
    for left, right in [('H2', 'G2'), ('H3', 'G4'), ('H4', 'G6')]:
        means = []; resampled = []
        for d in ds:
            per_group = np.array([np.mean([float(scores[g,c,n,left][METRIC]) - float(scores[g,c,n,right][METRIC]) for c in cond for n in budgets[1:]]) for g in groups[d]])
            n = len(per_group); rng = np.random.default_rng(manifest['bootstrap_seeds'][d]); ix = rng.integers(n, size=(manifest['bootstrap_replicates'], n))
            means.append(per_group.mean()); resampled.append(per_group[ix].mean(axis=1))
        interval = np.quantile(np.mean(resampled, axis=0), [.025, .975]); measured = [np.mean(means), *interval]
        r, = [r for r in summary if (r['method'],r['baseline'],r['condition'],r['domain'],r['n'],r['metric']) == (left,right,'all','equal_domains','positive',METRIC)]
        np.testing.assert_allclose(measured, [float(r[k]) for k in ('mean_diff_mm','lo95_mm','hi95_mm')], rtol=0, atol=1e-9)
        print(f'{left}-{right}: {measured[0]:+.2f} mm [{interval[0]:+.2f}, {interval[1]:+.2f}]')
    tuning = rows('development_tuning'); assert len(tuning) == 24
    delta = min((1,3,6), key=lambda h: np.mean([float(r[METRIC]) for r in tuning if int(r['huber_delta']) == h])); assert delta == manifest['huber_delta']
    events = indexed(rows('event_domain_gap'), ('group','n','subset','representation')); assert len(events) == 560
    for g, n in product(sum(groups.values(), []), budgets):
        assert len({events[g,n,'common',s]['contact_set_id'] for s in 'ABC'}) == 1
        for sub in ('common','full'):
            assert events[g,n,sub,'D']['status'].startswith('unavailable')
    hw = indexed(rows('historical_mannequin'), ('round','n','quality','method')); assert len(hw) == 240
    for rid, actual in [('round-01',7),('round-02',6)]:
        for n in budgets:
            rset = [hw[rid,n,q,m] for q,m in product(('nominal','recorded_proxy'),arms)]
            assert all(int(r['actual_n']) == min(int(n), actual) and r['status'] == 'ok' for r in rset)
            assert len({r['contact_set_id'] for r in rset}) == 1
    print('Verified: 4,200 development scores, 560 event rows, 240 historical rows; Huber delta =', delta)


if __name__ == '__main__':
    main()
