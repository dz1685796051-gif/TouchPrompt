"""Recompute key Task 6 results from derived tables only (no model or external assets)."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ERROR = 'Cam_P2S_untouched_mm'
DOMAINS = ('synthetic', 'real')


def rows(name):
    with (ROOT / (name + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def unique(records, *fields):
    result = {tuple(r[k] for k in fields): r for r in records}
    assert len(result) == len(records), 'Duplicate keys: ' + ', '.join(fields)
    return result


def main():
    manifest = json.loads((ROOT / 'experiment_manifest.json').read_text())
    budgets = [str(n) for n in manifest['budgets']]
    a = unique(rows('global_local_decomposition'), 'case', 'n', 'method')
    o = unique(rows('oracle_alignment'), 'case', 'n', 'method')
    c = unique(rows('modality_utilization'), 'case', 'n', 'condition')
    pairs = unique(rows('local_adapter_vs_g1'), 'case', 'n')
    assert (len(a), len(o), len(c), len(pairs)) == (4725, 2100, 4200, 525)
    values = defaultdict(list)
    for (case, n), pair in pairs.items():
        methods = [a[case,n,f'A{i}'] for i in range(9)]
        oracles = [o[case,n,f'O{i}'] for i in range(1,5)]
        conditions = [c[case,n,k] for k in ('C0','C1','C2','C3','C4','C5','C6','N')]
        assert all(r['contact_set_id'] == pair['contact_set_id'] for r in methods + oracles + conditions)
        assert all(float(r['rms_best_mm']) <= float(r['rms_before_mm']) + 1e-6 for r in oracles)
        baseline = float(methods[0][ERROR]); delta = float(methods[5][ERROR]) - float(methods[1][ERROR])
        np.testing.assert_allclose(delta, float(pair[ERROR + '_difference']), atol=1e-9)
        if n == '0':
            np.testing.assert_allclose([float(r[ERROR]) for r in methods], baseline, atol=1e-6, rtol=0)
        else:
            values[pair['domain'],pair['group']].append([delta, baseline, float(oracles[0][ERROR])])
    means, boot = [], []
    for d, seed in zip(DOMAINS, manifest['bootstrap_seeds']):
        grouped = np.array([np.mean(values[k], axis=0) for k in sorted(values) if k[0] == d]); size = len(grouped)
        assert size == manifest['groups'][d]; means.append(grouped.mean(axis=0))
        ix = np.random.default_rng(seed).integers(size, size=(manifest['bootstrap_replicates'],size)); boot.append(grouped[ix,0].mean(axis=1))
    delta, rgb, oracle = np.mean(means, axis=0); lo, hi = np.quantile(np.mean(boot, axis=0), [.025,.975])
    ref, = [r for r in rows('paired_group_statistics') if (r['left'],r['right'],r['scope'],r['n'],r['cluster'],r['metric']) == ('A5','A1','both','positive','group',ERROR)]
    np.testing.assert_allclose([delta,lo,hi], [float(ref[k]) for k in ('mean','lo95','hi95')], atol=1e-9, rtol=0)
    print(f'A5-A1: {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] mm; RGB {rgb:.2f}, translation oracle {oracle:.2f} mm')
    obs = rows('contact_observability'); assert len(obs) == 800
    for r in rows('observability_summary'):
        selected = [x for x in obs if x['n'] == r['n'] and x['strategy'] == r['policy']]; assert len(selected) == 40
        np.testing.assert_allclose(np.mean([float(x['balanced_template_accuracy']) for x in selected]), float(r['accuracy']), atol=1e-9)
    hidden = rows('hidden_pose_ambiguity'); assert len(hidden) == 8 and all(r['retained'] == r['visible_rgb_equal'] == 'True' and int(r['visible_pixel_differences']) == 0 for r in hidden)
    assert not any(r['retained'] == 'True' for r in rows('hidden_pose_rejected_thigh_panel'))
    out = rows('outlier_protocol_audit'); assert len(out) == 15750
    for n, expected in zip(budgets, [0,105,278,415,525]):
        sel = [r for r in out if (r['condition'],r['method'],r['n']) == ('ten_then_prefix','A1',n)]; assert len(sel) == 525
        assert sum(int(r['actual_outliers']) > 0 for r in sel) == expected
    print('Verified paired development scores, oracle objective checks, hidden-pose scores and outlier denominators.')


if __name__ == '__main__':
    main()
