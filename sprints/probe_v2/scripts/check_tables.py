"""Recompute sprint decisions using NumPy and the released derived tables only."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def check(x, row, fields):
    x = np.asarray(x, dtype=float)
    indices = np.random.default_rng(720345).integers(20, size=(10000, 20))
    values = [x.mean(), *np.quantile(x[indices].mean(1), [.025, .975])]
    np.testing.assert_allclose(values, [float(row[f]) for f in fields], rtol=0, atol=1e-8)
    return values


def main():
    paired = rows('paired_groups')
    assert len(paired) == len({r['group'] for r in paired}) == 20
    cf, = [r for r in rows('counterfactual_results') if (r['method'], r['budget'], r['family'], r['policy'], r['control']) == ('V2_full', 'positive', 'both', 'both', 'swapped')]
    model, = [r for r in rows('hidden_reconstruction') if (r['method'], r['budget'], r['family'], r['policy']) == ('V2_full', 'positive', 'both', 'both')]
    col = lambda key: np.array([float(r[key]) for r in paired])
    d = col('correct_minus_swapped_mm')
    primary = check(d, cf, ('correct_minus_control_mm', 'low95', 'high95'))
    rgb = check(col('minus_RGB_mm'), model, ('minus_RGB_hidden_mm', 'minus_RGB_hidden_mm_lo95', 'minus_RGB_hidden_mm_hi95'))
    np.testing.assert_allclose(100 * np.mean(d < 0), float(cf['pct_correct_better']))
    gate = json.loads((ROOT / 'gate.json').read_text())
    g = col('knee_B3_correct') - col('knee_B3_swapped')
    check(g, dict(mean=gate['correct'] - gate['swapped'], lo=gate['improvement_ci'][0], hi=gate['improvement_ci'][1]), ('mean', 'lo', 'hi'))
    for k in ('correct', 'swapped', 'null'):
        np.testing.assert_allclose(col('knee_B3_' + k).mean(), gate[k])
    assert gate['passed'] and gate['correct'] > .53 and gate['improvement_ci'][0] > 0
    stats = rows('dataset_statistics')
    assert sum(int(r['retained_pairs']) for r in stats) == 960
    for r in stats:
        assert int(r['pairs']) == int(r['retained_pairs']) and int(r['rgb_mismatched_pixels']) == int(r['visible_face_differences']) == 0
        assert float(r['visible_depth_max_m']) < 1e-6 and float(r['visible_geometry_max_m']) < 1e-5
    for r in rows('attempt_counts'):
        assert int(r['attempts']) == sum(int(r[k]) for k in ('valid_hits', 'valid_misses', 'invalid'))
    assert rgb[2] < 0 and primary[2] < 0
    print('V2 correct - swapped: %.2f [%.2f, %.2f] mm' % tuple(primary))
    print('V2 - frozen RGB: %.2f [%.2f, %.2f] mm' % tuple(rgb))
    print('Gate and paired simulation decision verified; no physical validation.')


if __name__ == '__main__':
    main()
