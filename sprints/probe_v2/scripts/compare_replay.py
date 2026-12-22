"""Compare two independently produced sprint score CSVs by key. Ignore latency only."""
import argparse
import csv
import json
import math

KEY = 'identity pair family state policy command_set n method mode train_seed'.split()
COUNTS = 'attempts valid_attempts input_hits original_target_hits encoded_events'.split()
METRICS = 'hidden_root_PVE_mm untouched_hidden_PVE_mm hidden_joint_mm visible_root_PVE_mm visible_degradation_mm minus_RGB_hidden_mm cam_pred_to_ref_stride32_mm'.split()


def records(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or ()) != set(KEY + COUNTS + METRICS + ['latency_ms']):
            raise ValueError(f'{path}: unexpected schema')
        for row in reader:
            yield tuple(row[k] for k in KEY), row


def compare(ref, replay, expected, tol):
    if not math.isfinite(tol) or tol < 0:
        raise ValueError('invalid tolerance')
    lookup = {}
    for k, row in records(ref):
        if k in lookup: raise ValueError(f'duplicate reference key {k}')
        lookup[k] = row
    if expected is not None and len(lookup) != expected:
        raise ValueError(f'expected {expected} reference rows, found {len(lookup)}')
    maxima = dict.fromkeys(METRICS,0.); rows = compared = 0
    for k, r in records(replay):
        old = lookup.pop(k, None)
        if old is None: raise ValueError(f'duplicate or unexpected replay key {k}')
        if any(old[f] != r[f] for f in COUNTS): raise ValueError(f'event counts differ at {k}')
        for f in METRICS:
            if old[f] == r[f] == '': continue
            if not old[f] or not r[f]: raise ValueError(f'missingness differs at {k}, {f}')
            diff = abs(float(r[f])-float(old[f]))
            if not math.isfinite(diff) or diff > tol: raise ValueError(f'{k} {f}: absolute difference {diff} mm exceeds {tol} mm')
            maxima[f] = max(maxima[f],diff); compared += 1
        rows += 1
    if lookup or rows == 0: raise ValueError(f'incomplete replay: {len(lookup)} missing rows')
    return dict(rows=rows, numeric_metric_cells=compared, max_abs_difference_mm=maxima, tolerance_mm=tol, ignored=['latency_ms'])


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('reference'); p.add_argument('replay')
    p.add_argument('--expected-rows', type=int); p.add_argument('--atol-mm',type=float,default=.001)
    a=p.parse_args(); print(json.dumps(compare(a.reference,a.replay,a.expected_rows,a.atol_mm),indent=2))


if __name__=='__main__': main()
