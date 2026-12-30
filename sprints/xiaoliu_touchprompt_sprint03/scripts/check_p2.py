"""Recompute the archived P2 cross-tab from Sprint 02 attempts; no robot reruns."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def check(source, reference):
    with source.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['policy'] == 'P2']
    keys = [(r['identity'], int(r['state']), int(r['attempt'])) for r in rows]
    expected = {(f'M{i}', s, a) for i in range(130, 134) for s in (0, 1) for a in range(1, 11)}
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError('Incomplete or duplicate P2 keys')
    counts = defaultdict(Counter)
    for r in rows:
        c = counts[r['status']]
        c['ideal_ray_hit' if int(r['ideal_ray_hit']) else 'ideal_ray_miss'] += 1
        c['attempts'] += 1
        for out, src in [('prepositioned', 'preposition'), ('valid', 'valid'), ('finite_hits', 'effective_hit')]:
            c[out] += int(r[src])
        if int(r['valid']) != int(r['effective_hit']) + int(r['complete_miss']):
            raise ValueError(f"Inconsistent validity: {r['identity'], r['state'], r['attempt']}")
    with reference.open(newline='') as f:
        refs = list(csv.DictReader(f))
    if set(counts) != {r['archived_first_stop'] for r in refs} or len(refs) != len(counts):
        raise ValueError('Stop category mismatch')
    for r in refs:
        for col in ('ideal_ray_hit', 'ideal_ray_miss', 'attempts', 'prepositioned', 'valid', 'finite_hits'):
            actual = counts[r['archived_first_stop']][col]
            if actual != int(r[col]):
                raise ValueError((r['archived_first_stop'], col, actual, r[col]))
    print(f'{len(keys)} unique attempts; {len(refs)} mutually exclusive stops; archived cross-tab agrees.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    check(args.attempts, args.reference)
