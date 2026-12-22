"""External trusted caches for the portable sprint training loops (no data discovery)."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

BUD = [0, 1, 3, 5, 10]
SEEDS = [7201, 7202, 7203]
SETP = 12
SLOTS = [53, 62, 36, 46]
JIDS = [[20, 4], [42, 78]]
FLIP = np.float32([.01, -.01, -.01])


def js(path):
    return json.loads(path.read_text(encoding='utf8'))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf8')


def put(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


manifest_path = Path(os.environ['SPRINT_MANIFEST']).expanduser().resolve(strict=True)
records = js(manifest_path)
entries = {int(r['group']): r for r in records}
if len(entries) != len(records) or {r['split'] for r in records} != {'train', 'validation'}:
    raise ValueError('Use unique integer groups and separate train/validation records only.')
GROUPS = sorted(entries)
RES = Path(os.environ['SPRINT_OUTPUT']).expanduser().resolve()
if RES.is_relative_to(Path(__file__).resolve().parents[3]):
    raise ValueError('SPRINT_OUTPUT must be outside the release repository.')
CK = RES / 'checkpoints'
CK.mkdir(parents=True, exist_ok=True)


def split(i):
    return entries[i]['split']


def file(i, kind):
    return (manifest_path.parent / entries[i][kind]).resolve(strict=True)
