"""Shared Task 2 I/O; no credentials, dataset discovery, or writes on import."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
ROOT=PACKAGE.parents[1]
sys.path.insert(0,str(ROOT))
BUDGET=[0,1,3,5,10]
MULT=[.5,1,2,4,8,16,32,40,64]


def js(path): return Path(path).read_text(encoding='utf-8')


def config():
    path=Path(os.environ['TASK2_MANIFEST']).resolve()
    data=json.loads(js(path))
    for row in data['cases']:
        if row['split'] not in ('train','validation'):raise ValueError('Development inputs only')
        for field in ('path','image'):
            if field in row:row[field]=path.parent/row[field]
    for field in ('stage1_root','mannequin_events'):
        if field in data:data[field]=path.parent/data[field]
    return data


def choose():
    cases=[r for r in config()['cases'] if r.get('selected')]
    if not cases or any(r['split']!='validation' or r['view']!='full_frame' for r in cases):
        raise ValueError('Expected selected full-frame development validation groups')
    for r in cases:
        if sha(r['path'])!=r['sha256']:raise ValueError('Development cache digest mismatch')
    return cases


def output():
    path=Path(os.environ['TASK2_OUT']).resolve()
    if path.is_relative_to(ROOT):raise ValueError('Use an external output directory')
    path.mkdir(parents=True,exist_ok=True)
    return path


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))


def table(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
