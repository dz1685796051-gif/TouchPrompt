import csv,json,os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
S=Path(__file__).resolve().parent; BASE=Path(os.environ.get('TP_DATA_ROOT',S.parent)); V4=Path(os.environ.get('TP_V4_RESULTS',BASE/'TouchPrompt_V4_0_Stage0/results'));D=Path(os.environ.get('TP_V3_FULL',BASE/'TouchPrompt_V3_0_results/full'));OUT=Path(os.environ.get('TP41_OUTPUT',S/'results'));OUT.mkdir(parents=True,exist_ok=True);REPO=Path(os.environ.get('TP_REPO',S.parents[1]));SEED=7201;DEV=np.arange(130,150);TRAIN=np.arange(100)
def table(p,rows):
    assert rows;tmp=p.with_suffix('.part');
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    tmp.replace(p)
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def load4(names):
    with np.load(V4/'static.npz') as a,np.load(V4/'motion.npz') as b:return {k:np.concatenate((a[k],b[k])) for k in names}
def scale(x,ix):
    mean=x[ix].mean(0,dtype=np.float64);sd=np.maximum(x[ix].std(0,dtype=np.float64),.001);return ((x-mean)/sd).clip(-12,12).astype('f')
def shuffle(ids,groups):
    rng=np.random.default_rng(SEED);s=np.arange(len(ids));ok=np.zeros(len(s),bool);p=defaultdict(list)
    for j,g in enumerate(groups):p[tuple(g)].append(j)
    for grp in p.values():
        blocks=defaultdict(list)
        for j in grp:blocks[int(ids[j])].append(j)
        order=list(sorted(blocks));rng.shuffle(order)
        for i in order:rng.shuffle(blocks[i])
        arr=np.array([j for i in order for j in blocks[i]]);b=np.roll(arr,-max(map(len,blocks.values())));use=ids[arr]!=ids[b];s[arr[use]]=b[use];ok[arr[use]]=True
    return s,ok
def stat(v,ids,mask,quant=None):
    ar=[];mask=mask&np.isfinite(v)
    for i in DEV:
        a=v[mask&(ids==i)];
        if len(a):ar.append(float(a.mean()) if quant is None else float(np.percentile(a,quant)))
    if not ar:return dict(value=None,lo95=None,hi95=None,ids=0,n=0)
    ar=np.array(ar);rng=np.random.default_rng(SEED);lo,hi=np.percentile(ar[rng.integers(len(ar),size=(4000,len(ar)))].mean(1),[2.5,97.5]);return dict(value=ar.mean(),lo95=lo,hi95=hi,ids=len(ar),n=int(mask.sum()))
