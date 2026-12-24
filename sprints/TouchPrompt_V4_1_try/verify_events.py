from common41 import DEV, TRAIN, OUT, save
import json
import numpy as np
from zipfile import ZipFile


def verify(z, design):
    key = z['key']; modes = design['modes']; n = len(key)
    levels = [np.r_[TRAIN, DEV], np.arange(10), np.arange(2), np.arange(len(modes)), np.arange(2)]
    assert n == np.prod([len(x) for x in levels]) and len(np.unique(key, axis=0)) == n
    assert all(np.array_equal(np.unique(c), x) for c, x in zip(key.T, levels))
    assert all(len(a) == n for a in z.values())
    L = z['L']; actual = z['actual']; hit = np.isfinite(actual); nh = hit.sum(1)
    for field in ('actual','old','current','comp','oracle'):
        a = z[field]; ok = np.isfinite(a); assert a.shape == (n,2) and not np.isinf(a).any()
        assert ((a[ok] >= 0) & (a[ok] <= L[ok])).all()
    assert np.isfinite(z['origin']).all() and np.allclose(np.linalg.norm(z['direction'],axis=2),1) and np.allclose(L,.44)
    tol = design['simultaneous_tolerance_m']; speed = design['speed_m_s']
    both = nh == 2; tie = both & (np.abs(actual[:,0]-actual[:,1]) <= tol)
    ev = np.select([nh==0, nh==1, tie],[0,1,2],default=3); active = (ev==1)|(ev==3)
    s = np.where(hit,actual,np.inf); p = np.where(nh>0,s.min(1),L.min(1)); winner=np.argmin(s,axis=1)
    assert np.array_equal(ev,z['event']) and np.array_equal(np.where(active,winner,-1),z['first'])
    assert np.allclose(z['progress'],p) and np.allclose(z['time'],p/speed)
    target = np.where(ev==3,np.abs(actual[:,0]-actual[:,1]),np.where(tie,0,np.nan))
    assert np.allclose(target,z['remaining'],equal_nan=True)
    available = np.isin(key[:,3],[modes.index(m) for m in design['current_available']]); assert np.array_equal(available,z['available'])
    assert not np.isfinite(z['current'][~available]).any() and not np.isfinite(z['comp'][~available]).any() and not z['regok'][~available].any()
    return dict(rows=n,train_rows=int(np.isin(key[:,0],TRAIN).sum()),dev_rows=int(np.isin(key[:,0],DEV).sum()),unique_keys=n,event_counts=np.bincount(ev,minlength=4).tolist(),all_event_labels_reconstructed=True,crc_ok=True)


def main():
    path=OUT/'B_events_private.npz'; design=json.loads((OUT/'B_design.json').read_text())
    with ZipFile(path) as f: assert f.testzip() is None
    with np.load(path, allow_pickle=False) as f: result=verify(dict(f),design)
    save(OUT/'B_integrity.json',result); print(result)

if __name__=='__main__': main()
