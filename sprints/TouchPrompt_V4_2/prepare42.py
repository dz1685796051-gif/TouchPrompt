import os, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

S=Path(__file__).resolve().parent
CFG=json.loads((S/'protocol.json').read_text()); SEED=CFG['seed']; MODES=CFG['conditions']
PRIVATE=Path(os.environ.get('TP42_PRIVATE',S/'private')); PRIVATE.mkdir(parents=True,exist_ok=True)
R=S/'results'; R.mkdir(exist_ok=True)
V40=Path(os.environ.get('TP_V4_RESULTS',S.parent/'TouchPrompt_V4_0_Stage0/results'))
V41=Path(os.environ.get('TP41_RESULTS',S.parent/'TouchPrompt_V4_1_try/results'))
TRAIN=np.arange(100); DEV=np.arange(130,150)

def save(path,**kw):
    tmp=path.with_suffix('.part.npz'); np.savez_compressed(tmp,**kw); tmp.replace(path)

def depth():
    root=Path(os.environ['TP_V3_FULL']); keys=[(int(i),p,o,m) for i in np.r_[TRAIN,DEV] for p in range(10) for o in range(2) for m in range(5)]
    def one(key):
        i,p,o,m=key
        with np.load(root/f'M{i:03}'/f'p{p:02}'/f'o{o}'/MODES[m]/'frame.npz') as z:d=z['depth']
        return np.mean(np.isfinite(d)&(d>0))
    with ThreadPoolExecutor(max_workers=4) as pool: vals=list(pool.map(one,keys))
    assert len(vals)==12000 and np.isfinite(vals).all(); save(PRIVATE/'depth.npz',key=keys,value=vals); print('depth coverage',len(vals),flush=True)

def visual():
    import torch
    from torch import nn
    from torch.nn import functional as F
    sys.path.insert(0,str(S.parent/'TouchPrompt_V4_1_try')); from stage_a import arch
    from common41 import scale
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    fields='key X y vt gt v_dist target_status'.split()
    with np.load(V40/'static.npz') as sa,np.load(V40/'motion.npz') as mo:a={k:np.concatenate([sa[k],mo[k]]) for k in fields}
    key=a['key']; X=a['X'].astype('f'); ids=key[:,0]; tr=np.flatnonzero(np.isin(ids,TRAIN)); de=np.flatnonzero(np.isin(ids,DEV)); assert len(tr)==80000 and len(de)==16000 and np.isin(key[:,3],np.arange(5)).all()
    ref=np.c_[a['v_dist'],a['vt'].reshape(-1,6)]; truth=np.c_[a['y'],a['gt'].reshape(-1,6)]; hit=a['target_status']==2; target=torch.tensor(np.c_[np.nan_to_num((truth-ref)/.05),hit].astype('f')); d=np.full(len(X),np.nan); prob=d.copy()
    for j in range(5):
        ix=tr[ids[tr]%5!=j]; hold=tr[ids[tr]%5==j]; assert not np.intersect1d(ids[ix],ids[hold]).size
        tx=torch.tensor(np.c_[scale(X,ix),np.zeros(len(ids),'f')]); torch.manual_seed(SEED); net=arch(tx.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        for b in np.random.default_rng(SEED).choice(ix,(1000,256)):
            out=net(tx[b]); t=target[b]; h=hit[b]; loss=F.smooth_l1_loss(out[h,0],t[h,0])+F.smooth_l1_loss(out[:,1:7],t[:,1:7])+.25*F.binary_cross_entropy_with_logits(out[:,7],t[:,7]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad(): out=net(tx[hold]);d[hold]=(ref[hold,0]+out[:,0].numpy()*.05).clip(0,.44);prob[hold]=out[:,7].sigmoid().numpy()
        print('OOF',j,flush=True)
    with np.load(V41/'A_local.npz') as az:
        assert np.array_equal(az['key'],key[de]) and np.array_equal(az['oof_train_fold'],ids[tr]%5); replay=float(abs(d[tr]-az['oof_train'][:,0]).max());assert replay<1e-6,replay
    with np.load(V40/'dev_predictions.npz') as p:
        j=list(p['methods']).index('Vfree');assert np.array_equal(p['dev'],de); d[de]=p['travel'][j];prob[de]=p['prob'][j]
    assert np.isfinite(d).all() and ((prob>=0)&(prob<=1)).all(); keep=key[:,5]==0;save(PRIVATE/'visual.npz',key=key[keep,:5],X=X[keep],d=d[keep],p=prob[keep],replay=replay);print('OOF distance replay max (m)',replay,flush=True)

if __name__=='__main__': {'depth':depth,'visual':visual}[sys.argv[1]]()
