from dataset import *
import torch
from torch import nn
from torch.nn import functional as fun

def load():
    a=np.load(R/'static.npz');b=np.load(R/'motion.npz');return {k:np.concatenate([a[k],b[k]]) for k in a.files}
def derange(key,status):
    from collections import defaultdict
    v=np.arange(len(key));ok=np.zeros(len(key),bool);rng=np.random.default_rng(SEED);pool=defaultdict(list)
    for j,(i,p,o,m,k,n) in enumerate(key):pool[o,m,k,n,status[j]].append(j)
    for group in pool.values():
        blocks=defaultdict(list)
        for j in group:blocks[key[j,0]].append(j)
        ids=sorted(blocks);rng.shuffle(ids)
        for i in ids:rng.shuffle(blocks[i])
        seq=np.array([j for i in ids for j in blocks[i]]);peers=np.roll(seq,-max(map(len,blocks.values())));valid=key[seq,0]!=key[peers,0];v[seq[valid]]=peers[valid];ok[seq[valid]]=True
    assert np.all(key[v[ok],0]!=key[ok,0]);return v,ok

def run():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);a=load();k=a['key'];tr=np.where(k[:,0]<100)[0];dev=np.where(k[:,0]>=130)[0];assert len(tr)==80000 and len(dev)==16000 and np.isfinite(a['X']).all();
    def shapes(v):return np.asarray(v,dtype=np.float32)
    # Units: length residual and six ordered semantic endpoint offsets scaled by 0.05 m, plus hit logit.
    q=shapes(a['v_dist']);vh=a['prior_hit'].astype(bool);valid=a['target_status']==2;touch=a['first_status']==2;valid_cmd=a['target_status']>0;vt=a['vt'];gt=a['gt'];dist=a['y'];expected=a['src_prior_distance'];delta=shapes(a['res']/.05);visual=shapes(a['X']);mean=visual[tr].mean(0,dtype=np.float64);std=np.maximum(visual[tr].std(0,dtype=np.float64),.001);visual=shapes((visual-mean)/std).clip(-12,12);X=np.c_[visual,np.zeros(len(k),'f')];Y=shapes(np.c_[np.nan_to_num((dist-q)/.05),((gt-vt)/.05).reshape(-1,6),valid]);tY=torch.from_numpy(Y);tH=torch.from_numpy(valid);tC=torch.from_numpy(valid_cmd);budget=1000;batch=256;sched=np.random.default_rng(SEED).choice(tr,size=(budget,batch));results={};curves=[];models=R/'models';models.mkdir(exist_ok=True);np.savez(models/'scaler.npz',mean=mean,std=std,split_ids=np.unique(k[tr,0]),schedule_seed=SEED)
    def pack(name,pd,pg,ph):
        pd=np.asarray(pd);pg=np.asarray(pg);ph=np.asarray(ph);assert pd.shape==(len(dev),) and pg.shape==(len(dev),2,3) and ph.shape==pd.shape and all(np.isfinite(v).all() for v in (pd,pg,ph));results[name]=(np.clip(pd,0,a['L'][dev,1]),pg,np.clip(ph,0,1))
    pack('B0',q[dev],vt[dev],vh[dev]);is_hit=touch[dev];src=a['o'][dev,0]+a['d'][dev,0]*np.nan_to_num(a['measured'][dev])[:,None];T=a['T'][dev];src=np.einsum('nij,nj->ni',T[:,:3,:3],src)+T[:,:3,3];axis=unit(a['d'][dev,0]);taxis=a['d'][dev,1];base=vt[dev];pri=base[:,1]-base[:,0];span=np.array([np.median(a['gt_span'][tr[(k[tr,4]//2==side)&(k[tr,3]==0)&(k[tr,5]==0)]]) for side in (0,1)]);savejson(models/'fixed_spans.json',dict(training_only_semantic_span_m=span.tolist(),B3_wrist_distance_m=.43))
    for name in ('B2','B3'):
        if name=='B2':nxt=src+unit(pri)*span[k[dev,4]//2,None]
        else:nxt=base[:,1]+axis*(np.sum((src-base[:,1])*axis,1)+.43)[:,None]
        # Surface proxy only: propagate opposite-end coordinate onto pre-fired target line.
        dd=((nxt-a['o'][dev,1])*taxis).sum(1);pnew=np.stack([src,nxt],1);enabled=is_hit&(a['X'][dev,-2]>0);pack(name,np.where(enabled,dd,q[dev]),np.where(enabled[:,None,None],pnew,base),np.where(enabled,(dd>=0)&(dd<=a['L'][dev,1]),vh[dev]))
    def fit(name):
        cut=name in ('B4','B5');xin=X.copy();xin[:,-1]=delta if name in ('B4','B5','B6') else 0
        if cut:xin=xin[:,-1:].copy()
        tx=torch.from_numpy(xin);torch.manual_seed(SEED);net=(nn.Linear(xin.shape[1],8) if name=='B4' else nn.Sequential(nn.Linear(xin.shape[1],48),nn.ReLU(),nn.Linear(48,48),nn.ReLU(),nn.Linear(48,8)));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);gated=name!='Vfree';updates=0
        for st,ix in enumerate(sched,1):
            if gated:ix=ix[touch[ix]]
            if len(ix)==0:continue
            y=net(tx[ix]);yy=tY[ix];h=tH[ix];vc=tC[ix];loss=(fun.smooth_l1_loss(y[h,0],yy[h,0]) if h.any() else y[:,0].sum()*0)+fun.smooth_l1_loss(y[:,1:7],yy[:,1:7])+.25*fun.binary_cross_entropy_with_logits(y[vc,7],yy[vc,7]);opt.zero_grad();loss.backward();opt.step();updates+=1
            if st==1 or st%50==0:curves.append(dict(method=name,step=st,train_loss=float(loss.detach()),batch_used=len(ix)))
        net.eval();path=models/(name+'.pt');assert not path.exists();torch.save(dict(state=net.state_dict(),params=sum(p.numel() for p in net.parameters()),seed=SEED,steps=budget,updates=updates,inputs=xin.shape[1],first_hit_gate=gated),path)
        def apply(label,xx):
            with torch.no_grad():yy=net(torch.from_numpy(xx)).numpy()
            d1=q[dev]+.05*yy[:,0];geo=base+.05*yy[:,1:7].reshape(-1,2,3);ph=1/(1+np.exp(-np.clip(yy[:,7],-40,40)));gate=is_hit if gated else np.ones_like(is_hit);pack(label,np.where(gate,d1,q[dev]),np.where(gate[:,None,None],geo,base),np.where(gate,ph,vh[dev]))
        apply(name,xin[dev]);
        if name=='B6':
            donor,eligible=derange(k[dev],a['first_status'][dev]);xs=xin[dev].copy();xs[:,-1]=xs[donor,-1];apply('B7',xs);xs[:,-1]=0;apply('B8',xs);np.savez(R/'shuffle.npz',donor_dev_row=donor,eligible=eligible)
        print(name,'updates',updates,flush=True)
    for model in ('B1','Vfree','B4','B5','B6'):fit(model)
    csvout(R/'learning.csv',curves);names=['B0','B1','B2','B3','B4','B5','B6','B7','B8','Vfree'];np.savez_compressed(R/'dev_predictions.npz',methods=names,dev=dev,travel=np.stack([results[m][0] for m in names]),sem=np.stack([results[m][1] for m in names]),prob=np.stack([results[m][2] for m in names]));savejson(R/'model_contract.json',dict(seed=SEED,steps=budget,batch=batch,split='M000–M099 train; M130–M149 dev',models=names,mlp='48-48 ReLU; B1/Vfree/B6 identical input width and parameter count; B1/B6 identical sample gates',inputs='observable query RGB-D prior geometry and local normal/covariance; t0 locked rays and initial prior; estimated registration using up to query frame; first measured scalar residual only where specified',distance='always return bounded estimate on all target hits even if classifier predicts miss; no scoring on target miss',classification='B0 prior ray hit; B2/B3 finite axial proxy; learned hit logit. Gate fallback = B0',B4='affine least-bias multioutput regression on measured residual only, trained Huber and logistic, added to RGB-D baseline',B5='48-48 MLP on scalar contact residual only, added to RGB-D baseline',B3='MT2 single lock direction, 430 mm wrist distance, surface substituted for wrist, preserve target visual transverse coordinates; not a measured wrist action',B7='same B6 checkpoint, shuffled scalar within direction, side, motion, occluder, noise, first state; unmatched retained B6 value and excluded from paired gain',B8='same weights and gate, actual scalar set to zero',Vfree='visual only, no use of actual contact or gate; trained and evaluated including first misses'))
if __name__=='__main__':run()
