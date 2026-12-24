import csv, platform, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare42 import S, R, CFG, MODES, SEED, TRAIN, DEV, V40, V41, PRIVATE, save
import json


def table(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def prepare():
    with np.load(PRIVATE/'visual.npz') as v: K=v['key']; X=v['X']; dist=v['d']; prob=v['p']; replay=float(v['replay'])
    lookup={tuple(x):j for j,x in enumerate(K)};assert len(lookup)==len(K)==48000
    with np.load(PRIVATE/'depth.npz') as d: depths=dict(zip(map(tuple,d['key']),d['value']))
    assert len(depths)==12000
    design=json.loads((V41/'B_design.json').read_text());assert design['current_available']==MODES
    with np.load(V41/'B_events_private.npz') as zz:
        sel=zz['available'].astype(bool);z={k:zz[k][sel] for k in ('key','first','event','actual','progress','remaining','L','origin','direction','regok')}
    key=z['key']; ids,pose,occ,code,side=key.T; mode=np.array([MODES.index(design['modes'][i]) for i in code]); actual=z['actual']; n=len(ids); ii=np.arange(n); tr=np.flatnonzero(np.isin(ids,TRAIN)); de=np.flatnonzero(np.isin(ids,DEV)); ev=z['event']; first=z['first']; active=first>=0; f=first.clip(0,1); target=1-f
    assert len(np.unique(key,axis=0))==n==24000 and len(tr)==20000 and len(de)==4000 and np.all(np.bincount(mode[de])==800) and np.array_equal(active,(ev==1)|(ev==3));assert (ev[de]==3).sum()==2772 and active[de].sum()==3993
    lead=z['progress']; L=z['L']; progress=np.minimum(L[:,0],lead+design['simultaneous_tolerance_m']); gt=np.where(ev==3,z['remaining']-(progress-lead),np.nan)
    assert np.allclose(gt[ev==3],(actual[ii,target]-progress)[ev==3]);assert np.array_equal(np.isfinite(actual[ii,target])[active],(ev==3)[active]);assert np.allclose(L,.44)
    def index(h,c):return np.array([lookup[t] for t in zip(ids,pose,occ,c,2*side+1-h)])
    ix=np.stack([index(h,mode) for h in (0,1)],axis=1);hist=np.stack([index(h,mode*0) for h in (0,1)],axis=1)
    d0,d1=dist[hist],dist[ix];p0,p1=prob[hist],prob[ix];
    assert np.array_equal(z['regok'],X[ix[:,0],61])
    depth=np.array([depths[k] for k in zip(ids,pose,occ,mode)]);assert np.all((depth>=0)&(depth<=1));
    viscount=X[ix[:,0],45:47].sum(1).astype(int); assert np.array_equal(viscount,X[ix[:,1],45:47].sum(1))
    travel=np.repeat(progress[:,None],2,axis=1); travel[ii,f]=lead; wrist=z['origin']+travel[:,:,None]*z['direction']
    select=active[:,None]&(np.arange(2)[None,:]==target[:,None]);dv=lead-d1[ii,f]
    # Relative endpoint order is target, then partner. No condition name, timestamp, GT visibility or motion magnitude enters a head.
    vs=[]; es=[]; rs=[]; gs=[]
    for h in (0,1):
        j=1-h; order=[h,j]; now=X[ix[:,h]]; old=X[hist[:,h]]; assert np.allclose(now[:,24:26],L[:,[j,h]])
        shared=np.c_[old[:,:49],now[:,:49],now[:,49:62],d0[:,order],d1[:,order],p0[:,order],p1[:,order],abs(d1[:,order]-d0[:,order]),depth]
        event=np.c_[first==0,first==1,lead,progress,wrist.reshape(n,6),np.ones(n)]
        reliability=np.c_[z['regok'],depth,abs(d1[:,order]-d0[:,order]),abs(dv),p1[:,order],p0[:,order]]
        vs.append(shared);es.append(event);rs.append(np.c_[dv,abs(dv)]);gs.append(reliability)
    # Fit each scaler on train scenes only. Untriggered slots receive zero event features *after* scaling.
    def normalized(items,event=False):
        x=np.stack(items,axis=1);fit=x[tr][select[tr]] if event else x[tr].reshape(-1,x.shape[-1]);mu=fit.mean(0,dtype='d');sd=fit.std(0,dtype='d').clip(.001);out=((x-mu)/sd).clip(-12,12).astype('f');
        if event:out[~select]=0
        return out
    v=normalized(vs);e=np.concatenate((normalized(es,True),select[:,:,None]),axis=2).astype('f');r=normalized(rs,True);g=normalized(gs,True)
    with np.load(V41/'B_private_predictions.npz') as bp:
        keep=np.isin(bp['key'][:,3],[design['modes'].index(x) for x in MODES]); assert np.array_equal(key[de],bp['key'][keep]) and np.allclose(gt[de],bp['gt'][keep],equal_nan=True); old={}
        for name,legacy in [('F0','CurrentVfree'),('F2','T6')]:
            m=list(bp['models']).index(legacy);old[name]=np.stack([bp['rem'][m,keep],bp['prob'][m,keep]])
    rec=(d1[ii,target]-progress).clip(0,.44-progress);assert np.allclose(rec[de][active[de]],old['F0'][0,active[de]],atol=2e-6) and np.allclose(p1[ii,target][de][active[de]],old['F0'][1,active[de]],atol=1e-6)
    return dict(v=v,e=e,r=r,g=g,selected=select,base=d1,logit=np.log(p1.clip(1e-7,1-1e-7)/(1-p1.clip(1e-7,1-1e-7))),actual=actual,tr=tr,de=de,ids=ids,mode=mode,vis=viscount,ev=ev,target=target,progress=progress,gt=gt,old=old,replay=replay)


class Head(nn.Module):
    def __init__(self,n,ng,gated):
        super().__init__(); w=CFG['width'];self.body=nn.Sequential(nn.Linear(n,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,2));self.gate=nn.Linear(ng,1) if gated else None
    def forward(self,x,reliability,sel,base,logit):
        o=self.body(x);c=torch.ones_like(base) if self.gate is None else torch.where(sel,self.gate(reliability).squeeze(-1).sigmoid(),1.);return base+.05*c*o[...,0],logit+c*o[...,1],c


def timed(fn):
    with torch.inference_mode():
        for _ in range(30):fn()
        vals=[]
        for _ in range(11):
            start=time.perf_counter_ns()
            for _ in range(100):fn()
            vals.append((time.perf_counter_ns()-start)/100000.)
    return float(np.median(vals)),float(np.percentile(vals,90))


def main():
    from prepare42 import sys
    sys.path.insert(0,str(S.parent/'TouchPrompt_V4_1_try'));from stage_a import arch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);z=prepare(); tr=z['tr'];de=z['de'];N=len(de);row=np.arange(N);b=z['target'][de]; active=np.isin(z['ev'][de],[1,3]); progress=z['progress'][de];T=lambda a:torch.as_tensor(a,dtype=torch.float32)
    actual=T(np.nan_to_num(z['actual']));hit=torch.from_numpy(np.isfinite(z['actual'])); base=T(z['base']);logit=T(z['logit']);rel=T(z['g']);sel=torch.from_numpy(z['selected']);sched=np.random.default_rng(SEED).choice(tr,(CFG['steps'],CFG['batch_events'])); out=dict(z['old']);times=[];params={};confs=None
    vf=arch(64); vf.load_state_dict(torch.load(V40/'models/Vfree.pt',weights_only=True,map_location='cpu')['state']);vf.eval();t6s=torch.load(V41/'models/T6.pt',weights_only=True,map_location='cpu'); t6=arch(t6s['0.weight'].shape[1],32,2);t6.load_state_dict(t6s);t6.eval()
    # Fixed representative, standardized shapes; no archive-lookup latency is reported as inference.
    vinput=torch.zeros(4,64);tinput=torch.zeros(1,t6s['0.weight'].shape[1]);sample=int(de[np.flatnonzero(active)[0]]); end=int(z['target'][sample]);pr=float(z['progress'][sample]);
    def bench(name,module,pipeline):
        a,b0=timed(module);c,d=timed(pipeline);times.append(dict(model=name,head_median_us=a,head_p90_us=b0,cached_path_median_us=c,cached_path_p90_us=d))
    def f0_path():
        o=vf(vinput[:2]);return (o[end,0]*.05+.2-pr).clamp(0,.44-pr),o[end,7].sigmoid()
    def f2_path():
        o=vf(vinput[:1]);q=t6(tinput);return (o[0,0]*.05+.2+q[0,0]*.05-pr).clamp(0,.44-pr),q[0,1].sigmoid()
    bench('F0',lambda:vf(vinput[:2]),f0_path);bench('F2',lambda:t6(tinput),f2_path);params['F0']=sum(p.numel() for p in vf.parameters());params['F2']=sum(p.numel() for p in t6.parameters())
    for name in ('F1','F3','F4','F5'):
        raw=np.concatenate([z['v'],z['e'] if name!='F1' else np.zeros_like(z['e']),z['r'] if name in ('F4','F5') else np.zeros_like(z['r'])],axis=2);tx=T(raw);torch.manual_seed(SEED);net=Head(raw.shape[-1],rel.shape[-1],name=='F5');params[name]=sum(p.numel() for p in net.parameters());opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        for ix in sched:
            d,l,_=net(tx[ix],rel[ix],sel[ix],base[ix],logit[ix]);h=hit[ix];loss=F.smooth_l1_loss((d[h]-actual[ix][h])/.05,torch.zeros_like(d[h]))+.25*F.binary_cross_entropy_with_logits(l,h.float());opt.zero_grad();loss.backward();opt.step()
        net.eval();torch.save(net.state_dict(),PRIVATE/(name+'.pt'))
        with torch.inference_mode():
            d,l,c=net(tx[de],rel[de],sel[de],base[de],logit[de]); full=d.numpy().clip(0,.44);p=l.sigmoid().numpy();v=np.stack([(full[row,b]-progress).clip(0,.44-progress),p[row,b]]);v[:,~active]=np.nan;out[name]=v
            if name=='F5':confs=c.numpy()[row,b][active];assert np.all((confs>=0)&(confs<=1))
        # F1's head is evaluated on both slots with null event channels; readout only uses the event afterwards.
        args=(tx[sample],rel[sample],sel[sample],base[sample],logit[sample]); fn=lambda:net(*args)
        def pipeline():
            visual=vf(vinput);d,l,_=net(args[0],args[1],args[2],args[3]+.05*visual[2:,0],args[4]+visual[2:,7]);return (d[end]-pr).clamp(0,.44-pr),l[end].sigmoid()
        bench(name,fn,pipeline);print('fit',name,params[name],flush=True)
    names=['F0','F1','F2','F3','F4','F5'];pred=np.stack([out[n] for n in names]);assert np.all(np.isfinite(pred)==active[None,None,:]);save(PRIVATE/'pred.npz',names=names,d=pred[:,0],p=pred[:,1],ids=z['ids'][de],ev=z['ev'][de],gt=z['gt'][de],mode=z['mode'][de],vis=z['vis'][de]);table('timing.csv',sorted(times,key=lambda r:r['model']));(R/'audit.json').write_text(json.dumps(dict(seed=SEED,train_events=len(tr),dev_events=N,distance_events=int(np.isfinite(z['gt'][de]).sum()),classification_events=int(active.sum()),train_identities=100,dev_identities=20,OOF_folds=5,OOF_distance_replay_max_m=z['replay'],frozen_predictions_exact=True,parameters=params,gate_confidence_p10_median_p90=np.percentile(confs,[10,50,90]).tolist(),timing_device=platform.machine(),torch_version=str(torch.__version__),torch_threads=1),indent=2)+'\n')

if __name__=='__main__':main()
