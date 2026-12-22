from protocol import choose, config, np, output, read, sha, table
import json
from pathlib import Path
import torch
from touchprompt.checkpoints import load_adapter
from touchprompt.train import augmentation
import torch.nn.functional as F

class ResidualFusion(torch.nn.Module):
    """Inference-only alternative. Affine-free LN; no new weights trained."""
    def __init__(self,original):super().__init__();self.original=original
    def forward(self,q,r,e):
        a=self.original
        if not e.shape[1] or not (e[...,-1]>.5).any():return q.new_zeros((1,3))
        h=a.camera_query(torch.cat([q,r],-1))[:,None];z=a.base.encoder(e*a.base.scales);att,_=a.base.attn(h,z,z,key_padding_mask=~(e[...,-1]>.5),need_weights=False)
        return a.metric_camera(F.layer_norm(h+att,(att.shape[-1],))[:,0])

def attention():
    a=load_adapter('P2-Hybrid-Metric').double().eval().requires_grad_(False);alt=ResidualFusion(a);meta=next(r for r in choose() if r['split']=='validation');z=np.load(meta['path']);t=lambda x:torch.tensor(x,dtype=torch.float64)[None];q=t(z['p2_q']);r=t(z['p2_raw']);ev=t(z['ev']);out=[];jacs={};torch.manual_seed(2212);dq=torch.randn_like(q)*q.std();dr=torch.randn_like(r)*r.std();
    for kind,fn in [('original',a.translation),('residual_LN_untrained',alt)]:
        for n in (1,3,5,10):
            for pattern in ('identical','distinct'):
                e=ev[:,:n].clone() if pattern=='distinct' else ev[:,:1].repeat(1,n,1);f=lambda x,y:fn(x,y,e)[0];J=torch.autograd.functional.jacobian(f,(q,r));key=f'{kind}_{n}_{pattern}';jacs[key+'_q']=J[0].numpy().reshape(3,-1);jacs[key+'_raw']=J[1].numpy().reshape(3,-1)
                assert e.shape[1]==n and bool((e[..., -1]>.5).all())
                if pattern=='distinct':assert torch.unique(e[0],dim=0).shape[0]==n
                for i,d in enumerate((dq,dr)):
                    step=d/d.norm();h=1e-4
                    plus,minus=(f(q+h*step,r),f(q-h*step,r)) if i==0 else (f(q,r+h*step),f(q,r-h*step))
                    fd=(plus-minus)/(2*h);ad=J[i].reshape(3,-1)@step.flatten()
                    torch.testing.assert_close(fd,ad,rtol=1e-4,atol=2e-10)
                for variant,x,y in [('baseline',q,r),('q_only',q+dq,r),('pose_only',q,r+dr)]:
                    ans=f(x,y).detach().numpy()*1000;base=f(q,r).detach().numpy()*1000;out.append(dict(case=meta['key'],variant=kind,n=n,events=pattern,query_change=variant,dx_mm=ans[0],dy_mm=ans[1],dz_mm=ans[2],difference_mm=np.linalg.norm(ans-base),Jq_fro_m=float(J[0].norm()),Jpose_fro_m=float(J[1].norm()),Jq_maxabs=float(J[0].abs().max()),Jpose_maxabs=float(J[1].abs().max()),jacobian_point='unperturbed',dtype='fp64_trained_weights_cast'))
                if kind=='original' and (n==1 or pattern=='identical'):assert max(float(j.abs().max()) for j in J)<1e-12
    table(O/'attention_degeneracy.csv',out);np.savez_compressed(O/'attention_jacobians.npz',**jacs)

def quality():
    out=[]
    def add(name,source,arrays,cases,case_unit,attempts=None):
        x=np.asarray(arrays,dtype=np.float64).reshape(-1,4)
        assert len(x) and np.isfinite(x).all()
        for i,k in enumerate(['confidence','var_x','var_y','var_z']):
            for scale in [False,True]:
                v=x[:,i] if not scale else (x[:,i].astype(np.float32)*np.float32(1e5 if i else 1)).astype(np.float64)
                ds=dict(source=source,scope=name,cases=cases,case_unit=case_unit,attempted_presentations=attempts,event_count=len(v),field=k,space='encoder_input' if scale else 'raw',min=v.min(),p05=np.quantile(v,.05),p50=np.median(v),p95=np.quantile(v,.95),max=v.max(),mean=v.mean(),std=0. if v.min()==v.max() else v.std(),unique=len(np.unique(v)));out.append(ds)
    cfg=config();P3=cfg['stage1_root'];proto=json.loads((P3/'protocol.json').read_text());seq=[]
    for i in range(130):
        for scene in proto['data']['scenarios']:
            with np.load(P3/'data'/f'M{i:03d}'/scene/'sensor.npz') as s:seq.append({k:s[k] for k in ['points','planned','direction','K','affine','events']})
    rng=np.random.default_rng(proto['seed']);allv=[];nonempty=0;attempts=0
    curves={int(row['epoch']):int(row['no_contact_cases']) for row in read(P3/'results/training_curves.csv') if row['method']=='P2-Hybrid'}
    best=json.loads((P3/'results/test_lock.json').read_text())['weights']['P2-Hybrid']['val_selected_epoch']
    for epoch in range(1,41):
        seqi=rng.permutation(len(seq));seqi=np.r_[seqi,seqi[:(-len(seqi))%8]];before=nonempty;attempts+=len(seqi)
        for i in seqi:
            ev,_=augmentation(seq[i],rng);allv.extend(ev[:,10:14]);nonempty+=int(len(ev)>0)
        assert len(seqi)-(nonempty-before)==curves[epoch]
        if epoch in (best,40):add(f'stage1_training_{epoch}_epochs','reconstructed quality stream; per-epoch empty counts checked against P2-Hybrid logs',allv,nonempty,'nonempty presentations',attempts)
    groups={}
    for m in cfg['cases']:
        assert m['split'] in ('train','validation');k=(m['split'],m['domain']);
        assert sha(m['path'])==m['sha256']
        with np.load(m['path']) as z:
            ev=z['ev'];assert len(ev)==m['actual_n'] and (ev[:,-1]>.5).all();groups.setdefault(k,[]).append(ev[:,10:14])
    for (split,domain),g in groups.items():add('stage2_'+split+'_'+domain,'all development view caches',np.concatenate(g),len(g),'cached views')
    e=list(json.loads(cfg['mannequin_events'].read_text())['events'].values());add('mannequin','recorded tactile plus heuristic proxy (not measured covariance)',[[s['confidence'],*s['variance_m2']] for s in e],len({s['round'] for s in e}),'recording rounds')
    for k in ('synthetic_heldout_nominal','3DPW_test_nominal','PROX_quantitative_nominal'):
        for f in ('confidence','var_x','var_y','var_z'):
            for scale in [False,True]:
                v=.9 if f=='confidence' else (1.8 if scale else .000018);out.append(dict(scope=k,source='generator nominal contract; NOT a held-out sample audit',field=f,space='encoder_input' if scale else 'raw',expected_constant=v))
    table(O/'uncertainty_distribution.csv',out)
if __name__=='__main__':
    O=output();torch.set_num_threads(1);attention();quality()
