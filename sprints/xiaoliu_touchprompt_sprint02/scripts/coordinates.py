"""Physical-path invariants and frozen forward diagnostics (NOT a confirmatory model benchmark)."""
import argparse,json,sys,csv,hashlib
from pathlib import Path
import numpy as np
from metric import dump,tx,mat

def c1(x,H):
    s=np.cbrt(np.linalg.det(H[:3,:3]));R=H[:3,:3]/s;assert np.allclose(R.T@R,np.eye(3),atol=1e-6) and s>0
    z=x.astype(float).copy();z[...,:3]=tx(np.linalg.inv(H),x[...,:3]);z[...,3:6]=x[...,3:6]@R;z[...,6:8]/=s;return z

def c2(x,H,B):
    x=np.asarray(x,dtype=float);p=x[...,:3];tip=p+x[...,3:6]*x[...,6:7];end=p+x[...,3:6]*x[...,7:8];h=np.linalg.inv(B@H);q,u,v=[tx(h,tx(B,y)) for y in (p,tip,end)];z=x.copy();z[...,:3]=q;L=np.linalg.norm(u-q,axis=-1);d=(u-q)/np.maximum(L[...,None],1e-12);z[...,3:6]=d;z[...,6]=L;z[...,7]=np.sum((v-q)*d,axis=-1);return z

def invariants(x,H,B):
    x=x.astype(float);a,b=c1(x,H),c2(x,H,B);valid=x[...,9]>0; s=np.cbrt(np.linalg.det(H[:3,:3])); R=H[:3,:3]/s;err=lambda v:float(np.max(np.abs(v))) if np.size(v) else 0.;return dict(origin_err_m=err(tx(H,a[...,:3])-x[...,:3]),direction_err=err(a[...,3:6]@R.T-x[...,3:6]),max_travel_err_m=err(a[...,6]*s-x[...,6]),actual_travel_err_m=err(a[...,7]*s-x[...,7]),end_err_m=err(tx(H,a[...,:3]+a[...,3:6]*a[...,7:8])-x[...,:3]-x[...,3:6]*x[...,7:8]),c1c2_max=err((a-b)[x[...,6]>0]),mask_error=err(a[...,8:]-x[...,8:]))

def test_geometry():
    x=np.array([[.1,.2,1,0,0,1,1.5,.7,1,1],[.2,0,1,1,0,0,1.5,1.5,0,1],[-.1,0,1,0,1,0,1.5,0,0,0],[0]*10],float);B=mat(r=np.array([[0,0,1],[-1,0,0],[0,-1,0]]),t=[.1,.5,.8]);res=[]
    for s in (1.,.65,1.45):
        H=mat(s,B[:3,:3].T,[.2,-.3,.8]);m=invariants(x,H,B);assert max(m.values())<1e-10;z=c1(x,H);plane=np.array([0.,0.,1.]);p=np.array([0.,0.,1.7]);nr=H[:3,:3].T@plane;pr=tx(np.linalg.inv(H),p);length=(pr-z[0,:3])@nr/(z[0,3:6]@nr);assert abs(length*s-.7)<1e-10;res.append(dict(scope='analytic_plane',mode='C1=C2',scale=s,**m))
    return res

def describe(x,scope):
    a=np.asarray(x).reshape(-1,10);v=a[:,9]>.5;h=v&(a[:,8]>.5);out=dict(scope='token_distribution',source=scope,attempts=len(a),valid=int(v.sum()),hits=int(h.sum()),misses=int((v&~h).sum()),invalid=int((~v).sum()),hit_rate=float(h.mean()));
    for k,n in enumerate(('ox','oy','oz','dx','dy','dz','max_m','travel_m')):
        if v.any():
            lo,md,hi=np.quantile(a[v,k],[.05,.5,.95]);out.update({n+'_q05':lo,n+'_median':md,n+'_q95':hi})
    return out

def main(w,o):
    sys.path.insert(0,str(w/'touchprompt_v2_2'));from train22 import Chain,Rig,torch
    T=lambda v:torch.as_tensor(np.ascontiguousarray(v),device='cuda',dtype=torch.float32);rig=Rig();p=json.loads((o/'frozen_protocol.json').read_text());root=o/'local_evidence';method=json.loads((root/'metric_gate.json').read_text())['selected'];rows=test_geometry();models={};locked=json.loads((w.parent/'Xiaoliu_TouchPrompt_Sprint01/local_evidence/ideal_lock.json').read_text());
    for k in ('K1','K2'):
        for s in p['event_seeds']:
            f=w/f'touchprompt_v2_3/checkpoints/{k}long_{s}.pt';assert hashlib.sha256(f.read_bytes()).hexdigest()==locked[f.name];m=Chain(k).cuda().eval();m.load_state_dict(torch.load(f,weights_only=True));models[k,s]=m
    # Exactly the historical knee-event bank, no optimisation and no old test identities.
    bank=[]
    for i in range(100):
        with np.load(w/f'touchprompt_v2_2/data/M{i:03}_data.npz') as z:
            for pair in range(4):bank.append(z[f'p{pair}_obs'].reshape(-1,10))
    rows.append(describe(np.concatenate(bank),'historical_train_knee_all'));del bank
    bypolicy={k:[] for k in ('P0','P1','P2','P3')};diffs=[]
    for i in p['robot_ids']:
        ident=f'M{i:03}';d=root/ident;z=np.load(d/'metric.npz');h=z[method+'_matrix']; B=np.load(d/'planner.npz')['T_base_from_optical'];r=np.load(w/f'touchprompt_v2/dataset/sprint_cache_headpanel/{ident}_rgb.npz');events=[];labels=[]
        with np.load(w/f'touchprompt_v2_2/data/{ident}_data.npz') as zn:
            # An archived informative distribution may contain valid misses, hits and invalid attempts; no outcome selection.
            for st in (0,1):events.append(zn['p0_obs'][st,0,0]);labels.append(('historical_control',st))
        for st in (0,1):
            ev=np.load(d/f'reach_state{st}.npz')['measured_optical'];
            for idx,k in enumerate(bypolicy):events.append(ev[idx]);labels.append((k,st));bypolicy[k].append(ev[idx]);
        E=np.stack(events);N=len(E);q=T(r['q'][None]).expand(N,-1);pose=T(r['p'][None]).expand(N,-1);shape=T(r['s'][None]).expand(N,-1);t=T(r['t0'][None]).expand(N,-1);fam=torch.zeros(N,device='cuda',dtype=torch.long)
        for g in dict.fromkeys((method,'G3')):
            H=z[g+'_matrix'];iv=invariants(E,H,B);assert max(iv.values())<1e-5; rows.append(dict(scope='path_roundtrip',identity=ident,transform=g,**iv));xx=[E,c1(E,H),c2(E,H,B)];
            for (name,seed),net in models.items():
                outs=[]
                with torch.inference_mode():
                    for x in xx:
                        pp=net(q,T(x),fam,pose,rig)[0];v,j,_=rig(shape,pp,t);outs.append(tx(H,v.cpu().numpy()));no_valid=~(x[...,9]>.5).any(1);assert np.allclose(pp.cpu().numpy()[no_valid],pose.cpu().numpy()[no_valid]);
                    for ix,(policy,st) in enumerate(labels):
                        eq=float(np.linalg.norm(outs[1][ix]-outs[2][ix],axis=1).max()*1000);diffs.append(eq)
                        for md,msh in zip(('C0','C1','C2'),outs):
                            rows.append(dict(scope='frozen_coordinate_diagnostic',identity=ident,state=st,source=policy,network=name+'long',seed=seed,transform=g,mode=md,valid=int(E[ix,:,9].sum()),hits=int(E[ix,:,8].sum()),output_shift_from_C0_mm=np.linalg.norm(msh[ix]-outs[0][ix],axis=1).mean()*1000,hidden_absolute_mm=np.linalg.norm(msh[ix]-z['truth'][st],axis=1)[z['hidden_idx']].mean()*1000,c1c2_vertex_max_mm=eq))
    for k,v in bypolicy.items():rows.append(describe(v,k+'_physical_execution'))
    dump(o/'coordinate_consistency_results.csv',rows);maxerr=max(diffs);(root/'coordinate_gate.json').write_text(json.dumps(dict(passed=maxerr<=.1,max_c1c2_vertex_mm=maxerr,archived_training_split='M000-M099 knee p0..3 metadata only',meaning='geometric consistency, not learned information gain'),indent=2));print('coordinate rows',len(rows),'max C1-C2 mm',maxerr)
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.workspace.resolve(),a.out.resolve())
