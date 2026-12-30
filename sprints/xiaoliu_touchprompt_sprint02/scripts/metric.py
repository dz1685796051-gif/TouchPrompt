"""Development-only metric ablation. Transform matrices act on column vectors in optical metres."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np

def dump(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def sim(x,y):
    a=x-x.mean(0);b=y-y.mean(0);u,sv,vt=np.linalg.svd(a.T@b);sg=np.ones(3);sg[-1]=np.sign(np.linalg.det(u@vt));R=((u*sg)@vt).T;s=sv@sg/(a*a).sum();return mat(s,R,y.mean(0)-s*R@x.mean(0))
def mat(s=1.,r=None,t=None):
    h=np.eye(4);h[:3,:3]=s*(np.eye(3) if r is None else r);h[:3,3]=0 if t is None else t;return h
def tx(h,x):return x@h[:3,:3].T+h[:3,3]
def main(w,o):
    sys.path.insert(0,str(w/'touchprompt_v2_2'));from common22 import Rig,torch;from touchprompt.geometry import raster,nearest;from touchprompt.baselines import icp
    p=json.loads((o/'frozen_protocol.json').read_text());assert p['development_ids']==list(range(130,150));rig=Rig();rows=[]; local=o/'local_evidence';old=w/'touchprompt_v2/dataset/sprint_cache_headpanel'; norm=lambda a:np.linalg.norm(a,axis=-1); torch.set_num_threads(1)
    for i in p['development_ids']:
        ident=f'M{i:03}';d=local/ident;d.mkdir(exist_ok=True);f1=old/(ident+'_data.npz');f2=old/(ident+'_rgb.npz');f3=w/'touchprompt_v2_2/data'/(ident+'_data.npz');
        with np.load(f1,allow_pickle=False) as z:edge=int(z['edge']);im=z['rgb']; 
        with np.load(f2,allow_pickle=False) as z:r={k:z[k] for k in z.files};assert str(r['rgb_hash'])==hashlib.sha256(im.tobytes()).hexdigest()
        with np.load(f3,allow_pickle=False) as z:F=z['F'];truth=z['p0_v'];jtrue=z['p0_j'];hidden=z['p0_hidden'];seen=z['seen']
        raw=r['v'];T=lambda x:torch.as_tensor(x[None],device='cuda');
        with torch.no_grad():v,j,_=rig(T(r['s']),T(r['p']),T(r['t0']));j=j[0].cpu().numpy();assert np.max(abs(v[0].cpu().numpy()-raw))<.002
        model_depth,_=raster(raw,F);dep,ids=raster(truth[0],F);dep[edge:]=0;D2,_=raster(truth[1],F);D2[edge:]=0;assert np.allclose(D2,dep,atol=1e-5);mask=(dep>0)&(model_depth>0);ys,xs=np.nonzero(mask);sel=np.linspace(0,max(0,len(xs)-1),min(512,len(xs))).astype(int);x,y=xs[sel],ys[sel];dirs=np.c_[(x+.5-256)/635,(y+.5-256)/635,np.ones(len(x))];obs=dirs*dep[y,x,None];src=dirs*model_depth[y,x,None];h0=np.eye(4);H={'G0':h0};status={'G0':'raw'};saved=dict(sample_uv=np.c_[x,y],raw_correspondence=src,measured_correspondence=obs,depth=dep,visible_idx=seen,hidden_idx=hidden,faces=F,truth=truth,gt_joint=jtrue,raw=raw,jraw=j,crop_affine=r['affine'],K=np.array([[635,0,256],[0,635,256],[0,0,1]]),panel_edge=edge);err={};
        for k in ('G1','G2','G3','G4','Oracle'):
            try:
                if k!='Oracle' and len(obs)<32:raise ValueError('insufficient_overlap')
                if k=='Oracle':h=sim(raw[seen],truth[0,seen]);saved['oracle_correspondence']=np.stack((raw[seen],truth[0,seen]));out='gt_visible_only'
                elif k=='G1':h=mat(t=np.median(obs-src,axis=0));out='ok'
                elif k=='G4':
                    delta=obs[:,2]-src[:,2];med=np.median(delta);use=abs(delta-med)<=max(.005,2.5*1.4826*np.median(abs(delta-med)));h=mat(t=[0,0,np.median(delta[use])]);saved['G4_inliers']=use;out='ok'
                else:
                    init=H['G1'] if k=='G2' else mat(np.median(obs[:,2]/src[:,2]));vv=tx(init,raw);_,_,m=icp(vv,tx(init,j),F,obs,iterations=8);h=mat(r=np.array(m['rotation']),t=m['translation'])@init;out='ok' if m['history'] else 'no_step';idsf,ww=nearest(tx(h,raw),F,obs);saved[k+'_final_corr_xyz']=(tx(h,raw)[F[idsf]]*ww[...,None]).sum(1);saved[k+'_cost_steps']=np.asarray(m['history'])
                if not np.isfinite(h).all() or np.linalg.det(h[:3,:3])<=0:raise ValueError('nonfinite')
            except (ValueError,np.linalg.LinAlgError) as e:h=h0;out='fallback:'+str(e)
            H[k]=h;status[k]=out
        for k,h in H.items():
            vv=tx(h,raw);jj=tx(h,j);sc=np.cbrt(np.linalg.det(h[:3,:3]));saved[k+'_matrix']=h;saved[k+'_mesh']=vv.astype('f');saved[k+'_correspondences_used']=np.array(len(seen) if k=='Oracle' else (len(obs) if k!='G0' else 0));errs=[]
            for state in (0,1):
                e=norm(vv-truth[state])*1000;best=sim(vv,truth[state]);rot=best[:3,:3]/np.cbrt(np.linalg.det(best[:3,:3]));angle=float(np.degrees(np.arccos(np.clip((rot.trace()-1)/2,-1,1))));errs.append(e.astype('f'));rows.append(dict(identity=ident,state=state,method=k,scope='oracle' if k=='Oracle' else 'development',status=status[k],failure=int(status[k].startswith('fallback') or status[k]=='no_step'),root_translation_mm=norm(jj[1]-jtrue[state,1])*1000,absolute_pve_mm=e.mean(),visible_mm=e[seen].mean(),hidden_mm=e[hidden].mean(),estimated_scale=sc,rotation_residual_deg=angle,correspondences=int(saved[k+'_correspondences_used']),overlap_pixels=len(xs)))
            saved[k+'_error_mm']=np.stack(errs)
        np.savez_compressed(d/'metric.npz',**saved)
    dump(o/'metric_alignment_results.csv',rows);by=lambda k,met:np.array([np.mean([r[met] for r in rows if r['identity']==f'M{i:03}' and r['method']==k]) for i in p['development_ids']]);summary=[];chosen=None
    for k in ('G1','G4','G2','G3'):
        delta=lambda f:by(k,f)-by('G0',f);v=[float(delta(f).mean()) for f in ('absolute_pve_mm','hidden_mm','visible_mm')];q=float(np.quantile(delta('hidden_mm'),.9));fail=by(k,'failure').mean();ok=v[0]<=5 and v[1]<=5 and v[2]<=-5 and q<=20 and fail<=.05;summary.append(dict(method=k,whole_delta=v[0],hidden_delta=v[1],visible_delta=v[2],hidden_q90=q,failure_rate=fail,passes=bool(ok)));chosen=k if ok and chosen is None else chosen
    (local/'metric_gate.json').write_text(json.dumps(dict(selected=chosen or 'G0',passed=chosen is not None,comparisons=summary),indent=2));print('开发对齐',len(rows),'行',chosen,summary,flush=True)
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.workspace.resolve(),a.out.resolve())
