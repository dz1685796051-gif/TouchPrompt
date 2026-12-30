"""Offline TP-Ideal. Separate scene/sensor, inference and truth-only scoring."""
import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser(); parser.add_argument('--workspace',type=Path,required=True); parser.add_argument('--out',type=Path,required=True); parser.add_argument('--split',choices=['development','independent'],required=True); parser.add_argument('--start',type=int,default=0); parser.add_argument('--stop',type=int,default=50); args=parser.parse_args()
W=args.workspace.resolve(); O=args.out.resolve(); proto=json.loads((O/'benchmark_protocol.json').read_text()); SPL=args.split
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MOMENTUM_ENABLED='0');sys.path[:0]=[str(W/'touchprompt_v2_3'),str(W/'FAST 3DB/results/run02/A0/_overlay')]
from residual23 import Chain,Rig,Residual,prior as rprior
import torch
from touchprompt.upstream import build
from touchprompt.bridge import cache_rgb,metric_inputs
from touchprompt.geometry import raster,ray,fnorm
from touchprompt.baselines import icp
from build_pairs import render,K
from PIL import Image
from surface_prior import solve

def sha(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f4').tobytes()).hexdigest()
def fsha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tensor(a):return torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float32)
def ar(t):return t.detach().cpu().numpy()
def writej(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def norm(a):return np.linalg.norm(a,axis=-1)
def meanmm(a,b,mask=None):
    dist=norm(a-b); v=dist if mask is None else dist[mask];return float(v.mean()*1000) if len(v) else ''
def simfit(v,t):
    x=v-v.mean(0);y=t-t.mean(0);u,s,vt=np.linalg.svd(x.T@y);sign=np.ones(3);sign[-1]=np.sign(np.linalg.det(u@vt));r=(u*sign)@vt;sc=(s@sign)/(x*x).sum();return sc,r,t.mean(0)-sc*v.mean(0)@r

def init_metric(raw,j,depth,rgb,F):
    md,_=raster(raw,F);mask=(depth>0)&(md>0)&np.any(rgb!=[80,92,104],axis=2)&np.any(rgb!=[225,232,237],axis=2)
    if mask.sum()<30: return (1.,np.eye(3),np.zeros(3)),dict(status='insufficient_overlap_raw_fallback',pixels=int(mask.sum()))
    lo,hi=np.quantile(md[mask],[.3,.7]); overlap=mask&(md>=lo)&(md<=hi);sc=float(np.median(depth[overlap]/md[overlap]));ys,xs=np.nonzero(mask);ix=np.linspace(0,len(xs)-1,min(512,len(xs)),dtype=int);u,v=xs[ix],ys[ix];z=depth[v,u];points=np.c_[(u+.5-256)/635*z,(v+.5-256)/635*z,z];_,_,res=icp(raw*sc,j*sc,F,points,iterations=8);return (sc,np.array(res['rotation']).T,np.array(res['translation'])),dict(status='rgbd',pixels=int(mask.sum()),scale=sc,icp_steps=len(res['history']))

def commands(j):
    targets=[]
    for step,(a,b) in enumerate([(0,.0),(.22,.012),(.44,-.012),(.66,.018),(.88,-.018)]):
        for knee,foot in [(19,20),(3,4)]:
            q=(1-a)*j[knee]+a*j[foot];targets.append([q[0]+b,q[1],max(.03,q[2]-.65),0,0,1,1.45])
    return np.asarray(targets,'f')

def measure(v,F,c):
    ids,w=ray(v,F,c[:,:3],c[:,3:6]);ds=c[:,6].copy();ok=ids>=0;pts=(v[F[ids[ok]]]*w[ok,:,None]).sum(1); ds[ok]=np.sum((pts-c[ok,:3])*c[ok,3:6],axis=1);ok &= (ds>=0)&(ds<=c[:,6]);return np.c_[c,np.where(ok,ds,c[:,6]),ok,np.ones(len(c))].astype('f')

def make_tokens(obs,alt,b,mode):
    x=(alt if mode=='swapped' else obs).copy();x[b:]=0
    if mode=='no_contact':x[:]=0
    if mode=='command_only':x[:,7:9]=0
    if mode=='hit_only':x[:,7]=0
    return x

def shape_pool():
    hashes=set()
    for g in ('TouchPrompt_Phase3B','TouchPrompt_Phase3C'):
        for f in (W/g/'data').glob('M*/visible/eval_only.npz'):
            with np.load(f,allow_pickle=False) as z:hashes.add(sha(z['shape']))
    for i in [*range(100),*range(130,150)]:
        with np.load(W/f'touchprompt_v2/dataset/sprint_cache_headpanel/M{i:03}_data.npz',allow_pickle=False) as z:hashes.add(sha(z['shape']))
    return hashes

def getshape(i):
    if SPL=='development':
        with np.load(W/f'TouchPrompt_Phase3C/data/M{i:03}/visible/eval_only.npz') as z:return z['shape'].astype('f')
    x=np.zeros(45,'f');x[:30]=np.random.default_rng(50123000+i).normal(0,1.8,30);return x

def normals(v,F):
    tri=v[F];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n=np.stack([sum(np.bincount(idx,weights=cross[:,axis],minlength=len(v)) for idx in F.T) for axis in range(3)],axis=1)
    return n/np.maximum(norm(n)[:,None],1e-12)

def score(v,j,gt,gj,h,visible,untouched,task,face,base_visible,ng):
    scale,R,t=simfit(v,gt); angle=Rotation.from_matrix(R).magnitude()*180/np.pi
    nr=normals(v,face);e=np.rad2deg(np.arccos(np.clip((nr*ng).sum(1),-1,1)))
    return dict(hidden_abs_pve_mm=meanmm(v,gt,h),hidden_root_pve_mm=meanmm(v-j[1],gt-gj[1],h),untouched_abs_mm=meanmm(v,gt,untouched),camera_pve_mm=meanmm(v,gt),task_optical_mm=meanmm(v,gt,task),root_translation_mm=meanmm(j[1:2],gj[1:2]),whole_similarity_rotation_deg=float(angle),whole_similarity_scale=float(scale),similarity_local_mm=meanmm(scale*v@R+t,gt),root_relative_pose_mm=meanmm(j-j[1],gj-gj[1]),joint_abs_mm=meanmm(j,gj),endpoint_mm=meanmm(j[[20,4]],gj[[20,4]]),hidden_normal_deg=float(e[h].mean()) if np.any(h) else '',visible_degradation_mm=meanmm(v,gt,visible)-base_visible if np.any(visible) else '')

def run_id(i,rig,est,models,m,F,spec,history):
    ident=f'M{i:03}' if SPL=='development' else f'SI{i:03}'; fdir=O/'local_evidence'/'ideal'/ident;fdir.mkdir(parents=True,exist_ok=True); assert not (fdir/'complete.json').exists()
    shape=getshape(i); fingerprint=sha(shape); assert SPL=='development' or fingerprint not in history
    G=[];J=[];pics=[];depths=[];faces=[]
    for knees in ((.65,1.65),(1.65,.65)):
        p=spec['pose'].copy();p[[53,62]]=knees
        with torch.inference_mode():v,j,_=rig(tensor(shape[None]),tensor(p[None]),tensor(np.zeros((1,3))))
        v=(ar(v)[0]@spec['rot'].T+spec['cam']).astype('f');j=(ar(j)[0]@spec['rot'].T+spec['cam']).astype('f');rgb,ids,dep=render(v,F,K);rgb[192:]=[80,92,104];ids[192:]=-1;dep[192:]=0;G.append(v);J.append(j);pics.append(rgb);depths.append(dep);faces.append(ids)
    # A separate simulator/scorer constructs paired observations; predictions never receive GT faces/IDs/masks.
    seen=np.unique(F[np.unique(faces[0][faces[0]>=0])]);visible=np.isin(np.arange(len(G[0])),seen);h=(norm(G[0]-G[1])>.02)&~visible;assert h.any() and visible.any(); mismatch=int(np.any(pics[0]!=pics[1],axis=2).sum());rows=[]; traces=[]
    keep=(SPL=='development' and i==130) or (SPL=='independent' and i==0);case=O/'representative_cases'/ident; case.mkdir(parents=True,exist_ok=True) if keep else None
    cache_by_rgb={}
    for st in (0,1):
        if len(cache_by_rgb) and np.array_equal(pics[0],pics[1]): raw,r,j0,aff=cache_by_rgb[0]
        else:
            with torch.inference_mode():
                cache=cache_rgb(est,pics[st],K,np.array([0,0,511,511],'f'));out=cache['output'];q,_=metric_inputs(est.model,cache,'P2-Hybrid');r={k:ar(t)[0].copy() for k,t in [('p',out['mhr_model_params']),('s',out['shape']),('t0',out['pred_cam_t']),('q',q)]};raw=ar(out['pred_vertices']+out['pred_cam_t'][:,None])[0].copy();aff=ar(cache['batch']['affine_trans']).reshape(-1,2,3)[0].copy();v0,j0,_=rig(tensor(r['s'][None]),tensor(r['p'][None]),tensor(r['t0'][None]));j0=ar(j0)[0];assert np.max(abs(ar(v0)[0]-raw))<.002;del cache,out
            cache_by_rgb[st]=(raw,r,j0,aff)
        tf,initlog=init_metric(raw,j0,depths[st],pics[st],F); transforms={'B':tf,'A':simfit(raw[seen],G[st][seen])};gt,gj=G[st],J[st];tab={};task=(np.minimum(norm(gt-gj[19]),norm(gt-gj[3]))<.15);target_gt_norm=normals(gt,F)
        for route,(sc,R,tr) in transforms.items():
            apply=lambda v:sc*v@R+tr;prior=apply(raw);pj=apply(j0); c=commands(pj if route=='B' else gj);obs=measure(gt,F,c);alt=measure(G[1-st],F,c);hits=lambda x:x[x[:,8]>.5,:3]+x[x[:,8]>.5,3:6]*x[x[:,8]>.5,7:8];both=np.concatenate([hits(obs),hits(alt)]);untouched=h&(cKDTree(both).query(gt)[0]>.05) if len(both) else h.copy(); basevis=meanmm(prior,gt,visible)
            traces.extend(dict(identity=ident,state=st,route=route,step=k+1,origin_m=z[:3].tolist(),direction=z[3:6].tolist(),limit_m=float(z[6]),range_m=float(z[7]),hit=int(z[8]),valid=int(z[9])) for k,z in enumerate(obs))
            tokens=[];labels=[]
            for b in proto['budgets_attempts']:
                for md in proto['conditions']:
                    labels.append((b,md));tokens.append(make_tokens(obs,alt,b,md))
            X=np.stack(tokens);x=tensor(X);f=torch.zeros(len(x),device='cuda',dtype=torch.long);p=tensor(r['p'][None]).expand(len(x),-1);q=tensor(r['q'][None]).expand(len(x),-1);s=tensor(r['s'][None]);tc=tensor(r['t0'][None]);metadata=dict(identity=ident,split=SPL,state=st,route=route,scope='ideal_geometry',rgb_mismatch_pixels=mismatch,init_status=initlog['status'] if route=='B' else 'GT_visible_similarity',depth_ratio=float(sc),visible_pixels=int(initlog['pixels']),shape_sha256=fingerprint)
            tab={}
            def emit(name,seed,ix,v,j,elapsed,points_available=True):
                b,md=labels[ix];key=(sha(v),sha(j));
                if key not in tab:tab[key]=score(v,j,gt,gj,h,visible,untouched,task,F,basevis,target_gt_norm)
                row=dict(**metadata,method=name,seed=seed,budget=b,condition=md,attempts=b,simulated_hits=int(obs[:b,8].sum()),model_valid_tokens=int(X[ix,:,9].sum()),algorithm_ms=elapsed,**tab[key]);rows.append(row)
                if not points_available:
                    for k in ('root_translation_mm','root_relative_pose_mm','endpoint_mm','joint_abs_mm','hidden_root_pve_mm'):row[k]=''
            if keep and st==0 and route=='B':
                Image.fromarray(pics[st]).save(case/'rgb.png');np.savez_compressed(case/'frame.npz',depth_m=depths[st],mask_visible=faces[st]>=0,faces=F,gt_mesh=gt,rgb_mesh=raw,rgbd_mesh=prior,raw_err_mm=norm(raw-gt)*1000,rgbd_err_mm=norm(prior-gt)*1000,hidden_mask=h,untouched_mask=untouched,task_mask=task,K=K,crop_affine=aff,box_xyxy=[0,0,511,511],gt_scene_R=spec['rot'],gt_scene_t=spec['cam'],common_scale=sc,common_R_row=R,common_t=tr,events=obs,swapped_events=alt)
            for name,v,j in [('SAM3D_RGB',raw,j0),('RGBD_common' if route=='B' else 'Oracle_common',prior,pj)]:
                for ix in range(len(labels)):emit(name,'',ix,v,j,'')
            for (name,seed),model in models.items():
                if name=='K1short':continue
                t0=time.perf_counter()
                with torch.inference_mode():
                    if name=='R1':
                        pp=rprior(models['K1short',seed],rig,r,0);pr=model(x,torch.zeros_like(x[...,:2]),f,pp.expand_as(p),rig);pr=torch.where(x[...,9].bool().any(1)[:,None],pr,p)
                    else:pr=model(q,x,f,p,rig)[0]
                    unique,inv=torch.unique(pr,dim=0,return_inverse=True);V=[];JJ=[]
                    for batch in unique.split(8):
                        vv,jj,_=rig(s.expand(len(batch),-1),batch,tc.expand(len(batch),-1));V.extend(ar(vv));JJ.extend(ar(jj))
                    inv=ar(inv);torch.cuda.synchronize();elapsed=(time.perf_counter()-t0)*1000/len(labels)
                for ix,ui in enumerate(inv):
                    v,j=(prior,pj) if not X[ix,:,9].any() else (apply(V[ui]),apply(JJ[ui]));emit(name,seed,ix,v,j,elapsed)
                    if keep and st==0 and route=='B' and seed==7201 and name=='K2long' and labels[ix]==(10,'correct'):np.savez_compressed(case/'touchprompt.npz',mesh=v,error_mm=norm(v-gt)*1000)
            mapcache={}
            for ix,(b,md) in enumerate(labels):
                pts=hits(X[ix]) if md in ('correct','swapped') else np.empty((0,3));key=pts.tobytes()
                if key not in mapcache:
                    t0=time.perf_counter();mesh,meta=solve(prior,F,pts);mapcache[key]=(mesh,(time.perf_counter()-t0)*1000)
                mesh,took=mapcache[key];emit('robust_surface_MAP','',ix,mesh,pj,took,False)
                if keep and st==0 and route=='B' and (b,md)==(10,'correct'):np.savez_compressed(case/'map.npz',mesh=mesh,error_mm=norm(mesh-gt)*1000)
    with (fdir/'scores.csv').open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    writej(fdir/'attempts.json',traces);writej(fdir/'complete.json',dict(identity=ident,split=SPL,rows=len(rows),states=2,sha256_shape=fingerprint,visible_pair_difference_pixels=mismatch,depth_difference_m=float(np.max(abs(depths[0]-depths[1])))));print('completed',ident,len(rows),flush=True)

def main():
    torch.set_num_threads(2);torch.manual_seed(7201); keys=[Path(__file__),Path(__file__).with_name('surface_prior.py'),O/'benchmark_protocol.json'];lock=O/'local_evidence'/'ideal_lock.json';lock.parent.mkdir(exist_ok=True); expected={k.name:fsha(k) for k in keys}; w23=W/'touchprompt_v2_3/checkpoints'; keys_models=[w23/f'{k}_{seed}.pt' for k in ('K1long','K2long') for seed in proto['model_seeds']]+[w23/'R1_7201.pt',W/'touchprompt_v2_2/checkpoints/K1_7201.pt'];expected.update({p.name:fsha(p) for p in keys_models});
    if SPL=='independent':
        assert json.loads(lock.read_text())==expected;assert all((O/'local_evidence/ideal'/f'M{i:03}/complete.json').exists() for i in proto['development_cases'])
    else:writej(lock,expected)
    hist=shape_pool();print('distinct historical shapes',len(hist),flush=True);dig=[sha(np.r_[np.random.default_rng(50123000+i).normal(0,1.8,30),np.zeros(15)].astype('f')) for i in range(50)];assert not hist.intersection(dig) and len(set(dig))==50
    rig=Rig();est=build(W/'assets/local/sam3d_dinov3','cuda');F=np.asarray(est.faces,np.int32);models={}
    for cp in keys_models:
        k,seed=cp.stem.split('_'); net=(Residual('R1') if k=='R1' else Chain(k[:2])).cuda().eval();net.load_state_dict(torch.load(cp,weights_only=True));models['K1short' if k=='K1' else k,int(seed)]=net
    with np.load(W/'TouchPrompt_Phase3C/data/M001/visible/eval_only.npz',allow_pickle=False) as z:spec={n:z[n] for n in ('pose','rot','cam')};assert np.array_equal(F,z['F'])
    for i in (proto['development_cases'] if SPL=='development' else range(args.start,min(50,args.stop))):
        ident=f'M{i:03}' if SPL=='development' else f'SI{i:03}'; marker=O/'local_evidence/ideal'/ident/'complete.json'
        if marker.exists():continue
        run_id(i,rig,est,models,None,F,spec,hist)

if __name__=='__main__':main()
