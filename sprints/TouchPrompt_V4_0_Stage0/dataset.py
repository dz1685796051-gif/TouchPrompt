from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os,sys,csv,json,hashlib,subprocess,time
import numpy as np
A=Path(__file__).resolve().parent; ROOT=A.parent; D=Path(os.environ['TP_V3_FULL']); repo=Path(os.environ.get('TP_REPO',A.parents[1])); sys.path.insert(0,str(repo));from touchprompt.geometry import ray,unit,native
R=A/'results';R.mkdir(exist_ok=True); F=np.load(D/'faces.npy'); IDS=np.array([7774,8021,6724,6889]);TRAIN=tuple(range(100));DEV=tuple(range(130,150));states=('static','rigid5','rigid15','rigid30','shrug');SEED=7201

def savejson(p,x):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n');tmp.replace(p)
def csvout(p,rs):
    tmp=p.with_suffix('.part');
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
    tmp.replace(p)
def query(v,o,d,L):
    idx,b=ray(v,F,o,d);y=(v[F[idx.clip(0)]]*b[:,:,None]).sum(1);s=((y-o)*d).sum(1);hit=(idx>=0)&(s>=0)&(s<=L);return np.where(hit,s,np.nan),hit

def vis(v,dep,K):
    finite=np.isfinite(v).all(1)&(v[:,2]>0);a=np.where(finite[:,None],v,[0,0,1]);uv=a@K.T;x,y=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T;H,W=dep.shape;ok=finite&(x>=0)&(x<W)&(y>=0)&(y<H);z=dep[y.clip(0,H-1),x.clip(0,W-1)];return ok&(z>0)&(abs(z-a[:,2])<=.025)

def local(v):
    res=[]
    for k,q in enumerate(IDS):
        ff=F[(F==q).any(1)];vv=v[np.unique(ff)]-v[q];normal=unit(np.cross(v[ff[:,1]]-v[ff[:,0]],v[ff[:,2]]-v[ff[:,0]]).sum(0));res.append(np.r_[normal,np.sqrt(np.maximum(0,np.linalg.eigvalsh(vv.T@vv/len(vv))))])
    return np.stack(res)
def fitrig(v,g):
    v0=v.mean(0);g0=g.mean(0);U,_,V=np.linalg.svd((v-v0).T@(g-g0));rot=U@np.diag([1,1,np.sign(np.linalg.det(U@V))])@V;return (v[IDS]-v0)@rot+g0

@lru_cache(16)
def frame(path):
    with np.load(path/'frame.npz') as z: v=z['prior']; dep=z['depth'];K=z['K']
    with np.load(path/'eval_only.npz') as z: g=z['v'];ts=float(z['sim_time_s']);tg=vis(g[IDS],dep,K);assert np.array_equal(tg,z['target_visible'])
    return v,g,dep,K,ts,tg

@lru_cache(16)
def prefix(src):
    with np.load(src/'frame.npz') as frame_data: AX=frame_data['T_optical_from_base'][:3,1]
    v,g,dep,K,ts,tg=frame(src); assert ts==0;ss=np.array([1 if a>=0 else -1 for a in (v[IDS[::2]]-v[IDS[1::2]])@AX]);d=np.repeat(AX[None],4,0);d[::2]*=-ss[:,None];d[1::2]=-d[::2];origs=v[IDS]-.22*d;L=np.full(4,.44)
    with np.load(src/'commands.npz') as z:
        assert np.allclose(z['origin'],origs,atol=1e-7) and np.allclose(z['direction'],d) and np.array_equal(L,z['max_travel']);o=z['origin'];ok=z['valid'];
    vs,vh=query(v,o,d,L);gs,gh=query(g,o,d,L);assert np.array_equal(ok,vh); rows=list(csv.DictReader((src/'attempts.csv').open()));assert np.array_equal(gh,[x['hit']=='True' for x in rows]);assert np.allclose(gs[gh],[float(x['travel_m']) for x in rows if x['hit']=='True'],atol=2e-6);cmd=np.isfinite(o).all(1)&np.isfinite(d).all(1)&np.isclose(np.linalg.norm(d,axis=1),1)&(L>0);return o,d,L,cmd,vs,gs,gh,vis(o+d*gs[:,None],dep,K),tg,v[IDS],g[IDS]

def sequence(job):
    i,pn,oc,modes=job;seq=D/f'M{i:03}'/f'p{pn:02}'/f'o{oc}';src=seq/'static';o,d,L,valid,vs0,s0,h0,sv0,tg0,v0,g0=prefix(src);rows=[]
    for m in modes:
        p=seq/states[m];v,g,dep,K,ts,tg=frame(p);assert ts==(0 if m==0 else .1);vs,vh=query(v,o,d,L);gs,gh=query(g,o,d,L);visible=vis(o+d*gs[:,None],dep,K);pv=vis(v[IDS],dep,K);lg=local(v);aligned=fitrig(v[::1].astype('d'),g.astype('d'));reg=json.loads((p/'registration.json').read_text())['matrix'];T=np.array(reg) if reg is not None else np.eye(4); vt=v[IDS];gt=g[IDS]
        for k in range(4):
            b=k^1;pair=[k,b];V=vt[pair];G=gt[pair];can=bool(valid[k]);hit=can and h0[k];initial=vs0[k] if np.isfinite(vs0[k]) else L[k];nextv=vs[b] if vh[b] else L[b];status=2 if hit else (1 if can else 0);eps=np.random.default_rng(100000*i+1000*pn+100*oc+10*k+SEED).normal()
            # Features carry observations only. Motion names, true visibility, targets and split IDs are evaluation metadata.
            f=np.r_[V.ravel(),v0[pair].ravel(),o[pair].ravel(),d[pair].ravel(),L[pair],initial,nextv,vh[b],np.linalg.norm(V[1]-V[0]),(V[0]+V[1])/2,lg[pair].ravel(),pv[pair],k//2,k%2,T[:3,:3].ravel(),T[:3,3],reg is not None,ts];
            for noise in (0,5):
                meas=np.clip(s0[k]+eps*noise*.001,0,L[k]) if hit else np.nan;res=meas-initial if hit else 0.;rows.append(dict(key=(i,pn,oc,m,k,noise),X=f,y=gs[b],target_status=2 if valid[b] and gh[b] else int(valid[b]),first_status=status,res=res,measured=meas,v_dist=nextv,vt=V,gt=G,aligned=aligned[pair],o=o[pair],d=d[pair],L=L[pair],T=T,prior_hit=vh[b],src_gt_distance=s0[k],src_prior_distance=vs0[k],query_gt_dist=gs[pair],query_prior_dist=vs[pair],src_vis=sv0[k] if h0[k] else -1,dst_vis=int(visible[b]) if gh[b] else -1,sem_vis=[tg0[k],tg[b]],prior_sem_vis=pv[pair],src_gt_vertex=g0[k],src_prior_vertex=v0[k],prior_surface=o[b]+d[b]*nextv,gt_surface=o[b]+d[b]*gs[b],gt_center=G.mean(0),gt_span=np.linalg.norm(G[1]-G[0]),visual_center=V.mean(0),visual_span=np.linalg.norm(V[1]-V[0]),local_geom=lg[pair]))
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}

def main():
    subprocess.run(['git','-C',str(repo),'merge-base','--is-ancestor','33812c5939c1','HEAD'],check=True)
    if os.environ.get('TP_INTERFACE_REPO'):
        assert subprocess.check_output(['git','-C',os.environ['TP_INTERFACE_REPO'],'rev-parse','--short=12','HEAD'],text=True).strip()=='b36a6ba4f360'
    native();ids=TRAIN+DEV
    for name,modes in [('static',(0,)),('motion',(1,2,3,4))]:
        path=R/(name+'.npz');
        if path.exists():continue
        jobs=((i,pn,o,modes) for i in ids for pn in range(10) for o in range(2)); collected=[]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for j,z in enumerate(pool.map(sequence,jobs,chunksize=4),1):
                collected.append(z)
                if j%200==0:print(name,j,'/2400',flush=True)
        arr={k:np.concatenate([v[k] for v in collected]) for k in collected[0]};assert np.isfinite(arr['X']).all() and len(np.unique(arr['key'],axis=0))==len(arr['key']);tmp=path.with_suffix('.part.npz');np.savez_compressed(tmp,**arr);os.link(tmp,path);tmp.unlink();del arr,collected;print('finished',name,flush=True)
if __name__=='__main__':main()
