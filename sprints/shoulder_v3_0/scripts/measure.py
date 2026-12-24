import csv,itertools
from scenes import *
from shoulder import fit_motion,transform,score


def table(p,rows):
    if not rows:raise ValueError(str(p))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in rows for k in a)));w.writeheader();w.writerows(rows)

def rays(v):
    d=np.tile(T[:3,1],(4,1)); sep=(v[IDS[::2]]-v[IDS[1::2]])@T[:3,1];d[::2]*=-np.where(sep>=0,1.,-1.)[:,None];d[1::2]=-d[::2];return v[IDS]-.22*d,d,np.full(4,.44)

def query(v,F,o,d,L):
    fi,b=ray(v,F,o,d); pts=(v[F[np.maximum(fi,0)]]*b[:,:,None]).sum(1); t=np.sum((pts-o)*d,1);ok=(fi>=0)&(t>=0)&(t<=L);return np.where(ok[:,None],pts,np.nan),ok,fi,b,t

def registration(a,b,rp):
    if a==b:return np.eye(4),'static',0,0.
    def image(path):return cv2.imread(str(path/'input.png'),cv2.IMREAD_GRAYSCALE)
    im0,im1=image(a),image(b);z0=np.load(a/'frame.npz')['depth'];z1=np.load(b/'frame.npz')['depth'];mid=projection(rp[IDS].mean(0)[None],K)[0]; span=np.clip(np.ptp(projection(rp[IDS],K)[:,0]),80,260);x,y=mid.astype(int);ms=np.zeros((H,W),np.uint8);ms[max(0,y+22):min(H,y+180),max(0,int(x-span*.48)):min(W,int(x+span*.48))]=255;ms[(z0<.80)|(z0>1.6)]=0;xy=cv2.goodFeaturesToTrack(im0,140,.006,6,mask=ms)
    if xy is None or len(xy)<8:return None,'few_visible_torso_features',0,None
    to,s,_=cv2.calcOpticalFlowPyrLK(im0,im1,xy,None);back,ss,_=cv2.calcOpticalFlowPyrLK(im1,im0,to,None);u=xy[:,0];w=to[:,0];ij=np.rint(w).astype(int);valid=(s.ravel()>0)&(ss.ravel()>0)&(np.linalg.norm(back[:,0]-u,axis=1)<1.25)&(ij[:,0]>=0)&(ij[:,0]<W)&(ij[:,1]>=0)&(ij[:,1]<H);u=u[valid];w=w[valid]
    def backproject(uv,z):
        x,y=np.rint(uv).astype(int).T;d=z[y,x];return np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T*d[:,None]
    A=backproject(u,z0);B=backproject(w,z1);keep=(np.linalg.norm(A-B,axis=1)<.12)&(B[:,2]>.8)&(B[:,2]<1.6);A,B=A[keep],B[keep];rng=np.random.default_rng(SEED);best=np.zeros(len(A),bool)
    if len(A)>=8:
        for _ in range(60):
            ix=rng.choice(len(A),3,replace=False)
            try:tt=fit_motion(A[ix],B[ix])
            except ValueError:continue
            good=np.linalg.norm(transform(tt,A)-B,axis=1)<.012
            if good.sum()>best.sum():best=good
    if best.sum()<8 or best.mean()<.55:return None,'insufficient_inliers',int(best.sum()),None
    tt=fit_motion(A[best],B[best]);res=float(np.median(np.linalg.norm(transform(tt,A[best])-B[best],axis=1))*1000);return tt,'estimated',int(best.sum()),res

def get_masks(F):
    with np.load(OUT/'topology/seated_check.npz') as z:v=z['vertices']
    if os.environ.get('TP_V3_FULL')=='1':
        with np.load(OUT/'pilot/M001/p00/o0/static/eval_only.npz') as z:v=z['v']
    return [(np.linalg.norm(v-v[IDS[k:k+2]].mean(0),axis=1)<.145,np.linalg.norm(v-v[IDS[k:k+2]].mean(0),axis=1)>.25) for k in [0,2]]

def evaluate(path,F,check=False):
    source=path.parent/'static'; prior0=np.load(source/'frame.npz')['prior'];base=np.load(path/'frame.npz'); prior=base['prior'];depth=base['depth'];o,d,L=rays(prior0);avec,va,_,_,_=query(prior0,F,o,d,L);pack(source/'commands.npz',origin=o,direction=d,max_travel=L,planned=avec,valid=va);g0=np.load(source/'eval_only.npz')['v'];ev=np.load(path/'eval_only.npz');gt=ev['v'];obs,hit,face,bary,travel=query(g0,F,o,d,L);est,why,nfit,res=registration(source,path,prior0); idx=np.arange(4); gtnear=np.linalg.norm(obs[:,None]-g0[IDS][None,:],axis=-1);masks=get_masks(F);model_samples=[];labels=[];rows=[]; audit=[]; reg=dict(reason=why,inliers=nfit,median_residual_mm=res,matrix=None if est is None else est.tolist());dump(path/'registration.json',reg);src_tag='/'.join(source.parts[-4:]); frame_tag='/'.join(path.parts[-4:]);rng=np.random.default_rng(int(digest(np.frombuffer(src_tag.encode(),np.uint8))[:8],16));err=rng.normal(size=(4,3))*.005
    if check:
        for k in range(4):
            h=first_hit(g0,F,o[k],d[k],L[k]);assert (h is not None)==hit[k];assert h is None or np.linalg.norm(h[0]-obs[k])<1e-6
    for k in idx:
        side=k//2; block=IDS[side*2:side*2+2];held=k%2^1;other=k^1;roi,far=masks[side];valid=bool(hit[k] and va[k]); at=f'{src_tag}:{k}';dist=gtnear[k,other];audit.append(dict(attempt=at,valid_command=bool(va[k]),hit=bool(hit[k]),travel_m=float(travel[k]) if hit[k] else float(L[k]),contact_to_planned_vertex_mm=1000*gtnear[k,k] if hit[k] else '',wrong_region=bool(hit[k] and gtnear[k,k]>.055),heldout_distance_mm=dist*1000 if hit[k] else '',contam20=bool(dist<.02),contam30=bool(dist<.03),contam50=bool(dist<.05)))
        for noise in [0,5]:
            obs0=obs[k]+(err[k] if noise else 0);other_motion=bool(ev['nonrigid']);oracle_point=(gt[F[face[k]]]*bary[k,:,None]).sum(0)+(err[k] if noise else 0) if valid and other_motion else transform(ev['oracle_rigid'],obs0) if valid else np.zeros(3);a0=np.eye(4);rt=(est if est is not None else a0); mapped=[('stale',obs0,True),('estimated',transform(rt,obs0) if valid else None,est is not None),('oracle',oracle_point,True)]; pc=prior[block];allpts={'RGBD':prior}; sq_methods={};
            for motion,y,ok in mapped:
                dv=np.zeros(3); enabled=valid and ok
                if enabled:
                    # Predicted first-hit triangle on the t0 prior is an observable surface association.
                    _,vh,fi,ba,_=query(prior0,F,o[k:k+1],d[k:k+1],L[k:k+1]); plan=(prior[F[fi[0]]]*ba[0,:,None]).sum(0);dv=y-plan
                else: plan=prior[IDS[k]]
                weights=np.exp(-np.sum((prior-plan)**2,axis=1)/(2*.11**2)); allpts['translation_'+motion]=prior+dv;allpts['RBF_'+motion]=prior+weights[:,None]*dv
                if motion=='estimated' or motion=='stale':
                    uv=np.zeros(2);vis=0
                    if enabled and y[2]>0:
                        pixel=projection(np.asarray(y)[None],K)[0];uv=base['affine']@np.r_[pixel,1.]/512; xx,yy=np.rint(pixel).astype(int);vis=int(0<=xx<W and 0<=yy<H and np.all((uv>=0)&(uv<1)) and depth[yy,xx]>0 and abs(depth[yy,xx]-y[2])<.03)
                    tok=np.r_[uv,vis,dv,dv[2],rt[:3,:3]@d[k] if motion=='estimated' else d[k],1.,np.full(3,(noise*.001)**2),float(enabled)].astype('f');sq_methods[motion]=tok
            model_samples.append(np.stack([sq_methods['estimated'],sq_methods['stale']]));labels.append((k,noise));
            for method,pred in allpts.items():
                # Euclidean errors are rigid-frame invariant; evaluate pair explicitly in robot base axes.
                gtbase=transform(np.linalg.inv(T),gt[block]);prbase=transform(np.linalg.inv(T),pred[block]);metrics=score(prbase,gtbase,held);e=pred-gt;align=e.mean(0);rows.append(dict(frame=frame_tag,attempt=at,side=side,input_member=k%2,noise_mm=noise,method=method,budget=int(method!='RGBD'),hit=int(hit[k]),usable=int(valid),reg_ok=int(est is not None),contam20=int(dist<.02),contam30=int(dist<.03),contam50=int(dist<.05),roi_pve_mm=1000*np.linalg.norm(e[roi],axis=-1).mean(),far_pve_mm=1000*np.linalg.norm(e[far],axis=-1).mean(),after_global_translation_alignment_mm=1000*np.linalg.norm((pred-gt-align)[block[held]]),**metrics))
                if os.environ.get('TP_V3_FULL')=='1':
                    ff=F[np.all(roi[F],axis=1)]; left=np.cross(pred[ff[:,1]]-pred[ff[:,0]],pred[ff[:,2]]-pred[ff[:,0]]);right=np.cross(gt[ff[:,1]]-gt[ff[:,0]],gt[ff[:,2]]-gt[ff[:,0]]);den=np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1);ok=den>1e-12;assert ok.any()
                    rows[-1].update({f'v{ix}_mm':float(np.linalg.norm(e[ix])*1000) for ix in IDS},local_detranslated_pve_mm=float(np.linalg.norm(e[roi]-e[roi].mean(0),axis=1).mean()*1000),roi_normal_deg=float(np.rad2deg(np.arccos(np.clip((left[ok]*right[ok]).sum(1)/den[ok],-1,1))).mean()),valid_command=int(va[k]),input_valid=int(valid and (method!='translation_estimated' and method!='RBF_estimated' or est is not None)))
    table(path/'attempts.csv',audit);pack(path/'tokens.npz',x=np.stack(model_samples),ordering=np.array(labels));table(path/'geometry.csv',rows);return rows

def run(mode):
    d=OUT/mode;F=np.load(d/'faces.npy');paths=sorted(p.parent for p in d.glob('M*/p*/o*/*/frame.json'));cnt=0
    for p in paths:
        if (p/'geometry.csv').exists():continue
        evaluate(p,F,check=(p.name=='static' and p.parent.name=='o0'));cnt+=1
    print(mode,'evaluated',cnt,'total scenes available',len(paths),flush=True)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'pilot')
