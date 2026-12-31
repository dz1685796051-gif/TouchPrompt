from base05 import *
from vision04 import bootstrap
import argparse

def masks(i,lv,s,gt,leg,bank):
    a=np.load(E4/f'M{i}'/f'{lv}_s{s}.npz');front=np.load(E4/f'M{i}'/f'V0_s{s}.npz')['observed_vertices'];v=a['observed_vertices'];keep=np.ones(len(gt),bool)
    for geom,rad in [('ray',.012),('capsule',.046)]:
        for e in bank[i,lv,geom][s]:
            if e[8] and e[9]:keep &= np.linalg.norm(gt-e[:3]-e[3:6]*e[7],axis=1)>rad
    return dict(all=np.arange(len(gt)),visible=v,hidden=np.setdiff1d(np.arange(len(gt)),v),external_hidden=np.setdiff1d(front,v),task=leg,uncontacted=leg[keep[leg]])

def kinfit(v,F,J,points,d,geom,lo,hi,decode):
    from touchprompt.geometry import nearest
    if not len(points):return v
    q=points+(.010*d if geom=='capsule' else 0.);coef=np.zeros(8);vv=v
    def cost(pos,par):
        idx,b=nearest(pos,F,q);t=F[idx];w=(pos[t]*b[...,None]).sum(1);off=w-q;mag=np.linalg.norm(off,axis=1);n=off/np.maximum(mag[:,None],1.e-12);err=mag-(.012 if geom=='capsule' else 0.);du=(J[t]*b[:,:,None,None]).sum(1);jac=np.einsum('ni,nij->nj',n,du);h=abs(err);obj=np.where(h<=.018,.5*h*h,.018*(h-.009)).sum()/.009**2+.5*np.sum((par/.25)**2);return obj,jac,err
    for _ in range(3):
        old,A,e=cost(vv,coef);w=np.minimum(1.,.018/np.maximum(abs(e),1.e-12))/.009**2;dp=-np.linalg.solve(A.T@(w[:,None]*A)+np.eye(8)/.25**2,A.T@(w*e)+coef/.25**2);dp/=max(1.,np.max(abs(dp))/.15)
        for alpha in [1.,.5,.25]:
            cc=np.clip(coef+alpha*dp,lo,hi);y=decode(cc)
            if cost(y,cc)[0]<old:vv,coef=y,cc;break
        else:break
    return vv

def run(first,last):
    torch=bootstrap();sys.path[:0]=[str(W/'touchprompt_v2_2'),str(S1/'scripts')];from train22 import Chain,Rig;from surface_prior import solve
    from touchprompt.upstream import build
    from touchprompt.bridge import cache_rgb,metric_inputs,conditioned,conditioned_metric
    from touchprompt.hardware import same_pixel_events
    from touchprompt.checkpoints import load_adapter
    T=lambda v:torch.as_tensor(np.ascontiguousarray(v),device='cuda',dtype=torch.float32);arr=lambda x:x.detach().cpu().numpy();os.environ['TOUCHPROMPT_WEIGHTS']=str(W/'TouchPrompt_OpenSource_Release/weights');est=build(W/'assets/local/sam3d_dinov3','cuda');rig=Rig();nets={};p2={name:load_adapter(name,device='cuda') for name in ['P2-Hybrid','P2-Hybrid-Metric']};lock=json.loads((S1/'local_evidence/ideal_lock.json').read_text());bank=make_eventbank()
    for name in ('K1','K2'):
        for seed in SEEDS:
            cp=W/f'touchprompt_v2_3/checkpoints/{name}long_{seed}.pt';assert sha(cp)==lock[cp.name];net=Chain(name).cuda().eval();net.load_state_dict(torch.load(cp,weights_only=True));nets[name+'long',seed]=net
    for i in range(first,last+1):
        dest=case(i);z=np.load(E4/f'M{i}'/'scene.npz');F,G,leg,K=(z[k] for k in ['faces','truth','leg_idx','K']);rs=[];aud=[]
        for lv in ['V1','V0']:
            for s in (0,1):
                g=G[s];aa=np.load(E4/f'M{i}'/f'{lv}_s{s}.npz');raw,shift,image=[aa[k] for k in ['raw','shift','image']];ih=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest();assert ih==str(aa['image_hash']);t0=time.perf_counter();c=cache_rgb(est,image,K,None);o=c['output'];q=metric_inputs(est.model,c,'P2-Hybrid')[0];assert q.shape==(1,1024);vec=arr(q);vh=hashlib.sha256(vec.tobytes()).hexdigest();aff=arr(c['batch']['affine_trans'].reshape(-1,2,3)[0]);p,shape,tr=[o[k] for k in ['mhr_model_params','shape','pred_cam_t']];v0=raw+shift;base_replay=arr(o['pred_vertices']+tr[:,None])[0];dif=np.max(abs(raw-base_replay));checks=[np.max(abs(aa[k]-arr(val)[0])) for k,val in [('pose',p),('shape',shape),('t0',tr)]];assert dif<.002 and max(checks)<.002;aud.append(dict(identity=i,level=lv,state=s,rgb_hash=ih,feature_hash=vh,replay_max_m=dif,max_pose_shape_t_residual=max(checks),extraction_ms=1000*(time.perf_counter()-t0)));mask=masks(i,lv,s,g,leg,bank);np.savez_compressed(dest/f'{lv}_s{s}_features_masks.npz',q=vec,affine=aff,**mask);art={};recon={};conditions=['correct','swapped','command_valid','hit_valid','no_contact'];idx=[50,51,52,59,60,61,53,62];lb,ub=arr(rig.limit[0]).T-arr(p)[0,idx];
                def decode(delta):
                    pp=p.clone();pp[0,idx]+=T(delta);return arr(rig(shape,pp,tr)[0])[0]+shift
                J=np.stack([(decode(a*.002)-decode(-a*.002))/.004 for a in np.eye(8)],axis=-1);assert np.max(abs(decode(np.zeros(8))-v0))<.002
                def score(method,seed,mesh,elapsed,reuse,geom,n,cond,valid,hits,status='ok',encoded=''):
                    row=dict(identity=f'M{i}',level=lv,state=s,geometry=geom,budget=n,condition=cond,method=method,seed=seed,valid=valid,hits=hits,encoded_ranges=encoded,status=status,compute_ms=elapsed,reused=int(reuse),rgb_hash=ih,q_hash=vh)
                    if mesh is not None:
                        er=np.linalg.norm(mesh-g,axis=1)*1000
                        for name,ids in mask.items():row[name+'_mm']=float(er[ids].mean()) if len(ids) else '';row[name+'_n']=len(ids)
                        if n==10 and cond in ('correct','swapped') and (not seed or seed==7201):
                            key=f'{geom}_{method}_{cond}';art[key]=er.astype('f');
                            if i==130:recon[key]=mesh.astype('f')
                    rs.append(row)
                for geom in ['ray','capsule']:
                    pair=bank[i,lv,geom];configs=[]
                    for n in budgets:
                        for cond in conditions+(['joint_correct','joint_swapped'] if n==10 else []):
                            x=variant(pair,s,n,{'joint_correct':'correct','joint_swapped':'swapped'}.get(cond,cond));
                            if cond.startswith('joint_'):x[np.min(pair[:,:,9],axis=0)==0,7:]=0
                            configs.append((n,cond,x))
                    xs=np.stack([r[2] for r in configs]);nat=xs.copy();nat[:,:,:3]-=shift;nat[xs[:,:,6]==0]=0
                    for (method,seed),net in nets.items():
                        for j0 in range(0,len(configs),4):
                            u=nat[j0:j0+4];N=len(u);torch.cuda.synchronize();ts=time.perf_counter();pp=net(q.expand(N,-1),T(u),torch.zeros(N,device='cuda',dtype=torch.long),p.expand(N,-1),rig)[0];yy=arr(rig(shape.expand(N,-1),pp,tr.expand(N,-1))[0])+shift;torch.cuda.synchronize();ms=(time.perf_counter()-ts)*1000/N
                            for k,mesh in enumerate(yy):
                                n,cond,x=configs[j0+k];v,h=x[:,9].sum(),x[:,8].sum()
                                if not v:assert np.max(abs(mesh-v0))<.002
                                score(method,seed,mesh,ms,False,geom,n,cond,int(v),int(h))
                    memo={}
                    for n,cond,x in configs:
                        v,h=int(x[:,9].sum()),int(x[:,8].sum());keep=x[:,8]*x[:,9]>.5;ds=x[keep,3:6];points=x[keep,:3]+ds*x[keep,7:8];score('SAM_G1','',v0,'',True,geom,n,cond,v,h,'fixed_visual_prior');
                        for method in ['P2-Hybrid','P2-Hybrid-Metric','SurfaceMAP','KinematicMAP']:
                            missing=(geom=='capsule' and method!='KinematicMAP' and n and cond!='no_contact') or (cond in ('hit_valid','command_valid') and n)
                            if missing:score(method,'',None,'',False,geom,n,cond,v,h,'incompatible_no_surface_point' if geom=='capsule' and method!='KinematicMAP' else 'no_range_ablation_not_supported');continue
                            key=(method,points.tobytes(),ds.tobytes());reuse=key in memo
                            if not reuse:
                                torch.cuda.synchronize();ts=time.perf_counter();encoded=len(points)
                                if method in p2:
                                    feat,_,kept=same_pixel_events(raw,F,K,aff,(512,512),points-shift,np.full(h,.9),np.full((h,3),.000018));encoded=int(kept.sum());fn=conditioned_metric if method.endswith('-Metric') else conditioned;oo,_=fn(est.model,c,p2[method],T(feat[None]));mesh=arr(oo['pred_vertices']+oo['pred_cam_t'][:,None])[0]+shift
                                elif method=='SurfaceMAP':mesh=solve(v0,F,points)[0]
                                else:mesh=kinfit(v0,F,J,points,ds,geom,lb,ub,decode)
                                torch.cuda.synchronize();ms=(time.perf_counter()-ts)*1000;memo[key]=(mesh,ms,encoded)
                            mesh,ms,encoded=memo[key];score(method,'',mesh,'' if reuse else ms,reuse,geom,n,cond,v,h,'ok' if encoded else 'no_hit_or_bridge_empty',encoded)
                np.savez_compressed(dest/f'{lv}_s{s}_vertex_errors.npz',**art);
                if recon:np.savez_compressed(dest/f'{lv}_s{s}_recon.npz',**recon)
                del c,o;print(i,lv,s,'OK',flush=True)
        write(dest/'ideal.csv',rs);write(dest/'feature_replay.csv',aud)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--first',type=int,default=130);ap.add_argument('--last',type=int,default=149);args=ap.parse_args();run(args.first,args.last)
