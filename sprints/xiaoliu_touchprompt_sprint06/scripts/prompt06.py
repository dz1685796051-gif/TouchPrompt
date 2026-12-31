"""Frozen-weight V1 contribution decomposition and local-prompt controls.

GT is used only in score(), after a method has produced a mesh. Every selection,
rejection and optimisation criterion uses stored RGB, visible depth, command,
valid/hit/reliability flags, range interval or known probe geometry.
"""
from base06 import *
from vision04 import bootstrap
import argparse,time
torch=bootstrap();os.environ['TOUCHPROMPT_WEIGHTS']=str(W/'TouchPrompt_OpenSource_Release/weights')
from touchprompt.upstream import build
from touchprompt.bridge import cache_rgb,metric_inputs,conditioned,conditioned_metric
from touchprompt.checkpoints import load_adapter
from touchprompt.hardware import same_pixel_events
from touchprompt.geometry import raster,nearest
from train22 import Rig
T=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32);A=lambda x:x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x);RAD=.012;HALF=.010;SIG=.009;DELTA=.018;TRUST=.15

def visible(v,F,depth,edge):
    z,_=raster(v,F);b=depth[:edge];a=z[:edge];u=(a>0)|(b>0);m=(a>0)&(b>0);return np.sum(m)/max(1,np.sum(u)),(np.abs(a[m]-b[m]).mean() if m.any() else np.inf)

def huber(e):
    h=np.abs(e);return np.where(h<=DELTA,.5*h*h,DELTA*(h-.5*DELTA)).sum()

def orientation_proxy_deg(a,b):
    x=a-a.mean(0);y=b-b.mean(0);u,_,vt=np.linalg.svd(x.T@y);r=u@vt;return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))

def map_fit(J,v0,F,points,miss,visible_fn,prior=None,seeds=3,steps=3,prior_scale=.09):
    """Linearised 8 leg pose + 3 translation DOF; fixed 3 starts and 3 trust steps."""
    n=J.shape[2];P=np.zeros((3,n));P[1,8]=.035;P[2,8]=-.035
    if prior is not None:P[:,:8]=np.clip(prior,-TRUST,TRUST)+P[:,:8]*.25
    reg=np.ones(n)/prior_scale**2;reg[8:]=1/.035**2
    def offset(u):return np.r_[u[:8]-prior,u[8:]] if prior is not None else u
    def geom(u):
        mesh=v0+J@u;ids,b=nearest(mesh,F,points);w=(mesh[F[ids]]*b[...,None]).sum(1);e=w-points;d=np.linalg.norm(e,axis=1);nv=e/np.maximum(d[:,None],1e-12);B=np.einsum('ni,nij->nj',nv,(J[F[ids]]*b[:,:,None,None]).sum(1));B[:,8:]=nv;res=d;Jb=B.copy();obj=huber(d)/SIG**2
        if len(miss):
            idm,bm=nearest(mesh,F,miss);q=(mesh[F[idm]]*bm[...,None]).sum(1);gap=np.linalg.norm(q-miss,axis=1);n2=(q-miss)/np.maximum(gap[:,None],1e-12);hinge=np.maximum(0.,RAD+.002-gap);Bf=np.einsum('ni,nij->nj',n2,(J[F[idm]]*bm[:,:,None,None]).sum(1));Bf[:,8:]=n2;res=np.r_[res,hinge];Jb=np.r_[Jb,-Bf];obj+=(hinge**2).sum()/(.012**2)
        obj+=.5*np.sum(reg*offset(u)**2)
        return dict(mesh=mesh,obj=obj,res=res,Jb=Jb,w=w,d=d)
    best=None
    for start in P[:seeds]:
        u=start.copy();st=geom(u)
        for _ in range(steps):
            wt=np.minimum(1.,DELTA/np.maximum(np.abs(st['res'][:len(points)]),1e-12))/SIG**2;wt=np.r_[wt,np.full(len(st['res'])-len(points),1/.012**2)]
            H=st['Jb'].T@(wt[:,None]*st['Jb'])+np.diag(reg);g=st['Jb'].T@(wt*st['res'])+reg*offset(u);du=-np.linalg.solve(H,g);du/=max(1.,np.max(np.abs(du))/.15)
            for alpha in (1.,.5,.25):
                trial=u+alpha*du;ts=geom(trial)
                if ts['obj']<st['obj']:break
            else:break
            if np.allclose(u,trial,atol=1e-8):break
            u,st=trial,ts
        cost=np.linalg.norm(st['w']-points,axis=1).mean() if len(points) else 0.;iou,mae=visible_fn(st['mesh'])
        if best is None or cost<best[0]:best=(cost,st['mesh'],u.copy(),iou,mae)
    return best

def rigid(v0,F,points,visible_fn,steps=8):
    dt=np.zeros(3);lam=1/.035**2
    for _ in range(steps):
        ids,b=nearest(v0+dt,F,points);w=((v0+dt)[F[ids]]*b[...,None]).sum(1);e=w-points;d=np.linalg.norm(e,axis=1);wt=np.minimum(1.,DELTA/np.maximum(d,1e-12))/SIG**2;step=np.linalg.solve(np.eye(3)*(wt.sum()+lam),-np.sum(wt[:,None]*e,axis=0)-lam*dt);step/=max(1.,np.max(np.abs(step))/.05);dt+=step
    mesh=v0+dt;iou,mae=visible_fn(mesh);return mesh,dt,iou,mae

def config_events(bank,i,s,n,condition):
    pair=bank[i,'V1','ray'];x=pair[s].copy()
    if condition=='swapped':x[:,7:]=pair[1-s,:,7:]
    if condition=='no_contact':x[:]=0
    elif condition=='invalid':x[:,9]=0
    x[n:]=0;keep=x[:,8]*x[:,9]>.5;d=x[keep,3:6];points=x[keep,:3]+d*x[keep,7:8];miss=[]
    for c in x:
        if c[9]>.5 and c[8]<.5:miss.extend(c[:3]+c[3:6]*c[6]*t for t in (.25,.55,.85))
    miss=np.array(miss).reshape(-1,3);conf=np.full(len(points),.05 if condition=='low_reliability' else .9);var=np.full((len(points),3),.0018 if condition=='low_reliability' else .000018);reliable=int(condition not in ('no_contact','invalid','low_reliability') and len(points)>0);return x,points,d,miss,conf,var,reliable

def score(mesh,gt,masks):
    er=np.linalg.norm(mesh-gt,axis=1)*1000;return {k+'_mm':float(er[m].mean()) if len(m) else np.nan for k,m in masks.items()}

def main(first,last):
    est=build(W/'assets/local/sam3d_dinov3','cuda');rig=Rig();p2=load_adapter('P2-Hybrid',device='cuda');metric=load_adapter('P2-Hybrid-Metric',device='cuda');bank=native_eventbank();rows=[];increments={};start=time.perf_counter()
    for i in range(first,last+1):
        ident=f'M{i}';z=np.load(E4/ident/'scene.npz');F,G,K=z['faces'],z['truth'],z['K']
        for s in (0,1):
            aa=np.load(E4/ident/f'V1_s{s}.npz');fm=np.load(E5/ident/f'V1_s{s}_features_masks.npz');masks={k:fm[k] for k in REG};raw,shift,image,depth=[aa[k] for k in ['raw','shift','image','visible_depth']];edge=int(z['edges'][1]);pose,shape,t0=[aa[k] for k in ['pose','shape','t0']];NP=len(pose);base=raw+shift;gt=G[s];assert hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()==str(aa['image_hash'])
            c=cache_rgb(est,image,K,None);o=c['output'];q,pose_raw=metric_inputs(est.model,c,'P2-Hybrid');assert np.max(abs(A(pose)-A(o['mhr_model_params'][0])))<.002;aff=A(c['batch']['affine_trans'].reshape(-1,2,3)[0]);iou0,mae0=visible(base,F,depth,edge);vis=lambda m:visible(m,F,depth,edge);ok=lambda m,ii,dd:np.isfinite(ii) and ii>=iou0-.01 and dd<=mae0+.002
            def decode(par):
                pp=T(pose)[None].clone();pp[0,IDX]+=T(par);v,j,qq=rig(T(shape)[None],pp,T(t0)[None]);return A(v[0]),A(j[0])
            vbase,jbase=decode(np.zeros(8));Jv=np.stack([(decode(np.eye(8)[k]*.002)[0]-decode(-np.eye(8)[k]*.002)[0])/.004 for k in range(8)],axis=-1);Jj=np.stack([(decode(np.eye(8)[k]*.002)[1]-decode(-np.eye(8)[k]*.002)[1])/.004 for k in range(8)],axis=-1);N=len(vbase);J=np.concatenate([Jv,np.tile(np.eye(3)[None],(N,1,1))],axis=2);Jj=np.concatenate([Jj,np.tile(np.eye(3)[None],(len(jbase),1,1))],axis=2);Jv=vbase+shift;jbase+=shift
            configs=[(n,'correct') for n in BUDGETS]+[(10,c) for c in ('swapped','no_contact','invalid','low_reliability')]
            for n,condition in configs:
                x,points,d,miss,conf,var,reliable=config_events(bank,i,s,n,condition);e,_,_=same_pixel_events(raw,F,K,aff,(512,512),points-shift,conf,var);e15=T(e[None]);valid=bool((e15[...,-1]>.5).any())
                torch.cuda.synchronize();ts=time.perf_counter();mo,dmetric=conditioned_metric(est.model,c,metric,e15);p2hy,dhy=conditioned(est.model,c,p2,e15);torch.cuda.synchronize();p2ms=(time.perf_counter()-ts)*1000/2
                delta=A(dmetric)[0];dhy=A(dhy);learned_camera=dhy[-3:] if dhy.size>=3 else np.zeros(3);p2v=A(mo['pred_vertices']+mo['pred_cam_t'][:,None]-dmetric[:,None])[0];p2pose=A(mo['mhr_model_params'])[0];pose_delta=p2pose-A(pose);p2hy_pose=A(p2hy['mhr_model_params'])[0]-A(pose);p2hy_vertices=A(p2hy['pred_vertices'])[0]+A(o['pred_cam_t'])[0]
                cam_residual=float(np.linalg.norm(A(p2hy['pred_cam_t'])[0]-learned_camera-A(o['pred_cam_t'])[0])*1000)
                meshes={'A0':base,'A1':p2hy_vertices+shift,'A2':base+delta,'A3':p2v+delta+shift,'L0':p2v+delta+shift};params={}
                ts=time.perf_counter();pp=T(pose)[None].clone();leg=np.zeros(NP);leg[IDX]=pose_delta[IDX];pp[0,IDX]+=T(pose_delta[IDX]);meshes['L1']=A(rig(T(shape)[None],pp,T(t0)[None])[0])[0]+shift;params['L1']=(leg,delta*0,np.r_[pose_delta[IDX],np.zeros(3)]);t1=(time.perf_counter()-ts)*1000
                cands=[]
                for alpha in (0.,.5,1.):
                    pq=T(pose)[None].clone();pq[0]+=T(alpha*pose_delta);vc=A(rig(T(shape)[None],pq,T(t0)[None])[0])[0]+shift
                    for beta in (0.,1.):cands.append((alpha*pose_delta,beta*delta,vc+beta*delta))
                def contact_cost(m):
                    if not len(points):return 0.
                    ids,b=nearest(m,F,points);w=(m[F[ids]]*b[...,None]).sum(1);return float(np.linalg.norm(w-points,axis=1).mean())
                ts=time.perf_counter();accepted=[(contact_cost(m),m,pinc,dt) for pinc,dt,m in cands if ok(m,*vis(m))];L2pinc,L2dt=(accepted[np.argmin([a[0] for a in accepted])][2:] if accepted else (np.zeros(NP),np.zeros(3)));meshes['L2']=base if not accepted else accepted[np.argmin([a[0] for a in accepted])][1];t2=(time.perf_counter()-ts)*1000;meshes['L4']=meshes['L2'] if reliable and accepted and ok(meshes['L2'],*vis(meshes['L2'])) else base;params['L2']=(L2pinc,L2dt,np.r_[L2pinc[IDX],L2dt]);params['L4']=params['L2'] if int(np.allclose(meshes['L4'],meshes['L2'])) else (np.zeros(NP),np.zeros(3),np.zeros(11))
                torch.cuda.synchronize();ts=time.perf_counter();rigid_mesh,dt,iou,mae=rigid(base,F,points,vis);t4=(time.perf_counter()-ts)*1000;meshes['A4']=rigid_mesh if ok(rigid_mesh,iou,mae) else base;params['A4']=(np.zeros(NP),dt if int(np.allclose(meshes['A4'],rigid_mesh)) else np.zeros(3),np.r_[np.zeros(8),dt])
                torch.cuda.synchronize();ts=time.perf_counter();a6=map_fit(J,Jv,F,points,miss,vis);t6=(time.perf_counter()-ts)*1000;a6_ok=bool(a6 and ok(a6[1],a6[3],a6[4]));u6c=a6[2] if a6 else np.zeros(11);u6=u6c if a6_ok else np.zeros(11);meshes['A6']=a6[1] if a6_ok else base;params['A6']=(np.zeros(NP),u6[8:],u6)
                torch.cuda.synchronize();ts=time.perf_counter();l3=map_fit(J,Jv,F,points,miss,vis,prior=pose_delta[IDX]);t3=(time.perf_counter()-ts)*1000;l3_ok=bool(l3 and ok(l3[1],l3[3],l3[4]));u3c=l3[2] if l3 else np.zeros(11);u3=u3c if l3_ok else np.zeros(11);meshes['L3']=l3[1] if l3_ok else base;params['L3']=(np.zeros(NP),u3[8:],u3)
                params.update({'A0':(np.zeros(NP),np.zeros(3),np.zeros(11)),'A1':(p2hy_pose,np.zeros(3),np.r_[p2hy_pose[IDX],np.zeros(3)]),'A2':(np.zeros(NP),delta,np.r_[np.zeros(8),delta]),'A3':(pose_delta,delta,np.r_[pose_delta[IDX],delta]),'L0':(pose_delta,delta,np.r_[pose_delta[IDX],delta])})
                timings={'A4':t4,'A6':t6,'L3':t3,'L1':p2ms+t1,'L2':p2ms+t2,'L4':p2ms+t2}
                cand={'A6':u6c[8:],'L3':u3c[8:],'A4':dt,'L2':L2dt,'L4':L2dt}
                pre={'A4':(iou,mae),'A6':(a6[3],a6[4]) if a6 else (np.nan,np.nan),'L3':(l3[3],l3[4]) if l3 else (np.nan,np.nan),'L2':vis(meshes['L2']),'L4':vis(meshes['L2'])}
                for method,mesh in meshes.items():
                    pinc,trans,u=params[method];ii,dd=vis(mesh);status='ok';reason='';pi,pd=pre.get(method,(ii,dd))
                    if method in ('L2','L4','A4','A6','L3') and np.allclose(mesh,base):status='rejected_to_G1';reason='screened_baseline_selected' if method=='L2' else 'deployment_observable_filter'
                    joint=float(np.linalg.norm(Jj@u,axis=1).mean()*1000);row=dict(identity=ident,state=s,budget=n,condition=condition,method=method,status=status,rejection_reason=reason,valid_events=int(valid),hit_points=len(points),reliable=reliable,compute_ms=timings.get(method,p2ms),visible_iou=ii,visible_depth_mae_mm=dd*1000,pre_filter_visible_iou=pi,pre_filter_visible_depth_mae_mm=pd*1000,contact_residual_mm=contact_cost(mesh)*1000,translation_increment_mm=np.linalg.norm(trans)*1000,candidate_translation_increment_mm=float(np.linalg.norm(cand.get(method,trans))*1000),learned_camera_delta_mm=float(np.linalg.norm(learned_camera)*1000),camera_replay_residual_mm=cam_residual,pose_param_delta_norm=float(np.linalg.norm(pinc)),shape_delta_norm=0.,global_orientation_proxy_deg=orientation_proxy_deg(mesh,base),joint_change_linearized_mm=joint,**score(mesh,gt,masks));rows.append(row)
                    if ident=='M130' and s==0 and n==10 and condition=='correct':increments[method+'_camera']=trans;increments[method+'_pose']=pinc.astype('f');increments[method+'_shape']=np.zeros(1);increments[method+'_mesh']=mesh.astype('f');increments[method+'_joints']=(jbase+Jj@u).astype('f');increments[method+'_orientation_proxy_deg']=np.array(row['global_orientation_proxy_deg'])
                    if method=='A1' and ident=='M130' and s==0 and n==10 and condition=='correct':increments['P2Hybrid_learned_camera']=learned_camera.astype('f');increments['P2Hybrid_vs_poseonly_pose']=pose_delta.astype('f');increments['A1_pose']=p2hy_pose.astype('f')
            del c,o
        print(ident,'done',flush=True)
    write(O/'local_prompt_results.csv',rows)
    np.savez_compressed(L/'parameter_increments.npz',**increments)
    write(O/'figure_assets'/'runtime_summary.csv',[dict(total_rows=len(rows),wall_seconds=time.perf_counter()-start,images=2*(last-first+1),budgets='0/1/3/5/10',conditions='correct,swapped,no_contact,invalid,low_reliability')])
    print('rows',len(rows),'wall',time.perf_counter()-start)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--first',type=int,default=130);a.add_argument('--last',type=int,default=149);p=a.parse_args();main(p.first,p.last)
