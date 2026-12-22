from common22 import *
from multiprocessing import get_context

def init():
    global rig,p0,limits,names
    rig=Rig('cpu');native();limits=A(rig.limit);names=list(rig.m.get_parameter_names());
    with np.load(BASE) as z:p0=z['pose']

def conventions():
    spec=[['upleg','knee'],['uparm','elbow']];out=[]
    for f,(limb,hinge) in enumerate(spec):
        ordered=[f'{s}_{limb}_{key}' for s in ['r','l'] for key in ['twist','ry','rz']]+[f'{s}_{hinge}_bend' for s in ['r','l']];assert [names[k] for k in IDX[f]]==ordered
        for pose in (p0,np.zeros_like(p0)):
            pert=np.tile(pose,(17,1));
            for n,ix in enumerate(IDX[f]):pert[1+2*n,ix]+=.01;pert[2+2*n,ix]-=.01
            with torch.no_grad():_,j,q=rig(torch.zeros(17,45),torch.tensor(pert),torch.zeros(17,3));j=A(j);R=np.diag([1,-1,-1])@Rotation.from_quat(A(q).reshape(-1,4)).as_matrix().reshape(17,-1,3,3)
            for side in (0,1):
                par=PAR[f][side];mid=MID[f][side];end=END[f][side];long=j[0,mid]-j[0,par];long/=np.linalg.norm(long);horizontal=j[0,18]-j[0,2];horizontal/=np.linalg.norm(horizontal);flex=horizontal-long*(long@horizontal);flex/=np.linalg.norm(flex);abd=np.cross(long,flex);basis=np.stack([long,flex,abd]);axes=[]
                for n in [side*3,side*3+1,side*3+2,6+side]:
                    joint=par if n<6 else mid;plus,minus=1+2*n,2+2*n;axis=Rotation.from_matrix(R[plus,joint]@R[minus,joint].T).as_rotvec()/.02;other=END[f][1-side];assert np.linalg.norm(j[plus,other]-j[minus,other])<1e-5 and np.linalg.norm(axis)>.03;proj=basis@axis;out.append(dict(family=FAM[f],side=['right','left'][side],posture='generator' if pose is p0 else 'neutral',name=ordered[n],index=IDX[f][n],asset_min=limits[f,n,0],asset_max=limits[f,n,1],axis_long=proj[0],axis_projected_lateral=proj[1],axis_cross=proj[2],angular_gain=np.linalg.norm(axis)));axes.append(axis)
                assert np.linalg.matrix_rank(axes[:3],tol=.005)==3
    put(RES/'fk_conventions.csv',out)

def make(i):
    z=load(i,'data',True);r=load(i,'rgb');rng=np.random.default_rng(220901+i);s=z['shape'];face=z['F'];R=z['rot'];cam=z['cam'];edge=int(z['edge']);seen=z['seen'];rgb=z['rgb'];assert str(r['rgb_hash'])==hashlib.sha256(rgb.tobytes()).hexdigest()
    def decode(p):
        with torch.no_grad():v,j,q=rig(torch.tensor(s[None]),torch.tensor(p[None]),torch.zeros(1,3));v=A(v)[0]@R.T+cam;j=A(j)[0]@R.T+cam;Q=R@np.diag([1,-1,-1])@Rotation.from_quat(A(q)[0]).as_matrix();return v,j,Q
    b,_,_=decode(p0);ref,ids,depth=render(b,face,K);ref[edge:]=[80,92,104];assert np.array_equal(rgb,ref);pack=dict(seen=seen,F=face);audit=[]
    for k in range(8):
        f=k//4;protocol=k%4//2;typ=(i+k)%3;ix=IDX[f];lo,hi=limits[f].T;center=p0[ix].copy();radius=np.array([.36,.28,.38]*2);L=np.maximum(center[:6]-radius,lo[:6]+.025);H=np.minimum(center[:6]+radius,hi[:6]-.025);assert np.all(H>L)
        for attempt in range(60):
            up=rng.uniform(L,H,(2,6));up[1]=up[1] if protocol else up[0];end=rng.uniform(.15,1.65,(2,2));
            if typ==0:end[1]=np.clip(end[0]+rng.choice([-1,1],size=2)*rng.uniform(.065,.18,2),.04,1.92)
            elif typ==1:end[0]=rng.uniform(.15,.8,2);end[1]=end[0]+rng.uniform(.3,.9,2)
            aa=np.c_[up,end].astype('f');assert np.all((aa>lo)&(aa<hi));v=[];j=[];o=[];leaks=[]
            for a in aa:
                p=p0.copy();p[ix]=a;vv,jj,Q=decode(p);im,ids2,dep=render(vv,face,K);im[edge:]=[80,92,104];leaks.append([np.any(im!=rgb,axis=-1).sum(),(ids2[:edge]!=ids[:edge]).sum(),abs(dep[:edge]-depth[:edge]).max(),np.linalg.norm(vv[seen]-b[seen],axis=1).max()]);v.append(vv.astype('f'));j.append(jj.astype('f'));o.append(Q[PAR[f]].astype('f'))
            lk=np.max(leaks,0);h=np.flatnonzero(np.linalg.norm(v[1]-v[0],axis=1)>.02);ok=(lk[0]==lk[1]==0 and lk[2]<1e-6 and lk[3]<1e-5 and len(h)>=256 and not np.intersect1d(h,seen).size)
            if ok:break
        else:raise ValueError(('failed screening',i,k,lk,len(h)))
        # Commands from the old geometry-independent random/distributed workcell sampler; no oracle column or target intersections used when selecting commands.
        cmd=z[f'p{k}_obs'][0,:2,:,:,:7].copy();origin=cmd[...,:3];direct=cmd[...,3:6];shape=cmd.shape[:-1];noise=rng.normal(0,.003,shape);invalid=rng.random(shape)<.02;obs=[]
        for vv in v:
            hits,w=ray(vv,face,origin.reshape(-1,3),direct.reshape(-1,3));dist=np.full(len(hits),2.8);q=hits>=0;dist[q]=(vv[face[hits[q]],2]*w[q]).sum(1)-origin.reshape(-1,3)[q,2];q=q&(dist>=0)&(dist<2.8);hit=q.reshape(shape)&~invalid;travel=np.where(hit,np.clip(dist.reshape(shape)+noise,0,2.8),2.8);travel[invalid]=0;obs.append(np.concatenate([cmd,travel[...,None],hit[...,None],(~invalid)[...,None]],-1).astype('f'))
        x=np.stack(obs);assert np.array_equal(x[0,...,:7],x[1,...,:7]) and np.array_equal(x[0,...,9],x[1,...,9]);prefix=f'p{k}_';pack.update({prefix+a:b for a,b in dict(obs=x,v=v,j=j,ori=o,angle=aa,hidden=h).items()});audit.append(dict(identity=i,split='train' if i in TRAIN else 'validation',family=FAM[f],protocol=['A1','A2'][protocol],pair=k,pattern=['small_distal','bilateral','asymmetric_continuous'][typ],retained=1,rejected_before=attempt,rgb_mismatch=int(lk[0]),face_mismatch=int(lk[1]),depth_max_m=lk[2],seen_max_m=lk[3],fixed_crop_camera=True,same_commands=True,upstream_delta_rad=np.linalg.norm(up[0]-up[1]),distal_delta_rad=np.linalg.norm(end[0]-end[1]),hidden_vertices=len(h),attempts=x[...,9].size,valid_hits=int(x[...,8].sum()),valid_misses=int((x[...,9]-x[...,8]).sum()),invalid=int((1-x[...,9]).sum())))
    target=DATA/f'M{i:03}_data.npz';np.savez(target,**pack);return audit
if __name__=='__main__':
    init();conventions();audit=[]
    with get_context('fork').Pool(5) as pool:
        for rs in pool.imap(make,GROUPS):audit+=rs
    put(RES/'dataset_v22_statistics.csv',audit);assert len(audit)==960;dump(RES/'dataset_gate.json',dict(retained=len(audit),rgb_features_reused=120,base='f6d4fca59b0e',rejected=sum(r['rejected_before'] for r in audit)));print('dataset ready',len(audit),flush=True)
