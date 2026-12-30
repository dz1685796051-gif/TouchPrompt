"""Offline MuJoCo FK, multistart oriented IK and paired finite-capsule probes. No hardware I/O."""
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from metric import dump,tx

def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
class Robot:
    def __init__(self,mjcf):
        self.m=m=mj.MjModel.from_xml_path(str(mjcf));self.d=d=mj.MjData(m);self.home=m.qpos0.copy();self.g=g=m.geom('col_LINK_F0_R2').id;self.b=m.geom_bodyid[g];self.rad,self.half=m.geom_size[g,:2];js=[m.joint('J_'+p).id for p in ('SHOULDER_R0','SHOULDER_R1','SHOULDER_R2','ELBOW_R0','ELBOW_R1','WRIST_R0','WRIST_R1')];self.a=m.jnt_qposadr[js];self.da=m.jnt_dofadr[js];self.lim=m.jnt_range[js];self.set(self.home[self.a]);self.static={tuple(sorted((c.geom1,c.geom2))):float(c.dist) for c in d.contact[:d.ncon] if c.dist<=0};self.other=np.array([i for i in range(m.ngeom) if i!=g and (m.geom_contype[i] or m.geom_conaffinity[i])]);self.jp=np.empty((3,m.nv));self.jr=self.jp.copy()
    def set(self,q):self.d.qpos[:]=self.home;self.d.qpos[self.a]=q;mj.mj_forward(self.m,self.d)
    def pos(self):return self.d.geom_xpos[self.g].copy()
    def axis(self):return self.d.geom_xmat[self.g].reshape(3,3)[:,2].copy()
    def collision(self):return any(c.dist<min(-.0005,self.static.get(tuple(sorted((c.geom1,c.geom2))),0)-.0005) for c in self.d.contact[:self.d.ncon])
    def ik(self,goal,axis,q0,n=50):
        q=q0.copy();err=ang=np.inf
        for _ in range(n):
            self.set(q);p=self.pos();v=self.axis();e=goal-p;err=np.linalg.norm(e);ang=np.degrees(np.arccos(np.clip(v@axis,-1,1)))
            if err<.003 and ang<25:return q,err,ang
            mj.mj_jac(self.m,self.d,self.jp,self.jr,p,self.b);ja=np.cross(self.jr[:,self.da].T,v).T;A=np.vstack((self.jp[:,self.da],.13*ja));b=np.r_[e,.13*(axis-v)];step=A.T@np.linalg.solve(A@A.T+np.eye(6)*.009**2,b);q=np.clip(q+step/max(1,np.max(abs(step))/.16),*self.lim.T)
        return None,err,ang
class Skin:
    def __init__(self,src,V,F):
        sys.path.insert(0,str(src));from touchprompt.geometry import native,ar,P,ray
        self.lib=native();self.P=P;self.ar=ar;self.V=ar(V);self.F=ar(F,np.int32);self.tree=self.lib.make_tree(P(self.V),len(V),P(self.F),len(F));self.ray=ray;assert self.tree
    def nearest(self,x):
        x=self.ar(x);inds=np.empty((len(x),1),'i');b=np.empty((len(x),1,3));self.lib.nearest(self.tree,self.P(x),len(x),1,self.P(inds),self.P(b));near=(self.V[self.F[inds[:,0]]]*b[:,0,:,None]).sum(1);return np.linalg.norm(x-near,axis=1),near
    def ideal(self,o,d,L):
        k,b=self.ray(self.V,self.F,o[None],d[None]);dist=float(((self.V[self.F[k[0]]]*b[0,:,None]).sum(0)-o)@d) if k[0]>=0 else np.inf;return bool(0<=dist<=L),min(max(dist,0),L)
    def close(self):self.lib.drop_tree(self.tree)

def sample(r,N,seed):
    rng=np.random.default_rng(seed);Q=rng.uniform(r.lim[:,0],r.lim[:,1],(N,7));Q[0]=r.home[r.a];pos=[];axis=[];free=[]
    for q in Q:r.set(q);pos.append(r.pos());axis.append(r.axis());free.append(not r.collision())
    return Q,np.array(pos),np.array(axis),np.array(free)

def pool(j,mesh):
    # Candidate centres are located on the visual mesh only; direction is the commanded approach vector.
    kdt=cKDTree(mesh);arr=[]
    for t in (.0,.22,.44,.66,.88):
        for knee,foot in ((19,20),(3,4)):
            p=(1-t)*j[knee]+t*j[foot];_,ix=kdt.query(p,k=200);v=mesh[ix];aim=v[np.argmin(v[:,2])];
            for dr in ([0,0,1],[.5,0,1],[-.5,0,1],[0,.4,1],[0,-.4,1]):
                dire=unit(np.array(dr));arr.append(np.r_[aim-.07*dire,dire,.145])
    return np.asarray(arr)

def main(w,o,robot):
    prot=json.loads((o/'frozen_protocol.json').read_text());sel=json.loads((o/'local_evidence/metric_gate.json').read_text())['selected'];root=o/'local_evidence';r=Robot(robot);Q,pos,axis,free=sample(r,prot['workspace_states'],prot['robot_seed']);ind=np.where(free)[0];tree=cKDTree(pos[ind]);h=r.home[r.a];r.set(h);homep=r.pos();baseR=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float);prior={};anchors=[]
    for i in prot['robot_ids']:
        with np.load(root/f'M{i:03}/metric.npz') as z:
            H=z[sel+'_matrix'];j=tx(H,z['jraw']);v=z[sel+'_mesh'];prior[i]=(j,v);anchors.append(j[[19,3]].mean(0))
    # Choose nominal forward workspace region solely from home FK and FK samples.
    _,idx=tree.query(homep+[.10,0,.06],k=min(96,len(ind)));anchor=pos[ind[idx]].mean(0);T=np.eye(4);T[:3,:3]=baseR;T[:3,3]=anchor-baseR@np.median(anchors,axis=0);Ti=np.linalg.inv(T);vox=np.floor(pos/.04).astype(int);az=np.arctan2(axis[:,1],axis[:,0]);direction_bin=(np.floor((az+np.pi)/(np.pi/4)).astype(int)%8)+8*np.clip(((axis[:,2]+1)*2).astype(int),0,3);u,c=np.unique(np.c_[vox[free],direction_bin[free]],axis=0,return_counts=True);np.savez_compressed(root/'workspace.npz',q_arm=Q,p_base=pos,axis_base=axis,collision_free=free,voxel_dir=u,counts=c,limits=r.lim,home=r.home,arm_qposadr=r.a,T_base_from_optical=T,probe_size=[r.rad,r.half]);ws=[dict(scope='FK_scan',identity='',count=len(Q),self_clear=int(free.sum()),self_collision=int((~free).sum()),voxel_m=.04,occupied_xyz_voxels=len(np.unique(vox[free],axis=0)),occupied_position_direction_bins=len(u),sampled_directions=len(np.unique(direction_bin[free])),position_min_m=json.dumps(pos[free].min(0).tolist()),position_max_m=json.dumps(pos[free].max(0).tolist()))];records=[];iklog=[]
    def quality(opt,dr):
        base=tx(T,opt);v=dr@baseR.T;ds,ix=tree.query(base,k=32);cs=np.clip((axis[ind[ix]]*v[:,None]).sum(-1),-1,1);return (ds+.09*(1-cs)).min(1)
    def seeds(goal,dire):
        _,ix=tree.query(goal,k=48);ix=ind[ix];order=np.argsort(np.linalg.norm(pos[ix]-goal,axis=1)+.10*(1-axis[ix]@dire));out=[h];
        for k in ix[order]:
            if all(np.linalg.norm(Q[k]-p)>.3 for p in out):out.append(Q[k]);
            if len(out)==5:break
        return out
    for i in prot['robot_ids']:
        ident=f'M{i:03}';case=root/ident;j,v=prior[i];z=np.load(case/'metric.npz');F=z['faces'];G=z['truth'];J=z['gt_joint'];pn=pool(j,v);quality_score=quality(pn[:,:3],pn[:,3:6])+quality(pn[:,:3]+pn[:,3:6]*pn[:,6:7],pn[:,3:6]);order=np.argsort(quality_score,kind='stable');top=order[:30];far=[order[0]];centres=pn[:,:3]+.07*pn[:,3:6]
        for _ in range(9):
            remaining=np.array([n for n in top if n not in far]);dmin=np.linalg.norm(centres[remaining,None]-centres[far][None],axis=-1).min(1);far.append(remaining[np.argmax(dmin-.25*quality_score[remaining])]);
        p0=[]
        for a,b in ((0,0),(.22,.012),(.44,-.012),(.66,.018),(.88,-.018)):
            for knee,foot in ((19,20),(3,4)):
                t=(1-a)*j[knee]+a*j[foot];p0.append([t[0]+b,t[1],max(.03,t[2]-.65),0,0,1,1.45])
        plans={'P0':np.array(p0),'P1':pn[::5],'P2':pn[order[:10]],'P3':pn[far]};heat=quality(v,np.tile([0.,0.,1.],(len(v),1)));np.savez_compressed(case/'planner.npz',**plans,candidate_optical=pn,prior_surface=v,heat_cost_m=heat,F=F,T_base_from_optical=T);ws.append(dict(scope='prior_surface_direction_support',identity=ident,count=len(heat),within_50mm_cost=int((heat<=.05).sum()),within_100mm_cost=int((heat<=.1).sum()),median_cost_m=np.median(heat)))
        for st in (0,1):
            skin=Skin(w/'TouchPrompt_GitHub',tx(T,G[st]),F);paths=[];tip=[];offs=[0];measured=[]
            for policy,plan in plans.items():
                for ix,cmd in enumerate(plan):
                    t0=time.perf_counter();start=tx(T,cmd[:3]);dire=baseR@cmd[3:6];L=cmd[6];ideal,idealrange=skin.ideal(start,dire,L);q=h.copy();r.set(q);paths.append(q.copy());tip.append(r.pos());outcome=None;touch=None;pre=False;home_ok=False;found=False;rescue=False;arc=0.;stages=0;dist=0.;tries=[]
                    # Seed trials find configurations only, never teleport the robot in the scored rollout.
                    for n,q0 in enumerate(seeds(start,dire)):
                        dest,er,ang=r.ik(start,dire,q0);tries.append((n,er,ang,dest is not None));
                        if dest is not None:found=True;home_ok=n==0;rescue=n>0;break
                    iklog.extend(dict(identity=ident,state=st,policy=policy,attempt=ix+1,seed_rank=n,residual_m=er,axis_deg=ang,solved=int(ok)) for n,er,ang,ok in tries)
                    if not found:outcome='pre_ik_no_solution'
                    def advance(dest):
                        nonlocal q,arc
                        initial=q.copy();ns=max(1,int(np.ceil(abs(dest-initial).max()/.018)));last=tip[-1]
                        for a in np.arange(1,ns+1)/ns:
                            q=initial+a*(dest-initial);r.set(q);p=r.pos();paths.append(q.copy());tip.append(p);arc+=np.linalg.norm(p-last);last=p
                            assert np.all(q>=r.lim[:,0]-1e-8) and np.all(q<=r.lim[:,1]+1e-8)
                            if r.collision():return 'robot_self_collision',None
                            test=r.d.geom_xpos[r.other];ds,_=skin.nearest(test);bound=ds<=r.m.geom_rbound[r.other];
                            if np.any(bound):return 'other_link_bounding_guard',None
                            ax=r.axis();ds,pts=skin.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*ax);kk=int(np.argmin(ds));
                            if ds[kk]<=r.rad:return 'finger_contact',pts[kk]
                            if ds[kk]-r.rad<=r.half/14:return 'capsule_sampling_guard',None
                        return None,None
                    if found:
                        outcome,_=advance(dest)
                        if outcome:outcome='pre_'+outcome
                        else:
                            pre=True
                            for l in np.linspace(0,L,int(np.ceil(L/.008))+1)[1:]:
                                dest,er,ang=r.ik(start+l*dire,dire,q,24)
                                if dest is None:outcome='path_ik_no_solution';break
                                outcome,touch=advance(dest);stages+=1
                                if outcome:break
                            if outcome is None:outcome='complete_miss'
                    hit=outcome=='finger_contact';valid=hit or outcome=='complete_miss';dist=(np.clip((touch-start)@dire,0,L) if hit else L if valid else 0.);tkn=np.r_[cmd,dist,int(hit),int(valid)];measured.append(tkn);offs.append(len(paths));records.append(dict(identity=ident,state=st,policy=policy,attempt=ix+1,status=outcome,ik_endpoint_solved=int(found),home_solved=int(home_ok),multistart_rescue=int(rescue),solver_trials=len(tries),preposition=int(pre),effective_hit=int(hit),complete_miss=int(outcome=='complete_miss'),collision=int('collision' in outcome or outcome=='pre_finger_contact'),guard=int('guard' in outcome),failed=int(not valid),valid=int(valid),ideal_ray_hit=int(ideal),ideal_range_m=idealrange,actual_range_m=dist,path_samples=offs[-1]-offs[-2],ee_path_m=arc,elapsed_ms=1000*(time.perf_counter()-t0))); 
            skin.close();np.savez_compressed(case/f'reach_state{st}.npz',q_arm=paths,probe_base=tip,offsets=offs,measured_optical=np.array(measured).reshape(4,10,10),endpoints_optical=J[st,[20,4]],T_base_from_optical=T)
        print(ident,'completed',flush=True)
    dump(o/'workspace_summary.csv',ws);dump(root/'attempts.csv',records);dump(root/'ik_seeds.csv',iklog)
if __name__=='__main__':a=argparse.ArgumentParser();[a.add_argument(k,type=Path) for k in ('workspace','out','robot')];p=a.parse_args();main(p.workspace.resolve(),p.out.resolve(),p.robot.resolve())
