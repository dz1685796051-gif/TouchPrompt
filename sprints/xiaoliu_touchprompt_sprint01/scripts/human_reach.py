"""Kinematic development-only first-contact replay against the same digital MHR mesh as evaluator."""
import argparse,csv,ctypes as ct,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import mujoco as mj


def main(robot,src,case,out):
    out.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(src));from touchprompt.geometry import native,ar,P
    with np.load(case/'frame.npz',allow_pickle=False) as z:
        truth=z['gt_mesh'];faces=z['faces'];prior=z['rgbd_mesh'];camK=z['K']
        # Commands were computed from the RGB-D prior and its predicted knees, not from the evaluation mesh.
        plan=z['events'][:,:7].copy()
    RB=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float); t=np.array([-2.85,0.,.95]); opt_to_base=lambda x:np.asarray(x)@RB.T+t; base_to_opt=lambda x:(np.asarray(x)-t)@RB
    assert np.linalg.det(RB)>0 and np.allclose(RB.T@RB,np.eye(3)); verts=ar(opt_to_base(truth)); F=ar(faces,np.int32); err=float(np.max(np.linalg.norm(base_to_opt(verts)-truth,axis=1)))
    assert err<1e-6; lib=native();tree=lib.make_tree(P(verts),len(verts),P(F),len(F));assert tree
    def nearest(pts):
        pts=ar(pts);ind=np.empty((len(pts),1),np.int32);w=np.empty((len(pts),1,3));lib.nearest(tree,P(pts),len(pts),1,P(ind),P(w));near=(verts[F[ind[:,0]]]*w[:,0,:,None]).sum(1);return np.linalg.norm(near-pts,axis=1),near
    m=mj.MjModel.from_xml_path(str(robot)); d=mj.MjData(m);g=m.geom('col_LINK_F0_R2').id;body=int(m.geom_bodyid[g]);radius,half=m.geom_size[g,:2]; jids=np.array([m.joint('J_'+part).id for part in ('SHOULDER_R0','SHOULDER_R1','SHOULDER_R2','ELBOW_R0','ELBOW_R1','WRIST_R0','WRIST_R1')]);a=m.jnt_qposadr[jids]; da=m.jnt_dofadr[jids];limits=m.jnt_range[jids];home=m.qpos0.copy();home[a]=np.clip(home[a],limits[:,0],limits[:,1]);mj.mj_forward(m,d); geoms=np.flatnonzero((m.geom_contype!=0)|(m.geom_conaffinity!=0));others=geoms[geoms!=g];
    def existing():return {tuple(sorted((int(c.geom1),int(c.geom2)))):float(c.dist) for c in d.contact[:d.ncon] if c.dist<=0}
    static=existing();rows=[];qs=[];centres=[];points=[];offsets=[0];samples=np.linspace(-half,half,21);tol=half/20+1e-8
    def status(target):
        s=existing()
        if any(k not in static or val<static[k]-.0005 for k,val in s.items()):return 'non_target_robot_collision',None
        dist,_=nearest(d.geom_xpos[others]);
        if np.any(dist<=m.geom_rbound[others]):return 'non_target_bound_stop',None
        centre=d.geom_xpos[g];axis=d.geom_xmat[g].reshape(3,3)[:,2]; ds,ns=nearest(centre[None]+samples[:,None]*axis);best=int(np.argmin(ds));gap=ds[best]-radius
        if gap<=0:return 'hit',ns[best]
        if gap<=tol:return 'ambiguous_gap_stop',None
        return 'clear',None
    def ik(goal):
        start=d.qpos.copy(); jp=np.empty((3,m.nv));jr=np.empty_like(jp)
        for _ in range(65):
            mj.mj_forward(m,d);e=goal-d.geom_xpos[g];
            if np.linalg.norm(e)<.002:return d.qpos.copy()
            mj.mj_jac(m,d,jp,jr,d.geom_xpos[g],body);J=jp[:,da];step=J.T@np.linalg.solve(J@J.T+.003**2*np.eye(3),e);d.qpos[a]=np.clip(d.qpos[a]+step/max(1,np.max(abs(step))/.10),limits[:,0],limits[:,1])
        d.qpos[:]=start;mj.mj_forward(m,d);return None
    measured=[];completed=[]
    try:
        for n,cmd in enumerate(plan):
            t0=time.perf_counter();d.qpos[:]=home;mj.mj_forward(m,d); qs.append(home.copy());centres.append(d.geom_xpos[g].copy()); contact=None; outcome='miss';approached=False;travel=0.;initial=opt_to_base(cmd[:3]);dire=RB@cmd[3:6];status0,_=status(None)
            if status0!='clear':outcome='initial_'+status0
            else:
                for k,travel_goal in enumerate(np.r_[0.,np.linspace(.005,cmd[6],int(np.ceil(cmd[6]/.005)))]):
                    start=d.qpos.copy();dest=ik(initial+dire*travel_goal)
                    if dest is None:outcome='preposition_unreachable' if k==0 else 'path_unreachable';break
                    steps=max(2,int(np.ceil(np.max(abs(dest[a]-start[a]))/.006)))
                    for alpha in np.linspace(0,1,steps+1)[1:]:
                        d.qpos[:]=start+alpha*(dest-start);mj.mj_forward(m,d); qs.append(d.qpos.copy());centres.append(d.geom_xpos[g].copy()); assert np.all(d.qpos[a]>=limits[:,0]-1e-7) and np.all(d.qpos[a]<=limits[:,1]+1e-7)
                        ret,loc=status(None)
                        if ret!='clear':
                            outcome=('preposition_'+ret if k==0 else ret);contact=loc if outcome=='hit' else None;break
                    if ret!='clear':break
                    if k==0:approached=True
                    travel=float(travel_goal)
            valid=outcome in ('hit','miss'); hit=outcome=='hit';xyz=base_to_opt(contact) if hit else np.full(3,np.nan);endpoint=base_to_opt(d.geom_xpos[g]); measured_range=float(np.clip((xyz-cmd[:3])@cmd[3:6],0,cmd[6])) if hit else (float(cmd[6]) if outcome=='miss' else 0.);token=np.r_[cmd,measured_range,int(hit),int(valid)];measured.append(token);points.append(xyz);completed.append(approached);offsets.append(len(qs));rows.append(dict(scope='human_kinematics_dev_same_mesh',identity=case.name,state=0,attempt=n+1,status=outcome,approach_reached=int(approached),effective_hit=int(hit),valid=int(valid),collision_or_guard=int('collision' in outcome or 'stop' in outcome or 'preposition_hit' in outcome),executed_path_samples=offsets[-1]-offsets[-2],ray_range_m=measured_range,elapsed_ms=(time.perf_counter()-t0)*1000));
    finally:lib.drop_tree(tree)
    with (out/'attempts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    T=np.eye(4);T[:3,:3]=RB;T[:3,3]=t;np.savez_compressed(out/'path.npz',qpos=qs,centre_base_m=centres,offsets=offsets,measured_surface_optical_m=points,token_optical=measured,command_optical=plan,T_base_from_optical=T,K=camK,home=home)
    meta=dict(scope='development kinematic digital body, not dynamics or a real patient',registration='identical triangulation by construction, not registered to the legacy MuJoCo human or to a real subject',roundtrip_max_m=err,face_sha256=hashlib.sha256(F.tobytes()).hexdigest(),unit='m',T_base_from_optical=T.tolist(),probe_geom=m.geom(g).name,capsule_radius_m=float(radius),capsule_half_length_m=float(half),axis_sample_centres=21,axis_distance_uncertainty_m=tol,ik_target_tolerance_m=.002,max_joint_path_step_rad=.006,other_human_collision='conservative bounding sphere of each non-target collision geom; counts as guard stop, not proven collision',self_collision='enabled MuJoCo collision pairs; pre-existing static overlaps recorded, new or worsened overlaps stop path',initial_contact_pairs=len(static),world_objects='robot and exact same synthetic MHR evaluation surface only; no furniture or cloth',continuous_collision_certified=False,reset='each attempted action starts from home; independent approach tests, not sequential execution',token_semantics='finite probe first surface projected onto commanded ray; misses valid only after full travel; aborted approaches invalid; not a certified centreline-ray measurement',attempts=len(rows),hits=sum(x['effective_hit'] for x in rows),preapproaches=sum(completed),outcomes={k:sum(x['status']==k for x in rows) for k in sorted({x['status'] for x in rows})});(out/'registration_audit.json').write_text(json.dumps(meta,indent=2));print(meta['outcomes'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+s,required=True,type=Path) for s in ('robot','src','case','out')];main(**vars(p.parse_args()))
