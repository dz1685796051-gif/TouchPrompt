"""Engineering positive/negative control only: known planar coupon and obstacle, not human performance."""
import csv,json,argparse,time
from pathlib import Path
import mujoco as m
import numpy as np


def main(robot,out):
    out.mkdir(parents=True,exist_ok=True); model=m.MjModel.from_xml_path(str(robot));d=m.MjData(model);m.mj_forward(model,d);g=model.geom('col_LINK_F0_R2').id;body=int(model.geom_bodyid[g]);radius,half=model.geom_size[g,:2];c0=d.geom_xpos[g].copy();a0=d.geom_xmat[g].reshape(3,3)[:,2];normal=np.array([1.,0.,0.]);plane_x=c0[0]+abs(a0[0])*half+radius+.016;centre=c0+np.array([.016,0,0]);obs=c0+np.array([.012,-.045,0]);geoms=np.flatnonzero((model.geom_contype!=0)|(model.geom_conaffinity!=0));others=geoms[geoms!=g];home=d.qpos.copy();jids=[model.joint('J_'+k).id for k in ('SHOULDER_R0','SHOULDER_R1','SHOULDER_R2','ELBOW_R0','ELBOW_R1','WRIST_R0','WRIST_R1')];a=model.jnt_qposadr[jids]; av=model.jnt_dofadr[jids];lim=model.jnt_range[jids];static={tuple(sorted((int(c.geom1),int(c.geom2)))):float(c.dist) for c in d.contact[:d.ncon] if c.dist<=0};offset_list=[(0,0),(.008,0),(-.008,0),(0,.012),(0,-.012),(.09,.02),(-.045,0),(.02,.04),(1.45,0),(.02,-.05)];cmd=[];qs=[];end=[];offs=[0];events=[];rows=[]
    for i,(y,z) in enumerate(offset_list):
        t0=time.perf_counter();d.qpos[:]=home;m.mj_forward(model,d);qs.append(home.copy());end.append(c0.copy());pre=c0+[0,y,z];cmd.append(pre.copy());status='miss';hit=None;achieved=False
        for stage,goal in enumerate([pre]+[pre+normal*k*.002 for k in range(1,31)]):
            start=d.qpos.copy()
            for _ in range(60):
                m.mj_forward(model,d);e=goal-d.geom_xpos[g]
                if np.linalg.norm(e)<.0007:break
                jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);m.mj_jac(model,d,jp,jr,d.geom_xpos[g],body);J=jp[:,av];dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*1e-5,e);d.qpos[a]=np.clip(d.qpos[a]+dq/max(1,np.max(abs(dq))/.09),lim[:,0],lim[:,1])
            else:status='path_unreachable' if stage else 'preposition_unreachable';break
            dest=d.qpos.copy();N=max(1,int(np.ceil(max(abs(dest[a]-start[a]))/.005)))
            for frac in np.arange(1,N+1)/N:
                d.qpos[:]=start+frac*(dest-start);m.mj_forward(model,d);p=d.geom_xpos[g].copy();axis=d.geom_xmat[g].reshape(3,3)[:,2];qs.append(d.qpos.copy());end.append(p);assert np.all(d.qpos[a]>=lim[:,0]-1e-8) and np.all(d.qpos[a]<=lim[:,1]+1e-8)
                if any(float(c.dist)<min(0,static.get(tuple(sorted((int(c.geom1),int(c.geom2)))),0)-.0005) for c in d.contact[:d.ncon]):status='non_target_self_collision';break
                # Conservative obstruction guard for every enabled robot geom; ignore bounds already occupied at reset only for unchanging geometry.
                if np.any(np.linalg.norm(d.geom_xpos[others]-obs,axis=1)<=model.geom_rbound[others]+.007):status='non_target_obstacle_guard';break
                nearest=p+np.clip((obs-p)@axis,-half,half)*axis
                if np.linalg.norm(nearest-obs)<=radius+.007:status='non_target_obstacle_contact';break
                tip=p+axis*(half if axis[0]>=0 else -half)+normal*radius
                if tip[0]>=plane_x and np.max(abs(tip[1:]-centre[1:]))<=.04:
                    status='hit' if stage else 'preposition_collision';hit=np.array([plane_x,*tip[1:]]) if stage else None;break
            if status!='miss':break
            if stage==0:achieved=True
        offs.append(len(qs));events.append(hit if hit is not None else [np.nan]*3);rows.append(dict(scope='engineering_fixture',identity='fixture',state=0,attempt=i+1,status=status,approach_reached=int(achieved),valid=int(status in ('hit','miss')),effective_hit=int(status=='hit'),collision_or_guard=int('collision' in status or 'obstacle' in status),elapsed_ms=(time.perf_counter()-t0)*1000))
    with (out/'attempts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'path.npz',qpos=qs,centre_base_m=end,offsets=offs,prepose_base_m=cmd,surface_base_m=events,plane_x=plane_x,obstacle_center=obs,obstacle_radius=.007,coupon_halfwidth=.04);(out/'fixture.json').write_text(json.dumps({'scope':'fixed ten commands in robot base, one planar 80 mm coupon, one 7 mm obstacle, no MHR, no visual evaluation','starting_rule':'all offsets fixed before this fixture run; centred on home FK, not a strategy for choosing human contacts','limits':'certifies position IK and finite target-finger coupon test at sampled configurations only; no continuous collision certificate, no plane test on non-target links, no dynamics or controller','outcomes':{s:sum(x['status']==s for x in rows) for s in sorted({x['status'] for x in rows})}},indent=2));print([r['status'] for r in rows])
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('--robot',required=True,type=Path);p.add_argument('--out',required=True,type=Path);main(**vars(p.parse_args()))
