"""Verify stored trajectories; reconstruct finite contact points and sample a prior-only oriented surface IK map."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from metric import tx,dump
from robot import Robot,Skin

def main(w,o,robot):
    p=json.loads((o/'frozen_protocol.json').read_text());root=o/'local_evidence';atlas=np.load(root/'workspace.npz');valid=np.flatnonzero(atlas['collision_free']);pos=atlas['p_base'];axis=atlas['axis_base'];Q=atlas['q_arm'];tree=cKDTree(pos[valid]);r=Robot(robot);T=atlas['T_base_from_optical'];inv=np.linalg.inv(T); rec=list(csv.DictReader((root/'attempts.csv').open()));out=[];contacts=0
    for i in p['robot_ids']:
        ident=f'M{i:03}';d=root/ident;z=np.load(d/'metric.npz');plan=np.load(d/'planner.npz');verts=plan['prior_surface'];ids=np.arange(0,len(verts),8);pts=verts[ids];chosen=[0];d2=np.full(len(pts),np.inf)
        for _ in range(95):
            d2=np.minimum(d2,((pts-pts[chosen[-1]])**2).sum(1));chosen.append(int(d2.argmax()))
        indices=ids[chosen]; goals=tx(T,verts[indices]);direction=T[:3,:3]@np.array([0.,0.,1.]);maps=[];sol=[]
        for goal in goals:
            _,ix=tree.query(goal,k=48);ii=valid[ix];order=np.argsort(np.linalg.norm(pos[ii]-goal,axis=1)+.1*(1-axis[ii]@direction));seeds=[r.home[r.a]]
            for k in ii[order]:
                if all(np.linalg.norm(Q[k]-x)>.3 for x in seeds):seeds.append(Q[k])
                if len(seeds)==5:break
            code=0;solution=np.full(7,np.nan)
            for seed in seeds:
                q,er,ang=r.ik(goal,direction,seed,50)
                if q is None:continue
                r.set(q);code=1
                if not r.collision():code=2;solution=q;break
            maps.append(code);sol.append(solution)
        np.savez_compressed(d/'surface_ik.npz',vertex_id=indices,optical=verts[indices],base=goals,status=maps,q_solution=sol,direction_base=direction);out.append(dict(identity=ident,subset='visual_prior_surface',vertices_sampled=len(maps),ik_self_clear=int(np.sum(np.array(maps)==2)),ik_self_collision_only=int(np.sum(np.array(maps)==1)),no_solution=int(np.sum(np.array(maps)==0)),definition='finger centre at surface, fixed approach, endpoint only; no collision with human assessed'))
        for st in (0,1):
            zt=np.load(d/f'reach_state{st}.npz'); skin=Skin(w/'TouchPrompt_GitHub',tx(T,z['truth'][st]),z['faces']);loc=[];offset_to_ray=[];orient=[];ee=np.tile(np.eye(4),(len(zt['q_arm']),1,1));
            for it,q in enumerate(zt['q_arm']):
                r.set(q);ee[it,:3,:3]=r.d.geom_xmat[r.g].reshape(3,3);ee[it,:3,3]=r.pos()
            np.testing.assert_allclose(ee[:,:3,3],zt['probe_base'],atol=1e-7);ev=zt['measured_optical'].reshape(40,10)
            for k,a in enumerate(ev):
                end=ee[zt['offsets'][k+1]-1];contact=np.full(3,np.nan);perp=np.nan
                if a[8]:
                    ds,near=skin.nearest(end[:3,3]+np.linspace(-r.half,r.half,15)[:,None]*end[:3,2]);j=int(ds.argmin());assert ds[j]<=r.rad+1e-9;contact=tx(inv,near[j]);rg=np.clip((contact-a[:3])@a[3:6],0,a[6]);assert abs(rg-a[7])<1e-5;perp=np.linalg.norm(contact-(a[:3]+a[3:6]*a[7]));contacts+=1
                loc.append(contact);offset_to_ray.append(perp)
            skin.close();np.savez_compressed(d/f'trajectory_state{st}.npz',T_base_from_probe=ee,T_optical_from_probe=inv@ee,actual_contact_optical_m=loc,lateral_to_ray_m=offset_to_ray,offsets=zt['offsets'])
    dump(o/'figure_assets/surface_ik_counts.csv',out);print('端姿/有限接触点复算',contacts,'热力图离散 IK',sum(x['vertices_sampled'] for x in out),'处')
if __name__=='__main__':p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('workspace','out','robot')];a=p.parse_args();main(a.workspace.resolve(),a.out.resolve(),a.robot.resolve())
