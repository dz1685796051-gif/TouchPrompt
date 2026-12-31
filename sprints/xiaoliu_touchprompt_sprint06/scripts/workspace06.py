"""Offline 7-DOF right-arm workspace screen for S06_workspace_screen_01.

No locked GT Oracle, no new independent test identity, no full probing matrix. Only
S02 self-collision-screened FK samples, S05 frozen layout/IK assets and the frozen
V1 visual prediction are used. All failures and guards are kept in the CSV.
"""
from base06 import *
from scipy.spatial import cKDTree
import json

SCENE='S06_workspace_screen_01'
WS=S2/'local_evidence/workspace.npz'
LAY=S5/'local_evidence/M130/V1_shin_workspace_01/layout.npz'
VIS=E4/'M130/V1_s0.npz'
POS_TOL=.050
DIR_COS=np.cos(np.deg2rad(15.))
TRANSIT_R=.120
CLEARANCE=.012+.010+.010

def freeze():
    w=np.load(WS);l=np.load(LAY)
    R02=w['T_base_from_optical'][:3,:3];t02=w['T_base_from_optical'][:3,3]
    targets=l['deployable_targets'];axis=l['axis_optical'];stand=float(l['standoff_m']);travel=float(l['max_travel_m'])
    origin=targets-stand*axis[None,:];direction=np.tile(axis,(len(targets),1))
    items=dict(scene=SCENE,parent='beafb8f3',source_workspace_sha256=sha(WS),source_layout_sha256=sha(LAY),
               source_visual_sha256=sha(VIS),T_base_from_optical=w['T_base_from_optical'],B=l['B'],
               deployable_targets=targets,origin_optical=origin,direction_optical=direction,
               standoff_m=stand,max_travel_m=travel,arm_qposadr=w['arm_qposadr'],limits=w['limits'],
               probe_size=w['probe_size'],dof_sampled=len(w['arm_qposadr']),dof_viewer_joints=38)
    f=L/(SCENE+'.npz')
    if f.exists():
        with np.load(f,allow_pickle=True) as old:
            for k,v in items.items():assert np.array_equal(v,old[k]),(k,'frozen layout changed')
    else:np.savez_compressed(f,**items)
    return f,w,l,R02,t02,origin,direction,stand,travel

def corridor(p,o,d,L,r):
    a=p-o;u=np.sum(a*d,axis=1);v=a-u[:,None]*d[None,:];rad=np.linalg.norm(v,axis=1)
    return (u>=-POS_TOL)&(u<=L+POS_TOL)&(rad<=r)

def run():
    f,w,l,R02,t02,origin,direction,stand,travel=freeze()
    p=w['p_base'];ax=w['axis_base'];q=w['q_arm'];free=w['collision_free'];lim=w['limits']
    pf=p[free];af=ax[free];qf=q[free];nf=len(pf)
    assert nf>0 and qf.shape[1]==7 and np.all((qf>=lim[:,0])&(qf<=lim[:,1]))
    vf=np.load(VIS);v=(vf['raw']+vf['shift'])@R02.T+t02;task=l['task_idx'];mask=np.zeros(len(v),bool);mask[task]=True
    nontree=cKDTree(v[~mask]);homep=pf[0];fktree=cKDTree(pf)
    rows=[];audit=[]
    dbase=direction@R02.T;obase=origin@R02.T+t02
    for k in range(len(origin)):
        ob=obase[k];db=dbase[k];end=ob+db*travel
        near=np.linalg.norm(pf-ob,axis=1)<=POS_TOL
        aligned=(af@db)>=DIR_COS
        legal=bool(np.any(near&aligned))
        endpoint=bool(np.any(near))
        dline,iline=fktree.query(ob);direc=np.linalg.norm(pf-ob,axis=1)
        along=np.sum((pf-ob)*db[None,:],axis=1);perp=np.sqrt(np.maximum(0.,direc**2-along**2))
        stroke=np.any((along>=-POS_TOL)&(along<=travel+POS_TOL)&(perp<=POS_TOL))
        vox=np.floor(ob/.04).astype(int);az=np.arctan2(db[1],db[0]);dbin=(int(np.floor((az+np.pi)/(np.pi/4)))%8)+8*int(np.clip(int((db[2]+1)*2),0,3))
        binhit=int(np.any(np.all(w['voxel_dir']==np.r_[vox,dbin],axis=1)))
        dseg=(ob-homep)/max(np.linalg.norm(ob-homep),1e-9)
        transit=corridor(pf,homep,dseg,np.linalg.norm(ob-homep)+POS_TOL,TRANSIT_R)
        tstates=int(transit.sum())
        hits=nontree.query(pf[transit])[0] if tstates else np.array([])
        clearance=float(hits.min()*1000) if tstates else np.nan
        safe=int(tstates>=3 and (not len(hits) or clearance>=CLEARANCE*1000))
        tgt=l['deployable_targets'][k];tv=l['deployable_vertices'][k]
        guards=[]
        if not endpoint:guards.append('no_self_collision_free_FK_endpoint')
        if endpoint and not legal:guards.append('probe_axis_bin_unoccupied')
        if not stroke:guards.append('no_FK_state_in_stroke_corridor')
        if not binhit:guards.append('position_direction_voxel_absent')
        if not safe:guards.append('conservative_transit_protection_failed')
        rows.append(dict(scene=SCENE,command=k+1,vertex=int(tv),in_task_region=int(mask[tv]),
                        origin_optical_m=json.dumps(origin[k].tolist()),direction_optical=json.dumps(direction[k].tolist()),
                        target_optical_m=json.dumps(tgt.tolist()),standoff_mm=stand*1000,max_travel_mm=travel*1000,
                        legal_position_direction=int(legal),endpoint_joint_feasible=int(endpoint),
                        stroke_joint_feasible=int(stroke),occupied_position_direction_bin=int(binhit),
                        nearest_free_FK_endpoint_mm=float(dline*1000),farthest_axis_cosine=float(np.max(af@db)),
                        transit_free_states=tstates,transit_min_nontarget_clearance_mm=clearance,
                        transit_protection=int(safe),guard_stop=int(len(guards)>0),guard_reason=';'.join(guards) or 'none'))
    audit=[dict(scope='DOF_audit',item='viewer_hinge_slide_joints',value=38,unit='enumeration'),
           dict(scope='DOF_audit',item='sampled_planning_dimensions',value=7,unit='right_arm_joints'),
           dict(scope='DOF_audit',item='FK_states',value=len(p),unit='samples'),
           dict(scope='DOF_audit',item='self_collision_free_FK_states',value=int(free.sum()),unit='samples'),
           dict(scope='DOF_audit',item='self_collision_free_fraction',value=float(free.mean()),unit='ratio'),
           dict(scope='DOF_audit',item='limits_checked',value=int(np.all((qf>=lim[:,0])&(qf<=lim[:,1]))),unit='bool'),
           dict(scope='placement_freeze',item='scene',value=SCENE,unit='id'),
           dict(scope='placement_freeze',item='layout_sha256',value=sha(f),unit='sha256'),
           dict(scope='placement_freeze',item='task_region_vertices',value=len(task),unit='vertices'),
           dict(scope='transit_guard',item='corridor_radius_mm',value=TRANSIT_R*1000,unit='mm'),
           dict(scope='transit_guard',item='required_clearance_mm',value=CLEARANCE*1000,unit='mm'),
           dict(scope='transit_guard',item='minimum_transit_states',value=3,unit='states'),
           dict(scope='result',item='commands_screened',value=len(rows),unit='commands'),
           dict(scope='result',item='legal_position_direction',value=sum(r['legal_position_direction'] for r in rows),unit='commands'),
           dict(scope='result',item='endpoint_and_stroke_feasible',value=sum(r['endpoint_joint_feasible'] and r['stroke_joint_feasible'] for r in rows),unit='commands'),
           dict(scope='result',item='transit_protected',value=sum(r['transit_protection'] for r in rows),unit='commands')]
    write(O/'robot_workspace_feasibility.csv',rows);write(O/'figure_assets'/'workspace_audit.csv',audit)
    print(SCENE,'screened',len(rows),'legal',sum(r['legal_position_direction'] for r in rows),'protected',sum(r['transit_protection'] for r in rows))
if __name__=='__main__':run()
