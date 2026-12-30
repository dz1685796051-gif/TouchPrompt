import argparse,csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import mujoco as mj
from geometry03 import Mesh

OUT=Path(__file__).resolve().parents[1];LOCAL=OUT/'local_evidence';EPS=.0005

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def write(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)

def key(r):return r['identity'],int(r['state']),r['policy'],int(r['attempt'])
def tx(H,p):return p@H[:3,:3].T+H[:3,3]
def js(a):return json.dumps(np.asarray(a).tolist(),separators=(',',':'))

def actual_kind(m,g):
    return {int(mj.mjtGeom.mjGEOM_SPHERE):0,int(mj.mjtGeom.mjGEOM_CAPSULE):1,int(mj.mjtGeom.mjGEOM_BOX):2}[m.geom_type[g]]

def guard(r,mesh,skin,kind):
    ids=np.array([r.g]) if kind=='capsule' else r.other
    p=r.d.geom_xpos[ids];d,_=skin.nearest(p);checks=[];tested=[]
    for g,dist in zip(ids,d):
        pos=r.d.geom_xpos[g];rad=r.m.geom_rbound[g];w=mesh.winding(pos) if mesh.closed else np.nan
        inside=bool(mesh.closed and abs(abs(w)-1)<1.e-3);outside=bool(mesh.closed and abs(w)<1.e-3)
        if dist-rad>EPS and outside:continue
        try:gap,face,_=mesh.gap(actual_kind(r.m,g),r.m.geom_size[g],pos,r.d.geom_xmat[g].reshape(3,3))
        except ArithmeticError:gap,face=np.nan,-1
        state='confirmed_collision' if inside or gap < -EPS else 'clear' if outside and gap>EPS else 'indeterminate_keep_guard'
        checks.append(state);tested.append(dict(geometry=r.m.geom(g).name,body=r.m.body(r.m.geom_bodyid[g]).name,face=face,surface_gap_m=float(gap),center_winding=float(w),label=state))
    label='confirmed_collision' if 'confirmed_collision' in checks else 'indeterminate_keep_guard' if 'indeterminate_keep_guard' in checks or not tested else 'conservative_false_alarm_at_stored_configuration'
    order={'confirmed_collision':0,'indeterminate_keep_guard':1,'clear':2};tested.sort(key=lambda z:(order[z['label']],z['surface_gap_m']))
    return label,tested

def sweep_trace(r,mesh,skin,Q,B,cmd):
    b=r.b;reach=np.linalg.norm(r.m.geom_pos[r.g])+r.half+r.rad
    while b>0:
        reach+=np.linalg.norm(r.m.body_pos[b]);b=int(r.m.body_parentid[b])
    reach+=2*np.linalg.norm(r.m.jnt_pos,axis=1).sum();bounds=reach*np.abs(np.diff(Q,axis=0)).sum(1);prefix=np.r_[0.,np.cumsum(bounds)];start=tx(B,cmd[:3]);axis=B[:3,:3]@cmd[3:6];first=None;last=None
    def point(i,t,exact=False):
        r.set(Q[i]+t*(Q[i+1]-Q[i]));p=r.pos();R=r.d.geom_xmat[r.g].reshape(3,3);ds,_=skin.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*R[:,2]);lb=ds.min()-r.rad-r.half/14
        if lb>.001 and not exact:return lb,None
        g,_,w=mesh.gap(1,r.m.geom_size[r.g],p,R);return g,(float((w-start)@axis),float((p-start)@axis))
    def scan(i,a,b):
        nonlocal first,last
        mid=(a+b)/2;g,_=point(i,mid);span=(b-a)*bounds[i]
        if g>.00003+span/2:return
        if span<=.00015:
            if first is None:first=(i,a)
            for t in (a,mid,b):
                g,z=point(i,t,True)
                if g<-.00003:last=(i,t,z);return
        else:
            scan(i,a,mid)
            if last is None:scan(i,mid,b)
    g0,_=point(0,0,True)
    if g0<=.00003:return dict(bracket='initial_or_uncertain',initial_gap_m=g0)
    for i in range(len(bounds)):
        scan(i,0.,1.)
        if last is not None:break
    if last is None:return dict(bracket='unconfirmed',initial_gap_m=g0)
    i,a=first;j,b,z=last;width=prefix[j]+bounds[j]*b-prefix[i]-bounds[i]*a
    return dict(bracket='bounded' if width<=.001 else 'uncertain_wide',initial_gap_m=g0,max_probe_motion_bracket_m=width,first_possible_step=i,first_possible_fraction=a,first_confirmed_step=j,first_confirmed_fraction=b,refined_projected_surface_m=z[0],refined_projected_center_m=z[1])

def main(work,prior,model):
    sys.path.insert(0,str(prior/'scripts'));from robot import Robot,Skin
    arch=prior/'local_evidence';r=Robot(model);recs=read(arch/'attempts.csv');seeds=defaultdict(list)
    for v in read(arch/'ik_seeds.csv'):seeds[key(v)].append(v)
    records={key(v):(i+2,v) for i,v in enumerate(recs)};assert len(records)==len(recs)==320
    res=[];details=[];brackets=[];home=r.home[r.a];policies=['P0','P1','P2','P3']
    for ident in ['M130','M131','M132','M133']:
        case=arch/ident
        with np.load(case/'metric.npz') as z:F,G,prior_mesh=z['faces'],z['truth'],z['G1_mesh']
        with np.load(case/'planner.npz') as z:plans={p:z[p] for p in policies};B=z['T_base_from_optical']
        source=work/'TouchPrompt_GitHub';pred=Skin(source,tx(B,prior_mesh),F)
        for st in (0,1):
            with np.load(case/f'reach_state{st}.npz') as z:Q,tip,off,events=z['q_arm'],z['probe_base'],z['offsets'],z['measured_optical'];np.testing.assert_array_equal(z['T_base_from_optical'],B)
            with np.load(case/f'trajectory_state{st}.npz') as z:T=z['T_base_from_probe'];contact=z['actual_contact_optical_m'];np.testing.assert_array_equal(z['offsets'],off)
            assert len(off)==41 and off[0]==0 and off[-1]==len(Q)==len(tip)==len(T) and np.all(np.diff(off)>0)
            np.testing.assert_allclose(T[:,:3,3],tip,atol=1.e-7,rtol=0);V=tx(B,G[st]);skin=Skin(source,V,F);mesh=Mesh(V,F)
            for ip,policy in enumerate(policies):
                for j,cmd in enumerate(plans[policy]):
                    k=ip*10+j;a,b=off[k:k+2];take=(ident,st,policy,j+1);lin,v=records[take];status=v['status'];event=events[ip,j];np.testing.assert_array_equal(event[:7],cmd);np.testing.assert_array_equal(Q[a],home);assert int(v['path_samples'])==b-a and list(event[8:])==[int(v['effective_hit']),int(v['valid'])] and abs(event[7]-float(v['actual_range_m']))<1.e-9
                    ss=seeds[take];assert len(ss)==int(v['solver_trials']) and any(int(s['solved']) for s in ss)==bool(int(v['ik_endpoint_solved']))
                    o=tx(B,cmd[:3]);d=B[:3,:3]@cmd[3:6];gt,rg=skin.ideal(o,d,cmd[6]);pr,rp=pred.ideal(o,d,cmd[6]);assert int(gt)==int(v['ideal_ray_hit']) and abs(rg-float(v['ideal_range_m']))<.00001
                    r.set(Q[b-1]);np.testing.assert_allclose(r.pos(),tip[b-1],atol=1.e-7,rtol=0);stage='endpoint_ik' if status=='pre_ik_no_solution' else 'preposition_transit' if status.startswith('pre_') else 'probe_ik' if status=='path_ik_no_solution' else 'probe';best=min(ss,key=lambda s:float(s['residual_m']))
                    row=dict(identity=ident,state=st,policy=policy,attempt=j+1,source_csv_line=lin,status=status,stage=stage,ik_endpoint_solved=v['ik_endpoint_solved'],preposition=v['preposition'],valid=v['valid'],finite_hit=v['effective_hit'],complete_miss=v['complete_miss'],ideal_gt_ray_hit=int(gt),ideal_gt_range_m=rg if gt else '',ideal_prior_ray_hit=int(pr),ideal_prior_range_m=rp if pr else '',prior_aim_to_gt_surface_m=skin.nearest((o+.07*d)[None])[0][0] if policy!='P0' else '',endpoint_ik_best_seed=best['seed_rank'],endpoint_ik_best_residual_m=best['residual_m'],endpoint_ik_same_seed_axis_deg=best['axis_deg'],first_stop_q_evidence='last executed only; failed IK iterate not archived' if 'ik_no_solution' in status else 'archived terminal FK sample',q_begin=int(a),q_end_exclusive=int(b),q_last=js(Q[b-1]),tip_last_base_m=js(tip[b-1]),gap_m='',link='',other_object='',guard_verdict='not_applicable')
                    if 'guard' in status:
                        label,tools=guard(r,mesh,skin,'capsule' if 'capsule' in status else 'others');row.update(guard_verdict=label,other_object=ident+f'_state{st}_mesh')
                        if tools:row.update(link=tools[0]['geometry'],gap_m=tools[0]['surface_gap_m'])
                        details.extend([{**dict(zip(['identity','state','policy','attempt'],take)),**t} for t in tools])
                    elif 'self_collision' in status:
                        old=[c for c in r.d.contact[:r.d.ncon] if c.dist<min(-.0005,r.static.get(tuple(sorted((c.geom1,c.geom2))),0)-.0005)];assert old;c=min(old,key=lambda c:c.dist);row.update(link=r.m.geom(c.geom1).name,other_object=r.m.geom(c.geom2).name,gap_m=c.dist)
                    elif status.endswith('finger_contact'):
                        gap,face,w=mesh.gap(1,r.m.geom_size[r.g],r.pos(),r.d.geom_xmat[r.g].reshape(3,3));row.update(link=r.m.geom(r.g).name,other_object=ident+f'_state{st}_face{face}',gap_m=gap)
                        if int(v['effective_hit']):
                            assert np.isfinite(contact[k]).all();result=sweep_trace(r,mesh,skin,Q[a:b],B,cmd);old=float(v['actual_range_m']);brackets.append(dict(identity=ident,state=st,policy=policy,attempt=j+1,archive_range_m=old,**result,range_delta_m=result.get('refined_projected_surface_m',np.nan)-old))
                    res.append(row)
            skin.close()
        pred.close();print(ident,'replayed',flush=True)
    write(OUT/'failure_attribution.csv',res);write(LOCAL/'guard_geometry.csv',details);write(LOCAL/'human_range.csv',brackets)
    print('guard:',Counter(x['guard_verdict'] for x in res if 'guard' in x['status']));print('human range:',[(r['bracket'],r['range_delta_m']) for r in brackets]);print('rows',len(res))
if __name__=='__main__':
    a=argparse.ArgumentParser();[a.add_argument(k,type=Path) for k in ('workspace','sprint02','model')];p=a.parse_args();main(p.workspace,p.sprint02,p.model)
