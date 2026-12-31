from base05 import *
from fixed04 import Safety,Robot,Mesh,Skin,run_trace,witness
from common04 import segment
from measure05 import estimate,pose
from touchprompt.geometry import ray
from scipy.spatial import cKDTree
from itertools import combinations

IDENTITY='V1_shin_workspace_01'
def plan_task(v,j,idx):
    surface=v[idx];tree=cKDTree(surface);targets=[];selected=[]
    for f in np.linspace(.18,.82,10):
        c=(1-f)*j[19]+f*j[20];_,ii=tree.query(c,k=min(45,len(idx)));n=idx[ii[np.argmin(surface[ii,2])]];targets.append(v[n]);selected.append(n)
    return np.array(targets),np.array(selected)

def freeze(i):
    d=case(i)/IDENTITY;d.mkdir(exist_ok=True);scene=np.load(E4/f'M{i}/scene.npz');F=scene['faces'];g,j=scene['truth'],scene['gt_joint'];leg=scene['leg_idx'];rest=np.load(W/'TouchPrompt_Phase3C/data/M000/visible/eval_only.npz');v0,j0=rest['v'],rest['j'][:,:3];dist=lambda k:segment(v0,j0[k],j0[k+1]);idx=np.intersect1d(leg,np.flatnonzero(dist(19)<dist(3)));vf=np.load(E4/f'M{i}/V1_s0.npz');v=vf['raw']+vf['shift'];jp=vf['jraw']+vf['shift'];visual,ids=plan_task(v,jp,idx);gt,ig=plan_task(g[0],j[0],idx);r=Robot(XML);z=r.axis();y=np.cross(np.array([0.,0.,1.]),z);y/=np.linalg.norm(y);x=np.cross(y,z);R=np.stack([x,y,z],axis=1);assert np.allclose(np.linalg.det(R),1);B=np.eye(4);B[:3,:3]=R;B[:3,3]=r.pos()+.070*z-R@visual[[4,5]].mean(0);fr=np.isin(F,idx).all(1)
    file=d/'layout.npz';items=dict(B=B,K=scene['K'],edge=scene['edges'][1],home=r.home.copy(),task_idx=idx,task_faces=fr,oracle_targets=gt,oracle_vertices=ig,deployable_targets=visual,deployable_vertices=ids,axis_optical=np.array([0.,0,1.]),max_travel_m=.145,standoff_m=.070,scene=IDENTITY,source_rgb_hash=str(vf['image_hash']))
    if file.exists():
        with np.load(file) as old:
            for k,v in items.items():np.testing.assert_array_equal(v,old[k])
    else:np.savez_compressed(file,**items)
    return file

def execute(i,stage):
    d=case(i)/IDENTITY;lay=np.load(d/'layout.npz');lock=sha(d/'layout.npz');B=lay['B'];R=B[:3,:3];dire=R[:,2];r=Robot(XML);q0=r.home[r.a].copy();z=np.load(E4/f'M{i}/scene.npz');F=z['faces'];faces=lay['task_faces'];Lmax=float(lay['max_travel_m']);mask_vertex=lay['task_idx'];tar=lay[stage+'_targets'];rows=[]
    for st in (0,1):
        G=z['truth'][st]@R.T+B[:3,3];m=Mesh(G,F);sk=Skin(W/'TouchPrompt_GitHub',G,F);safe=Safety(r,m,sk)
        for k,t in enumerate(tar):
            o=(t-[0,0,.070])@R.T+B[:3,3];key=f'{stage}_s{st}_c{k+1}';base=dict(scene=IDENTITY,identity=f'M{i}',stage=stage,state=st,command=k+1,layout_sha256=lock,preposition=0,actual_geometric_contact=0,task_region=0,measurement_valid=0,qualified_hit=0,target_5mm=0,target_error_hi_mm='',non_target_collision='none_observed',point_localized_5mm=0,robot_motion_seconds='',path_method='direct',executed_seconds_source='no_controller_clock');refidx,b=ray(G,F,o[None],dire[None]);ref=np.full(3,np.nan)
            if refidx[0]>=0:
                pt=(G[F[refidx[0]]]*b[0,:,None]).sum(0);ref=pt if 0<=(pt-o)@dire<=Lmax else ref
            q=q0.copy();Q=[q.copy()];Tip=[pose(r,q)[:3,3]];ev={};start=time.monotonic();status='clear';T=np.full((2,4,4),np.nan);tok=np.r_[t-[0,0,.070],0.,0.,1.,Lmax,0.,0.,0.];probes=0
            def path_segment(dest,pre):
                nonlocal q,status
                old=q.copy();initial=safe.certify(old,dest)
                if initial!='clear':return initial
                n=max(1,int(np.ceil(np.max(abs(dest-old))/.018)))
                for fr in np.arange(1,n+1)/n:
                    q=old+(dest-old)*fr;r.set(q);Q.append(q.copy());p=r.pos();Tip.append(p);s0,ok=safe.clearance(q,np.zeros(7))
                    if s0!='clear' or not ok:return s0 if not ok and s0!='clear' else 'continuous_guard_uncertain'
                    ax=r.axis();ds,_=sk.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*ax)
                    if ds.min()<=r.rad:return 'pre_finger_contact' if pre else 'finger_contact'
                    if ds.min()-r.rad<=r.half/14:return 'capsule_sampling_guard'
                return 'clear'
            init,isc=safe.clearance(q,np.zeros(7));d0,_=sk.nearest(r.pos()+np.linspace(-r.half,r.half,15)[:,None]*r.axis());
            if init!='clear' or not isc or d0.min()<=r.rad+r.half/14 or abs(m.winding(r.pos()))>.5:status='initial_'+(init if init!='clear' else 'probe_or_containment_guard')
            if status=='clear':
                dest,_,_=r.ik(o,dire,q,70)
                if dest is None:status='pre_ik_no_solution'
                else:
                    status=path_segment(dest,True)
                    if status!='clear' and len(Q)==1 and status not in ['initial_probe_or_containment_guard']:
                        base['direct_stop']=status;base['path_method']='direct_then_intermediate';mid,_,_=r.ik(Tip[0]-.025*dire+.015*R[:,1],dire,q,60);status=path_segment(mid,True) if mid is not None else 'midpoint_ik_failure';
                        if status=='clear':status=path_segment(dest,True)
                        if status!='clear' and len(Q)==1:
                            from ompl05 import transit
                            base['intermediate_stop']=status;base['path_method']='direct_then_intermediate_then_OMPL';way,base['ompl_callbacks']=transit(safe,sk,q,dest);ev['ompl_nodes']=way;status='ompl_no_safe_path'
                            if len(way):
                                status='clear'
                                for nextq in way[1:]:
                                    status=path_segment(nextq,True)
                                    if status!='clear':break
                    if status=='clear':
                        R0,_=run_trace(r,np.array(Q),sk,m,o,dire,np.array(Tip)) if len(Q)>1 else ({'status':'no_certified_crossing'},{});status='clear' if R0['status']=='no_certified_crossing' else 'transit_contact_or_uncertain'
                        if status=='clear':base['preposition']=1
            if status=='clear':
                probe_start=len(Q)-1
                for dist in np.linspace(.002,Lmax,73):
                    dest,_,_=r.ik(o+dist*dire,dire,q,40)
                    if dest is None:status='probe_ik_failure';break
                    status=path_segment(dest,False);probes+=1
                    if status!='clear':break
                if status in ('clear','finger_contact'):
                    R0,info=run_trace(r,np.array(Q[probe_start:]),sk,m,o,dire,np.array(Tip[probe_start:]));base['continuous_status']=R0['status'];ev.update({k:v for k,v in info.items() if k not in ['Q','tip']});
                    if status=='clear' and R0['status']=='no_certified_crossing':status='complete_miss';base['measurement_valid']=1;tok[7:]=[Lmax,0,1]
                    elif status=='finger_contact' and R0['status']=='pass':
                        base['actual_geometric_contact']=1;vv,T=estimate(r,np.array(Q),o,dire,Lmax);base.update(vv);ww=info['witness_inside_endpoint'];r.set(info['bracket_Q'][0]);centre=r.pos();ax=r.axis();motion=R0['motion_width_mm']/1000;bounds=np.array([witness(m,centre,ax,r.half,r.rad,motion,ww,e) for e in np.eye(3)]);rad=np.linalg.norm(np.max(abs(bounds),axis=1));near=np.asarray(m.tree.query_ball_point(ww,m.rmax+rad+.00001),int);poss=near[np.linalg.norm(m.c[near]-ww,axis=1)<=m.r[near]+rad+.00001];region=bool(len(poss) and faces[poss].all());base.update(task_region=int(region),qualified_hit=int(region and vv['measurement_valid']),oracle_witness_lo_mm=R0['surface_range_lo_mm'],oracle_witness_hi_mm=R0['surface_range_hi_mm']);
                        if np.isfinite(ref).all():
                            box=bounds+((ww-ref)[:,None]);er=np.linalg.norm(np.max(abs(box),axis=1))*1000;base.update(target_error_hi_mm=er,target_5mm=int(region and er<=5))
                        if vv['measurement_valid']:tok[7:]=[vv['center_range_est_m'],1,1]
                        status='local_measured_hit' if base['qualified_hit'] else 'non_task_or_invalid_contact';base['non_target_collision']='unconfirmed_task_region' if not region else 'none_observed'
                    else:status='ambiguous_terminal_geometry'
            base.update(status=status,steps=probes,fk_samples=len(Q),wall_compute_ms=1000*(time.monotonic()-start));base['guard_stop']=int('guard' in status or 'collision' in status);base['invalid_or_ambiguous']=1-base['measurement_valid'];base['end_q_hash']=hashlib.sha256(q.tobytes()).hexdigest();rows.append(base);np.savez_compressed(d/(key+'.npz'),Q=Q,tip=Tip,origin=o,direction=dire,reference_ray_gt=ref,measurement_bracket_T=T,event10=tok,t_base_from_optical=B,**ev)
        sk.close()
    assert len(rows)==20;pairs=[]
    for n in range(10):
        a,b=rows[n],rows[n+10];ok=all(x['measurement_valid'] and (not x['actual_geometric_contact'] or x['task_region']) for x in [a,b]);gap=max(0,a['center_lo_m']-b['center_hi_m'],b['center_lo_m']-a['center_hi_m'])*1000 if ok and a['qualified_hit'] and b['qualified_hit'] else 0;info=ok and (a['qualified_hit']!=b['qualified_hit'] or gap>6);pairs.append(dict(command=n+1,joint_valid=int(ok),reliable=int(info),range_difference_lower_mm=gap))
    write(d/(stage+'_results.csv'),rows);write(d/(stage+'_pairs.csv'),pairs);good=sum(r['preposition'] for r in rows)>=14 and min(sum(r['qualified_hit'] for r in rows if r['state']==s) for s in (0,1))>=3 and any(p['reliable'] for p in pairs);print(i,stage,'pre',sum(r['preposition'] for r in rows),'contacts',sum(r['actual_geometric_contact'] for r in rows),'qualified',sum(r['qualified_hit'] for r in rows),'gate',good,flush=True);return rows,good

def main():
    rr=[];dec=[]
    for i in range(130,134):
        f=freeze(i);r,go=execute(i,'oracle');rr.extend(r);dec.append(dict(identity=i,phase='oracle',passed=int(go),status='executed'))
        if not go:dec.append(dict(identity=i,phase='deployable',passed='',status='not_run_oracle_gate'));break
        r,go=execute(i,'deployable');rr.extend(r);dec.append(dict(identity=i,phase='deployable',passed=int(go),status='executed'))
        if not go:break
    write(O/'robot_results.csv',rr);write(O/'robot_gates.csv',dec)
if __name__=='__main__':main()
