from fixed04 import *
from touchprompt.geometry import ray

def target(sk,mesh,o,d,L):
    h,b=ray(mesh.v,mesh.f,o[None],d[None]);
    if h[0]<0:return None
    x=(mesh.tri[h[0]]*b[0,:,None]).sum(0);return x if 0<=(x-o)@d<=L else None

def pilot(i):
    case=S2/f'local_evidence/M{i}';outdir=LOCAL/f'oracle_M{i}';outdir.mkdir(exist_ok=True);z=np.load(case/'metric.npz');B=np.load(case/'planner.npz')['T_base_from_optical'];r=Robot(XML);home=r.home[r.a].copy();r.set(home);p0=r.pos();dire=r.axis();meshes=[Mesh(g@B[:3,:3].T+B[:3,3],z['faces']) for g in z['truth']];skins=[Skin(W/'TouchPrompt_GitHub',m.v,m.f) for m in meshes];commands=[];candidates=[];out=[]
    for st,(m,sk) in enumerate(zip(meshes,skins)):
        normal=np.cross(m.tri[:,1]-m.tri[:,0],m.tri[:,2]-m.tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-16);order=np.argsort(np.linalg.norm(m.c-p0-.075*dire,axis=1));chosen=[];n=0
        for f in order[::4]:
            t=m.c[f];o=t-.060*dire
            if abs(normal[f]@dire)<.65 or any(np.linalg.norm(t-u)<.015 for u in chosen):continue
            if n>=100 or len(chosen)==5:break
            n+=1;ref=target(sk,m,o,dire,.11);why='occluded_or_not_first';ok=False
            if ref is not None and np.linalg.norm(ref-t)<.001 and abs(m.winding(o))<.01:
                q,_,_=r.ik(o,dire,home);why='pre_ik_failed'
                if q is not None:
                    r.set(q);why='pre_endpoint_collision'
                    if not r.collision():
                        dest,_,_=r.ik(t-(r.half+r.rad)*dire,dire,q);why='target_ik_failed'
                        if dest is not None:r.set(dest);ok=not r.collision();why='selected' if ok else 'target_endpoint_collision'
            candidates.append(dict(identity=f'M{i}',source_state=st,rank=n,face=int(f),reason=why))
            if ok:chosen.append(t.copy());commands.append((5*st+len(chosen),o.copy(),dire.copy(),.11,st))
    write(outdir/'candidates.csv',candidates);np.savez_compressed(outdir/'commands.npz',id=[c[0] for c in commands],origin=[c[1] for c in commands],direction=[c[2] for c in commands],travel=[c[3] for c in commands],source_state=[c[4] for c in commands],B=B)
    for st,(m,sk) in enumerate(zip(meshes,skins)):
        safe=Safety(r,m,sk);np.savez_compressed(outdir/f'gt_s{st}.npz',v=m.v,F=m.f)
        for n in range(1,11):
            row=dict(scene='historical_fixed_placement',identity=f'M{i}',state=st,command=n,method='direct',oracle='GT_surface_known',status='no_eligible_target',reason='',effective_hit=0,target_error_mm='',valid=0,actual_contact=0,executed=0,preposition=0,surface_range_lo_mm='',surface_range_hi_mm='');cmd=next((c for c in commands if c[0]==n),None)
            if cmd is None:out.append(row);continue
            _,o,d,L,_=cmd;row['executed']=1;q=home.copy();r.set(q);Q=[q.copy()];P=[r.pos()];ref=target(sk,m,o,d,L);status,clear=safe.clearance(q,np.zeros(7));ev={};oldguard=False
            if status=='clear' and not clear:status='initial_uncertain'
            if status=='clear':
                for k,goal in enumerate([o]+[o+l*d for l in np.linspace(.002,L,55)]):
                    dest,_,_=r.ik(goal,d,q,70 if k==0 else 32)
                    if dest is None:status='pre_ik_failed' if not k else 'probe_ik_failed';break
                    stop=safe.certify(q,dest)
                    if stop!='clear':status=stop;break
                    r.set(dest);p=r.pos();ax=r.axis();Q.append(dest.copy());P.append(p);ds,_=sk.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*ax);q=dest
                    if not k:
                        R,_=run_trace(r,np.array(Q),sk,m,o,d,np.array(P))
                        if R['status']!='no_certified_crossing':status='pre_contact_or_uncertain';break
                    if ds.min()-r.rad<=r.half/14:
                        if ds.min()>r.rad:status='capsule_sampling_guard';oldguard=True;break
                        status='finger_contact' if k else 'pre_finger_contact';break
                    if not k:row['preposition']=1
                else:status='probe_complete'
                if status in ['probe_complete','finger_contact'] and len(Q)>1:
                    R,info=run_trace(r,np.array(Q),sk,m,o,d,np.array(P));ev.update(info);row['actual_contact']=int('motion_width_mm' in R)
                    if status=='probe_complete':status='complete_miss' if R['status']=='no_certified_crossing' else 'unsampled_or_uncertain_contact';row['valid']=int(status=='complete_miss')
                    elif R['status']=='pass' and ref is not None:
                        row.update(surface_range_lo_mm=R['surface_range_lo_mm'],surface_range_hi_mm=R['surface_range_hi_mm']);r.set(info['bracket_Q'][0]);p=r.pos();ax=r.axis();width=R['motion_width_mm']/1000;bb=np.array([witness(m,p,ax,r.half,r.rad,width,ref,e) for e in np.eye(3)]);error=np.linalg.norm(np.max(np.abs(bb),axis=1))*1000;row['target_error_mm']=error;ev.update(reference_ray_skin=ref,error_box=bb);ok=bool(error<=5);status='verified_contact' if ok else 'contact_target_error';row.update(valid=int(ok),effective_hit=int(ok))
                    else:status='contact_not_localized_or_range_unresolved'
            row['status']=status;row['reason']='no rollback or guard-to-hit relabel';row['samples']=len(Q);ev.update(Q=np.array(Q),tip=np.array(P),origin=o,direction=d,independent_target=ref if ref is not None else np.full(3,np.nan));np.savez_compressed(outdir/f's{st}_cmd{n}.npz',**ev);out.append(row)
    for sk in skins:sk.close()
    useful=0
    for n in range(10):
        a,b=out[n],out[n+10];pair=bool(a['valid'] and b['valid']);dis=bool(pair and (a['effective_hit']!=b['effective_hit'] or a['effective_hit'] and max(a['surface_range_lo_mm']-b['surface_range_hi_mm'],b['surface_range_lo_mm']-a['surface_range_hi_mm'])>6));useful+=dis
        for rr in (a,b):rr.update(jointly_valid=int(pair),informative=int(dis))
    counts=[sum(r['effective_hit'] for r in out if r['state']==s) for s in (0,1)];print('A3',i,len(commands),counts,useful,flush=True);return out,min(counts)>=3 and useful>=1

def main():
    fixture=rows(LOCAL/'fixture/attempts.csv');old=rows(OUT/'first_contact_validation.csv');assert all(r['status']=='pass' for r in old) and all(any(r['command']==str(n) and r['status']=='verified_contact' for r in fixture) for n in [1,2]);out=list(fixture);a,go=pilot(130);out+=a
    if go:
        for i in (131,132,133):more,_=pilot(i);out+=more
    else:out.append(dict(scene='historical_fixed_placement',identity='M131-M133',method='not_run',status='blocked_by_M130_gate',effective_hit=''))
    write(OUT/'robot_oracle_results.csv',out)
if __name__=='__main__':main()
