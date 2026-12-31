from contact04 import *
from collections import defaultdict,Counter

def main():
    rr=rows(OUT/'robot_oracle_results.csv');cases=[r for r in rr if r['identity']=='M130'];r=Robot(XML);out=[];checks=[];d=LOCAL/'oracle_M130';safety_overrides=0
    for s in (0,1):
        G=np.load(d/f'gt_s{s}.npz');skin=Skin(W/'TouchPrompt_GitHub',G['v'],G['F']);
        for item in [x for x in cases if x['state']==str(s) and x['executed']=='1']:
            k=int(item['command']);z=np.load(d/f's{s}_cmd{k}.npz');Q=z['Q'];moved=0;first='none';step='';errbox=z['error_box'] if 'error_box' in z.files else None
            for j,(a,b) in enumerate(zip(Q[:-1],Q[1:])):
                n=max(1,int(np.ceil(np.max(abs(b-a))/.018)))
                for u in np.arange(1,n+1)/n:
                    r.set(a+u*(b-a));moved+=1;p=r.pos();ax=r.axis();other,_=skin.nearest(r.d.geom_xpos[r.other]);ds,_=skin.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*ax)
                    first='self_collision' if r.collision() else 'other_link_guard' if np.any(other<=r.m.geom_rbound[r.other]) else 'finger_contact' if ds.min()<=r.rad else 'capsule_sampling_guard' if ds.min()-r.rad<=r.half/14 else 'none'
                    if first!='none':step=f'{j}+{u:.8f}';break
                if first!='none':break
            item['original_rollout_status']=item.get('original_rollout_status') or item['status'];item['legacy_path_audit']=first;item['legacy_first_sample']=step
            if first not in ('none','finger_contact') and item['actual_contact']=='1':
                item.update(status='retained_intermediate_'+first,effective_hit='0',actual_contact='0',valid='0',surface_range_lo_mm='',surface_range_hi_mm='',target_error_mm='');safety_overrides+=1
            if item['actual_contact']=='1' and errbox is not None:
                lo=np.maximum(0,np.maximum(errbox[:,0],-errbox[:,1]));item['target_error_lower_mm']=1000*np.linalg.norm(lo)
            out.append(dict(state=s,command=k,archived_oracle_status=item['original_rollout_status'],guard_check_at_max_0p018_rad=first,first_sample=step,micro_samples_visited=moved,final_status=item['status']))
        skin.close()
    for k in range(1,11):
        x,y=[next(v for v in cases if v['state']==str(s) and v['command']==str(k)) for s in [0,1]];meas=all(r['actual_contact']=='1' and r['surface_range_lo_mm'] for r in (x,y));lb=max(0.,float(x['surface_range_lo_mm'])-float(y['surface_range_hi_mm']),float(y['surface_range_lo_mm'])-float(x['surface_range_hi_mm'])) if meas else None;valid=all(r['valid']=='1' for r in (x,y));info=valid and (x['effective_hit']!=y['effective_hit'] or lb is not None and lb>6)
        for v in (x,y):v.update(jointly_valid=int(valid),informative=int(info))
        checks.append(dict(command=k,physical_both_hit=int(bool(meas)),range_difference_lower_mm=lb,physical_range_difference_gt6=int(lb is not None and lb>6),target_qualified_jointly_valid=int(valid),target_qualified_informative=int(info)))
    write(LOCAL/'oracle_guard_audit.csv',out);write(OUT/'figure_assets/oracle_pose_pairs.csv',checks);write(OUT/'robot_oracle_results.csv',rr)
    vis=rows(OUT/'visibility_ladder_results.csv');err=rows(OUT/'visual_error_decomposition.csv');obs=rows(OUT/'ideal_probe_observability.csv');events=rows(LOCAL/'probe_events.csv');assert (len(vis),len(err),len(obs),len(events))==(160,1280,1600,4800);old={ (r['identity'],r['state'],r['method']):r for r in rows(S2/'metric_alignment_results.csv') if r['method'] in ['G0','G1']};v3=max(abs(float(r['root_mm'])-float(old[r['identity'],r['state'],r['method']]['root_translation_mm'])) for r in err if r['level']=='V3' and r['method'] in ['G0','G1']);assert v3<.05
    vals=rows(OUT/'figure_assets/hypothesis64.csv');oldh={(r['identity'],r['state']):r for r in rows(S3/'hypothesis_coverage.csv') if r['K']=='64'};assert all(r['joint_coverage_pass']==oldh[r['identity'],r['state']]['joint_coverage_pass'] for r in vals if r['level']=='V3')
    E={(r['identity'],r['level'],r['geometry'],r['command'],r['source']):r for r in events};assert len(E)==4800;maxerr=0
    for v in obs:
        x,y=(E[v['identity'],v['level'],v['geometry'],v['command'],s] for s in ['GT0','GT1']);assert bool(int(v['joint_valid']))==all(r['valid']=='1' for r in (x,y));both=x['hit']==y['hit']=='1';diff=max(0.,float(x['range_lo_m'])-float(y['range_hi_m']),float(y['range_lo_m'])-float(x['range_hi_m'])) if both else 0.;assert int(v['informative'])==int(v['hit_disagreement'])+int(diff>.006);maxerr=max(maxerr,abs(diff*1000-float(v['range_diff_lower_mm'])))
    assert maxerr<1e-7;print('historical G0/G1 V3 root max delta mm',v3,'original->protected overrides',safety_overrides,'pose pairs',[(x['command'],x['range_difference_lower_mm']) for x in checks if x['physical_both_hit']]);write(LOCAL/'audit_summary.csv',[dict(visual_scenes=len(vis),repair_rows=len(err),joint_pairs=len(obs),individual_events=len(events),V3_root_recheck_max_delta_mm=v3,old_guard_overrides=safety_overrides,finite_checks_pair_delta_max_mm=maxerr)])
if __name__=='__main__':main()
