"""Pool poses and seeds within subject before paired resampling. No bootstrap across frames."""
import argparse,csv,json,shutil
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np


def mean(v):return float(np.mean(v))
def dump(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(root):
    folder=root/'local_evidence/ideal'; spec=json.loads((root/'benchmark_protocol.json').read_text());data=defaultdict(lambda:defaultdict(list)); completed=defaultdict(list);qc=defaultdict(list);methods=set(); total=0; allids=set(); output=root/'ideal_results.csv'; counters=Counter();high=defaultdict(list)
    with output.open('w',newline='') as out:
        writer=None
        for p in sorted(folder.glob('*/complete.json')):
            meta=json.loads(p.read_text()); i=meta['identity'];s=meta['split'];assert i not in allids;allids.add(i);completed[s].append(i);qc[s].append(meta['visible_pair_difference_pixels']);
            with (p.parent/'scores.csv').open() as f:
                reader=csv.DictReader(f); group=list(reader); keys={(x['identity'],x['state'],x['route'],x['method'],x['seed'],x['budget'],x['condition']) for x in group};assert len(keys)==len(group)==meta['rows'];assert all(x['identity']==i and x['split']==s for x in group);assert len(group)==1000
                if writer is None:writer=csv.DictWriter(out,fieldnames=reader.fieldnames);writer.writeheader()
                writer.writerows(group);total+=len(group)
                for r in group:
                    b=int(r['budget']);k=(s,r['route'],r['method'],r['condition'],b);methods.add(r['method']);counters[(s,r['route'])]+=1
                    for metric in ('hidden_abs_pve_mm','hidden_root_pve_mm','untouched_abs_mm','camera_pve_mm','task_optical_mm','root_translation_mm','whole_similarity_rotation_deg','whole_similarity_scale','similarity_local_mm','root_relative_pose_mm','joint_abs_mm','endpoint_mm','hidden_normal_deg','visible_degradation_mm','algorithm_ms','simulated_hits'):
                        if r[metric]!='':data[k+(metric,)][i].append(float(r[metric]))
                    if r['route']=='B' and r['method']=='RGBD_common' and b==0 and r['condition']=='correct':high[(s,'init_overlap_pixels')].append(float(r['visible_pixels']));high[(s,'depth_ratio')].append(float(r['depth_ratio']));high[(s,'init_fallback')].append(int(r['init_status']!='rgbd'))
    assert len(completed['independent'])==spec['independent_ids']['count'] and len(completed['development'])==2
    val=lambda k:{i:mean(a) for i,a in data[k].items()};summary=[];contrasts=[]
    for k in sorted(data):
        s,route,method,cond,b,metric=k;v=list(val(k).values());summary.append(dict(split=s,route=route,method=method,condition=cond,attempt_budget=b,metric=metric,n_identities=len(v),mean=mean(v)))
    for s in completed:
        for route in ('B','A'):
            for b in spec['budgets_attempts']:
                for metric in ('hidden_abs_pve_mm','hidden_root_pve_mm','untouched_abs_mm','camera_pve_mm','task_optical_mm'):
                    for left,lc,right,rc in [('K1long','correct','K2long','correct'),('K2long','swapped','K2long','correct'),('K2long','no_contact','K2long','correct'),('K2long','command_only','K2long','correct'),('K2long','hit_only','K2long','correct'),('robust_surface_MAP','correct','K2long','correct'),('R1','correct','K2long','correct')]:
                        A=val((s,route,left,lc,b,metric));B=val((s,route,right,rc,b,metric));ids=sorted(set(A)&set(B));
                        if not ids:continue
                        delta=np.array([A[x]-B[x] for x in ids]);rnd=np.random.default_rng(260123);ci=np.quantile(delta[rnd.integers(0,len(ids),(4000,len(ids)))].mean(1),[.025,.975]);contrasts.append(dict(split=s,route=route,budget=b,metric=metric,left=f'{left}:{lc}',right=f'{right}:{rc}',positive_favors='right',n=len(ids),delta_mm=mean(delta),ci95_low_mm=float(ci[0]),ci95_high_mm=float(ci[1]),improved=int((delta>0).sum())))
    out=root/'figure_assets';out.mkdir(exist_ok=True);dump(out/'identity_macro.csv',summary);dump(out/'paired_ci.csv',contrasts)
    with (root/'representative_cases/reachable_M130/attempts.csv').open() as f: r=list(csv.DictReader(f));assert len(r)==10 and [int(x['attempt']) for x in r]==list(range(1,11))
    rr=[]
    for b in spec['budgets_attempts']:
        acts=r[:b];hit=sum(int(x['effective_hit']) for x in acts);ap=sum(int(x['approach_reached']) for x in acts);rr.append(dict(scope='human_kinematics_dev_same_mesh',identity='M130',state=0,budget=b,attempts=b,preposition_reached=ap,valid=sum(int(x['valid']) for x in acts),hits=hit,failures=sum(int(x['valid'])==0 for x in acts),misses=sum(x['status']=='miss' for x in acts),contact_or_guard_stops=sum(int(x['collision_or_guard']) for x in acts),reach_rate=ap/b if b else '',effective_hit_rate=hit/b if b else '',failure_rate=sum(int(x['valid'])==0 for x in acts)/b if b else '',time_ms=sum(float(x['elapsed_ms']) for x in acts),independent_performance='not_evaluated'))
    dump(root/'human_reach_summary.csv',rr)
    diag={'complete':{k:len(v) for k,v in completed.items()},'total_rows':total,'rgb_pair_pixel_difference':{s:{'min':min(v),'max':max(v),'mean':mean(v)} for s,v in qc.items()},'rgbd':{s:{k:mean(v) for (sp,k),v in high.items() if sp==s} for s in completed},'methods':sorted(methods),'reach':rr[-1]};(root/'local_evidence/summary.json').write_text(json.dumps(diag,indent=2));print(json.dumps(diag,indent=2));primary=[x for x in contrasts if x['split']=='independent' and x['route']=='B' and x['budget']==10 and x['metric'] in ('hidden_abs_pve_mm','untouched_abs_mm') and x['left'] in ('K1long:correct','K2long:swapped','robust_surface_MAP:correct')];print(json.dumps(primary,indent=2))
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
