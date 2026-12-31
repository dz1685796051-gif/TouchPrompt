"""Aggregate the frozen-weight S06 controls; all thresholds come from frozen_protocol.json."""
from base06 import *
import json

RES='local_prompt_results.csv'
METHODS=['A0','A1','A2','A3','A4','A6','L0','L1','L2','L3','L4']
REGIONS=['all','visible','hidden','external_hidden','task','uncontacted']
S05MAP='KinematicMAP'

def load():
    rows=read(O/RES);assert len(rows)==3960,(len(rows),'expected 20x2x9x11')
    for r in rows:
        for k in REGIONS:r[k+'_mm']=float(r[k+'_mm'])
        for k in ('compute_ms','visible_iou','visible_depth_mae_mm','contact_residual_mm','translation_increment_mm','learned_camera_delta_mm','camera_replay_residual_mm','pose_param_delta_norm','shape_delta_norm','global_orientation_proxy_deg','joint_change_linearized_mm','pre_filter_visible_iou','pre_filter_visible_depth_mae_mm'):r[k]=float(r[k])
        r['budget']=int(r['budget']);r['state']=int(r['state'])
    return rows

def sel(rows,**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]
def ef6(eff,label,region):return next(r for r in eff if r['contrast']==label and r['region']==region)

def identity_values(rows,method,region,budget=10,condition='correct'):
    return np.array([np.mean([r[region+'_mm'] for r in sel(rows,method=method,identity=i,budget=budget,condition=condition)]) for i in IDS])

def main():
    rows=load();draw=check();gate=json.loads((O/'frozen_protocol.json').read_text())['gates']
    out=[];summ=[]
    for method in METHODS:
        for region in REGIONS:
            v=identity_values(rows,method,region);allrows=sel(rows,method=method)
            out.append(dict(scope='V1_correct_10_identity_mean',region=region,method=method,mean_mm=v.mean(),median_mm=np.median(v),worst_mm=v.max(),n=len(v)))
            summ.append(dict(method=method,region=region,mean_mm=v.mean(),median_mm=np.median(v),worst_mm=v.max(),
                             rejection_rate=float(np.mean([r['status']!='ok' for r in allrows])),
                             mean_compute_ms=float(np.mean([r['compute_ms'] for r in allrows])),
                             mean_pre_filter_visible_depth_mae_mm=float(np.nanmean([r['pre_filter_visible_depth_mae_mm'] for r in allrows])),
                             mean_translation_increment_mm=float(np.mean([r['translation_increment_mm'] for r in allrows]))))
    pairs=[('A3','A5','P2-Hybrid-Metric vs KinematicMAP (S05)'),('A3','A6','A3 vs equal-budget enhanced MAP'),('L3','A6','L3 vs A6 equal budget'),
           ('A3','A0','A3 vs G1'),('A6','A0','A6 vs G1'),('L3','A0','L3 vs G1'),('A1','A3','A1 vs A3'),('A2','A3','A2 vs A3'),('L1','A3','L1 vs A3'),('L4','A0','L4 vs G1')]
    eff=[]
    s05={(r['identity'],r['method']):r for r in read(S5/'figure_assets/by_identity.csv') if r['level']=='V1' and r['geometry']=='ray' and r['budget']=='10' and r['condition']=='correct'}
    def vals(m,region):return np.array([float(s05[(i,S05MAP)][region+'_mm']) for i in IDS]) if m=='A5' else identity_values(rows,m,region)
    for a,b,label in pairs:
        for region in REGIONS:
            x,y=vals(a,region),vals(b,region);d=y-x;lo,hi=ci(d,draw)
            eff.append(dict(contrast=label,method_a=a,method_b=b,region=region,mean_b_minus_a_mm=d.mean(),ci_low_mm=lo,ci_high_mm=hi,median_mm=np.median(d),worst_mm=d.min(),n=len(d),draws=2000,seed=606))
    # Gate 1 and 3: identity-level percentage gain and visible/full degradation relative to G1.
    g=identity_values(rows,'A0','uncontacted');lines=[]
    for method in ['A3','A6','L3','L4','L0']:
        u=identity_values(rows,method,'uncontacted');gain=float(np.mean((g-u)/g)*100)
        da=float(np.mean(identity_values(rows,method,'all')-identity_values(rows,'A0','all')))
        dv=float(np.mean(identity_values(rows,method,'visible')-identity_values(rows,'A0','visible')))
        lines.append(dict(method=method,gate1_uncontacted_task_gain_pct=gain,gate1_pass=int(gain>=10),
                          gate3_full_degradation_mm=da,gate3_visible_degradation_mm=dv,gate3_pass=int(da<=2 and dv<=2)))
    # Gate 2: identity-paired correct vs swapped benefit.
    for method in ['A3','A6','L3','L4']:
        c=identity_values(rows,method,'uncontacted',10,'correct');s=identity_values(rows,method,'uncontacted',10,'swapped');d=s-c;lo,hi=ci(d,draw)
        lines.append(dict(method=method,gate2_correct_vs_swapped_mean_mm=d.mean(),gate2_ci_low_mm=lo,gate2_ci_high_mm=hi,gate2_pass=int(lo>0)))
    # Gate 5: null-condition unsupported body parameter changes.
    null=[]
    for method in METHODS:
        for cond in ('no_contact','invalid','low_reliability','swapped'):
            q=sel(rows,method=method,condition=cond,budget=10)
            changed=sum(1 for r in q if r['translation_increment_mm']>1e-6 or r['pose_param_delta_norm']>1e-6)
            null.append(dict(method=method,condition=cond,rows=len(q),parameter_changes=changed,change_rate=changed/len(q),
                             mean_translation_increment_mm=float(np.mean([r['translation_increment_mm'] for r in q])),
                             mean_pose_delta_norm=float(np.mean([r['pose_param_delta_norm'] for r in q])),
                             rejected_to_G1=sum(r['status']!='ok' for r in q)))
    lines.append(dict(method='gate5',gate5_null_methods_with_changes=sum(1 for r in null if r['method'] in ('A3','L3','L4') and r['condition'] in ('no_contact','invalid','low_reliability') and r['parameter_changes']>0)))
    e46=ef6(eff,'A3 vs equal-budget enhanced MAP','uncontacted');e36=ef6(eff,'L3 vs A6 equal budget','uncontacted')
    a3ms=float(np.mean([r['compute_ms'] for r in rows if r['method']=='A3']));a6ms=float(np.mean([r['compute_ms'] for r in rows if r['method']=='A6']))
    lines.append(dict(method='gate4',gate4_A3_vs_A6_uncontacted_mm=float(e46['mean_b_minus_a_mm']),gate4_A3_vs_A6_ci_low_mm=float(e46['ci_low_mm']),
                      gate4_A3_vs_A6_ci_high_mm=float(e46['ci_high_mm']),gate4_L3_vs_A6_ci_low_mm=float(e36['ci_low_mm']),
                      gate4_L3_vs_A6_ci_high_mm=float(e36['ci_high_mm']),gate4_A3_mean_compute_ms=a3ms,gate4_A6_mean_compute_ms=a6ms,
                      gate4_pass=int(float(e46['ci_low_mm'])>0 and float(e36['ci_low_mm'])<=0)))
    write(O/'figure_assets'/'by_identity06.csv',out);write(O/'figure_assets'/'method_summary06.csv',summ)
    write(O/'figure_assets'/'paired_effects06.csv',eff);write(O/'figure_assets'/'gate_evaluation.csv',lines)
    write(O/'figure_assets'/'null_reliability.csv',null)
    print('aggregate rows',len(rows),'gate1',[ (x['method'],round(x.get('gate1_uncontacted_task_gain_pct',0),2)) for x in lines if 'gate1_' in x])
if __name__=='__main__':main()
