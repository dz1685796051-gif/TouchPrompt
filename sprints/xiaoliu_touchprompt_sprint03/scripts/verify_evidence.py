import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from check_p2 import check
ROOT=Path(__file__).resolve().parents[1];ev=ROOT/'local_evidence'

def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def main(w,s2):
    a=s2/'local_evidence';check(a/'attempts.csv',ROOT/'figure_assets/p2_archived_stops.csv');sys.path.insert(0,str(s2/'scripts'));from robot import Skin
    fr=rows(ROOT/'failure_attribution.csv');cov=rows(ROOT/'hypothesis_coverage.csv');tests=[];narrow=[];pair_count=0
    atlas=np.load(a/'workspace.npz');rad,half=atlas['probe_size'];B=atlas['T_base_from_optical'];home=atlas['home'][atlas['arm_qposadr']]
    for name in ['M130','M131','M132','M133']:
        case=a/name;z=np.load(case/'metric.npz');v,j,gold,gj,h=(z[k] for k in ['G1_mesh','jraw','truth','gt_joint','hidden_idx']);H=z['G1_matrix'];Z=np.load(ev/(name+'_visual_pool.npz'));V,J,accept,io,mae=(Z[k] for k in ['vertices','joints','accepted','silhouette_iou','visible_depth_mae_m']);assert np.max(abs(v-V[0]))<.002 and np.max(abs(j@H[:3,:3].T+H[:3,3]-J[0]))<.002
        np.testing.assert_array_equal(accept,(io>=io[0]-.01)&(mae<=mae[0]+.002)&np.isfinite(mae));t0,t1=[np.load(case/f'reach_state{s}.npz') for s in (0,1)];np.testing.assert_array_equal(t0['measured_optical'][:,:,:7],t1['measured_optical'][:,:,:7]);pair_count+=40
        for st,t in enumerate([t0,t1]):
            np.testing.assert_allclose(t['T_base_from_optical'],B,rtol=0,atol=0);np.testing.assert_array_equal(t['q_arm'][t['offsets'][:-1]],np.tile(home,(40,1)))
            for r in [r for r in cov if r['identity']==name and int(r['state'])==st]:
                n=int(r['K']);ix=np.nonzero(accept[1:n+1])[0]+1;assert len(ix)==int(r['retained']);base=np.mean(np.linalg.norm(V[0,h]-gold[st,h],axis=1));err=np.array([np.mean(np.linalg.norm(V[k,h]-gold[st,h],axis=1)) for k in ix]);ends=np.array([np.linalg.norm(J[k,[20,4]]-gj[st,[20,4]],axis=1).max() for k in ix]);assert np.any((err<base)&(ends<=.145))==bool(int(r['joint_coverage_pass']));np.testing.assert_allclose(1000*err.min(),float(r['best_whole_hidden_mm']),atol=.001);tests.append((name,st,n))
            for r in [r for r in fr if r['identity']==name and int(r['state'])==st and 'capsule_sampling_guard' in r['status']]:
                k=['P0','P1','P2','P3'].index(r['policy'])*10+int(r['attempt'])-1;e=np.load(case/f'trajectory_state{st}.npz')['T_base_from_probe'][t['offsets'][k+1]-1];skin=Skin(w/'TouchPrompt_GitHub',gold[st]@B[:3,:3].T+B[:3,3],z['faces']);dist,_=skin.nearest(e[:3,3]+np.linspace(-half,half,8193)[:,None]*e[:3,2]);skin.close();upper=float(dist.min()-rad);lower=upper-half/8192;gap=float(r['gap_m']);expected='conservative_false_alarm_at_stored_configuration' if lower>.0005 else 'confirmed_collision' if upper<-.0005 else 'indeterminate_keep_guard';narrow.append(dict(identity=name,state=st,policy=r['policy'],attempt=r['attempt'],lower_m=lower,upper_m=upper,gjk_m=gap,fine_axis_verdict=expected,agrees=expected==r['guard_verdict']))
    with (ev/'independent_capsule_bounds.csv').open('w',newline='') as f:
        d=csv.DictWriter(f,narrow[0].keys());d.writeheader();d.writerows(narrow)
    result=dict(paired_commands_checked=pair_count,coverage_rows_recomputed=len(tests),capsule_guards_crosschecked=len(narrow),capsule_disagreements=sum(not r['agrees'] for r in narrow));(ev/'evidence_checks.json').write_text(json.dumps(result,indent=2));print(result);assert not result['capsule_disagreements']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('sprint02',type=Path);a=p.parse_args();main(a.workspace,a.sprint02)
