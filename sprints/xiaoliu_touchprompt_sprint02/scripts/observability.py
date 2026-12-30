"""Same-command swaps and leave-one-identity-out probe-only endpoint decoding. No neural training."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from metric import dump

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def ridge(x,y,xt):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-6]=1.;X=(x-mu)/sd;Xtest=(xt-mu)/sd;ym=y.mean(0);return Xtest@X.T@np.linalg.solve(X@X.T+np.eye(len(x))*5,y-ym)+ym

def main(o):
    root=o/'local_evidence';p=json.loads((o/'frozen_protocol.json').read_text());ids=p['robot_ids'];at=read(root/'attempts.csv');assert len(at)==len(ids)*2*4*10;out=[];pairs=[];decoder=[];gate={}
    for pi,policy in enumerate(('P0','P1','P2','P3')):
        ar=[];ys=[];groups=[];cmd=[];flags=[];swap=[];valid_only=[];means=[];tests=[];hold=[]
        for i in ids:
            d=root/f'M{i:03}';a,b=[np.load(d/f'reach_state{st}.npz') for st in (0,1)];t0=a['measured_optical'][pi];t1=b['measured_optical'][pi];assert np.array_equal(t0[:,:7],t1[:,:7]);np.testing.assert_array_equal(a['T_base_from_optical'],b['T_base_from_optical']);valid=(t0[:,9]>0)&(t1[:,9]>0);hd=(t0[:,8]!=t1[:,8])&valid;rd=(abs(t0[:,7]-t1[:,7])>.006)&(t0[:,8]>0)&(t1[:,8]>0)&valid;inform=hd|rd;flags.append(bool(inform.any()));
            for k in range(10):pairs.append(dict(identity=f'M{i:03}',policy=policy,attempt=k+1,same_command=True,jointly_valid=int(valid[k]),valid0=int(t0[k,9]),valid1=int(t1[k,9]),hit0=int(t0[k,8]),hit1=int(t1[k,8]),correct_range_state0_m=t0[k,7],swapped_range_state0_m=t1[k,7],informative=int(inform[k])))
            for st,(mine,alt,z) in enumerate(((t0,t1,a),(t1,t0,b))):
                # Outcome-aborted slots are masked symmetrically in both states; neither shape nor visual input enters the probe decoder.
                feat=lambda t:np.r_[t[:,8]*valid,t[:,7]*valid,valid.astype(float)]; ar.append(feat(mine));swap.append(feat(alt));valid_only.append(valid.astype(float));cmd.append(np.r_[mine[:,:7].ravel(),valid.astype(float)]);ys.append(z['endpoints_optical'].ravel());groups.append(i)
            out.append(dict(scope='paired_pose',identity=f'M{i:03}',policy=policy,attempts=20,paired_commands=10,jointly_valid=int(valid.sum()),informative_pairs=int(inform.sum()),informative_per_all=inform.mean(),both_hit_range_diff_6mm=int(rd.sum()),hit_disagreement=int(hd.sum())))
        y=np.array(ys);group=np.array(groups);x=np.array(ar);xs=np.array(swap);xc=np.array(cmd);xv=np.array(valid_only); pooled={k:[] for k in ('probe','swapped','command_valid','valid_only','training_mean')}
        for i in ids:
            test=group==i;tr=~test;pred={'probe':ridge(x[tr],y[tr],x[test]),'swapped':ridge(x[tr],y[tr],xs[test]),'command_valid':ridge(xc[tr],y[tr],xc[test]),'valid_only':ridge(xv[tr],y[tr],xv[test]),'training_mean':np.repeat(y[tr].mean(0,keepdims=True),2,axis=0)}
            for typ,v in pred.items():
                e=np.linalg.norm((v-y[test]).reshape(2,2,3),axis=2)*1000;pooled[typ].append(e.mean());decoder.append(dict(policy=policy,held_out_identity=f'M{i:03}',mode=typ,endpoint_mean_mm=e.mean(),state0_mm=e[0].mean(),state1_mm=e[1].mean()))
        def summarize(rs,st):
            su=lambda k:sum(int(r[k]) for r in rs); n=len(rs);return dict(scope='execution',identity='all_robot_development',state=st,policy=policy,attempts=n,preposition=su('preposition'),effective_hits=su('effective_hit'),complete_misses=su('complete_miss'),collisions=su('collision'),guard_stops=su('guard'),failures=su('failed'),ik_endpoint_solutions=su('ik_endpoint_solved'),home_solutions=su('home_solved'),multistart_rescues=su('multistart_rescue'),ideal_hits=su('ideal_ray_hit'),reach_rate=su('preposition')/n,effective_hit_rate=su('effective_hit')/n,full_miss_rate=su('complete_miss')/n,collision_rate=su('collision')/n,guard_rate=su('guard')/n,failure_rate=su('failed')/n)
        rs=[r for r in at if r['policy']==policy];stats=[summarize([r for r in rs if r['state']==str(st)],st) for st in (0,1)];ALL=summarize(rs,'both');out+=stats+[ALL];assert ALL['effective_hits']+ALL['complete_misses']+ALL['failures']==ALL['attempts'];errs={k:float(np.mean(v)) for k,v in pooled.items()};out.append(dict(scope='LOIO_endpoint',policy=policy,identities=len(ids),**{k+'_mm':v for k,v in errs.items()}));reach=ALL['reach_rate']>=.70 and all(u['effective_hit_rate']>=.30 for u in stats);obs=reach and np.mean(flags)>=.5 and errs['probe']<min(errs['training_mean'],errs['command_valid']);gate[policy]=dict(reach=bool(reach),observability=bool(obs),informative_identities=sum(flags),metrics=ALL,each_state_hits=[u['effective_hits'] for u in stats],endpoint_mm=errs)
    dump(o/'probing_observability.csv',out);dump(root/'paired_observations.csv',pairs);dump(o/'figure_assets/endpoint_loio.csv',decoder);(root/'observable_gate.json').write_text(json.dumps(gate,indent=2));print([(k,v['each_state_hits'],v['informative_identities'],v['reach'],v['observability']) for k,v in gate.items()])
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
