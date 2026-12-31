from base05 import *
from collections import defaultdict,Counter

REG=['all','visible','hidden','external_hidden','task','uncontacted'];COL=['level','geometry','method','budget','condition'];IDS=[f'M{i}' for i in range(130,150)]

def main():
    allrows=[];checks=[]
    for i in range(130,150):
        d=case(i);allrows+=read(d/'ideal.csv');checks+=read(d/'feature_replay.csv')
    assert len(checks)==80 and len({(r['identity'],r['level'],r['state']) for r in checks})==80;assert max(float(r['replay_max_m']) for r in checks)<.002;assert len(set(r['rgb_hash'] for r in checks))==80
    keys=[tuple(r[k] for k in ['identity','state','level','geometry','budget','condition','method','seed']) for r in allrows];assert len(set(keys))==len(keys)==47520
    for r in allrows:
        if r['status'].startswith(('incompatible','no_range_ablation')):assert not r['all_mm']
    write(O/'ideal_model_results.csv',allrows);write(Figs/'feature_checks.csv',checks);supp=read(O/'ideal_supplement_controls.csv');groups=defaultdict(lambda:defaultdict(list));timing=defaultdict(list);unsupported=Counter();rng=np.random.default_rng(505);draw=rng.integers(0,20,(2000,20));summary=[];effects=[];byid=[];scores={}
    for r in allrows+supp:
        k=tuple(r[v] for v in COL)
        if not r['all_mm']:unsupported[k]+=1;continue
        groups[k][r['identity']].append([float(r[x+'_mm']) if r[x+'_mm']!='' else np.nan for x in REG]);
        if r.get('compute_ms','')!='' and r.get('reused','0')=='0':timing[k].append(float(r['compute_ms']))
    for k,gs in groups.items():
        assert set(gs)==set(IDS);a=np.array([np.mean(gs[i],axis=0) for i in IDS]);scores[k]=a;summary.append(dict(zip(COL,k))|dict(identities=20,effective_times=len(timing[k]),median_compute_ms=np.median(timing[k]) if timing[k] else '',**{m+'_mm':a[:,j].mean() if np.isfinite(a[:,j]).all() else '' for j,m in enumerate(REG)}));
        for i,v in zip(IDS,a):byid.append(dict(zip(COL,k))|dict(identity=i,**{m+'_mm':v[j] if np.isfinite(v[j]) else '' for j,m in enumerate(REG)}))
    for k,a in scores.items():
        if k[-1] not in ['correct','joint_correct']:continue
        for typ,other in [('swap_minus_correct',(*k[:-1],'swapped' if k[-1]=='correct' else 'joint_swapped')),('G1_minus_correct',(k[0],k[1],'SAM_G1',k[3],k[-1]))]:
            if other not in scores:continue
            df=scores[other]-a
            for j,m in enumerate(REG):
                vals=df[:,j];ok=np.isfinite(vals)
                if not ok.all():continue
                ci=np.percentile(vals[draw].mean(1),[2.5,97.5]);effects.append(dict(zip(COL,k))|dict(comparison=typ,region=m,unit='mm',mean=vals.mean(),ci_low=ci[0],ci_high=ci[1],identity_n=len(vals)))
    write(Figs/'method_summary.csv',summary);write(Figs/'paired_effects.csv',effects);write(Figs/'by_identity.csv',byid);write(Figs/'unsupported_cells.csv',[dict(zip(COL,k))|dict(unscored_rows=v) for k,v in unsupported.items()]);print('primary',[(x['comparison'],x['mean'],x['ci_low'],x['ci_high']) for x in effects if all(x[k]==v for k,v in dict(level='V1',method='K2long',geometry='ray',budget='10',condition='correct',region='uncontacted').items())]);print('P2 metric',[(x['comparison'],x['mean'],x['ci_low'],x['ci_high']) for x in effects if all(x[k]==v for k,v in dict(level='V1',method='P2-Hybrid-Metric',geometry='ray',budget='10',condition='correct',region='uncontacted').items())]);
    bank=make_eventbank();dis=[]
    for lv in ['V1','V0']:
        for geom in ['ray','capsule']:
            X=np.concatenate([bank[i,lv,geom].reshape(-1,10) for i in range(130,150)]);ok=X[:,9]>.5;hit=ok&(X[:,8]>.5);dis.append(dict(level=lv,geometry=geom,attempts=len(X),valid=int(ok.sum()),hits=int(hit.sum()),stroke_m=np.median(X[ok,6]),travel_valid_m=np.median(X[ok,7]),travel_hit_m=np.median(X[hit,7])))
    write(Figs/'event_distribution.csv',dis)
if __name__=='__main__':main()
