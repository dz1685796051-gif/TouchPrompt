import csv
import numpy as np
from prepare42 import DEV, PRIVATE, R, MODES, CFG, SEED


def table(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def ci(values):
    a=np.array(values);a=a[np.isfinite(a)]
    if not len(a):return dict(estimate=None,lo95=None,hi95=None,identities=0)
    sample=np.random.default_rng(SEED).integers(len(a),size=(CFG['bootstrap'],len(a)));lo,hi=np.percentile(a[sample].mean(1),[2.5,97.5]);return dict(estimate=a.mean(),lo95=lo,hi95=hi,identities=len(a))


def run():
    with np.load(PRIVATE/'pred.npz') as z: names=list(z['names']);ids=z['ids'];ev=z['ev'];gt=z['gt'];err=abs(z['d']-gt)*1000;prob=z['p'];mode=z['mode'];vis=z['vis']
    active=np.isin(ev,[1,3]);two=ev==3;wrong=((prob>=.5)!=two).astype(float)*100;assert np.array_equal(np.unique(ids),DEV) and len(ids)==4000 and active.sum()==3993 and two.sum()==2772
    assert np.all(np.isfinite(err)==two[None,:]) and np.all(np.isfinite(prob)==active[None,:]) and np.isin(vis,[0,1,2]).all();groups={'all':np.ones(len(ids),bool),**{m:mode==j for j,m in enumerate(MODES)},**{f'visible_{j}':vis==j for j in range(3)}};pairs=CFG['primary']+CFG['attribution_and_visual_checks']; scores=[];gains=[];coverage=[];robust=[]
    for group,mask in groups.items():
        coverage.append(dict(group=group,events=mask.sum(),both_miss=(mask&(ev==0)).sum(),single_only=(mask&(ev==1)).sum(),simultaneous=(mask&(ev==2)).sum(),sequential=(mask&two).sum(),classified=(mask&active).sum()))
        for metric in ('MAE_mm','P90_mm','P95_mm','class_error_pct'):
            q=mask&(active if metric=='class_error_pct' else two);data=wrong if metric=='class_error_pct' else err;stat=np.mean if metric in ('MAE_mm','class_error_pct') else lambda x:np.percentile(x,int(metric[1:3])); v=np.array([[stat(arr[q&(ids==i)]) if (q&(ids==i)).any() else np.nan for i in DEV] for arr in data]);
            for n,a in zip(names,v):scores.append(dict(group=group,model=n,metric=metric,n=q.sum(),**ci(a)))
            for ca,re in pairs:
                c=names.index(ca);r=names.index(re);diff=v[r]-v[c];gains.append(dict(group=group,candidate=ca,reference=re,metric=metric,n=q.sum(),**ci(diff)))
                if group!='all' or metric!='MAE_mm':continue
                dif=data[r,q]-data[c,q];ti=ids[q];trim=[];best=[]
                for i in DEV:
                    x=dif[ti==i];k=int(np.ceil(.01*len(x)));trim.append(x[np.argsort(abs(x),kind='stable')[:-k]].mean());best.append(np.sort(x)[:-k].mean())
                loo=(diff.sum()-diff)/(len(diff)-1);ct=ci(trim);bt=ci(best);robust.append(dict(candidate=ca,reference=re,events=len(dif),event_win_pct=100*(dif>0).mean(),event_tie_pct=100*(dif==0).mean(),identity_wins=(diff>0).sum(),loo_min_mm=loo.min(),loo_max_mm=loo.max(),trim_abs1_mm=ct['estimate'],trim_abs_lo=ct['lo95'],trim_abs_hi=ct['hi95'],trim_best1_mm=bt['estimate'],trim_best_lo=bt['lo95'],trim_best_hi=bt['hi95']))
    for f,rows in [('scores.csv',scores),('paired.csv',gains),('coverage.csv',coverage),('influence.csv',robust)]:table(f,rows)
    assert len(scores)==9*6*4 and len(gains)==9*len(pairs)*4
    print('scores, paired, influence:',len(scores),len(gains),len(robust))

if __name__=='__main__':run()
