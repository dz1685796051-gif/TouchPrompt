from dataset import *
from scipy.stats import rankdata
from functools import lru_cache

def get():
    pr=np.load(R/'dev_predictions.npz');dev=pr['dev'];a={};
    with np.load(R/'static.npz') as s,np.load(R/'motion.npz') as m:
        for n in s.files:a[n]=np.concatenate([s[n],m[n]])[dev]
    assert set(a['key'][:,0])==set(DEV) and len(dev)==16000;return a,{k:pr[k] for k in pr.files},np.load(R/'shuffle.npz')['eligible']
@lru_cache(100)
def boots(n):return np.random.default_rng(SEED).integers(n,size=(4000,n))
def ci(means):
    v=np.asarray(means);v=v[np.isfinite(v)]
    if not len(v):return np.nan,np.nan,np.nan,0
    b=v[boots(len(v))].mean(1);l,h=np.percentile(b,[2.5,97.5]);return float(v.mean()),l,h,len(v)
def strata(a):
    ids,p,o,m,k,n=a['key'].T;h=a['first_status']==2;target=a['target_status']==2;vis=a['sem_vis'].sum(1);sv=a['src_vis'];dv=a['dst_vis'];return {'all':np.ones(len(m),bool),'static':m==0,'moving':m!=0,'rigid':(m>0)&(m<4),'shrug':m==4,'A_to_B':k%2==0,'B_to_A':k%2==1,'right':k<2,'left':k>=2,'first_hit':h,'first_valid_miss':a['first_status']==1,'first_invalid':a['first_status']==0,'target_miss':a['target_status']==1,'both_hits':h&target,'noise0':n==0,'noise5':n==5,'no_occluder':o==0,'occluder':o==1,**{f'sem_visible_{j}':vis==j for j in range(3)},**{f'surface_visible_{j}':(sv>=0)&(dv>=0)&(sv+dv==j) for j in range(3)},**{f'motion_{name}':m==j for j,name in enumerate(states)}}
def err(a,p,i):
    gt=a['gt'];g=p['sem'][i];z=(g-gt)*1000;span=np.linalg.norm(g[:,1]-g[:,0],axis=1);diff=(p['travel'][i]-a['y'])*1000;axis=a['d'][:,1];along=(z[:,1]*axis).sum(1);other=z[:,1]-along[:,None]*axis;return dict(mae=np.abs(diff),p90=np.abs(diff),p95=np.abs(diff),untouched=np.linalg.norm(z[:,1],axis=1),center=np.linalg.norm(z.mean(1),axis=1),span=np.abs(span-a['gt_span'])*1000,local=np.linalg.norm(z[:,1]-z.mean(1),axis=1),along_abs=np.abs(along),perp=np.linalg.norm(other,axis=1),brier=(p['prob'][i]-(a['target_status']==2))**2)
def perid(v,mask,ids,mode='mean'):
    out=[]
    for i in DEV:
        a=v[(ids==i)&mask&np.isfinite(v)];out.append((np.mean(a) if mode=='mean' else np.percentile(a,int(mode[1:]))) if len(a) else np.nan)
    return np.array(out)
def corr(x,y,sp):
    if len(x)<4 or np.std(x)<1e-8 or np.std(y)<1e-8:return np.nan
    if sp:x,y=rankdata(x),rankdata(y)
    return float(np.corrcoef(x,y)[0,1])
def label(z):return (z['method'],z['condition'],z['metric'])
def main():
    a,p,shuf=get();k=a['key'];ids=k[:,0];target=a['target_status']==2;classifiable=a['target_status']>0;first=a['first_status']==2;ss=strata(a);models=list(p['methods']);errors={m:err(a,p,i) for i,m in enumerate(models)}; rows=[]; btid=[];cov=[];cor=[];cid=[];pairs=[];conf=[];gs=a['gt'];vs=a['vt'];al=a['aligned'];axis=a['d'][:,1];gerr=gs[:,1]-vs[:,1];global_motion=al[:,1]-vs[:,1];local_error=gs[:,1]-al[:,1];assert np.max(abs(global_motion+local_error-gerr))<1e-6
    for name,mask in ss.items():
        count=int(mask.sum());
        if not count:continue
        cov.append(dict(condition=name,total=count,source_hit=int((mask&first).sum()),source_valid_miss=int((mask&(a['first_status']==1)).sum()),source_invalid=int((mask&(a['first_status']==0)).sum()),target_hit=int((mask&target).sum()),target_valid_miss=int((mask&(a['target_status']==1)).sum()),target_invalid=int((mask&(a['target_status']==0)).sum()),both_hits=int((mask&first&target).sum()),source_target_sem_visibility_counts=np.bincount(a['sem_vis'][mask].sum(1).astype(int),minlength=3).tolist(),surface_visibility_unknown=int((mask&((a['src_vis']<0)|(a['dst_vis']<0))).sum())))
        for field,vv in dict(first_hit=first,target_hit=target,both_command_valid=(a['first_status']>0)&classifiable,both_hit=first&target,none_visible=a['sem_vis'].sum(1)==0,one_visible=a['sem_vis'].sum(1)==1,both_visible=a['sem_vis'].sum(1)==2).items():
            val,lo,hi,nid=ci(perid(vv,mask,ids));rows.append(dict(method='coverage',condition=name,metric=field,estimate=val,lo95=lo,hi95=hi,identities=nid,rows=count))
        for i,m in enumerate(models):
            hflag=p['prob'][i]>=.5;cm=mask&classifiable;tp=int((cm&hflag&target).sum());tn=int((cm&~hflag&~target).sum());fp=int((cm&hflag&~target).sum());fn=int((cm&~hflag&target).sum());conf.append(dict(method=m,condition=name,TP=tp,TN=tn,FP=fp,FN=fn,target_invalid=count-int(cm.sum()),hit_recall=tp/(tp+fn) if tp+fn else None,miss_recall=tn/(tn+fp) if tn+fp else None));
            metrics=dict(errors[m],hit_recall=np.where(target,hflag,np.nan),miss_recall=np.where(~target&classifiable,~hflag,np.nan));
            for field,x in metrics.items():
                pop=mask&(classifiable if field in ('brier','hit_recall','miss_recall') else True);vals=perid(x,pop,ids,field if field in ('p90','p95') else 'mean');v,l,h,nid=ci(vals);row=dict(method=m,condition=name,metric=field,estimate=v,lo95=l,hi95=h,identities=nid,rows=int((pop&np.isfinite(x)).sum()));rows.append(row)
                if name in ('all','static','moving','shrug'):btid.extend(dict(identity=j,method=m,condition=name,metric=field,estimate=x) for j,x in zip(DEV,vals))
        for cand,ref in [('B6',z) for z in ('B0','B1','B2','B3','B4','B5','B7','B8','Vfree')]+[('B4','B0'),('B5','B0'),('B2','B0'),('B1','B0')]:
            mask2=mask&(shuf if ref=='B7' else True)
            for field in ('mae','untouched','center','span','local','brier'):
                val=errors[ref][field]-errors[cand][field];v,l,h,nid=ci(perid(val,mask2,ids));pairs.append(dict(candidate=cand,reference=ref,condition=name,metric=field,gain=v,lo95=l,hi95=h,rows=int((mask2&np.isfinite(val)).sum()),identities=nid))
        # Clean t0 residual, t1 signed errors; a separate noise stratum measures the noisy observation.
        measured=a['res']*1000;obs=mask&first&target&((k[:,5]==0) if name!='noise5' else (k[:,5]==5));
        for field,z in dict(next_travel=(a['y']-a['v_dist'])*1000,surface_along=(gerr*axis).sum(1)*1000,surface_perp=np.linalg.norm(gerr-(gerr*axis).sum(1)[:,None]*axis,axis=1)*1000,global_rigid_along=(global_motion*axis).sum(1)*1000,local_after_rigid_along=(local_error*axis).sum(1)*1000,center=np.linalg.norm(a['gt_center']-a['visual_center'],axis=1)*1000,signed_span=(a['gt_span']-a['visual_span'])*1000).items():
            for typ in ('Pearson','Spearman'):
                ar=[]
                for j in DEV:
                    h=obs&(ids==j);x=corr(measured[h],z[h],typ=='Spearman');ar.append(x);cid.append(dict(identity=j,condition=name,target=field,stat=typ,r=x,n=int(h.sum())))
                val,l,h,nid=ci(ar);cor.append(dict(condition=name,target=field,stat=typ,r=val,lo95=l,hi95=h,identities=nid,n=int(obs.sum())))
    for n,rr in [('coverage',cov),('scores',rows),('paired_gains',pairs),('correlations',cor),('correlations_by_id',cid),('scores_by_id',btid),('hit_miss',conf)]:csvout(R/(n+'.csv'),rr)
    savejson(R/'evaluated.json',dict(dev_identities=20,dev_rows=len(k),distance_rows=int(target.sum()),bootstrap_unit='paired identity; 4000 replicates; P90/P95=mean of per-ID percentiles',shuffle_matched=int(shuf.sum()),unique_static_noiseless_attempts=int(((k[:,3]==0)&(k[:,5]==0)).sum()),rigid_decomposition='Kabsch full mesh for diagnosis only: truth minus prior = rigid displacement plus residual; center/span separately reported'))
if __name__=='__main__':main()
