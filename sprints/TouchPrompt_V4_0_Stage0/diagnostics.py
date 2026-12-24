from statistics40 import *

def run():
    a,p,elig=get();kk=a['key'];ids=kk[:,0];methods=list(p['methods']);masks=strata(a);rows=[];conditional=[];decomp=[];visrows=[];r=a['res']*1000;y=(a['y']-a['v_dist'])*1000;valid=(a['target_status']==2)&(a['first_status']==2)&(kk[:,5]==0);ds=np.array([tuple(z) for z in kk[:,[2,3,4]]]);
    for kind in ('Pearson','Spearman'):
        results=[]
        for i in DEV:
            X=[];Y=[]
            for cond in np.unique(ds,axis=0):
                good=(ids==i)&valid&(ds==cond).all(1);x1=r[good];x2=y[good]
                if len(x1)<4 or np.std(x1)<1e-8 or np.std(x2)<1e-8:continue
                if kind=='Spearman':x1=rankdata(x1);x2=rankdata(x2)
                X.extend((x1-x1.mean())/x1.std());Y.extend((x2-x2.mean())/x2.std())
            q=corr(np.array(X),np.array(Y),False);results.append(q);conditional.append(dict(identity=i,stat=kind,r=q,rows=len(X)))
        val,l,h,n=ci(results);rows.append(dict(analysis='within_identity_motion_occlusion_side_direction',stat=kind,r=val,lo95=l,hi95=h,identities=n))
    csvout(R/'conditional_correlation.csv',rows);csvout(R/'conditional_by_id.csv',conditional)
    for cond,b in masks.items():
        both=b&(a['src_vis']>=0)&(a['dst_vis']>=0)
        for mode,v,mask in [('semantic',a['sem_vis'].sum(1),b),('actual_surface',a['src_vis']+a['dst_vis'],both)]:
            if not mask.any():continue
            for n in range(3):
                val,l,h,nid=ci(perid(v==n,mask,ids));visrows.append(dict(condition=cond,point_definition=mode,visible_endpoints=n,rows=int(mask.sum()),count=int(((v==n)&mask).sum()),share=val,lo95=l,hi95=h,identities=nid))
    csvout(R/'visibility.csv',visrows)
    for cand,ref in [('B6',s) for s in ('B0','B1','B2','B3','B7','Vfree')]:
        es=[(p['sem'][methods.index(m)]-a['gt'])*1000 for m in (ref,cand)]; pair,center,local=[f(es[0])-f(es[1]) for f in (lambda e:np.square(e).sum(2).mean(1),lambda e:np.square(e.mean(1)).sum(1),lambda e:np.square(e-e.mean(1)[:,None]).sum(2).mean(1))];assert np.allclose(pair,center+local,atol=.00001)
        for field,v in [('pair_mse',pair),('common_translation_mse',center),('relative_geometry_mse',local)]:
            val,l,h,n=ci(perid(v,np.ones(len(ids),bool),ids));decomp.append(dict(candidate=cand,reference=ref,component=field,gain_mm2=val,lo95=l,hi95=h,identities=n))
    csvout(R/'pair_mse_decomposition.csv',decomp)
    # Additional surface-calibrated sensitivity, not an extra model or tuned span. Wrist offsets from the query prior only.
    src=a['o'][:,0]+a['d'][:,0]*np.nan_to_num(a['measured'])[:,None];T=a['T'];src=np.einsum('nij,nj->ni',T[:,:3,:3],src)+T[:,:3,3];axis=a['d'][:,0];target=a['prior_surface'];z=a['query_prior_dist'][:,0];sp=a['o'][:,0]+axis*np.nan_to_num(z)[:,None];sep=((target-sp)*axis).sum(1);offset=(.43-sep)/2;correct=src+axis*(.43-2*offset)[:,None];travel=((correct-a['o'][:,1])*a['d'][:,1]).sum(1);enabled=(a['first_status']==2)&(a['X'][:,-2]>0)&np.isfinite(z)&a['prior_hit'];pd=np.where(enabled,np.clip(travel,0,a['L'][:,1]),a['v_dist']);loss=np.abs(pd-a['y'])*1000;bs=[]
    for label,x in [('proxy_MAE',loss),('B6_advantage_vs_adjusted_proxy',loss-np.abs(p['travel'][methods.index('B6')]-a['y'])*1000)]:
        val,l,h,n=ci(perid(x,np.ones(len(ids),bool),ids));bs.append(dict(measure=label,value_mm=val,lo95=l,hi95=h,identities=n))
    csvout(R/'wrist_offset_sensitivity.csv',bs)
if __name__=='__main__':run()
