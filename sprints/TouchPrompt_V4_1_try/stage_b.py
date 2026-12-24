from common41 import *
from stage_a import arch, torch, nn, F
from verify_events import verify


def main():
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    desc=json.loads((OUT/'B_design.json').read_text()); modes=desc['modes']
    with np.load(OUT/'B_events_private.npz',allow_pickle=False) as fz: z=dict(fz)
    verify(z,desc); (OUT/'models').mkdir(exist_ok=True)
    key=z['key']; ids,pose,oc,m,side=key.T; first=z['first']; active=first>=0; two=z['event']==3
    f=first.clip(min=0); b=1-f; I=np.arange(len(key)); k=2*side+f
    lead=z['progress']; L=z['L'][I,b]; tol=desc['simultaneous_tolerance_m']; speed=desc['speed_m_s']
    progress=np.minimum(L,lead+tol); clock=(lead+tol)/speed; margin=L-progress
    gt=np.where(two,z['remaining']-(progress-lead),np.nan); has=z['available'].astype(bool)
    assert np.all(gt[two]>0) and np.allclose(gt[two],(z['actual'][I,b]-progress)[two])
    tr=np.flatnonzero(np.isin(ids,TRAIN)); dev=np.flatnonzero(np.isin(ids,DEV)); fit=tr[active[tr]]
    assert len(fit) and two[fit].any(); gate=active[dev]; y=gt[dev]; label=two[dev]; iv=ids[dev]
    a=load4(['key','X','v_dist']); allkeys=a['key']; keep=allkeys[:,5]==0; keys=allkeys[keep]; vis=a['X'][keep].astype('f'); dist=a['v_dist'][keep]
    lookup={tuple(row[:5]):j for j,row in enumerate(keys)}; assert len(lookup)==len(keys)==48000
    def index(code):return np.array([lookup[tuple(t)] for t in zip(ids,pose,oc,code,k)])
    past=index(np.zeros_like(m)); cached=desc['current_available']; cq=index(np.array([cached.index(modes[j]) if modes[j] in cached else 0 for j in m]))
    assert np.array_equal(has,np.isin(m,[modes.index(j) for j in cached]))
    pri=np.where(np.isfinite(z['old']),z['old'],z['L']); base=pri[I,b]; delta=lead-pri[I,f]
    assert np.allclose(base,dist[past],atol=2e-6) and np.allclose(vis[past,26],pri[I,f],atol=2e-6)
    vf=arch(vis.shape[1]+1); vf.load_state_dict(torch.load(V4/'models/Vfree.pt',map_location='cpu',weights_only=True)['state']); vf.eval()
    with np.load(V4/'models/scaler.npz') as sc: xx=np.c_[((vis-sc['mean'])/sc['std']).clip(-12,12).astype('f'),np.zeros(len(vis),'f')]
    with torch.no_grad(): oo=vf(torch.tensor(xx)).numpy()
    vfd=(dist+.05*oo[:,0]).clip(0,.44); vfp=1/(1+np.exp(-oo[:,7]))
    train4=np.isin(allkeys[:,0],TRAIN); dev4=np.isin(allkeys[:,0],DEV)
    with np.load(OUT/'A_local.npz',allow_pickle=False) as az:
        assert np.array_equal(az['key'],allkeys[dev4]) and np.array_equal(az['oof_train_fold'],allkeys[train4,0]%5)
        assert np.allclose(vfd[np.isin(keys[:,0],DEV)],az['prediction'][list(az['models']).index('H0'),keep[dev4],0],atol=1e-6)
        vfd[np.isin(keys[:,0],TRAIN)]=az['oof_train'][keep[train4],0]
    axis=z['direction'][I,f]; dx=z['direction'][I,b]; org=z['origin']; target_org=org[I,b]; src=org[I,f]+lead[:,None]*axis
    traveled=np.broadcast_to(progress[:,None],(len(f),2)).copy(); traveled[I,f]=lead
    robot=org+traveled[:,:,None]*z['direction']; common=np.c_[vis[past],robot.reshape(len(f),-1),lead,progress,clock,f,k,active,vfd[past]]
    assert np.allclose(src,robot[I,f]) and np.isfinite(common).all()
    pred={}; prob={}
    def add(name,full,chance,avail=active):
        mask=(active&avail)[dev]; pred[name]=np.where(mask,(full-progress).clip(0,margin)[dev],np.nan); prob[name]=np.where(mask,chance[dev],np.nan)
    def ahead(s):return np.isfinite(s)&(s>progress)&(s<=L)
    add('T0',base,ahead(z['old'][I,b])); add('T1',vfd[past],vfp[past]); span=np.array(json.loads((V4/'models/fixed_spans.json').read_text())['training_only_semantic_span_m'])
    vpair=vis[past,:6].reshape(-1,2,3); vec=vpair[:,1]-vpair[:,0]; norm=np.linalg.norm(vec,axis=1); assert norm.min()>0
    arc=((src+span[side,None]*vec/norm[:,None]-target_org)*dx).sum(1); add('T2',arc,ahead(arc))
    rev=base+delta*(axis*dx).sum(1); add('T3',rev,np.isfinite(z['old'][I,b])&ahead(rev))
    wrist=((src+.43*axis-target_org)*dx).sum(1); add('T4',wrist,ahead(wrist))
    for name,raw in [('T8',z['oracle']),('CurrentRGBD',z['current']),('VisualComp',z['comp'])]:
        s=raw[I,b]; add(name,np.where(np.isfinite(s),s,L),ahead(s),active if name=='T8' else has)
    add('CurrentVfree',vfd[cq],vfp[cq],has)
    x0=scale(common,fit); ds=scale((delta/.05)[:,None],fit)[:,0]; baseline=(vfd[past]-progress).clip(0,margin)
    target=torch.tensor(np.nan_to_num((gt-baseline)/.05).astype('f')); h=torch.tensor(two.astype('f'))
    sched=np.random.default_rng(SEED).choice(fit,(700,256)); strata=np.c_[oc[dev],m[dev],side[dev],first[dev],gate]; don,match=shuffle(iv,strata)
    assert (iv[match]!=iv[don[match]]).all() and np.array_equal(strata[match],strata[don[match]])
    for name in ('T5','T6','MatchedVisual'):
        xt=np.c_[x0,ds if name!='MatchedVisual' else np.zeros_like(ds)]; tx=torch.from_numpy(xt); torch.manual_seed(SEED)
        net=nn.Linear(xt.shape[1],2) if name=='T5' else arch(xt.shape[1],32,2); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        for ix in sched:
            o=net(tx[ix]); yes=two[ix]; loss=.25*F.binary_cross_entropy_with_logits(o[:,1],h[ix]);
            if yes.any():loss=loss+F.smooth_l1_loss(o[yes,0],target[ix[yes]])
            opt.zero_grad();loss.backward();opt.step()
        torch.save(net.state_dict(),OUT/'models'/(name+'.pt'))
        for flavor in ([name,'T7'] if name=='T6' else [name]):
            xd=xt[dev].copy(); valid=gate.copy()
            if flavor=='T7':xd[:,-1]=xd[don,-1]; valid &= match
            with torch.no_grad(): out=net(torch.tensor(xd)).numpy()
            assert np.isfinite(out).all(); pred[flavor]=np.where(valid,(baseline[dev]+out[:,0]*.05).clip(0,margin[dev]),np.nan); prob[flavor]=np.where(valid,1/(1+np.exp(-out[:,1].clip(-40,40))),np.nan)
        print('scored',name,flush=True)
    groups={'all':np.ones(len(dev),bool),'cached_now':has[dev],'history_only':~has[dev],'registered_now':has[dev]&z['regok'][dev].astype(bool),'shuffle_matched':gate&match,'first_A':gate&(f[dev]==0),'first_B':gate&(f[dev]==1),'single_hit':gate&~label,'sequential':label,**{name:m[dev]==j for j,name in enumerate(modes)}}
    scores=[]; gains=[]; coverage=[]; rel=[]; class_gains=[]; ev=z['event'][dev]; err={name:abs(v-y)*1000 for name,v in pred.items()}; delta_mm=delta[dev]*1000; res2=(y-pred['T0'])*1000
    for group,mask in groups.items():
        counts=np.bincount(ev[mask],minlength=4); coverage.append(dict(condition=group,total=int(mask.sum()),both_miss=counts[0],only_one=counts[1],simultaneous=counts[2],sequential=counts[3],remaining_mae_rows=counts[3],other_not_yet_hit_rows=(mask&gate).sum(),shuffle_matched=(mask&gate&match).sum(),registration_failures=(mask&has[dev]&~z['regok'][dev].astype(bool)).sum()))
        for j,side_name in enumerate(('A','B','either')):
            use=mask&label&((f[dev]==j) if j!=2 else True); corr=[]; ci=[]; n=0
            for i in DEV:
                q=use&(iv==i); x=delta_mm[q]; v=res2[q]
                if len(x)>=4 and min(x.std(),v.std())>1e-7:corr.append(np.corrcoef(x,v)[0,1]);ci.append(i);n+=len(x)
            rel.append(dict(condition=group,first_member=side_name,correlated_rows=n,**stat(np.array(corr),np.array(ci),np.ones(len(ci),bool))))
        for name,v in pred.items():
            q=mask&np.isfinite(prob[name]); pr=prob[name]>=.5
            scores.append(dict(method=name,condition=group,TP=(q&pr&label).sum(),FN=(q&~pr&label).sum(),FP=(q&pr&~label).sum(),TN=(q&~pr&~label).sum(),**stat(err[name],iv,mask)))
            if name=='T6':continue
            gains.append(dict(candidate='T6',reference=name,condition=group,**stat(err[name]-err['T6'],iv,mask)))
            wrong=lambda n: ((prob[n]>=.5)!=label).astype(float); class_gains.append(dict(candidate='T6',reference=name,condition=group,**stat(100*(wrong(name)-wrong('T6')),iv,q&np.isfinite(prob['T6']))))
    for name,rows in [('scores',scores),('coverage',coverage),('gains',gains),('relation',rel),('classification_gains_pp',class_gains)]:table(OUT/f'B_{name}.csv',rows)
    np.savez_compressed(OUT/'B_private_predictions.npz',key=key[dev],models=list(pred),rem=np.stack(list(pred.values())),prob=np.stack(list(prob.values())),gt=y,event=ev,first=first[dev],lead=lead[dev],progress=progress[dev],delta_mm=delta_mm,donor=don,matched=match)
    save(OUT/'B_controls.json',dict(train_rows=len(fit),dev_pairs=len(dev),matched=int((gate&match).sum()),eligible_dev=int(gate.sum()),timing='winner stops at first; other advances for 5 ms tie-resolution, capped at command limit. At window end both poses, time, winner and no opposite contact are observed. All regressions subtract current other progress.',features='frozen historical RGB-D, robot event state; train Vfree travel from A identity-held-out predictions; dev from frozen Vfree',T7='matched across identities on motion/occluder/shoulder/first member/eligibility, never future outcome; only redundant scalar is shuffled, not a physical counterfactual',MatchedVisual='identical MLP, updates and shared information, residual channel zero; delta reconstructible from winner progress and historical predicted intersection',T8='privileged rigid transform on historical predicted mesh; shrug uses best whole-body rigid fit',classification='future opposite hit on unilateral triggers only; geometric hits must be ahead; Vfree probability is unconditioned full-ray baseline',VisualComp='fallback to identity on failed registration; separate registered_now group',units='MAE and gain mm; classification gain percentage points; Pearson identity-mean; 4000 identity resamples'))
    print('completed B',flush=True)

if __name__=='__main__': main()
