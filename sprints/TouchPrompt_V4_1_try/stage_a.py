from common41 import *
import torch
from torch import nn
from torch.nn import functional as F

def arch(n,sz=48,out=8):return nn.Sequential(nn.Linear(n,sz),nn.ReLU(),nn.Linear(sz,sz),nn.ReLU(),nn.Linear(sz,out))
def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);a=load4(['key','first_status','X','target_status','y','vt','gt','res','v_dist','L']);k=a['key'];ids=k[:,0];tr=np.flatnonzero(ids<100);dev=np.flatnonzero(ids>=130);assert len(tr)==80000 and len(dev)==16000;vis=a['X'].astype('f');gate=a['first_status']==2;hit=a['target_status']==2; y=a['y'];ref=np.c_[a['v_dist'],a['vt'].reshape(-1,6)];truth=np.c_[y,a['gt'].reshape(-1,6)];target=torch.tensor(np.c_[np.nan_to_num((truth-ref)/.05),hit].astype('f'));p=np.load(V4/'dev_predictions.npz');assert np.array_equal(dev,p['dev']);names=list(p['methods']);base=np.full_like(ref,np.nan);folds=[]
    def old(m):j=names.index(m);return np.c_[p['travel'][j],p['sem'][j].reshape(-1,6)]
    def output(net,x,ix):
        with torch.no_grad():r=net(torch.from_numpy(x[ix])).numpy()[:,:7]*.05+ref[ix];r[:,0]=np.clip(r[:,0],0,a['L'][ix,1]);return r
    freeze=arch(vis.shape[1]+1);freeze.load_state_dict(torch.load(V4/'models/Vfree.pt',weights_only=False,map_location='cpu')['state']);freeze.eval();x=np.c_[scale(vis,tr),np.zeros(len(ids),'f')];base[dev]=output(freeze,x,dev);assert np.max(abs(base[dev]-old('Vfree')))<1e-6
    for fold in range(5):
        fit=tr[ids[tr]%5!=fold];held=tr[ids[tr]%5==fold];assert set(ids[fit]).isdisjoint(ids[held]);x=np.c_[scale(vis,fit),np.zeros(len(ids),'f')];tx=torch.from_numpy(x);torch.manual_seed(SEED);net=arch(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        for ix in np.random.default_rng(SEED).choice(fit,(1000,256)):
            out=net(tx[ix]);t=target[ix];h=hit[ix];loss=F.smooth_l1_loss(out[h,0],t[h,0])+F.smooth_l1_loss(out[:,1:7],t[:,1:7])+.25*F.binary_cross_entropy_with_logits(out[:,7],t[:,7]);opt.zero_grad();loss.backward();opt.step()
        base[held]=output(net,x,held);folds.append(dict(fold=fold,fit_id_count=len(set(ids[fit])),held_id_count=len(set(ids[held])),overlap=0));print('OOF fold',fold,flush=True)
    assert np.isfinite(base).all();G=gate[dev,None];h0=old('Vfree');pred={'B0':old('B0'),'B1':old('B1'),'B6':old('B6'),'H0':h0,'H1':np.where(G,old('B6'),h0),'H2':np.where(G,old('B1'),h0)};assert np.array_equal(pred['B6'][~G[:,0]],pred['B0'][~G[:,0]]) and np.array_equal(pred['B1'][~G[:,0]],pred['B0'][~G[:,0]]);res=a['res'].astype('f')/.05;xt=np.c_[scale(np.c_[vis,base-ref],tr),res];yy=torch.from_numpy(np.nan_to_num((truth-base)/.05).astype('f'));si,eligible=shuffle(ids[dev],np.c_[k[dev,2:6],a['first_status'][dev]]);fit=tr[gate[tr]];schedule=np.random.default_rng(SEED).choice(fit,(600,256));md=OUT/'models';md.mkdir(exist_ok=True)
    for name in ('H3','H3_visual'):
        xx=xt.copy();
        if name=='H3_visual':xx[:,-1]=0
        tx=torch.from_numpy(xx);torch.manual_seed(SEED);net=arch(xx.shape[1],32,7);opt=torch.optim.AdamW(net.parameters(),lr=.0008)
        for ix in schedule:
            out=net(tx[ix]);t=yy[ix];h=hit[ix];loss=F.smooth_l1_loss(out[h,0],t[h,0])+F.smooth_l1_loss(out[:,1:],t[:,1:]);opt.zero_grad();loss.backward();opt.step()
        torch.save(dict(model=net.state_dict(),input_dim=xx.shape[1],steps=600,seed=SEED),md/(name+'.pt'))
        for label in ([name,'H3_zero','H3_shuffle'] if name=='H3' else [name]):
            xd=xx[dev].copy()
            if label=='H3_zero':xd[:,-1]=0
            if label=='H3_shuffle':xd[:,-1]=xd[si,-1]
            with torch.no_grad():v=h0+G*net(torch.tensor(xd)).numpy()*.05;v[:,0]=v[:,0].clip(0,a['L'][dev,1]);pred[label]=v
    scores=[];gains=[];contrib=[];E={};ids0=ids[dev];mask={'all':np.ones(len(dev),bool),'valid':gate[dev],'invalid_or_miss':~gate[dev]};
    for name,v in pred.items():
        dd=abs(v[:,0]-truth[dev,0])*1000;gg=np.linalg.norm(v[:,4:7]-truth[dev,4:7],axis=1)*1000;E[name]=(dd,gg)
        for m,pop in mask.items():
            for label,arr,qq in [('distance_MAE',dd,None),('semantic_mm',gg,None),('P90',dd,90),('P95',dd,95)]:scores.append(dict(model=name,group=m,metric=label,**stat(arr,ids0,pop,qq)))
            if m!='all':
                z=np.where(np.isfinite(dd),np.where(pop,dd,0.),np.nan);contrib.append(dict(model=name,group=m,all_target_hit_MAE_contribution_mm=stat(z,ids0,mask['all'])['value'],all_scene_semantic_contribution_mm=stat(np.where(pop,gg,0),ids0,mask['all'])['value'],attempts=int(pop.sum()),distance_rows=int(np.sum(pop&hit[dev]))))
    for cand,refname in [('H1','H0'),('H1','H2'),('H2','H0'),('H1','B6'),('H3','H0'),('H3','H1'),('H3','H3_visual'),('H3','H3_zero'),('H3','H3_shuffle')]:
        for m,pop in mask.items():
            for j,label in enumerate(('distance_MAE','semantic_mm')):gains.append(dict(candidate=cand,reference=refname,group=m,metric=label,**stat(E[refname][j]-E[cand][j],ids0,pop&(eligible if refname=='H3_shuffle' else True))))
    table(OUT/'A_scores.csv',scores);table(OUT/'A_gains.csv',gains);table(OUT/'A_gate_contribution.csv',contrib);save(OUT/'A_audit.json',dict(folds=folds,source_training_rows=len(tr),source_training_valid=int(gate[tr].sum()),dev_rows=len(dev),dev_valid=int(gate[dev].sum()),dev_invalid=int((a['first_status'][dev]==0).sum()),dev_valid_misses=int((a['first_status'][dev]==1).sum()),correct_replay_max_m=float(np.max(abs(base[dev]-h0))),B1_B6_miss_exact_B0=True,OOF='Vfree replica 5 identity-held folds; train-only scaling per fold, 1000 steps each; dev uses untouched frozen Vfree. Residual 600 steps with only valid observations.',matched_shuffle=int(eligible.sum())));np.savez_compressed(OUT/'A_local.npz',key=k[dev],models=list(pred),prediction=np.stack(list(pred.values())),oof_train=base[tr],oof_train_fold=ids[tr]%5)
if __name__=='__main__':main()
