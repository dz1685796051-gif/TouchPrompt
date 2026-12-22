from torch.nn import functional as F
from sprint_io import BUD, CK, GROUPS, RES, SEEDS, SETP, dump, file, np, put, split, torch
from probe_net import ProbeNet

class Bank:
    def __init__(self,splitname):
        obs=[];qs=[];keys=[];angs=[];self.qidx={};self.lookup={};self.face=None
        for i in GROUPS:
            if split(i)!=splitname:continue
            rgb=np.load(file(i,'rgb'));self.qidx[i]=len(qs);qs.append(rgb['q']);rgb.close()
            with np.load(file(i,'data')) as z:
                if not len(z['pairs']): raise ValueError(f'{splitname}: group {i} has no retained pairs; inspect the leakage audit')
                for p in z['pairs']:
                    tag=f'p{p}';x=z[tag+'_obs'][:,:2];ang=z[tag+'_angle'];
                    for s in (0,1):
                        for pol in (0,1):
                            for k in range(SETP):
                                self.lookup[(i,int(p),s,pol,k)]=len(keys);keys.append((i,int(p),s,pol,k));obs.append(x[s,pol,k]);angs.append(ang[s])
        self.keys=np.array(keys,dtype=int);self.obs=torch.from_numpy(np.stack(obs));self.ang=torch.from_numpy(np.stack(angs));self.q=torch.from_numpy(np.stack(qs));self.fam=torch.tensor(self.keys[:,1]//4);self.idx=torch.tensor([self.qidx[i] for i in self.keys[:,0]]);self.y=torch.tensor(self.keys[:,2],dtype=torch.float32);self.sw=np.array([self.lookup[i,p,1-s,pol,k] for i,p,s,pol,k in keys]);rng=np.random.default_rng(88114);self.sh=[]
        for i,p,s,pol,k in keys:
            candidates=sorted({g for g in self.qidx if g!=i and (g,p,0,pol,k) in self.lookup})
            if not candidates: raise ValueError(f'{splitname}: pair {p} of group {i} has no other retained group for the shuffled control')
            j=candidates[(i+7)%len(candidates)];self.sh.append(self.lookup[j,p,int(rng.integers(2)),pol,k]);
        self.sh=np.array(self.sh)
    def batch(self,ix,n,input_type='correct',device='cpu'):
        src=self.sw[ix] if input_type=='swapped' else self.sh[ix] if input_type=='shuffled' else ix;x=self.obs[src].clone();n=torch.as_tensor(n);x[...,9]*=torch.arange(10)[None,:]<n.reshape(-1,1)
        if input_type=='null':x[...,9]=0
        return self.q[self.idx[ix]].to(device),x.to(device),self.fam[ix].to(device)

def interval(arr):
    arr=np.asarray(arr,float);ix=np.random.default_rng(720345).integers(len(arr),size=(10000,len(arr)));return np.quantile(arr[ix].mean(1),[.025,.975])

def run_train(net,bank,seed,hit_only=False):
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);rng=np.random.default_rng(seed);net.train();device=next(net.parameters()).device
    for j in range(1400):
        ix=rng.integers(len(bank.y),size=192);n=rng.choice([1,3,5,10,10],size=len(ix));q,x,f=bank.batch(ix,n,device=device);log,ang=net(q,x,f,hit_only);target=bank.ang[ix].to(device);loss=F.binary_cross_entropy_with_logits(log,bank.y[ix].to(device))+.5*F.smooth_l1_loss(ang,target,beta=.15);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
    return net.eval()

def evaluate(net,bank,name,seed):
    device=next(net.parameters()).device;out=[];keys=bank.keys
    for n in BUD:
        ref=bank.obs.numpy();other=ref[bank.sw];valid=(ref[:,:n,9]>0)&(other[:,:n,9]>0);inform=(valid&((ref[:,:n,8]!=other[:,:n,8])|((ref[:,:n,8]>0)&(abs(ref[:,:n,7]-other[:,:n,7])>.006)))).any(1)
        for hit in (False,True):
            for typ in ('correct','swapped','shuffled','null'):
                preds=[];regs=[]
                with torch.no_grad():
                    for ix in np.array_split(np.arange(len(keys)),max(1,len(keys)//256)):
                        q,x,f=bank.batch(ix,n,typ,device);l,a=net(q,x,f,hit);preds.extend((l.cpu().numpy()>=0).tolist());regs.extend(abs(a.cpu().numpy()-bank.ang[ix].numpy()).mean(1).tolist())
                ok=np.array(preds)==keys[:,2];regs=np.rad2deg(regs)
                for i in bank.qidx:
                    for fam in (0,1):
                        for inf in (False,True):
                            mask=(keys[:,0]==i)&(keys[:,1]//4==fam);mask &= inform if inf else True
                            if not mask.any():continue
                            out.append(dict(model=name,seed=seed,identity=i,family=['knee','elbow'][fam],budget=n,subset='informative' if inf else 'all_attempts',mode=typ,representation='hits' if hit else 'hit_and_miss',trials=int(mask.sum()),balanced_accuracy=ok[mask].mean(),angle_MAE_deg=regs[mask].mean()))
    return out

def main():
    torch.set_num_threads(3);train=Bank('train');test=Bank('validation');rows=[];seed=SEEDS[0];device='cpu'
    for name in ('B0','B1','B2','B3'):
        torch.manual_seed(seed);path=CK/f'{name}_{seed}.pt';net=ProbeNet(name).to(device)
        if path.exists():net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        else:run_train(net,train,seed);torch.save(net.state_dict(),path)
        rr=evaluate(net.eval(),test,name,seed);rows+=rr;put(RES/(name+'_gate.csv'),rr);print(name,'done',flush=True)
    put(RES/'learnability_results.csv',rows);vals={}
    for mode in ('correct','swapped','null'):
        vals[mode]=np.array([r['balanced_accuracy'] for r in rows if r['model']=='B3' and r['family']=='knee' and r['subset']=='all_attempts' and r['mode']==mode and r['representation']=='hit_and_miss' and r['budget']==10]);
    ci=interval(vals['correct']-vals['swapped']);passed=bool(vals['correct'].mean()>.53 and ci[0]>0);dump(RES/'gate.json',dict(passed=passed,correct=vals['correct'].mean(),swapped=vals['swapped'].mean(),null=vals['null'].mean(),improvement_ci=ci.tolist(),identities=len(vals['correct'])));print('gate',passed,vals['correct'].mean(),ci,flush=True)
if __name__=='__main__':main()
