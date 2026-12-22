import os
from gate import Bank
from sprint_io import CK, FLIP, JIDS, RES, SEEDS, SLOTS, file, js, np, put, torch
from probe_net import V2

class Decoder:
    def __init__(self,device):
        self.device=device;self.m=torch.jit.load(os.environ['SPRINT_MHR_MODEL'],map_location=device).eval();self.flip=torch.tensor(FLIP,device=device)
        for p in self.m.parameters():p.requires_grad_(False)
    def __call__(self,s,p,t):
        v,j=self.m(s,p,torch.zeros(len(s),72,device=p.device));return v*self.flip+t[:,None],j[:,:,:3]*self.flip+t[:,None]

def update(p,ang,fam,absolute=False):
    idx=torch.tensor([SLOTS[:2],SLOTS[2:]],device=p.device)[fam];new=ang if absolute else p.gather(1,idx)+ang;return p.scatter(1,idx,new.clamp(-.05,2.75))

class Targets:
    def __init__(self,b):
        self.items={};self.rgb={}
        for i in b.qidx:
            with np.load(file(i,'rgb')) as rgb:self.rgb[i]={k:rgb[k] for k in ('s','p','t0','v')}
            with np.load(file(i,'data')) as z:
                for p in z['pairs']:
                    tag=f'p{p}';hidden=z[tag+'_hidden'];seen=z['seen'];rng=np.random.default_rng(3921+i*13+p);h=rng.choice(hidden,min(len(hidden),256),False);s=rng.choice(seen,min(len(seen),64),False);assert len(h)==256 and len(s)==64
                    for state,(v,j) in enumerate(zip(z[tag+'_v'],z[tag+'_j'])):self.items[i,p,state]=(h,s,v[h]-j[1],j[JIDS[p//4]]-j[1],v[s],j[1])

def trainlocal(bank,targets,dec,seed,hit):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);dev=dec.device;net=V2().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0005);name='V2_hits' if hit else 'V2_full';cp=CK/f'{name}_{seed}.pt';stats=[]
    if cp.exists():return
    for step in range(300):
        ix=rng.integers(len(bank.keys),size=12);n=rng.choice([1,3,5,10,10],size=len(ix));q,x,f=bank.batch(ix,n,device=dev);pinfo=[targets.rgb[i] for i in bank.keys[ix,0]];ref=[targets.items[tuple(row[:3])] for row in bank.keys[ix]];tensor=lambda ar:torch.as_tensor(np.stack(ar),device=dev);s,p,t=[tensor([r[k] for r in pinfo]) for k in ('s','p','t0')];h,seen,hgt,jgt,visgt,rootgt=map(tensor,zip(*ref));dz=net(q,x,f,hit);v,j=dec(s,update(p,dz,f),t);batch=torch.arange(len(ix),device=dev)[:,None];root=j[:,1:2];jidx=torch.tensor(JIDS,device=dev)[f];err=lambda vv:torch.sqrt(torch.square(vv).sum(-1)+1e-8).mean();lh=err(v[batch,h]-root-hgt);lj=err(j[batch,jidx]-root-jgt);vis0=tensor([m['v'][r[1]] for m,r in zip(pinfo,ref)]);lv=err(v[batch,seen]-vis0);loss=lh+.5*lj+.35*lv;hc=fc=loss.new_zeros(())
        if step>=180:
            # Fixed full-surface sample in camera frame. Surface-to-endpoint distance is a one-sided hit surrogate.
            # Penalize predicted sampled surface inside the free ray tube up to (but not at) the measured stop.
            ids=torch.linspace(0,v.shape[1]-1,2048,device=dev).long();pts=v[:,ids];origin=x[:,:,:3];d=x[:,:,3:6];travel=x[:,:,7];valid=x[:,:,9]>0;hits=(x[:,:,8]>.5)&valid;valid=hits if hit else valid;dif=pts[:,None]-origin[:,:,None];along=(dif*d[:,:,None]).sum(-1);off=(dif-along[...,None]*d[:,:,None]).square().sum(-1);end=origin+d*travel[...,None];distance=torch.cdist(end,pts).amin(-1);hc=(distance.clamp(max=.25)*hits).sum()/hits.sum().clamp(min=1);inside=(along>0)&(along<travel[:,:,None]-.012);tube=(.025-(off+1e-9).sqrt()).relu();pen=(tube*inside).amax(-1);fc=(pen*valid).sum()/valid.sum().clamp(min=1);loss=loss+.10*hc+.20*fc
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if step%25==0 or step==299:stats.append(dict(step=step,seed=seed,model=name,hidden_loss_m=lh.item(),joint_loss_m=lj.item(),visible_loss_m=lv.item(),hit_loss_m=hc.item(),free_space_loss_m=fc.item(),loss=loss.item()));print(name,seed,step,round(loss.item(),4),flush=True)
    torch.save(net.cpu().state_dict(),cp);put(RES/f'{name}_{seed}_training.csv',stats)

def main():
    torch.set_num_threads(2);assert js(RES/'gate.json')['passed'];b=Bank('train');t=Targets(b);dev='cuda';dec=Decoder(dev)
    for seed in SEEDS:
        for hit in (False,True):trainlocal(b,t,dec,seed,hit)
if __name__=='__main__':main()
