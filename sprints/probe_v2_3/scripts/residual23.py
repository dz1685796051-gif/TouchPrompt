from base23 import *
from torch import nn

def tokens(x,g=None):
    valid=x[...,9:10];hit=x[...,8:9];orig=(x[...,:3]-x.new_tensor([0,.3,1.6]))*3;dire=x[...,3:6];travel=x[...,7:8];L=x[...,6:7];raw=torch.cat([orig,dire,L,travel,hit,valid,(travel-.7)*hit],-1)
    if g is not None:
        predh=g[...,0:1];pd=g[...,1:2];raw=torch.cat([raw,predh,pd,hit*predh*(travel-pd),hit-predh],-1)
    return raw*valid
class Pool(nn.Module):
    def __init__(self,n,out):
        super().__init__();self.enc=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU());self.head=nn.Sequential(nn.Linear(194,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,out))
    def forward(self,raw,x,f):
        keep=x[...,9:10];z=self.enc(raw)*keep;return self.head(torch.cat([z.sum(1)/3,z.amax(1),F.one_hot(f,2).float()],1))
class Residual(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.pool=Pool(11 if kind=='R1' else 15,8);nn.init.zeros_(self.pool.head[-1].weight);nn.init.zeros_(self.pool.head[-1].bias)
    def forward(self,x,g,f,p,rig):
        if self.kind=='R4':
            x=x.clone();x[...,7:9]=0;g=torch.zeros_like(g) # matched capacity; no measured or predicted body geometry, no range/hit leakage
        raw=tokens(x,None if self.kind=='R1' else g);delta=self.pool(raw,x,f);return offsets(p,delta.masked_fill(~x[...,9].bool().any(1)[:,None],0),f,rig)

def bank23():
    bank=trainbank()
    for i in TRAIN:
        geo=np.load(TMP/f'prior_{i}.npz');
        for k in range(8):
            z=bank[i,k];f=k//4
            for s in SEEDS:z[f'pr{s}']=geo[f'{s}_{f}_p'];z[f'g{s}']=geo[f'{s}_{f}_pred'][k%4]
        geo.close()
    return bank

def batches(bank,rng,seed):
    out=defaultdict(list)
    for _ in range(6):
        i,k,pol,cs,n=int(rng.choice(TRAIN)),rng.integers(8),rng.integers(2),rng.integers(12),rng.choice([1,3,5,10]);z=bank[i,k];x=z['obs'][:,pol,cs].copy();x[:,n:,9]=0
        for st in (0,1):
            for field in ('p','s','t','h','seen','vis'):out[field].append(z[field]);
            for field in ('gt','jgt','ang','ori'):out[field].append(z[field][st]);
            out['x'].append(x[st]);out['g'].append(z[f'g{seed}'][pol,cs]);out['pr'].append(z[f'pr{seed}']);out['f'].append(k//4)
    return {k:T(np.stack(v)) for k,v in out.items()}

def learnres(kind,seed,bank,rig):
    dest=WEIGHTS/f'{kind}_{seed}.pt';assert not dest.exists();rng=np.random.default_rng(seed+23);torch.manual_seed(seed);m=Residual(kind).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);lg=[]
    for step in range(1600):
        b=batches(bank,rng,seed);x=b['x'];f=b['f'];p=m(x,b['g'],f,b['pr'],rig);v,j,q=rig(b['s'],p,b['t']);bi=torch.arange(len(p),device='cuda')[:,None];hv=v[bi,b['h']]-j[:,1:2];ev=j[bi,T(END)[f]]-j[:,1:2];h=(hv-b['gt']).norm(dim=-1).mean();e=(ev-b['jgt']).norm(dim=-1).mean();vis=(v[bi,b['seen']]-b['vis']).norm(dim=-1).mean();rot=(rig.orient(q,f)-b['ori']).square().sum((-1,-2)).mean()/4;ag=p.gather(1,rig.idx[f]);dist=F.smooth_l1_loss(ag[:,6:],b['ang'][:,6:],beta=.15);delta=ag-b['pr'].gather(1,rig.idx[f]);inf=info(x[::2],x[1::2]);lpd=F.smooth_l1_loss(hv[::2]-hv[1::2],b['gt'][::2]-b['gt'][1::2],beta=.02,reduction='none').mean((1,2));pair=(lpd*inf).sum()/inf.sum().clamp_min(1);loss=h+.5*e+.35*vis+.2*rot+.25*dist+.008*delta.square().mean()+(pair if kind=='R3' else 0);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%50==0 or step==1599:lg.append(dict(method=kind,seed=seed,step=step+1,loss=loss.item(),mean_residual_L2_rad=delta.norm(dim=1).mean().item(),paired_output_L2_rad=(ag[::2]-ag[1::2]).norm(dim=1).mean().item(),share_residual_over_1rad=(delta.norm(dim=1)>1).float().mean().item(),pair_term=pair.item()))
    saveweights(m,dest);put(TMP/f'reslog_{kind}_{seed}.csv',lg);print('residual complete',kind,seed,flush=True)

def opt5(rig,r,p,f,x):
    B=len(x);p=p.expand(B,-1);ff=torch.full((B,),f,device='cuda',dtype=torch.long);s=T(r['s']).expand(B,-1);t=T(r['t0']).expand(B,-1);z=torch.zeros(B,8,device='cuda',requires_grad=True);opt=torch.optim.Adam([z],lr=.06);bi=torch.linspace(0,len(r['v'])-1,1024,device='cuda').long();valid=x[...,9];hit=valid*x[...,8];o=x[...,:3];dire=x[...,3:6];travel=x[...,7];y=o+dire*travel[...,None];best=p.clone();bestloss=torch.full((B,),float('inf'),device='cuda')
    for step in range(10):
        pr=offsets(p,z,ff,rig);v,_,_=rig(s,pr,t);pts=v[:,bi];dd=torch.cdist(y,pts).amin(-1);lh=((torch.where(dd<.03,.5*dd.square()/.03,dd-.015))*hit).sum(1)/hit.sum(1).clamp_min(1);d=pts[:,None]-o[:,:,None];ax=(d*dire[:,:,None]).sum(-1);perp=((d-ax[...,None]*dire[:,:,None]).square().sum(-1)+1e-10).sqrt();free=(((.025-perp).relu()*((ax>0)&(ax<travel[:,:,None]-.012))).amax(-1)*valid).sum(1)/valid.sum(1).clamp_min(1);loss=lh+.5*free+.04*(pr.gather(1,rig.idx[ff])-p.gather(1,rig.idx[ff])).square().mean(1);best=torch.where((loss.detach()<bestloss)[:,None],pr.detach(),best);bestloss=torch.minimum(loss.detach(),bestloss);opt.zero_grad();loss.sum().backward();opt.step()
    return best
if __name__=='__main__':
    bank=bank23();rig=Rig();jobs=[(k,7201) for k in ('R1','R2','R3','R4')] if sys.argv[1]=='pilot' else [(k,s) for s in SEEDS[1:] for k in replication_methods()];
    for k,s in jobs:learnres(k,s,bank,rig)
