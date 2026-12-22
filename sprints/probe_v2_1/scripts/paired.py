from core import *

class PairData:
    def __init__(self,groups):
        self.out={};self.full={};self.groups=groups
        for i in groups:
            d,r=read(i);self.full[i]=(d,r) if groups==VAL else None
            for k in range(8):
                tag=f'p{k}_';rng=np.random.default_rng(3921+i*13+k);h=rng.choice(d[tag+'hidden'],256,False);u=rng.choice(d['seen'],64,False);v=d[tag+'v'];j=d[tag+'j'];self.out[i,k]=dict(q=r['q'],p=r['p'],s=r['s'],t=r['t0'],angle=d[tag+'angle'],obs=d[tag+'obs'][:,:2],h=h,seen=u,vis=r['v'][u],gt=v[:,h]-j[:,1:2],jgt=j[:,END[k//4]]-j[:,1:2])
    def batch(self,keys):
        batch=defaultdict(list)
        for i,k,pol,cs,n in keys:
            z=self.out[i,k];x=z['obs'][:,pol,cs].copy();x[:,n:,9]=0;assert np.array_equal(x[0,:,:7],x[1,:,:7]) and np.array_equal(x[0,:,9],x[1,:,9]);
            for state in range(2):
                for f in ('q','p','s','t','h','seen','vis'):batch[f].append(z[f])
                for f in ('angle','gt','jgt'):batch[f].append(z[f][state])
                batch['x'].append(x[state]);batch['fam'].append(k//4)
        return {k:tensor(np.stack(v)) for k,v in batch.items()}

class Net(V2):
    def __init__(self,rep,up):
        super().__init__();self.rep=rep;self.up=up;self.bias_chain=torch.nn.Parameter(torch.zeros(2,6));self.miss_token=torch.nn.Parameter(torch.zeros(64));self.empty_token=torch.nn.Parameter(torch.zeros(64))
    def forward(self,q,x,f,p):
        valid=x[...,9]>.5;hit=valid&(x[...,8]>.5);miss=valid&~hit;empty=~valid.any(1);raw,_=self.tokens(x);z=self.enc(raw)
        if self.rep=='rgb':
            z=self.empty_token.expand_as(z);keep=torch.zeros_like(valid);keep[:,0]=True
        else:
            keep=hit.clone() if self.rep=='hits' else valid.clone()
            if self.rep=='count':z=torch.where(miss[...,None],self.miss_token,z)
            none=~keep.any(1);keep[:,0]|=none;z=torch.where((none[:,None]&(torch.arange(x.shape[1],device=x.device)==0))[...,None],self.empty_token,z)
        v=self.query(torch.cat([self.visual(q),F.one_hot(f,2).float()],1));a,_=self.attn(v[:,None],z,z,key_padding_mask=~keep,need_weights=False);h=self.norm(v+a[:,0]);raw=self.dec(torch.cat([h,(z*keep[...,None]).sum(1)/4],1));idx=tensor(np.array(IDX))[f];current=p.gather(1,idx);pred=scatter(p,idx,(current+2.6*raw.tanh()).clamp(-.05,2.75));
        if self.up:
            ix=tensor([[50,51,52,59,60,61],[33,34,35,43,44,45]])[f];pred=scatter(pred,ix,pred.gather(1,ix)+1.5*self.bias_chain[f].tanh())
        return torch.where(empty[:,None],p,pred)

def learn(bank,rig,method,seed,up,rep):
    ck=NEW/f'{method}_{seed}.pt'
    if ck.exists():raise FileExistsError(ck)
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Net(rep,up).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0005);log=[];nmask=0;prefixes=0
    for step in range(300):
        keys=[(TRAIN[rng.integers(len(TRAIN))],rng.integers(8),rng.integers(2),rng.integers(12),rng.choice([1,3,5,10,10])) for _ in range(6)];b=bank.batch(keys);x=b['x'];fam=b['fam'];p=net(b['q'],x,fam,b['p']);v,j,_=rig(b['s'],p,b['t']);bi=torch.arange(12,device='cuda')[:,None];root=j[:,1:2];h=v[bi,b['h']]-root;end=j[bi,tensor(END)[fam]]-root;err=lambda a:(a.square().sum(-1)+1e-8).sqrt().mean();rec=err(h-b['gt'])+.5*err(end-b['jgt'])+.35*err(v[bi,b['seen']]-b['vis']);a=p.gather(1,tensor(IDX)[fam]);la=F.smooth_l1_loss(a,b['angle'],beta=.15);inf=informative(x[::2],x[1::2]);lp=F.smooth_l1_loss(h[::2]-h[1::2],b['gt'][::2]-b['gt'][1::2],beta=.02,reduction='none').mean((1,2));pair=(lp*inf).sum()/inf.sum().clamp_min(1);loss=rec+(.25*la if method not in ('NewRec',) else 0)+(1.*pair if method in ('M2','M2_fixed','Hits','Count') else 0);nmask+=int(inf.sum());prefixes+=6
        if step>=180:
            # Same two late proxy losses as historical training. For fair hit/miss ablations keep identical supervision; the representation is restricted at inference.
            pts=v[:,torch.linspace(0,v.shape[1]-1,2048,device='cuda').long()];o=x[:,:,:3];di=x[:,:,3:6];travel=x[:,:,7];valid=x[:,:,9]>0;hits=(x[:,:,8]>.5)&valid;dif=pts[:,None]-o[:,:,None];al=(dif*di[:,:,None]).sum(-1);off=(dif-al[...,None]*di[:,:,None]).square().sum(-1);dist=torch.cdist(o+di*travel[...,None],pts).amin(-1);hc=(dist.clamp(max=.25)*hits).sum()/hits.sum().clamp_min(1);fc=(((.025-(off+1e-9).sqrt()).relu()*((al>0)&(al<travel[:,:,None]-.012))).amax(-1)*valid).sum()/valid.sum().clamp_min(1);loss=loss+.1*hc+.2*fc
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if step%50==0 or step==299:log.append(dict(step=step,loss=float(loss.detach()),rec=float(rec.detach()),angle=float(la.detach()),pair=float(pair.detach()),informative_pairs=nmask))
    put(WORK/f'{method}_{seed}_training.csv',log);torch.save(net.cpu().state_dict(),ck);print('trained',method,seed,prefixes,'matched pairs,',2*prefixes,'states',flush=True)

def config(method,gate):return dict(rep={'M3':'rgb','Hits':'hits','Count':'count'}.get(method,'spatial'),up=gate['upstream'] and method not in ('NewRec','M1_fixed','M2_fixed'))
if __name__=='__main__':
    gate=json.loads((RES/'correctness_gate.json').read_text());assert gate['gt_replay_passed'];stage=sys.argv[1];bank=PairData(TRAIN);rig=Rig()
    if stage=='pilot':jobs=[(n,7201) for n in ('NewRec','M1','M2','M3','Hits','Count')]
    elif stage=='fixed':jobs=[(m,7201) for m in ('M1_fixed','M2_fixed')]
    elif stage=='replicate':jobs=[(m,s) for m in json.loads((RES/'shortlist.json').read_text())['replicate'] for s in SEEDS[1:]]
    else:raise ValueError('expected pilot, replicate or fixed')
    for m,s in jobs:learn(bank,rig,m,s,**config(m,gate))
