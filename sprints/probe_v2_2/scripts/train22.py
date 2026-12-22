from common22 import *

class Chain(V2):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.up=torch.nn.Sequential(torch.nn.Linear(128,96),torch.nn.GELU(),torch.nn.Linear(96,6));torch.nn.init.zeros_(self.up[-1].weight);torch.nn.init.zeros_(self.up[-1].bias);self.prior=torch.nn.Parameter(torch.zeros(2,6))
    def forward(self,q,x,f,p,rig):
        tok,mask=self.tokens(x);empty=~mask.any(1);safe=mask.clone();safe[:,0]|=empty;z=self.enc(tok);v=self.query(torch.cat([self.visual(q),F.one_hot(f,2).float()],1));att,_=self.attn(v[:,None],z,z,key_padding_mask=~safe,need_weights=False);joined=torch.cat([self.norm(v+att[:,0]),(z*mask[...,None]).sum(1)/4],1);rgb=torch.cat([self.norm(v),torch.zeros_like(v)],1);u=self.prior[f] if self.kind=='K0' else self.prior[f]+self.up(rgb if self.kind=='K1' else joined);dist=self.dec(rgb if self.kind=='K1' else joined);pr=rig.apply(p,f,torch.cat([u,dist],1));return torch.where(empty[:,None],p,pr),u,dist

def trainbank():
    out={}
    for i in TRAIN:
        z=load(i,'data');r=load(i,'rgb');
        for k in range(8):
            tag=f'p{k}_';rng=np.random.default_rng(21000+i*13+k);h=rng.choice(z[tag+'hidden'],256,False);seen=rng.choice(z['seen'],64,False);v=z[tag+'v'];j=z[tag+'j'];out[i,k]=dict(q=r['q'],p=r['p'],s=r['s'],t=r['t0'],obs=z[tag+'obs'],gt=v[:,h]-j[:,1:2],jgt=j[:,END[k//4]]-j[:,1:2],h=h,seen=seen,vis=r['v'][seen],ang=z[tag+'angle'],ori=z[tag+'ori'])
    return out

def batch(bank,rng):
    out=defaultdict(list)
    for _ in range(6):
        i,k,pol,cs,n=int(rng.choice(TRAIN)),rng.integers(8),rng.integers(2),rng.integers(12),rng.choice([1,3,5,10,10]);z=bank[i,k];x=z['obs'][:,pol,cs].copy();x[:,n:,9]=0
        for st in (0,1):
            for field in ('q','p','s','t','h','seen','vis'):out[field].append(z[field])
            for field in ('gt','jgt','ang','ori'):out[field].append(z[field][st]);
            out['x'].append(x[st]);out['f'].append(k//4)
    return {k:T(np.stack(v)) for k,v in out.items()}

def train(kind,seed,bank,rig):
    cp=CK/f'{kind}_{seed}.pt';assert not cp.exists();rng=np.random.default_rng(seed);torch.manual_seed(seed);net=Chain(kind).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0005);log=[]
    for step in range(300):
        b=batch(bank,rng);p,u,dis=net(b['q'],b['x'],b['f'],b['p'],rig);u.retain_grad();dis.retain_grad();v,j,q=rig(b['s'],p,b['t']);bi=torch.arange(12,device='cuda')[:,None];root=j[:,1:2];hv=v[bi,b['h']]-root;jj=j[bi,T(END)[b['f']]]-root;nrm=lambda xx:(xx.square().sum(-1)+1e-8).sqrt().mean();lh=nrm(hv-b['gt']);lj=nrm(jj-b['jgt']);lv=nrm(v[bi,b['seen']]-b['vis']);la=F.smooth_l1_loss(p.gather(1,rig.idx[b['f']])[:,6:],b['ang'][:,6:],beta=.15);R=rig.orient(q,b['f']);lr=(R-b['ori']).square().sum((-1,-2)).mean()/4;obs=b['x'];valid=obs[...,9]>.5;hit=(obs[...,8]>.5)&valid;d=obs[...,3:6];o=obs[...,:3];travel=obs[...,7];pts=v[:,torch.linspace(0,v.shape[1]-1,2048,device='cuda').long()];end=o+d*travel[...,None];dist=torch.cdist(end,pts).amin(-1);hc=(dist.clamp(max=.35)*hit).sum()/hit.sum().clamp_min(1);dif=pts[:,None]-o[:,:,None];along=(dif*d[:,:,None]).sum(-1);perp=((dif-along[...,None]*d[:,:,None]).square().sum(-1)+1e-9).sqrt();fc=(((.025-perp).relu()*((along>0)&(along<travel[:,:,None]-.012))).amax(-1)*valid).sum()/valid.sum().clamp_min(1);obsflag=info(obs[::2],obs[1::2]);pd=F.smooth_l1_loss(hv[::2]-hv[1::2],b['gt'][::2]-b['gt'][1::2],beta=.02,reduction='none').mean((1,2));lp=(pd*obsflag).sum()/obsflag.sum().clamp_min(1);loss=lh+.5*lj+.35*lv+.25*la+.2*lr+.10*hc+.20*fc+(lp if kind=='K3' else 0);opt.zero_grad();loss.backward();log.append(dict(method=kind,seed=seed,step=step,hidden=lh.item(),endpoint=lj.item(),visible=lv.item(),distal=la.item(),rotation_chord=lr.item(),hit=hc.item(),free=fc.item(),pair=lp.item(),informative_pairs=int(obsflag.sum()),upstream_output_grad=u.grad.norm(dim=1).mean().item(),distal_output_grad=dis.grad.norm(dim=1).mean().item(),upstream_head_param_grad=sum(float(t.grad.square().sum()) for t in net.up.parameters() if t.grad is not None)**.5,shared_prior_grad=net.prior.grad.norm().item(),distal_head_param_grad=sum(float(t.grad.square().sum()) for t in net.dec.parameters() if t.grad is not None)**.5));torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    torch.save(net.cpu().state_dict(),cp);put(WORK/f'train_{kind}_{seed}.csv',log);print('trained',kind,seed,flush=True)
if __name__=='__main__':
    assert (RES/'dataset_gate.json').is_file();bank=trainbank();rig=Rig();modes=['K0','K1','K2','K3'] if sys.argv[1]=='pilot' else json.loads((RES/'shortlist.json').read_text())['learned'];
    for seed in (SEEDS[:1] if sys.argv[1]=='pilot' else SEEDS[1:]):
        for kind in modes:train(kind,seed,bank,rig)
