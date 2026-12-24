import math,random,shutil
from functools import lru_cache
from measure import *
from torch import nn
from torch.nn import functional as nnf
from touchprompt.bridge import suffix_forward

METHODS=('prompt','no_uv','no_history','external','prior_only'); STAGES=(300,1000,3000,6000)
class Adapter(nn.Module):
    def __init__(self,method):
        super().__init__();self.method=method;self.lora_names=[];self.loras=nn.ModuleDict();self.encoder=nn.Sequential(nn.Linear(15,64),nn.GELU(),nn.Linear(64,64));self.k=nn.Linear(1280,64);self.v=nn.Linear(1280,64);self.mix=nn.Sequential(nn.Linear(128,96),nn.GELU(),nn.Linear(96,64));self.local=nn.Linear(64,1024);self.cam=nn.Linear(64,3);self.external=nn.Linear(64,12); self.globalq=nn.Linear(1024,64); xy=(torch.arange(32)+.5)/32;yy,xx=torch.meshgrid(xy,xy,indexing='ij');self.register_buffer('grid',torch.stack([xx,yy],-1).reshape(1,-1,2));self.register_buffer('scale',torch.tensor([1.,1.,1.,10.,10.,10.,10.,1.,1.,1.,1.,1e4,1e4,1e4,1.]));self.context=None
        for l in [self.local,self.cam,self.external]:nn.init.normal_(l.weight,std=.0005);nn.init.zeros_(l.bias)
    def latent(self,x,e):
        raw=e.clone();uv=raw[:,:,:2].clone()
        if self.method in ('no_uv','prior_only'):raw[:,:,:2]=0
        if self.method=='prior_only':raw=raw*0
        q=self.encoder(raw*self.scale)+self.globalq(x[:,:1]); im=self.context;att=(q@self.k(im).transpose(1,2))/8
        if self.method not in ('no_uv','prior_only'):
            att=att-((uv[:,:,None]-self.grid[:,None])**2).sum(-1)*16*e[:,:,2:3]
        probs=att.softmax(-1); values=self.v(im)
        if getattr(self,'observe_attention',False):
            self.observed_attention=(probs.detach(),(q.shape[1],im.shape[1],values.shape[1]))
        z=self.mix(torch.cat([q,probs@values],-1));return z.mean(1)
    def forward(self,x,raw,e):
        z=self.latent(x,e); loc=self.local(z); weights=torch.softmax((x*loc[:,None]).mean(-1),dim=-1)*x.shape[1]; residual=loc[:,None]*weights[:,:,None]
        self.injection_norm=residual.detach().norm();return residual,self.cam(z)

def cuda(x):
    if torch.is_tensor(x):return x.cuda()
    if isinstance(x,dict):return {k:cuda(v) for k,v in x.items() if k!='img_ori'}
    if isinstance(x,(list,tuple)):return type(x)(cuda(v) for v in x)
    return x

def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
@lru_cache(maxsize=3)
def observations(p):
    c=torch.load(p/'cache.pt',map_location='cpu',weights_only=False);c=cuda(c)
    with np.load(p/'frame.npz') as f, np.load(p/'tokens.npz') as z:
        assert np.array_equal(z['ordering'],[(k,s) for k in range(4) for s in (0,5)])
        x=z['x'];assert x.shape==(8,2,15) and np.isfinite(x).all()
        return c,tensor(f['raw']),tensor(f['prior']),float(f['scale']),tensor(x)

def loadframe(p):
    c,raw,prior,scale,x=observations(p)
    with np.load(p/'eval_only.npz') as g:return c,raw,prior,scale,tensor(g['v']),x
loadframe.cache_clear=observations.cache_clear

def grad_l2(*modules):
    terms=[p.grad.detach().square().sum() for m in modules for p in m.parameters() if p.grad is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.

def predict(est,net,c,raw,prior,scale,e):
    if (net.method!='prior_only' or os.environ.get('TP_V3_FULL')=='1') and not bool(e[...,-1].any()):return prior
    net.context=c['boundary'][1]
    if net.method=='external':
        z=net.latent(c['boundary'][0],e); offsets=net.external(z).reshape(4,3);ds=torch.cdist(prior,prior[IDS]);w=torch.exp(-ds.square()/(2*.12**2));return prior+(w/w.sum(1,keepdim=True).clamp(min=1))@offsets
    out,_=suffix_forward(est.model,c,net,e);return (out['pred_vertices'][0]+out['pred_cam_t'][0])*scale

def setup(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);torch.set_num_threads(2);return build(ASSETS,'cuda')

def train(mode,est,seed=SEED,methods=METHODS,steps=None):
    d=OUT/mode; dest=d/'learning';dest.mkdir(exist_ok=True);paths=sorted(p.parent for p in d.glob('M*/p*/o*/*/tokens.npz') if int(p.parts[-5][1:]) in TRAIN);assert paths;steps=steps or (8 if mode=='pilot' else 6000);F=np.load(d/'faces.npy');fixed=get_masks(F);roi=[np.where(x[0])[0][::9] for x in fixed]
    for method in methods:
        torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Adapter(method).cuda();opt=torch.optim.AdamW(net.parameters(),lr=8e-5); rec=[];start=0; ckdir=dest/f'{method}_{seed}';ckdir.mkdir(exist_ok=True); latest=sorted(ckdir.glob('step_*.pt'))
        if latest:
            ck=torch.load(latest[-1],weights_only=False,map_location='cpu');net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['step'];rng.bit_generator.state=ck['rng'];rec=ck['losses']
        for it in range(start+1,steps+1):
            net.injection_norm=None
            p=paths[rng.integers(len(paths))]; n=int(rng.integers(8));k=n//2; c,raw,prior,sc,gt,obs=loadframe(p);e=obs[n,1 if method=='no_history' else 0].reshape(1,1,-1);opt.zero_grad(set_to_none=True);pred=predict(est,net,c,raw,prior,sc,e);loss=nnf.smooth_l1_loss(pred[IDS[k^1]],gt[IDS[k^1]],beta=.015)+.3*nnf.smooth_l1_loss(pred[roi[k//2]],gt[roi[k//2]],beta=.015)
            assert torch.isfinite(loss);enc_grad=att_grad=0.
            if loss.requires_grad:
                loss.backward();enc_grad=grad_l2(net.encoder);att_grad=grad_l2(net.globalq,net.k,net.v);norm=nn.utils.clip_grad_norm_(net.parameters(),1.);assert torch.isfinite(norm);opt.step()
            rec.append(dict(step=it,loss_m=float(loss.detach()),had_update=bool(loss.requires_grad),source='/'.join(p.parts[-4:]),prompt_encoder_grad_l2=enc_grad,cross_attention_grad_l2=att_grad,injection_residual_l2=None if method=='external' else float(net.injection_norm) if net.injection_norm is not None else 0.))
            if mode=='full' and (it%100==0 or it in STAGES or it==steps):
                part=ckdir/'curve.partial';table(part,rec);part.replace(ckdir/'curve.csv')
            if it in STAGES or it==steps:
                target=ckdir/f'step_{it:06}.pt';tmp=ckdir/f'.step_{it:06}.{os.getpid()}.partial';torch.save(dict(step=it,seed=seed,model=net.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,losses=rec,method=method),tmp);os.link(tmp,target);tmp.unlink();table(ckdir/'curve.csv',rec);print(mode,method,it,'updated',sum(r['had_update'] for r in rec),flush=True)
        if not any(r['had_update'] for r in rec):raise RuntimeError('No gradients/observations for '+method)
    loadframe.cache_clear()

def val(mode,est,seed=SEED,methods=METHODS,step=None):
    d=OUT/mode;F=np.load(d/'faces.npy');masks=get_masks(F);paths=sorted(p.parent for p in d.glob('M*/p*/o*/*/tokens.npz') if int(p.parts[-5][1:]) in DEV); assert paths; nets={};step=step or (8 if mode=='pilot' else 6000)
    for name in methods:
        net=Adapter(name).cuda().eval();net.load_state_dict(torch.load(d/'learning'/f'{name}_{seed}'/f'step_{step:06}.pt',weights_only=False,map_location='cpu')['model']);nets[name]=net
    with torch.no_grad():
        for p in paths:
            target=p/f'learned_{seed}_{step}.csv'
            if target.exists():continue
            c,raw,prior,sc,gt,obs=loadframe(p);gg=gt.cpu().numpy();au=list(csv.DictReader((p/'attempts.csv').open()));rows=[];base=prior.cpu().numpy();empty=obs[:1,:1].reshape(1,1,-1)*0;assert torch.equal(predict(est,nets[methods[0]],c,raw,prior,sc,empty),prior); frame='/'.join(p.parts[-4:]);
            for n in range(8):
                k=n//2;side=k//2;roi,far=masks[side];block=IDS[2*side:2*side+2];a=au[k];held=k%2^1; inv=np.linalg.inv(T)
                for name,net in nets.items():
                    e=obs[n,int(name=='no_history')].reshape(1,1,-1);vv=predict(est,net,c,raw,prior,sc,e).cpu().numpy();err=vv-gg;rows.append(dict(frame=frame,attempt=a['attempt'],side=side,input_member=k%2,noise_mm=5*(n%2),method=name,budget=1,seed=seed,step=step,hit=int(a['hit']=='True'),usable=int(a['hit']=='True' and a['valid_command']=='True'),reg_ok=int(json.loads((p/'registration.json').read_text())['matrix'] is not None),contam20=int(a['contam20']=='True'),contam30=int(a['contam30']=='True'),contam50=int(a['contam50']=='True'),roi_pve_mm=1000*np.linalg.norm(err[roi],axis=-1).mean(),far_pve_mm=1000*np.linalg.norm(err[far],axis=-1).mean(),after_global_translation_alignment_mm=1000*np.linalg.norm((err-err.mean(0))[block[held]]),**score(transform(inv,vv[block]),transform(inv,gg[block]),held)))
            table(target,rows)
    loadframe.cache_clear()

if __name__=='__main__':
    mode=sys.argv[1];est=setup(SEED);train(mode,est);val(mode,est)
