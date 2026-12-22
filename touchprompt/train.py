"""Two-stage P2-Hybrid reference trainer on authorized, precomputed development caches."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from .bridge import conditioned
from .geometry import nearest, p2s, perturb, projection
from .model import MetricAdapter, TouchAdapter
from .upstream import build


def augmentation(sensor, rng):
    n = min(len(sensor['points']), rng.integers(0, 11))
    keep = np.arange(n)[rng.random(n) > .2]
    plan = sensor['planned'][keep]
    sigma, shared, angle = rng.uniform(.002, .005), rng.uniform(.002, .004), rng.uniform(1, 2)
    pts, dirs, _ = perturb(sensor['points'][keep], sensor['direction'][keep], plan, rng, sigma, shared, angle)
    xy = projection(pts, sensor['K']); uv = np.c_[xy, np.ones(len(xy))] @ sensor['affine'].T / 512
    delta = pts-plan
    return np.c_[uv, sensor['events'][keep,2], delta, delta[:,2], dirs, np.full(len(pts),.9), np.full((len(pts),3),sigma**2+shared**2), np.ones(len(pts))].astype('f'), pts


def closest(v, f, queries):
    ids, w = nearest(v.detach().cpu().numpy(), f, queries.detach().cpu().numpy())
    if (ids < 0).any(): raise ValueError('No closest triangle')
    faces = torch.as_tensor(f[ids], device=v.device, dtype=torch.long)
    return (v[faces] * v.new_tensor(w)[:,:,None]).sum(1)


def norms(x): return torch.linalg.vector_norm(x, dim=-1)


def contact_term(v, f, y):
    if not len(y): return v.sum()*0
    r = norms(closest(v,f,y)-y)
    return (torch.sqrt(r.square()+.003**2)-.003).mean()


def case_loss(stage, model, data, path, adapter, rng, training):
    device = next(adapter.parameters()).device
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    if stage == 1:
        cache = torch.load(path/'features.pt', weights_only=True, map_location=device)
        with np.load(path/'sensor.npz',allow_pickle=False) as s, np.load(path/'eval_only.npz',allow_pickle=False) as g:
            ev, y = augmentation(s,rng) if training else (s['events'][:10],s['points'][:10])
            if training and not len(ev): return None
            out, residual = conditioned(model, cache, adapter, tensor(ev)[None]); v = (out['pred_vertices']+out['pred_cam_t'][:,None])[0]; err = norms(v-tensor(g['v']))
            if not training: return err[torch.as_tensor(g['untouched'].astype(bool),device=device)].mean()*1000
            return err.mean()+.1*contact_term(v,g['F'],tensor(y))+.001*residual.square().mean()
    with np.load(path,allow_pickle=False) as a:
        ev = tensor(a['ev'])[None]; d = adapter.translation(tensor(a['p2_q'])[None],tensor(a['p2_raw'])[None],ev)
        v = tensor(a['p2_v'])+d; gt=tensor(a['gt']); f,g=a['F'],a['G']; mi,gi=[np.flatnonzero(a[k]) for k in ('mask','gtmask')]
        if not len(mi) or not len(gi): raise ValueError('Empty fixed untouched mask')
        if not training:
            vv=v.detach().cpu().numpy(); return tensor(.5*(p2s(a['gt'],g,vv[mi])+p2s(vv,f,a['gt'][gi])))
        if not (ev[...,-1]>.5).any(): return None
        mi,gi=(ids[np.linspace(0,len(ids)-1,min(1024,len(ids)),dtype=int)] for ids in (mi,gi))
        return .5*(norms(v[mi]-closest(gt,g,v[mi])).mean()+norms(gt[gi]-closest(v,f,gt[gi])).mean())+.1*contact_term(v,f,tensor(a['y']))+.001*d.square().mean()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',type=int,choices=(1,2));p.add_argument('--manifest',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--sam-assets',type=Path);p.add_argument('--base',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int);p.add_argument('--seed',type=int,default=41209);a=p.parse_args()
    if a.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]) or a.out.exists(): p.error('Choose a NEW checkpoint path outside the repository')
    if (a.stage==1 and not a.sam_assets) or (a.stage==2 and not a.base): p.error('Stage 1 needs --sam-assets; stage 2 needs --base')
    rows=json.loads(a.manifest.read_text());sets={s:[r for r in rows if r['split']==s] for s in ('train','val')}
    if not all(sets.values()) or len(rows)!=sum(map(len,sets.values())): raise ValueError('Use only nonempty development train and val splits')
    tasks=[{(r['domain'],r['group']) for r in split} for split in sets.values()];
    if tasks[0]&tasks[1]: raise ValueError('Identity or track leakage between train and val')
    paths=[(a.manifest.parent/r['path']).resolve() for r in rows];
    if len(set(paths))!=len(paths):raise ValueError('Duplicate cache paths')
    for r,path in zip(rows,paths):r['cache']=path
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);base=TouchAdapter('P2-Hybrid').to(a.device);model=None
    if a.stage==1:
        model=build(a.sam_assets,a.device).model;net=base
        groups=[{'params':[v for k,v in net.named_parameters() if k.startswith(('camera.','loras.'))==special],'lr':2e-4 if special else 6e-4} for special in (False,True)]
    else:
        digest=sha256(a.base.read_bytes()).hexdigest();ck=torch.load(a.base,map_location=a.device,weights_only=True);base.load_state_dict(ck['state_dict'],strict=True);net=MetricAdapter(base);groups=[{'params':[v for v in net.parameters() if v.requires_grad],'lr':3e-4}]
        if any({r['domain'] for r in split}!={'synthetic','real'} for split in sets.values()):raise ValueError('Both domains required in each stage-two split')
    epochs=a.epochs or (40 if a.stage==1 else 12);opt=torch.optim.AdamW(groups,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5) if a.stage==1 else None;best=np.inf
    for epoch in range(1,epochs+1):
        order=sets['train'][:]
        if a.stage==2:
            syn=[r for r in order if r['domain']=='synthetic']; real=[r for r in order if r['domain']=='real'];order=syn+[real[i] for i in rng.integers(len(real),size=len(syn))]
        idx=rng.permutation(len(order));idx=np.resize(idx,len(idx)+(-len(idx))%8);net.train()
        if a.stage==2:net.base.eval()
        for batch in idx.reshape(-1,8):
            opt.zero_grad(set_to_none=True)
            for i in batch:
                row=order[i];loss=case_loss(a.stage,model,row,row['cache'],net,rng,True)
                if loss is not None:
                    if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
                    (loss/8).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if sched:sched.step()
        net.eval(); scores=defaultdict(lambda:defaultdict(list))
        with torch.no_grad():
            for r in sets['val']:scores[r['domain']][r['group']].append(float(case_loss(a.stage,model,r,r['cache'],net,rng,False)))
        val=float(np.mean([np.mean([np.mean(v) for v in g.values()]) for g in scores.values()]))
        if not np.isfinite(val):raise ValueError('Non-finite validation metric')
        if val<best:
            best=val;state={'epoch':epoch,'val_mm':val}
            if a.stage==1:state.update(kind=base.kind,hidden=base.output[0].out_features,state_dict=base.state_dict())
            else:state.update(base_kind=base.kind,base_weight_sha256=digest,state_dict=net.trainable_state())
            torch.save(state,a.out)
        print(f'epoch={epoch} validation_mm={val:.4f}')

if __name__=='__main__':main()
