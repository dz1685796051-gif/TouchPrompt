"""Replay all legacy and learned sprint reconstructions from trusted external inputs."""
import argparse
import hashlib
import json
import numpy as np
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from mesh_metrics import Surface, hits, score_mesh, untouched
from diagnostics.task3_5.scripts.geom35 import translation
from touchprompt.hardware import same_pixel_events
from touchprompt.bridge import conditioned_metric
from touchprompt.upstream import build
from touchprompt.checkpoints import load_adapter


def arr(x): return x.detach().cpu().numpy()


def digest(x): return hashlib.sha256(x.tobytes(order='C')).hexdigest()


def chunks(items,size):
    for n in range(0,len(items),size):yield items[n:n+size]

def records(bank,i,mode,n):
    out=[]
    for key in bank.keys[(bank.keys[:,0]==i)&(bank.keys[:,4]==0)]:
        ix=bank.lookup[tuple(key)];_,x,_=bank.batch(np.array([ix]),n,mode);x=x[0].numpy();_,p,s,pol,k=key;out.append((int(p),int(s),int(pol),x))
    return out

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--part',choices=['legacy','learned'],required=True)
    pa.add_argument('--out',type=Path,required=True,help='new external directory; never reuse score shards')
    pa.add_argument('--checkpoints',type=Path,help='learned weights directory; default SPRINT_OUTPUT/checkpoints')
    pa.add_argument('--gate',type=Path,help='gate decision; default SPRINT_OUTPUT/gate.json')
    pa.add_argument('--audit-key',type=json.loads,help='optional JSON object: identity,pair,state,policy,n,method,mode,train_seed; save exactly one private mesh fixture')
    args=pa.parse_args(); selected=args.audit_key; audit_count=0
    if selected is not None and (not isinstance(selected,dict) or set(selected)!=set('identity pair state policy n method mode train_seed'.split())):
        pa.error('--audit-key must contain exactly the eight selection fields')
    from sprint_io import BUD, CK, JIDS, RES, SEEDS, file, js, put, torch
    from local_fit import Bank, Decoder, update
    from probe_net import ProbeNet, V2
    part=args.part; out=args.out.resolve()
    if out.is_relative_to(ROOT): pa.error('output must be outside the checkout')
    out.mkdir(parents=True,exist_ok=False); checkpoints=args.checkpoints or CK
    torch.set_num_threads(1);dev='cuda';bank=Bank('validation');dec=Decoder(dev);models={}
    names=['RGB','G1','B4'] if part=='legacy' else ['B0','B1','B2','B3']+(['V2_hits','V2_full'] if js(args.gate or RES/'gate.json')['passed'] else [])
    seeds=[SEEDS[0]] if part=='legacy' else SEEDS; K=np.float32([[635,0,256],[0,635,256],[0,0,1]])
    if part=='legacy':
        os.environ['MOMENTUM_ENABLED']='0'
        est=build(os.environ['SAM_ASSETS'],dev);a=load_adapter('P2-Hybrid-Metric',device=dev).eval()
    def toc():torch.cuda.synchronize();return time.perf_counter()
    results=[]
    for i in bank.qidx:
        output=out/f'{part}_M{i:03}.csv'
        with np.load(file(i,'rgb')) as f:rgb={k:f[k] for k in f.files}
        with np.load(file(i,'data')) as f:data={k:f[k] for k in f.files}
        face=data['F'];seen=data['seen'];v0=rgb['v'];tensor=lambda t:torch.as_tensor(t,device=dev);ps=tensor(rgb['p'][None]);ss=tensor(rgb['s'][None]);t0=tensor(rgb['t0'][None]);q=tensor(rgb['q'][None]);
        with torch.no_grad():vv,j0=dec(ss,ps,t0);j0=j0[0].cpu().numpy();assert np.max(abs(vv[0].cpu().numpy()-v0))<2e-5
        if part=='legacy':
            def gpu(t):
                if torch.is_tensor(t):return t.to(dev)
                if isinstance(t,dict):return {k:gpu(v) for k,v in t.items()}
                if isinstance(t,(tuple,list)):return type(t)(gpu(v) for v in t)
                return t
            cache=gpu(torch.load(file(i,'rgb').parent/('boundary_'+str(rgb['rgb_hash'])+'.pt'),map_location='cpu',weights_only=False));assert np.allclose(arr(cache['output']['pred_cam_t'])[0],rgb['t0']);legacy={};shifts={}
        truth={};rows=[]
        for p in data['pairs']:
            tag=f'p{p}';hid=data[tag+'_hidden'];obs=data[tag+'_obs'];
            for state,(vg,jg) in enumerate(zip(data[tag+'_v'],data[tag+'_j'])):
                surf=Surface(vg,face)
                for pol in (0,1):
                    for n in BUD:
                        y=hits(obs[state,pol,0,:n]);unt=untouched(vg,hid,y);truth[p,state,pol,n]=(vg,jg,hid,unt,surf,len(y))
        def score(item,n,name,mode,v,j,ms,seed,encoded):
            nonlocal audit_count
            p,state,pol,x=item;vg,jg,hid,unt,surf,num=truth[p,state,pol,n];hit=x[:,8]*x[:,9]
            secondary=surf if n==10 and mode=='correct' and seed==SEEDS[0] else None
            metrics=score_mesh(v,j,vg,jg,v0,j0,hid,unt,seen,JIDS[p//4],secondary)
            rows.append(dict(identity=i,pair=p,family=['knee','elbow'][p//4],state=state,policy=['random','distributed'][pol],command_set=0,n=n,method=name,mode=mode,train_seed=seed,attempts=n,valid_attempts=int(x[:,9].sum()),input_hits=int(hit.sum()),original_target_hits=num,encoded_events=encoded,**metrics,latency_ms=ms))
            if selected is not None and all(rows[-1][k]==value for k,value in selected.items()):
                correct=hits(data[f'p{p}_obs'][state,pol,0,:n]);audit_count+=1
                with (out/'one_prediction.npz').open('xb') as stream:
                    np.savez(stream,v=v,j=j,vg=vg,jg=jg,v0=v0,j0=j0,F=face,hidden=hid,seen=seen,joint_ids=JIDS[p//4],correct_hits=correct)
        for n in BUD:
            for mode in ('correct','swapped','shuffled','null'):
                rs=records(bank,i,mode,n)
                for name in names:
                    if name=='RGB' and mode!='correct':continue
                    for seed in seeds if name.startswith('V2') else [SEEDS[0]]:
                        if name in ('RGB','B4','G1'):
                            for item in rs:
                                x=item[-1];y=hits(x);key=digest(y);start=toc()
                                if name=='RGB' or not len(y):v,j,enc=v0,j0,0
                                elif name=='G1':
                                    if key not in shifts:
                                        sh,_=translation(v0,face,y,None);shifts[key]=(sh,1000*(toc()-start))
                                    sh,ms=shifts[key];v,j,enc=v0+sh,j0+sh,len(y)
                                else:
                                    if key not in legacy:
                                        ev,_,_=same_pixel_events(v0,face,K,rgb['affine'],(512,512),y,np.full(len(y),.9),np.full((len(y),3),.000018));
                                        with torch.no_grad():o,dt=conditioned_metric(est.model,cache,a,tensor(ev[None]));v=arr(o['pred_vertices']+o['pred_cam_t'][:,None])[0];_,jp=dec(o['shape'],o['mhr_model_params'],o['pred_cam_t']);j=arr(jp)[0];enc=len(ev);ms=1000*(toc()-start);legacy[key]=(v,j,enc,ms)
                                    v,j,enc,ms=legacy[key]
                                if name=='RGB' or not len(y):ms=1000*(toc()-start)
                                score(item,n,name,mode,v,j,ms,seed,enc)
                            continue
                        if (name,seed) not in models:
                            model=V2() if name.startswith('V2') else ProbeNet(name);model.load_state_dict(torch.load(checkpoints/f'{name}_{seed}.pt',map_location='cpu',weights_only=True));models[name,seed]=model.to(dev).eval()
                        net=models[name,seed];isv=name.startswith('V2');only=name=='V2_hits'
                        for batch in chunks(rs,16):
                            x=tensor(np.stack([r[-1] for r in batch]));fam=tensor([r[0]//4 for r in batch]);m=len(batch);tic=toc()
                            with torch.no_grad():
                                ang=net(q.expand(m,-1),x,fam,only) if isv else net(q.expand(m,-1),x,fam)[1];pnew=update(ps.expand(m,-1),ang,fam,absolute=not isv);v,j=dec(ss.expand(m,-1),pnew,t0.expand(m,-1));empty=~((x[:,:,9]>0)&((x[:,:,8]>0) if only else True)).any(1)
                                if isv:v=torch.where(empty[:,None,None],tensor(v0)[None],v);j=torch.where(empty[:,None,None],tensor(j0)[None],j)
                                ms=1000*(toc()-tic)/m;v,j=v.cpu().numpy(),j.cpu().numpy()
                            for k,item in enumerate(batch):
                                if isv and empty[k]:assert np.array_equal(v[k],v0)
                                score(item,n,name,mode,v[k],j[k],ms,seed,int((x[k,:,9]*(x[k,:,8] if only else 1)).sum()))
        put(output,rows);results.extend(rows);print('scored',part,i,len(rows),flush=True)
    if selected is not None and audit_count!=1: raise ValueError('audit key did not select exactly one score')
    put(out/(part+'_reconstruction.csv'),results)
if __name__=='__main__':main()
