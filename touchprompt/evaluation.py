"""Frame-level, fixed-region camera-space evaluation; reference geometry is never passed to SAM."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .baselines import MAPBaseline, icp
from .bridge import cache_rgb, conditioned, conditioned_metric
from .checkpoints import HASHES, load_adapter
from .datasets import NativeSMPL24, Prox, ThreeDPW
from .geometry import features, p2s, pa_error, raster_K, touches, untouched
from .upstream import build


def vertices(out):
    return (out['pred_vertices']+out['pred_cam_t'][:,None])[0].detach().cpu().numpy()


def scores(v,f,gt,g,m0,mg,corr=None):
    a,b=p2s(gt,g,v[m0]),p2s(v,f,gt[mg])
    row={'pred_to_ref_mm':a,'ref_to_pred_mm':b,'Cam_P2S_untouched_mm':(a+b)/2}
    if corr is not None:
        j,k=corr.pred(v),corr.gt(gt)
        if j.shape!=(24,3) or k.shape!=(24,3): raise ValueError('Expected SMPL24')
        row.update(Cam_MPJPE_mm=1000*np.linalg.norm(j-k,axis=1).mean(),PA_MPJPE_mm=pa_error(j,k))
    if not np.isfinite(list(row.values())).all(): raise ValueError('Nonfinite metric')
    return row


def score_frame(est,adapters,data,index,corr=None,baseline=None,use_depth=False):
    f=np.asarray(est.faces,np.int32); gt,g=data['gt'],data['F']; rgb,K=data['image'],data['K']
    cache=cache_rgb(est,rgb,K); v0=vertices(cache['output'])
    clean,y,plan,d,attempts=touches(v0,f,gt,g,np.random.default_rng(1041209+index))
    m0,mg=untouched(v0,clean),untouched(gt,clean)
    h,w=rgb.shape[:2]; depth,_=raster_K(v0,f,K,w,h)
    aff=cache['batch']['affine_trans'].reshape(-1,2,3)[0].cpu().numpy()
    ev=torch.as_tensor(features(y,plan,d,K,aff,depth)[None],device=cache['q'].device)
    vd=None; depth_n=0
    if use_depth and len(data['depth_points'])>=500:
        points=data['depth_points'];depth_n=min(2048,len(points))
        ix=np.random.default_rng(41209+index).choice(len(points),depth_n,replace=False)
        vd=icp(v0,np.empty((0,3)),f,points[ix])[0]
    for n in (0,1,3,5,10):
        predictions={'RGB':v0}
        for name,adapter in adapters.items():
            forward=conditioned_metric if name.endswith('-Metric') else conditioned
            with torch.no_grad(): out,_=forward(est.model,cache,adapter,ev[:,:n])
            if (n==0 or len(clean)==0) and out is not cache['output']: raise RuntimeError('Bypass failed')
            predictions[name]=vertices(out)
        if baseline:
            with torch.enable_grad(): predictions['B4_MAP']=baseline.run(cache,f,y[:n],d[:n])[0] if n and len(y) else v0
        if use_depth: predictions['RGBD_ICP']=vd
        for name,v in predictions.items():
            actual=0 if name in ('RGB','RGBD_ICP') else min(n,len(y))
            status='insufficient_depth' if v is None else 'short_contacts' if name not in ('RGB','RGBD_ICP') and actual<n else 'ok'
            row=dict(index=index,method=name,requested_n=n,actual_n=actual,attempts=attempts,available=len(clean),pred_region_n=int(m0.sum()),gt_region_n=int(mg.sum()),depth_used_n=depth_n if name=='RGBD_ICP' else 0,status=status)
            row.update(scores(v,f,gt,g,m0,mg,corr) if v is not None else dict(pred_to_ref_mm=None,ref_to_pred_mm=None,Cam_P2S_untouched_mm=None))
            yield row


def main(dataset):
    p=argparse.ArgumentParser(description=f'{dataset}: full-frame RGB, simulated Protocol B contacts, fixed untouched masks.')
    p.add_argument('--sam-assets',required=True,type=Path); p.add_argument('--root',required=True,type=Path)
    p.add_argument('--cases',type=Path,help='Optional trusted local JSON list, or object with ordered cases; preserve order for seeds')
    p.add_argument('--output',required=True,type=Path,help='New CSV outside the checkout'); p.add_argument('--limit',type=int)
    p.add_argument('--device',default='cuda'); p.add_argument('--adapter',choices=HASHES,action='append')
    p.add_argument('--p1-base',type=Path); p.add_argument('--map',action='store_true',help='Also fit MHR B4_MAP')
    if dataset=='3DPW':
        p.add_argument('--smpl-dir',required=True,type=Path); p.add_argument('--mapping-dir',required=True,type=Path)
    else: p.add_argument('--depth-icp',action='store_true')
    a=p.parse_args()
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]): p.error('Write evaluation outputs outside checkout')
    if a.limit is not None and a.limit<1: p.error('--limit must be positive')
    adapters={k:load_adapter(k,a.p1_base,a.device) for k in (a.adapter or ['P2-Hybrid-Metric'])}
    est=build(a.sam_assets,a.device); baseline=MAPBaseline(est.model,a.sam_assets/'assets/mhr_model.pt') if a.map else None
    ds=ThreeDPW(a.root,a.smpl_dir) if dataset=='3DPW' else Prox(a.root)
    if a.cases:
        raw=json.loads(a.cases.read_text()); cases=raw['cases'] if isinstance(raw,dict) else raw
    elif dataset=='3DPW': cases=[row for track in ds.tracks()[0].values() for row in track]
    else:
        cases=[{'sequence':p.parents[2].name,'frame_name':p.parent.name,'mesh':str(p.relative_to(a.root))} for p in sorted((a.root/'fittings/mosh').glob('*/meshes/*/000.ply'))]
    if not cases: raise ValueError('No cases found')
    correspondences={}
    with a.output.open('x',newline='') as stream:
        writer=None
        for i,case in enumerate(cases[:a.limit]):
            data=ds.frame(case); corr=None
            if dataset=='3DPW':
                model=data['smpl']; key=id(model)
                if key not in correspondences: correspondences[key]=NativeSMPL24(est.faces,model,a.mapping_dir)
                corr=correspondences[key]
            for row in score_frame(est,adapters,data,i,corr,baseline,getattr(a,'depth_icp',False)):
                row.update(sequence=case['sequence'],frame=case.get('frame_name',case.get('frame')),person=case.get('person',''))
                if writer is None: writer=csv.DictWriter(stream,fieldnames=list(row)); writer.writeheader()
                writer.writerow(row)
            stream.flush()
