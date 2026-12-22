"""Generate matched knee/elbow poses and ray measurements from authorized external assets."""
import argparse
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from touchprompt.geometry import fnorm, native, projection, raster, unit

K = np.float32([[635,0,256],[0,635,256],[0,0,1]])
FLIP = np.float32([.01,-.01,-.01]); SLOTS = [53,62,36,46]; JIDS = [[20,4],[42,78]]; SETP = 12


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def render(v,F,K):
    z,idx=raster(v,F);body=idx>=0;rgb=np.tile(np.uint8([225,232,237]),(512,512,1));shade=.46+.54*abs(fnorm(v,F)@unit(np.array([-.4,-.6,-.75])));rgb[body]=(shade[idx[body],None]*np.array([162,144,122])).astype('uint8');return rgb,idx,z

def make(i):
    src, sp = groups[i]; df = output / f'M{i:03}_data.npz'
    rng = np.random.default_rng(710000+i)
    with np.load(src) as f:shape=f['shape']
    F=base['F'];cam=base['cam'];rot=base['rot'];p0=base['pose'];tr=sp=='train'
    def synth(p):
        with torch.no_grad():v,j=mh(torch.tensor(shape[None]),torch.tensor(p[None]),torch.zeros(1,72))
        return (v[0].numpy()*FLIP)@rot.T+cam,(j[0,:,:3].numpy()*FLIP)@rot.T+cam
    v0,j0=synth(p0);kp=kap@np.concatenate([v0,j0]);edge=int(np.min(projection(kp,K)[[5,6],1]))-34;assert 0<edge<512
    rgb0,ids0,dep0=render(v0,F,K);rgb0[edge:]=[80,92,104];seen=np.unique(F[np.unique(ids0[:edge][ids0[:edge]>=0])]);assert len(seen)>100
    rows_out=[];audit=[];pack=dict(rgb=rgb0,F=F,cam=cam,rot=rot,edge=edge,shape=shape,seen=seen);cmdx=np.linspace(-.37,.37,37);cmdy=np.linspace(-.28,.84,47);grid=np.stack(np.meshgrid(cmdx,cmdy),-1).reshape(-1,2);cmd_by=[]
    for policy in range(2):
        sets=[]
        for q in range(SETP):
            if policy==0:ids=rng.choice(len(grid),10,False)
            else:
                # One jittered command per stratum; independent of the hidden target, shared between pair members.
                perm=rng.permutation(10);xy=np.c_[-.37+(.74/2)*((perm%2)+rng.uniform(size=10)),-.28+(1.12/5)*((perm//2)+rng.uniform(size=10))];sets.append(xy);continue
            sets.append(grid[ids])
        cmd_by.append(sets)
    def depthlookup(v):
        # Orthographic +Z first intersection using perspective-correct raster on projected x*z,y*z.
        scale=420.;vp=np.c_[v[:,:2]*v[:,2:]*scale,v[:,2]];return raster(vp,F,512,1024,1.)[0]
    combos=((.12,1.22),(.25,1.48),(.32,1.8),(.45,2.0)) if tr else ((.18,1.33),(.28,1.59),(.38,1.88),(.48,2.08));
    for family in range(2):
        for ix,(lo,hi) in enumerate(combos):
            angles=np.float32([[lo,hi],[hi,lo]]);vs=[];js_= [];ps=[];depth=[];diff=[];ks=SLOTS[family*2:family*2+2];joint=JIDS[family]
            for ang in angles:
                p=p0.copy();p[ks]=ang;v,j=synth(p);rgb,ids,dep=render(v,F,K);rgb[edge:]=[80,92,104];diff.append((np.any(rgb!=rgb0,axis=2).sum(),np.sum(ids[:edge]!=ids0[:edge]),np.abs(dep[:edge]-dep0[:edge]).max(),np.linalg.norm(v[seen]-v0[seen],axis=1).max()));vs.append(v.astype('f'));js_.append(j.astype('f'));ps.append(p);depth.append(depthlookup(v))
            move=np.linalg.norm(vs[0]-vs[1],axis=1);hid=np.flatnonzero(move>.02);dif=np.max(diff,axis=0);ok=bool(dif[0]==0 and dif[1]==0 and dif[2]<1e-6 and dif[3]<1e-5 and len(hid)>64);audit.append(dict(identity=i,split=sp,family=['knee','elbow'][family],pair=ix,retained=ok,rgb_mismatched_pixels=int(dif[0]),visible_face_differences=int(dif[1]),visible_depth_max_m=dif[2],visible_geometry_max_m=dif[3],crop_equal=True,global_translation_equal=True,command_geometry_equal=True,hidden_vertices=len(hid),rgb_sha=digest(rgb0)));
            if not ok:continue
            # Compute exact intersections for the small selected set after selecting oracle candidates from a raster proxy.
            gy=np.rint(grid[:,1]*420+512).astype(int);gx=np.rint(grid[:,0]*420+256).astype(int);signal=np.abs(depth[0][gy,gx]-depth[1][gy,gx]);best=np.argsort(-signal,kind='stable')[:max(20,int((signal>.005).sum()))];oracle=[grid[rng.choice(best,10,replace=False)] for q in range(SETP)];cmd=np.array([*cmd_by,oracle],dtype='f');orig=np.concatenate([cmd,np.full(cmd.shape[:-1]+(1,),1.7,'f')],-1);dirs=np.zeros_like(orig);dirs[...,2]=1;flat=orig.reshape(-1,3);unique,inv=np.unique(flat,axis=0,return_inverse=True);from touchprompt.geometry import ray
            xall=[];noise=rng.normal(0,.003,cmd.shape[:-1]);invalid=rng.uniform(size=cmd.shape[:-1])<.02
            for v in vs:
                direction=np.zeros_like(unique);direction[:,2]=1;hits,w=ray(v,F,unique,direction);k=hits>=0;distance=np.full(len(k),2.8);distance[k]=(v[F[hits[k]],2]*w[k]).sum(1)-unique[k,2];k&=(distance>=0)&(distance<2.8);hit=k[inv].reshape(cmd.shape[:-1]);travel=np.where(hit,np.clip(distance[inv].reshape(hit.shape)+noise,0,2.8),2.8);hit&=~invalid;travel[invalid]=0;x=np.concatenate([orig,dirs,np.full_like(travel[...,None],2.8),travel[...,None],hit[...,None],(~invalid)[...,None]],-1).astype('f');xall.append(x)
            x=np.array(xall);assert np.array_equal(x[0,...,:7],x[1,...,:7]) and np.array_equal(x[0,...,9],x[1,...,9]);tag=f'p{family*4+ix}';pack.update({tag+'_obs':x,tag+'_v':np.array(vs),tag+'_j':np.array(js_),tag+'_angle':angles,tag+'_hidden':hid});rows_out.append(family*4+ix)
    pack['pairs']=np.array(rows_out,int);np.savez(df,**pack);return audit

def main():
    global mh, base, kap, groups, output
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--mhr-model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new external cache directory')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(); output = args.out.resolve()
    if args.workers < 1 or output.is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error('positive worker count and external output required')
    spec = json.loads(args.sources.read_text()); parent = args.sources.resolve().parent
    groups = {int(r['group']): (parent / r['shape'], r['split']) for r in spec['groups']}
    if len(groups) != len(spec['groups']) or not groups or any(i < 0 or s not in ('train','validation') for i,(_,s) in groups.items()):
        parser.error('groups must be unique nonnegative integers with train/validation splits')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); native(); mh = torch.jit.load(str(args.mhr_model), map_location='cpu').eval()
    with np.load(parent / spec['base']) as z: base = {k:z[k] for k in ('pose','rot','cam','F')}
    with np.load(parent / spec['mapping']) as z: kap = z['mapping']
    audit = []
    with get_context('fork').Pool(args.workers) as pool:
        for rows in pool.imap(make, sorted(groups)): audit.extend(rows)
    with (output/'dataset_statistics.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    manifest = [dict(group=i, split=groups[i][1], data=f'M{i:03}_data.npz', rgb=f'M{i:03}_rgb.npz') for i in sorted(groups)]
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f"{len(groups)} groups, {sum(r['retained'] for r in audit)}/{len(audit)} retained pairs")


if __name__ == '__main__':
    main()
