"""Optical metres. Procedural proxy by default; pass a licensed surface for body rendering."""
import argparse
from pathlib import Path
import numpy as np
from .geometry import checkmesh, fnorm, raster, ray, unit, perturb, features

K = np.array([[635., 0, 256], [0, 635., 256], [0, 0, 1]])
AFFINE = np.eye(2, 3)


def proxy():
    # Closed convex proxy with distinct poles and outward normals; not a body model.
    a = np.arange(24) * (2*np.pi/24)
    rings = [np.c_[np.sin(t)*np.cos(a), np.full_like(a, np.cos(t)), np.sin(t)*np.sin(a)]
             for t in np.linspace(0, np.pi, 13)[1:-1]]
    v = np.vstack(([0,1,0], *rings, [0,-1,0])) * [.36,.85,.23] + [0,0,3.2]
    faces = []
    for i in range(24):
        j = (i+1) % 24
        faces.extend([[0,1+j,1+i], [len(v)-1,len(v)-25+i,len(v)-25+j]])
        for ring in range(len(rings)-1):
            l, r = 1+24*ring+i, 1+24*ring+j
            faces.extend([[l,r,r+24],[l,r+24,l+24]])
    return checkmesh(v, np.asarray(faces))


def render(v, f, rng, occluded=True, crop_top=True):
    depth, ids = raster(v, f)
    fg = ids >= 0
    if not fg.any():
        raise ValueError('Surface is outside the camera view')
    image = np.full((*fg.shape,3), [225,232,237], dtype=np.uint8)
    light = .46 + .54*np.abs(fnorm(v,f) @ unit(np.array([-.4,-.6,-.75])))
    image[fg] = (light[ids[fg],None] * rng.uniform([120,110,95],[190,165,145])).astype('uint8')
    visible = ids.copy()
    if occluded:
        ys,xs = np.nonzero(fg)
        mid = (ys.min()+ys.max())//2
        half = int(rng.uniform(.12,.24)*np.ptp(ys))
        band = np.s_[mid-half:mid+half,xs.min():xs.max()+1]
        image[band],visible[band] = [80,92,104],-1
        if crop_top:
            cut = int(ys.min()+.14*np.ptp(ys))
            image[:cut],visible[:cut] = [225,232,237],-1
    return image, depth, visible


def first_hits(v, f, gt, g, rng):
    faces = rng.permutation(len(f))[:900]
    plan = v[f[faces]].mean(1)
    directions = -fnorm(v,f)[faces]
    ids, w = ray(gt,g,plan-1.2*directions,directions)
    ok = np.flatnonzero(ids >= 0)[:10]
    clean = (gt[g[ids[ok]]]*w[ok,:,None]).sum(1)
    return clean, plan[ok], directions[ok], int(ok[-1]+1 if len(ok)==10 else len(faces))


def scan(clean, plan, dirs, seed):
    if len(clean) != 10:
        raise ValueError('Stress scan requires ten successful probes')
    rng = np.random.default_rng(seed+100000)
    order, offsets = rng.permutation(10), unit(rng.normal(size=(10,3)))
    groups = {'position': [(n,0,0,0) for n in (0,3,10,20,35)],
              'extrinsic': [(3,t,r,0) for t,r in ((0,0),(3,1.5),(10,3),(20,5))],
              'outliers': [(3,3,1.5,k) for k in (0,1,2)]}
    for group, levels in groups.items():
        for sigma,t,r,k in levels:
            y,d,_ = perturb(clean,dirs,plan,np.random.default_rng(seed),sigma/1000,t/1000,r)
            y[order[:k]] += .15*offsets[order[:k]]
            yield group, (sigma,t,r,k), y, d


def main():
    p = argparse.ArgumentParser(description='Render an occluded optical-metre mesh and simulate Protocol B; no dataset required.')
    p.add_argument('--surface',type=Path,help='Optional local npz containing v and f, already in camera metres')
    p.add_argument('--output',type=Path,required=True,help='New local .npz outside the release tree')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.output.suffix != '.npz' or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        p.error('Choose a .npz output outside the source checkout')
    v,f=proxy()
    if args.surface:
        with np.load(args.surface,allow_pickle=False) as z: v,f=checkmesh(z['v'],z['f'])
    rng=np.random.default_rng(args.seed)
    image,depth,visible=render(v,f,rng)
    m0=v+[0,0,-.04]
    clean,plan,d,attempts=first_hits(m0,f,v,f,rng)
    y,d,_=perturb(clean,d,plan,rng,.003,.003,1.5)
    m0_depth,_=raster(m0,f)
    foreground=(image != [225,232,237]).any(-1) & (image != [80,92,104]).any(-1)
    ev=features(y,plan,d,K,AFFINE,np.where(foreground,m0_depth,0))
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,rgb=image,depth=depth,visible_faces=visible,events=ev,measured=y,planned=plan,directions=d,K=K,attempts=attempts)

if __name__=='__main__': main()
