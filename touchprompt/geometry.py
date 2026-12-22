import ctypes as ct
import tempfile
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np

def rotation_matrix(rotvec):
    theta = np.linalg.norm(rotvec)
    if theta == 0:
        return np.eye(3)
    x, y, z = np.asarray(rotvec) / theta
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(theta) * cross + (2 * np.sin(theta / 2)**2) * (cross @ cross)

_ptr = ct.c_void_p

def checkmesh(v,f):
    v=np.ascontiguousarray(v,dtype=np.float64);f=np.asarray(f)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v):
        raise ValueError('Invalid triangular mesh')
    return v,np.ascontiguousarray(f,dtype=np.int32)

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'geometry.so'
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(Path(__file__).with_name('geom.cpp')),'-o',str(path)],check=True)
        lib = ct.CDLL(str(path))
        ptr = ct.c_void_p
        I = ct.c_int
        lib.make_tree.argtypes = [ptr, I, ptr, I]
        lib.make_tree.restype = ptr
        lib.drop_tree.argtypes = [ptr]
        lib.nearest.argtypes = [ptr, ptr, I, I, ptr, ptr]
        lib.raycast.argtypes = [ptr, ptr, I, ptr, ptr, I, ptr, ptr]
        lib.raster.argtypes = [ptr, ptr, I, I, I, ct.c_double, ptr, ptr]

        return lib

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def fnorm(v, f):
    return unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))

def ar(x, dtype=float):
    return np.ascontiguousarray(x, dtype=dtype)

def P(x):
    return x.ctypes.data_as(_ptr)

def raster(v, f, width=512, height=512, focal=635.):
    v, f = checkmesh(v,f)
    z = np.empty((height, width), np.float32)
    ids = np.empty((height, width), np.int32)
    native().raster(P(v), P(f), len(f), width, height, focal, P(z), P(ids))
    return z, ids

def ray(v, f, o, d):
    v, f = checkmesh(v,f)
    o,d=ar(o),ar(d)
    if o.ndim!=2 or o.shape[1]!=3 or d.shape!=o.shape: raise ValueError("Invalid rays")
    ids = np.empty(len(d), np.int32)
    w = np.zeros((len(d), 3))
    native().raycast(P(v), P(f), len(f), P(o), P(d), len(d), P(ids), P(w))
    return ids, w

def nearest(v, f, y):
    v, f = checkmesh(v,f)
    y=ar(y)
    if y.ndim!=2 or y.shape[1]!=3 or not np.isfinite(y).all(): raise ValueError("Invalid query points")
    tree = native().make_tree(P(v), len(v), P(f), len(f))
    ids = np.empty((len(y), 1), np.int32)
    w = np.empty((len(y), 1, 3))
    native().nearest(tree, P(y), len(y), 1, P(ids), P(w))
    native().drop_tree(tree)
    return ids[:, 0], w[:, 0]

def tree_match(v,f,y,k):
    if k!=1: raise ValueError("Public MAP supports surface nearest only")
    i,w=nearest(v,f,y);return i[:,None],w[:,None]

def projection(x,K):
    h=x @ K.T
    return h[:,:2]/h[:,2:]

def raster_K(v,f,K,w,h):
    xy=v @ K[:2].T-v[:,2:] * [w/2,h/2]
    return raster(np.column_stack((xy,v[:,2])),f,w,h,1.)
def perturb(points,directions,plan,rng,sigma,translation,rotation):
    pivot=plan.mean(0) if len(plan) else np.zeros(3)
    axis=unit(rng.normal(size=3))
    R=rotation_matrix(axis*np.deg2rad(rotation))
    t=rng.normal(0,translation,3)
    y=(points-pivot)@R.T+pivot+t+rng.normal(0,sigma,points.shape)
    return y,directions@R.T,{'R':R,'t':t,'pivot':pivot}
def touches(v,F,gt,G,rng):
    cand=rng.permutation(len(F))[:900];plans=v[F[cand]].mean(1);dirs=-fnorm(v,F)[cand];hits,w=ray(gt,G,plans-1.2*dirs,dirs);ok=np.flatnonzero(hits>=0)[:10];clean=(gt[G[hits[ok]]]*w[ok,:,None]).sum(1);y,d,_=perturb(clean,dirs[ok],plans[ok],rng,.003,.003,1.5)
    return clean,y,plans[ok],d,int(ok[-1]+1 if len(ok)==10 else len(cand))

def features(y,plan,dirs,K,aff,depth):
    uv=projection(y,K);crop=np.c_[uv,np.ones(len(y))]@aff.T/512;h,w=depth.shape;xy=np.rint(uv).astype(int);inside=(xy>=0).all(1)&(xy<[w,h]).all(1)&(y[:,2]>0);ii=np.flatnonzero(inside);x,z=xy[ii].T;visible=np.zeros(len(y));visible[ii]=(depth[z,x]>0)&(y[ii,2]<=depth[z,x]+.03);diff=y-plan
    return np.c_[crop,visible,diff,diff[:,2],dirs,np.full(len(y),.9),np.full((len(y),3),.003**2*2),np.ones(len(y))].astype('f')

def untouched(v,clean):
    keep = np.ones(len(v), bool)
    for point in clean:
        keep &= np.linalg.norm(v - point, axis=1) > .05
    return keep

def p2s(v,F,y):
    if not len(y):raise ValueError('empty fixed untouched region')
    tri,w=nearest(v,F,y);assert (tri>=0).all();return float(np.linalg.norm(y-(v[F[tri]]*w[:,:,None]).sum(1),axis=1).mean()*1000)
def pa_error(v,gt):
    x,y=v-v.mean(0),gt-gt.mean(0)
    U,s,Vh=np.linalg.svd(x.T@y)
    d=np.ones(3);d[-1]=np.sign(np.linalg.det(U@Vh))
    R=U@np.diag(d)@Vh
    scale=(s*d).sum()/max((x*x).sum(),1e-12)
    return float(np.linalg.norm(scale*x@R-y,axis=1).mean()*1000)
