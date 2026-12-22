"""Offline same-pixel contact construction and branch diagnostics, in optical-camera metres."""
import numpy as np
from .geometry import ray, fnorm, features, raster_K


def same_pixel_events(v, f, K, affine, size, points, confidence, variance_m2, direction=None):
    y=np.asarray(points,float); c=np.asarray(confidence,float); var=np.asarray(variance_m2,float)
    if y.ndim!=2 or y.shape[1]!=3 or c.shape!=(len(y),) or var.shape!=y.shape:raise ValueError('Incompatible event shapes')
    if not all(np.isfinite(a).all() for a in (y,c,var)) or (y[:,2]<=0).any() or (var<0).any() or not ((c>=0)&(c<=1)).all():raise ValueError('Invalid measurements or quality fields')
    if not len(y):return np.empty((0,15),'f'),np.empty((0,3)),np.empty(0,dtype=bool)
    ids,w=ray(v,f,np.zeros_like(y),y/np.linalg.norm(y,axis=1,keepdims=True));keep=ids>=0
    width,height=size;hom=y@np.asarray(K).T;px=np.rint(hom[:,:2]/hom[:,2:]).astype(int);keep&=(px>=0).all(1)&(px<[width,height]).all(1)
    hit=ids[keep];plan=(v[f[hit]]*w[keep,:,None]).sum(1)
    if direction is None:d=-fnorm(v,f)[hit]
    else:
        d=np.asarray(direction,float)
        if d.shape!=y.shape or not np.isfinite(d).all() or not np.allclose(np.linalg.norm(d,axis=1),1,atol=1e-4):raise ValueError('Expected unit approach directions')
        d=d[keep]
    depth,_=raster_K(v,f,K,width,height);ev=features(y[keep],plan,d,K,affine,depth);ev[:,10]=c[keep];ev[:,11:14]=var[keep];return ev,plan,keep


def split_branches(rgb_vertices, conditioned_vertices, metric_delta):
    v0=np.asarray(rgb_vertices);v=np.asarray(conditioned_vertices);d=np.asarray(metric_delta).reshape(3)
    if v.shape!=v0.shape or v.ndim!=2 or v.shape[1]!=3:raise ValueError('Expected identical mesh topology')
    return {'rgb':v0,'pose_only':v-d,'translation_only':v0+d,'full':v}
