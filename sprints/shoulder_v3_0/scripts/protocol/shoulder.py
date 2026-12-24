"""Offline geometry checks. Metres, column transforms T_dst_from_src, points stored by row."""
import numpy as np

INDEX = {"right": (7774, 8021), "left": (6724, 6889)}

def check_topology(production_faces, research_faces, n_vertices):
    a,b=map(np.asarray,(production_faces,research_faces))
    if (a.ndim!=2 or a.shape[1]!=3 or len(a)==0 or a.dtype.kind not in "iu"
        or b.dtype.kind not in "iu" or not np.array_equal(a,b)
        or a.min()<0 or a.max()>=n_vertices
        or not np.isin(np.asarray(list(INDEX.values())),a).all()):
        raise ValueError("Check MHR topology/version and zero-based vertex order before scoring")

def transform(T, points):
    T, p = np.asarray(T,float), np.asarray(points,float)
    if T.shape!=(4,4) or p.shape[-1]!=3 or not np.isfinite(T).all() or not np.isfinite(p).all():
        raise ValueError("Invalid points or transform")
    R=T[:3,:3]
    if (not np.allclose(R.T@R,np.eye(3),atol=1e-6) or np.linalg.det(R)<0
        or not np.allclose(T[3],[0,0,0,1])):
        raise ValueError("Expected SE(3)")
    return p@R.T+T[:3,3]

def fit_motion(previous, current):
    """Rigid least squares using corresponding stable landmarks only."""
    a,b=map(lambda x:np.asarray(x,float),(previous,current))
    if a.ndim!=2 or a.shape[1]!=3 or a.shape!=b.shape or len(a)<3 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Missing or mismatched landmarks")
    x,y=a-a.mean(0),b-b.mean(0)
    u,s,vt=np.linalg.svd(x.T@y)
    if s[1]<max(1e-12,s[0]*1e-5):
        raise ValueError("Motion not observable from collinear landmarks")
    R=vt.T@np.diag([1.,1.,np.sign(np.linalg.det(vt.T@u.T))])@u.T
    T=np.eye(4)
    T[:3,:3]=R
    T[:3,3]=b.mean(0)-R@a.mean(0)
    return T

def project(point_base, optical_from_base, K, image_wh, affine=None, crop_wh=(512,512)):
    """Return pixel, normalized crop coordinate, in-frame flag. No claim of visibility."""
    p=transform(optical_from_base, point_base)
    if p.shape!=(3,) or p[2]<=0:
        raise ValueError("Expected a point in front of camera")
    h=np.asarray(K,float)@p
    uv=h[:2]/h[2]
    crop=uv/np.asarray(image_wh) if affine is None else np.asarray(affine)@np.r_[uv,1.]/np.asarray(crop_wh)
    return uv,crop,bool(np.all(uv>=0) and np.all(uv<image_wh) and np.all(crop>=0) and np.all(crop<1))

def first_hit(vertices, faces, origin, direction, max_travel):
    """First two-sided triangle hit on a finite ray. None means geometric miss."""
    o,d=map(lambda x: np.asarray(x,float),(origin,direction))
    if o.shape!=(3,) or d.shape!=(3,) or not np.isfinite(np.r_[o,d,max_travel]).all() or np.linalg.norm(d)<1e-12 or max_travel<=0:
        raise ValueError("Invalid attempt")
    d=d/np.linalg.norm(d)
    V=np.asarray(vertices,float)
    F=np.asarray(faces)
    if (V.ndim!=2 or V.shape[1]!=3 or not np.isfinite(V).all() or F.ndim!=2 or F.shape[1]!=3
        or not len(F) or F.dtype.kind not in 'iu' or F.min()<0 or F.max()>=len(V)):
        raise ValueError("Invalid geometry")
    a,b,c=V[F].transpose(1,0,2)
    e1,e2=b-a,c-a
    cross=np.cross(d,e2)
    dot=lambda x,y:np.einsum("ij,ij->i",x,y)
    det=dot(e1,cross)
    inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-12)
    q=o-a
    u=dot(q,cross)*inv
    r=np.cross(q,e1)
    v=(r@d)*inv
    t=dot(e2,r)*inv
    ok=(abs(det)>1e-12)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>=0)&(t<=max_travel)
    if not ok.any():
        return None
    i=np.argmin(np.where(ok,t,np.inf))
    return o+t[i]*d,float(t[i])

def score(pred_pair, gt_pair, heldout):
    """Eval only. Both pairs have shape (2,3) in the same frame at query time."""
    p,g=map(lambda a:np.asarray(a,float),(pred_pair,gt_pair))
    if p.shape!=(2,3) or g.shape!=(2,3) or heldout not in (0,1) or not np.isfinite([p,g]).all():
        raise ValueError("Invalid evaluation pair")
    norm=np.linalg.norm
    return {"untouched_mm":1000*norm(p[heldout]-g[heldout]),
            "center_mm":1000*norm(p.mean(0)-g.mean(0)),
            "span_mm":1000*abs(norm(p[0]-p[1])-norm(g[0]-g[1]))}
