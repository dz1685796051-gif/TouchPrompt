"""Robust surface-displacement MAP: nearest triangles + Gaussian basis prior. Optical metres."""
import numpy as np
from scipy.spatial.distance import cdist
from touchprompt.geometry import nearest


def solve(prior_vertices,faces,hit_points):
    v=np.asarray(prior_vertices,dtype=float); y=np.asarray(hit_points,dtype=float).reshape(-1,3)
    if not len(y):return v,{'steps':0,'status':'no_range'}
    F=np.asarray(faces,np.int32); ids,w=nearest(v,F,y); anchor=(v[F[ids]]*w[...,None]).sum(1)
    basis=np.column_stack((np.ones(len(v)),np.exp(-cdist(v,anchor,'sqeuclidean')/(2*.12**2))))
    # Translational and local offsets have fixed Gaussian priors, isotropic in x/y/z.
    lam=np.r_[1/.035**2,np.full(len(y),1/.065**2)]; coef=np.zeros((len(lam),3)); sigma=.009;delta=.018
    def eval_at(u):
        fit=v+basis@u;id_,ww=nearest(fit,F,y);tri=F[id_];pos=(fit[tri]*ww[...,None]).sum(1);e=pos-y;length=np.linalg.norm(e,axis=1);loss=np.where(length<=delta,.5*length**2,delta*(length-.5*delta)).sum()/sigma**2+.5*(lam[:,None]*u**2).sum();return loss,e,(basis[tri]*ww[...,None]).sum(1),length
    old,e,B,length=eval_at(coef);initial=old;steps=0
    for _ in range(8):
        wt=np.minimum(1.,delta/np.maximum(length,1e-12))/sigma**2;A=B.T@(wt[:,None]*B)+np.diag(lam);du=np.linalg.solve(A,-B.T@(wt[:,None]*e)-lam[:,None]*coef)
        for alpha in (1.,.5,.25,.125):
            trial=coef+alpha*du;new,en,bn,ln=eval_at(trial)
            if new<old:break
        else:break
        coef=trial;e,B,length=en,bn,ln;gain=old-new;old=new;steps+=1
        if gain<1e-5:break
    assert old<=initial+1e-8
    return v+basis@coef,dict(steps=steps,status='surface_map',initial=float(initial),final=float(old))
