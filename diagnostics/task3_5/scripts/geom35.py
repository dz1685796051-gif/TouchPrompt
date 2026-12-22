"""Geometry-only fitting in optical metres. No reference surface, masks or GT in this module."""
import numpy as np
import torch,time,json
from touchprompt import solver
from touchprompt.geometry import nearest
SIG=np.hypot(.002,.003)

def errors(v,f,y):
    if not len(y):return np.empty((0,3))
    ids,w=nearest(v,f,y);return y-(v[f[ids]]*w[:,:,None]).sum(1)

def rho(e,delta):
    m=np.linalg.norm(e,axis=1)/SIG
    return float(.5*(np.minimum(m,delta)**2+2*delta*np.maximum(m-delta,0)).sum()) if delta is not None else float(.5*m@m)

def translation(v,F,y,delta):
    t=np.zeros(3);tic=time.perf_counter();hist=[];s=w0='unchanged';e=errors(v,F,y);initial=rho(e,delta);down=lambda x:int((np.linalg.norm(x,axis=1)>SIG*delta).sum()) if delta is not None else 0
    first=down(e)
    for it in range(12 if len(y) else 0):
        old=rho(e,delta);w=np.ones(len(y)) if delta is None else np.minimum(1,delta*SIG/np.maximum(np.linalg.norm(e,axis=1),1e-15));step=np.average(e,weights=w,axis=0);new=rho(e-step,delta);hist.append([it,old,new]);s='cap'
        if new>old+1e-6:s='rejected';break
        t+=step;e=errors(v+t,F,y)
        if old-new<.001*max(1,old):s='tolerance';break
    return t,dict(solver_status=s,converged=s=='tolerance',n_iter=len(hist),objective_initial=initial,objective_final=rho(e,delta),solver_s=time.perf_counter()-tic,robust=delta is not None,huber_delta=delta,downweighted_initial=first,downweighted_final=down(e),iteration_history=json.dumps(hist))

class Fixed:
    def __init__(self,st):self.v=torch.as_tensor(st['v']);self.j=torch.as_tensor(st['kp']);self.Rbase=np.eye(3);self.cam=np.zeros(3)
    def __call__(self,q):return self.v,self.j

class Engine:
    def __init__(self,path,sc,mapping):
        self.m=torch.jit.load(str(path),map_location='cpu').eval();self.sc=torch.as_tensor(sc);self.map=torch.as_tensor(mapping);self.path=path
        for p in self.m.parameters():p.requires_grad_(False)
    def run(self,method,st,F,y,d,delta):
        if method in ('G1','G2','H2'):
            t,info=translation(st['v'],F,y,None if method=='G1' else delta);return st['v']+t,st['kp']+t,info
        name={'G3':'B1','G4':'B1-R','H3':'B1-R','G5':'B4-MAP','G6':'B4-Robust','H4':'B4-Robust'}[method];rob=name in ('B4-Robust','B1-R');g=name.startswith('B4');h=delta if rob else 3.;body=solver.Body(self.m,self.sc,dict(p=st['p'],s=st['s'],cam=st['t0'])) if g else Fixed(st);replay=None
        if g:
            with torch.no_grad():v,j=body(torch.zeros(209));replay=float(np.max(abs(v.numpy()+st['t0']-st['v'])))
            if replay>=1e-5:raise ValueError('incompatible MHR replay: '+str(replay))
        with torch.enable_grad():r=solver.fit(body,F,(y,d,np.empty((0,3)),.002),name,mode='surface',subspace='expanded',prior=3.,delta=h,tol=.001,cap=12,oracle=None,diagnose=False)
        v=r['mesh'];kp=(self.map@torch.tensor(np.concatenate([v,r['joint']]),dtype=torch.float32)).numpy() if g else r['joint'];qo=r['q'][solver.EXT]/solver.SCALE[np.asarray(solver.EXT)-6];e=errors(v,F,y);ei=errors(st['v'],F,y);hd=h if rob else None;ss=r['status'];ss='cap' if ss=='rigid' and len(r['hist'])==12 else ss;return v,kp,dict(solver_status=ss,converged=ss=='tolerance',n_iter=len(r['hist']),objective_initial=rho(ei,hd),objective_final=rho(e,hd)+1.5*float(qo@qo),solver_s=r['fit_s'],correspondence_s=r['correspondence_s'],jacobian_s=r['jacobian_s'],robust=rob,huber_delta=hd,downweighted_initial=int(np.sum(np.linalg.norm(ei,axis=1)>h*SIG)) if rob else 0,downweighted_final=int(np.sum(np.linalg.norm(e,axis=1)>h*SIG)) if rob else 0,rank_deficient=len(y)<3 or np.linalg.matrix_rank(y-y.mean(0),tol=1e-8)<2,replay_max_m=replay,iteration_history=json.dumps(r['hist']))
