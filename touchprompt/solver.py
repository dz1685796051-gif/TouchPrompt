"""No reference geometry or evaluation mask in this module. Row-vector optical meters."""
import numpy as np
from .geometry import unit, tree_match
import torch,time
from .geometry import rotation_matrix
T=lambda x: torch.as_tensor(x,dtype=torch.float32)
POSE=[8,10,12,20,23,26,32,35];LEG=POSE+[164,165,166,139,140,141];EXT=POSE+[9,11,17,24,30,33,34,36,39,40,43,44,46,50,52,53,59,61,62]+list(range(164,174))+[139,140,141,142,143,146,149,150]; SCALE=np.r_[np.repeat(.11,130),np.repeat(.25,28),np.repeat(1.2,45)];idxj=[1,2,3,4,18,19,20,34,35,36,37,39,40,42,];REGIONCOL={'B2':POSE,'B3':LEG[:11],'B4':LEG}
class Body:
    def __init__(self,m,sc,base):self.m=m;self.sc=sc;self.p=T(base['p']);self.s=T(base['s']);self.cam=base['cam'];self.Rbase=base.get('extR',np.eye(3));self.flip=T([.01,-.01,-.01])
    def params(self,q):
        p=self.p+torch.cat([torch.zeros(6),q[6:136],q[136:164]@self.sc]);return p,self.s+q[164:]
    def __call__(self,q):
        p,s=self.params(q);v,j=self.m(s[None],p[None],torch.zeros(1,72));return v[0]*self.flip,j[0,:,:3]*self.flip

def transform(v,R,t,a):return a*(v@R.T)+t

def rigid(x,y,w,sim=False):
    w=w/max(w.sum(),1e-20);a=w@x;b=w@y;xc=x-a;yc=y-b;U,S,Vh=np.linalg.svd((xc*w[:,None]).T@yc);d=np.ones(3);d[-1]=np.sign(np.linalg.det(U@Vh));R=(U*d)@Vh;scale=np.clip((S@d)/max((w[:,None]*xc**2).sum(),1e-12),.7,1.3) if sim else 1.;return R.T,b-scale*a@R,scale

def make_match(v,F,y,approach,oracle,mode,nc):
    soft=mode in ('soft','direction');k=4 if soft else 1
    ids,w=tree_match(v,F,y,k);tri=F[ids];pos=(v[tri]*w[...,None]).sum(2);g=v[tri];ns=unit(np.cross(g[:,:,1]-g[:,:,0],g[:,:,2]-g[:,:,0]));alpha=np.ones(ids.shape)
    if soft:
        logit=-np.sum((pos-y[:,None])**2,2)/(2*.012**2)
        if mode=='direction':logit[:nc]+=(np.sum(-approach[:,None]*ns[:nc],axis=2).clip(-1,1))*2
        alpha=np.exp(logit-logit.max(1,keepdims=True));alpha/=alpha.sum(1,keepdims=True)
    if oracle is not None and nc:
        ii,ww=oracle; ids[:nc]=ii[:,None];w[:nc]=ww[:,None];tri=F[ids];alpha[:nc]=0;alpha[:nc,0]=1;u=v[tri[:nc,0]];ns[:nc]=unit(np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]))[:,None]
    no=unit((alpha[...,None]*ns).sum(1));return tri,w*alpha[...,None],no,ids[:,0]

def points(v,tri,b):return (v[tri]*b[...,None]).sum((1,2))
def cost(v,R,t,a,tri,b,y,normal,sig,plane,robust,delta,q,prior):
    err=(transform(points(v,tri,b),R,t,a)-y)/sig[:,None];mag=np.linalg.norm(err,axis=1);mag[plane]=abs((err[plane]*normal[plane]).sum(1));data=(np.where(mag<=delta,mag**2,2*delta*mag-delta**2) if robust else mag**2).sum();return (data+prior*(q@q))*.5+0.

def fit(body,F,obs,method,mode='surface',subspace='expanded',prior=1.,delta=3.,tol=.001,cap=12,oracle=None,diagnose=False):
    start=time.perf_counter();cv,dirs,depth,ns=obs;nc=len(cv); y=np.concatenate([cv,depth]);sig=np.r_[np.full(nc,np.hypot(ns,.003)),np.full(len(depth),.009)];plane=np.full(len(y),mode=='plane',bool);plane[nc:]=True; robust=method in ['B1-R','B4-Robust']; rigidonly=method in ['B1','B1-R','B1-S'];cols=REGIONCOL.get(method,LEG if subspace=='legacy' else EXT if subspace=='expanded' else list(range(6,209)));cols=np.array(cols);sc=SCALE[cols-6];q=torch.zeros(209);R=body.Rbase.copy();t=body.cam.astype(float).copy();a=1.;withgrad=not rigidonly and method!='B0'; hist=[];tcore=tc=0.;status='cap';lastid=None;swap=0.;spec={};qstd=np.zeros(len(cols));
    with torch.no_grad():vb,jb=body(q);vb=vb.numpy().astype(float);jb=jb.numpy().astype(float)
    if method=='B0' or not len(y):cap=0;status='unchanged'
    for it in range(cap):
        tm=time.perf_counter();vw=transform(vb,R,t,a);tri,b,no,ids=make_match(vw,F,y,dirs,oracle,mode,nc);tc+=time.perf_counter()-tm
        if lastid is not None:swap=float(np.mean(ids!=lastid));
        lastid=ids.copy();xp=points(vb,tri,b);xpW=transform(xp,R,t,a);e=xpW-y;mag=np.linalg.norm(e,axis=1)/sig;mag[plane]=abs((e[plane]*no[plane]).sum(1))/sig[plane];wt=np.minimum(1,delta/np.maximum(mag,1e-8)) if robust else np.ones(len(y));old=cost(vb,R,t,a,tri,b,y,no,sig,plane,robust,delta,qstd,prior);oldq=qstd.copy();oldR=R.copy();oldt=t.copy();olda=a;oldv=vb;oldj=jb
        if rigidonly:
            R,t,a=rigid(xp,y,wt/sig**2,method=='B1-S');new=cost(vb,R,t,a,tri,b,y,no,sig,plane,robust,delta,qstd,prior);status='rigid'
        else:
            tm=time.perf_counter();q.requires_grad_(True);v,j=body(q);tb=torch.from_numpy(b).float();proj=(v[torch.from_numpy(tri).long()]*tb[...,None]).sum((1,2))@T(R.T)*a+T(t);r=(proj-T(y))/T(sig[:,None]);norm=torch.linalg.vector_norm(r,dim=-1);norm=torch.where(torch.from_numpy(plane),(r*T(no)).sum(1).abs(),norm);loss=(torch.where(norm<=delta,norm.square(),2*delta*norm-delta**2) if robust else norm.square()).sum()/2;grad=torch.autograd.grad(loss,q)[0].detach().numpy()[cols]*sc; q=q.detach();tcore+=time.perf_counter()-tm
            # Rotation/translation block uses the same residual and tangent projector as the shape gradient.
            off=xpW-t;G=np.concatenate([np.tile(np.eye(3),(len(y),1,1)),-np.cross(np.eye(3)[None,:,:],off[:,None,:]).transpose(0,2,1)*(-1)],axis=2);projmat=np.tile(np.eye(3),(len(y),1,1));projmat[plane]=no[plane,:,None]*no[plane,None,:];A=(projmat@G)*(np.sqrt(wt)/sig)[:,None,None];rr=((projmat@e[:,:,None])[:,:,0]*(np.sqrt(wt)/sig)[:,None]).ravel();A=A.reshape(-1,6);rigstep=-np.linalg.solve(A.T@A+np.diag([100]*3+[4]*3),A.T@rr);gn=grad+prior*qstd
            if it==0: Hinv=np.eye(len(cols))/max(prior,5.*len(y));oldgrad=None
            elif oldgrad is not None:
                dy=gn-oldgrad;sstep=qstd-prevq;den=sstep@dy
                if den>1e-8:
                    B=np.eye(len(cols))-np.outer(sstep,dy)/den;Hinv=B@Hinv@B.T+np.outer(sstep,sstep)/den
            step=-Hinv@gn;step/=max(1,np.linalg.norm(step)/1.8);rigstep/=max(1,np.linalg.norm(rigstep[:3])/.18,np.linalg.norm(rigstep[3:])/.25);oldgrad=gn.copy();prevq=qstd.copy();new=old
            if method=='B4-SVD':
                tm_svd=time.perf_counter();J,_=design(body,q,R,a,tri,b,no,plane,sig,cols,sc,xpW-t);tcore+=time.perf_counter()-tm_svd;u,ss,vh=np.linalg.svd(J,full_matrices=False);keep=ss>max(1,.015*ss[0]);stepall=-(vh[keep].T*(ss[keep]/(ss[keep]**2+prior)))@(u[:,keep].T@rr);rigstep=stepall[:6]*np.r_[[.07]*3,[.15]*3];step=stepall[6:];step/=max(1,np.linalg.norm(step)/1.8)
            for factor in (1.,.4,.15,.05):
                qtry=np.clip(qstd+factor*step,-3,3);qt=q.clone();qt[cols]=T(qtry*sc);rt=rotation_matrix(factor*rigstep[3:])@R;tt=t+rigstep[:3]*factor
                with torch.no_grad():nv,nj=body(qt);nv=nv.numpy().astype(float);nj=nj.numpy().astype(float)
                test=cost(nv,rt,tt,a,tri,b,y,no,sig,plane,robust,delta,qtry,prior)
                if test<old: new=test;q=qt;qstd=qtry;R=rt;t=tt;vb=nv;jb=nj;break
        hist.append([it,float(old),float(new),swap]);
        if new>old+1e-5: R,t,a=oldR,oldt,olda;status='rejected';break
        if old-new<tol*max(1,old):status='tolerance' if new<old else 'no_accepted_step';break
    if diagnose and len(y):
        vw=transform(vb,R,t,a);tm=time.perf_counter();tri,b,no,ids=make_match(vw,F,y,dirs,oracle,mode,nc);xx=points(vw,tri,b);actual=plane.copy();actual[:nc]=oracle is None;J,nuis=design(body,q,R,a,tri,b,no,actual,sig,cols,sc,xx-t);sing=np.linalg.svd(J,compute_uv=False);C=J.T@J;den=np.sqrt(np.maximum(C.diagonal(),1e-15));corr=C/(den[:,None]*den[None,:]);i1=6+sum(cols<136);i2=i1+sum((cols>=136)&(cols<164));groups=[np.arange(6),6+np.flatnonzero(cols<136),6+np.flatnonzero(cols>=164),6+np.flatnonzero((cols>=136)&(cols<164))];conf={f'{i}-{k}':float(np.max(abs(corr[np.ix_(u,v)]))) for i,u in enumerate(groups) for k,v in enumerate(groups) if i<k and len(u)*len(v)};P=np.eye(len(J))-nuis@np.linalg.pinv(nuis);ss2=np.linalg.svd(P@J,compute_uv=False);spec=dict(singular=sing.tolist(),rank=int((sing>1).sum()),rank_free_extrinsic=int((ss2>1).sum()),block_max_abs_cos=conf,unknown_tangents_eliminated=oracle is None);tcore+=time.perf_counter()-tm
    mesh=transform(vb,R,t,a);joint=transform(jb,R,t,a);res=float('nan');corrids=np.empty(0,int)
    if len(y):
        tm=time.perf_counter();tri,b,no,corrids=make_match(mesh,F,y,dirs,oracle,mode,nc);dist=np.linalg.norm(points(mesh,tri,b)-y,axis=1);res=float(dist[:nc].mean()*1000) if nc else float('nan');tc+=time.perf_counter()-tm
    return dict(mesh=mesh,joint=joint,q=q.detach().numpy(),R=R,t=t,a=a,hist=hist,correspondence_s=tc,jacobian_s=tcore,fit_s=time.perf_counter()-start,status=status,spec=spec,res=res,ids=corrids[:nc])

def design(body,q,R,a,tri,b,n,plane,sig,cols,sc,off):
    # Batched central finite differences at the CURRENT iterate, analytic external rigid columns.
    J=[];d=.025
    for col,sd in zip(cols,sc):
        u=q.detach().clone();u[col]+=d*sd;v=q.detach().clone();v[col]-=d*sd
        with torch.no_grad():vp=body(u)[0].numpy();vm=body(v)[0].numpy()
        J.append((points(vp-vm,tri,b)@R.T)*a/(2*d))
    grot=np.cross(np.eye(3)[None,:,:],off[:,None,:]).transpose(0,2,1);g=np.concatenate([np.tile(np.eye(3)*.07,(len(n),1,1)),grot*.15],axis=-1);allj=np.concatenate([g,np.stack(J,axis=-1)],axis=2)/sig[:,None,None];N=g/sig[:,None,None];P=np.tile(np.eye(3),(len(n),1,1));P[plane]=n[plane,:,None]*n[plane,None,:];return (P@allj).reshape(-1,allj.shape[-1]),(P@N).reshape(-1,6)
