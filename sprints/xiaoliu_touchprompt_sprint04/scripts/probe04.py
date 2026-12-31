from common04 import *
from scipy.spatial import cKDTree
from touchprompt.geometry import ray,nearest,raster

class Surface:
    def __init__(self,v,f):
        self.v=np.array(v,dtype=float);self.f=f;self.T=self.v[f];T=self.T;self.c=T.mean(1);self.lo=T.min(1);self.hi=T.max(1);self.normal=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);mag=np.linalg.norm(self.normal,axis=1);self.area=mag/2;self.normal/=np.maximum(mag,1.e-30)[:,None]
    def inside(self,p):
        if np.any(p<self.lo.min(0)) or np.any(p>self.hi.max(0)):return False
        a,b,c=(self.T-p).transpose(1,0,2);x,y,z=[np.linalg.norm(k,axis=1) for k in (a,b,c)];dot=lambda u,v:(u*v).sum(1);den=x*y*z+dot(a,b)*z+dot(b,c)*x+dot(c,a)*y;return abs(np.arctan2(dot(a,np.cross(b,c)),den).sum())>np.pi
    def sphere(self,o,R,L):
        ids=np.flatnonzero(np.all((self.lo[:,:2]-R<=o[:2])&(o[:2]<=self.hi[:,:2]+R),axis=1)&(self.hi[:,2]+R>=o[2])&(self.lo[:,2]-R<=o[2]+L));T=self.T[ids];N=self.normal[ids];best=np.inf;face=-1;w=None
        if not len(T):return best,face,w
        def offer(ts,pt,ok):
            nonlocal best,face,w
            ind=np.flatnonzero(ok&(ts>=-1.e-10)&(ts<=L+1.e-10)&np.isfinite(ts));
            if len(ind):
                k=ind[np.argmin(ts[ind])];v=max(0.,ts[k]);
                if v<best:best=v;face=ids[k];w=pt[k]
        with np.errstate(divide='ignore',invalid='ignore'):
            for sign in [-1,1]:
                t=(((T[:,0]-o)*N).sum(1)+sign*R)/N[:,2];p=np.broadcast_to(o,N.shape).copy();p[:,2]+=t;p-=sign*R*N;ok=abs(N[:,2])>1.e-13
                for k in range(3):ok &= (np.cross(T[:,(k+1)%3]-T[:,k],p-T[:,k])*N).sum(1)>=-1.e-14
                offer(t,p,ok)
            for k in range(3):
                a=T[:,k];e=T[:,(k+1)%3]-a;d=o-a;dist=R*R-(d[:,:2]**2).sum(1);offer(-d[:,2]-np.sqrt(np.maximum(dist,0)),a,dist>=0)
                ee=(e*e).sum(1);ed=(e*d).sum(1);ez=e[:,2];A=1-ez**2/ee;B=d[:,2]-ed*ez/ee;C=(d*d).sum(1)-ed**2/ee-R**2;disc=B**2-A*C;t=(-B-np.sqrt(np.maximum(disc,0)))/A;u=(ed+t*ez)/ee;offer(t,a+e*u[:,None],(A>1.e-12)&(disc>=0)&(u>=0)&(u<=1))
        return best,face,w
    def command(self,o,L,finite):
        dr=np.array([0.,0,1.]);h=.010 if finite else 0.;rad=.012 if finite else 0.;rear=o-h*dr
        if self.inside(rear):return 'initial_inside',None,None,None
        if not finite:
            fi,b=ray(self.v,self.f,o[None],dr[None]);
            if fi[0]>=0:
                p=(self.T[fi[0]]*b[0,:,None]).sum(0);t=p[2]-o[2]
                if 0<=t<=L:return 'hit',(max(0.,t-1.e-7),min(L,t+1.e-7)),p,fi[0]
            return 'miss',(L,L),None,None
        f,b=nearest(self.v,self.f,rear[None]);d=np.linalg.norm((self.T[f[0]]*b[0,:,None]).sum(0)-rear)
        if d<=rad+.00001:return 'initial_overlap',None,None,None
        hits=[self.sphere(rear,R,L+2*h) for R in (rad+.00001,rad,rad-.00001)];ts=np.array([k[0] for k in hits])-2*h
        if ts[0]<=0:return 'initial_overlap',None,None,None
        if not np.isfinite(ts[0]):return 'miss',(L,L),None,None
        if not np.isfinite(ts).all() or ts[2]-ts[0]>.001:return 'grazing_or_range_uncertain',None,None,None
        return 'hit',(ts[0]-1.e-9,ts[2]+1.e-9),hits[1][2],hits[1][1]

def geometry_test():
    F=np.array([[0,1,2],[0,2,3]]);D=[0,0,1];o=np.array([.01,.02,.1]);checks=[]
    for slope in [0.,.6,-.4]:
        v=np.array([[a,b,.3+slope*a] for a,b in [(-.2,-.2),(.2,-.2),(.2,.2),(-.2,.2)]]);s=Surface(v,F);t=.3+slope*o[0]-o[2]-.01-.012*np.sqrt(1+slope**2);status,b,w,f=s.command(o,.4,True);ok=status=='hit' and b[0]<=t<=b[1];checks.append(dict(case='plane_'+str(slope),expected_m=t,lo=b[0],hi=b[1],ok=int(ok)));assert ok
    tri=Surface(np.array([[0.,0.,.25],[.1,0,.25],[0,.1,.25]]),np.array([[0,1,2]]));
    for name,x,y,status in [('edge',.035,-.006,'hit'),('corner',-.004,-.005,'hit'),('grazing',.04,-.012,'grazing_or_range_uncertain'),('miss',.04,-.02,'miss'),('initial',.03,.03,'initial_overlap')]:
        p=np.array([x,y,.25 if name=='initial' else .1]);st,b,w,f=tri.command(p,.3,True);assert st==status,(name,st);t=.25-p[2]-.01-np.sqrt(max(0,.012**2-(min(x,0)**2+min(y,0)**2))) if st=='hit' else None;assert t is None or b[0]<=t<=b[1];checks.append(dict(case=name,expected_m=t,lo=b[0] if b else '',hi=b[1] if b else '',ok=1))
    write(LOCAL/'finite_sweep_tests.csv',checks)

def main():
    geometry_test();allrows=[];pairs=[];levelstats=[]
    for i in range(130,150):
        d=path(i);z=np.load(d/'scene.npz');F,G=z['faces'],z['truth'];truth=[Surface(g,F) for g in G];visible=[]
        for g in G:
            _,ids=raster(g,F);visible.append(ids)
        for level in range(4):
            tag=f'V{level}';a,b=[np.load(d/f'{tag}_s{st}.npz') for st in (0,1)];v=a['raw']+a['shift'];j=a['jraw']+a['shift'];tree=cKDTree(v);cmd=[]
            for t in [0,.22,.44,.66,.88]:
                for k,f in [(19,20),(3,4)]:
                    _,ix=tree.query((1-t)*j[k]+t*j[f],k=200);p=v[ix[np.argmin(v[ix,2])]];cmd.append(p-[0,0,.07])
            pred=Surface(v,F);same=str(a['image_hash'])==str(b['image_hash']);edge=int(z['edges'][level]);held=[]
            for source,mesh in [('reference_prior',pred),('GT0',truth[0]),('GT1',truth[1])]:
                for typ in ['ray','capsule']:
                    covered=np.zeros(len(F),bool);vals=[]
                    for n,o in enumerate(cmd):
                        result,rg,wit,face=mesh.command(o,.145,typ=='capsule');row=dict(identity=f'M{i}',level=tag,command=n+1,source=source,geometry=typ,status=result,valid=int(result in ['hit','miss']),hit=int(result=='hit'),range_lo_m=rg[0] if rg else '',range_hi_m=rg[1] if rg else '',same_rgb=int(same));allrows.append(row);vals.append(row)
                        if wit is not None:covered|=np.linalg.norm(mesh.c-wit,axis=1)<=.012
                    if source!='reference_prior':
                        s=int(source[-1]);fvis=visible[s];full=np.unique(fvis[fvis>=0]);front=fvis[:edge];seen=np.unique(front[front>=0]);occ=np.setdiff1d(full,seen);area=mesh.area[occ].sum();levelstats.append(dict(identity=f'M{i}',level=tag,state=s,geometry=typ,valid=sum(r['valid'] for r in vals),true_hits=sum(r['hit'] for r in vals),hidden_external_area_m2=area,footprint_hidden_area_m2=mesh.area[occ[covered[occ]]].sum(),fraction_of_hidden_area_uncontacted=1-mesh.area[occ[covered[occ]]].sum()/area if area else '',all_surface_fraction_uncontacted=1-mesh.area[covered].sum()/mesh.area.sum()));held.append(vals)
            for mode,(l,r) in zip(['ray','capsule'],[(held[0],held[2]),(held[1],held[3])]):
                for x,y in zip(l,r):
                    valid=x['valid'] and y['valid'];hit=bool(valid and x['hit']!=y['hit']);gap=max(0.,x['range_lo_m']-y['range_hi_m'],y['range_lo_m']-x['range_hi_m']) if x['hit'] and y['hit'] else 0.;pairs.append(dict(identity=f'M{i}',level=tag,geometry=mode,command=x['command'],joint_valid=int(valid),hit_disagreement=int(hit),range_diff_lower_mm=1000*gap,reliable_range_disagreement=int(gap>.006),informative=int(hit or gap>.006),same_rgb=int(same)))
            np.savez_compressed(d/f'{tag}_commands.npz',origin=cmd,direction=np.tile([0.,0,1.],(10,1)),limit_m=.145,reference_state=0)
        print('B4',i,flush=True)
    write(OUT/'ideal_probe_observability.csv',pairs);write(LOCAL/'probe_events.csv',allrows);write(OUT/'figure_assets/probe_footprint.csv',levelstats)
if __name__=='__main__':(OUT/'figure_assets').mkdir(exist_ok=True);main()
