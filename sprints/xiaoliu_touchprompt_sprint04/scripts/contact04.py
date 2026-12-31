from common04 import *
sys.path[:0]=[str(S2/'scripts'),str(S3/'scripts')]
from robot import Robot,Skin
from geometry03 import Mesh
from scipy.spatial import cKDTree

NUM=2.e-9

def levers(r,g):
    m=r.m;b=int(m.geom_bodyid[g]);assert not np.any(m.jnt_pos);l=np.linalg.norm(m.geom_pos[g])+m.geom_rbound[g];out=np.zeros(7)
    while b:
        for j in range(m.body_jntadr[b],m.body_jntadr[b]+m.body_jntnum[b]):
            hit=np.flatnonzero(r.a==m.jnt_qposadr[j]);out[hit]=l
        l+=np.linalg.norm(m.body_pos[b]);b=int(m.body_parentid[b])
    return out

def near_axis(p,a,X,h):
    t=np.clip((X-p)@a,-h,h);return np.linalg.norm(X-p-t[:,None]*a,axis=1)

def witness(mesh,p,a,h,r,motion,start,dr):
    ids=mesh.tree.query_ball_point(p,r+h+motion+mesh.rmax+NUM);tri=mesh.tri[ids].copy();lo=np.inf;hi=-lo
    for depth in range(19):
        if not len(tri):break
        c=tri.mean(1);rr=np.linalg.norm(tri-c[:,None],axis=2).max(1);keep=near_axis(p,a,c,h)-rr<=r+motion+NUM;tri=tri[keep];rr=rr[keep]
        if not len(tri):break
        small=(rr<=.000018)|(depth==18);x=(tri[small]-start)@dr
        if x.size:lo=min(lo,x.min());hi=max(hi,x.max())
        tri=tri[~small];A,B,C=tri.transpose(1,0,2);AB=(A+B)/2;BC=(B+C)/2;CA=(C+A)/2;tri=np.concatenate([np.stack(t,1) for t in [(A,AB,CA),(AB,B,BC),(CA,BC,C),(AB,BC,CA)]])
    if not np.isfinite(lo):return np.nan,np.nan
    return lo-NUM,hi+NUM

def run_trace(r,Q,skin,mesh,start,dr,record_tip):
    lever=levers(r,r.g);bounds=np.abs(np.diff(Q,axis=0))@lever;cum=np.r_[0,np.cumsum(bounds)];trace=[];endpts=[];maxratio=0.
    for q in Q:
        r.set(q);p=r.pos();a=r.axis();trace.append(p);endpts.append([p+r.half*a,p-r.half*a]);
    trace=np.array(trace);endpts=np.array(endpts);np.testing.assert_allclose(trace,record_tip,atol=1.e-7,rtol=0);lengths=np.linalg.norm(np.diff(endpts,axis=0),axis=2).max(1);assert np.all(lengths<=bounds+1.e-10)
    first=None;last=None;scans=0
    def eval_(i,t,span):
        r.set(Q[i]+t*(Q[i+1]-Q[i]));p=r.pos();a=r.axis()
        for n in (9,33,129,513,2049,8193):
            ds,ww=skin.nearest(p+np.linspace(-r.half,r.half,n)[:,None]*a);k=ds.argmin();high=ds[k]-r.rad+NUM;low=np.sqrt(max(0.,ds[k]**2-(r.half/(n-1))**2))-r.rad-NUM
            # The nearest point along the segment is either a sampled endpoint or an interior orthogonal projection.
            if low>span/2 or high<0 or n==8193:return low,high,ww[k]
    def scan(i,a,b):
        nonlocal first,last,scans
        scans+=1;mid=(a+b)/2;span=bounds[i]*(b-a);lo,hi,w=eval_(i,mid,span)
        if lo>span/2:return
        if span<.00000012 or b-a<1.e-10:
            if first is None:first=(i,a)
            for t in (a,mid,b):
                l,u,w=eval_(i,t,0)
                if u<0:last=(i,t,w.copy());return
            return
        scan(i,a,mid)
        if last is None:scan(i,mid,b)
    low,hi,_=eval_(0,0,0);inside=abs(mesh.winding(trace[0]))>.5
    base=dict(initial_gap_lb_m=low,initially_inside=int(inside),fk_arc_m=np.linalg.norm(np.diff(trace,axis=0),axis=1).sum(),max_fk_to_bound_ratio=float(np.max(lengths/np.maximum(bounds,1.e-18))),joint_motion_bound_m=bounds.sum())
    if low<=0 or inside:return dict(**base,status='initial_overlap_or_ambiguous'),{}
    for i in range(len(bounds)):
        scan(i,0.,1.)
        if last is not None:break
    if last is None:return dict(**base,status='no_certified_crossing' if first is None else 'grazing_or_unresolved'),{}
    i,a=first;j,b,w=last;motion=cum[j]+b*bounds[j]-cum[i]-a*bounds[i];r.set(Q[i]+a*(Q[i+1]-Q[i]));p=r.pos();axis=r.axis();lo,hi=witness(mesh,p,axis,r.half,r.rad,motion,start,dr);center=(p-start)@dr;valid=np.isfinite(lo+hi) and motion<=.001 and hi-lo<=.001
    return dict(**base,status='pass' if valid else 'range_or_motion_unresolved',time_lo_sample=i+a,time_hi_sample=j+b,motion_width_mm=motion*1000,surface_range_lo_mm=1000*lo,surface_range_hi_mm=1000*hi,surface_range_width_mm=1000*(hi-lo),center_range_lo_mm=1000*(center-motion),center_range_hi_mm=1000*(center+motion),subintervals=scans),dict(Q=Q,tip=trace,axis_endpoints=endpts,levers=lever,segment_bounds=bounds,bracket_Q=np.stack([Q[i]+a*(Q[i+1]-Q[i]),Q[j]+b*(Q[j+1]-Q[j])]),witness_inside_endpoint=w,axis_at_lower=axis,centre_at_lower=p)

def main():
    r=Robot(XML);old=rows(S3/'local_evidence/human_range.csv');out=[];unique={};d=LOCAL/'contact';d.mkdir(exist_ok=True);P=['P0','P1','P2','P3']
    for row in old:
        s=int(row['state']);k=P.index(row['policy'])*10+int(row['attempt'])-1;idir=S2/'local_evidence'/row['identity'];Z=np.load(idir/'metric.npz');A=np.load(idir/f'reach_state{s}.npz');B=A['T_base_from_optical'];idx=A['offsets'][k:k+2];Q=A['q_arm'][slice(*idx)];V=Z['truth'][s]@B[:3,:3].T+B[:3,3];F=Z['faces'];cmd=A['measured_optical'].reshape(40,10)[k,:7];key=(digest(V),digest(Q),digest(cmd));label=f"{row['identity']}_{s}_{row['policy']}_{row['attempt']}";duplicate=key in unique
        if not duplicate:
            sk=Skin(W/'TouchPrompt_GitHub',V,F);res,info=run_trace(r,Q,sk,Mesh(V,F),cmd[:3]@B[:3,:3].T+B[:3,3],B[:3,:3]@cmd[3:6],A['probe_base'][slice(*idx)]);sk.close();unique[key]=(label,res);np.savez_compressed(d/(label+'.npz'),mesh=V,faces=F,command_optical=cmd,T_base_from_optical=B,**info)
        primary,res=unique[key];out.append(dict(identity=row['identity'],state=s,policy=row['policy'],attempt=row['attempt'],unique_record=primary,duplicate=int(duplicate),former_motion_width_mm=float(row['max_probe_motion_bracket_m'])*1000,**res));print(label,res['status'],res.get('surface_range_width_mm'),flush=True)
    write(OUT/'first_contact_validation.csv',out)
if __name__=='__main__':main()
