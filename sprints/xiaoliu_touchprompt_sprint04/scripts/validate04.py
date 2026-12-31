from contact04 import *
from scipy.optimize import brentq

def plane(center,n):
    e=np.eye(3)[np.argmin(abs(n))];u=np.cross(n,e);u/=np.linalg.norm(u);v=np.cross(n,u);V=np.array([center+.18*(a*u+b*v) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]);return Mesh(V,np.array([[0,1,2],[0,2,3]]))

def check():
    d=LOCAL/'fixture';A=np.load(d/'cmd2_direct.npz');r=Robot(XML);Q=A['Q'];c=A['coupon'].mean(0);rs=[]
    def test(name,Q,center,N,expected,ref=None):
        mesh=plane(center,N);skin=Skin(W/'TouchPrompt_GitHub',mesh.v,mesh.f);P=[]
        for q in Q:r.set(q);P.append(r.pos())
        res,_=run_trace(r,Q,skin,mesh,P[0],N,np.array(P));skin.close();ok=res['status']==expected
        if ref is not None:ok=ok and res['surface_range_lo_mm']<=ref<=res['surface_range_hi_mm']
        rs.append(dict(case=name,status=res['status'],expected=expected,lower_mm=res.get('surface_range_lo_mm',''),upper_mm=res.get('surface_range_hi_mm',''),analytic_millimetres=ref,passed=int(ok)));return ok
    for ang in [0,.22]:
        N=np.array([np.cos(ang),np.sin(ang),0]);r.set(Q[-1]);c=r.pos()+N*(r.half*abs(N@r.axis())+r.rad-.00012);r.set(Q[0]);test('plane_coupon_oblique_'+str(ang),Q,c,N,'pass',(c-r.pos())@N*1000)
    r.set(Q[0]);p=r.pos();N=np.array([1.,0,0]);c=p+N*(r.half*abs(N@r.axis())+r.rad-.002);test('initial_penetration',Q[:2],c,N,'initial_overlap_or_ambiguous')
    q=r.home[r.a].copy();r.set(q);id=r.m.joint('J_WRIST_R1').id;a=r.d.xaxis[id];origin=r.d.xanchor[id];e=np.stack([r.pos()+s*r.half*r.axis() for s in (-1,1)]);v=e-origin;radial=v-(v@a)[:,None]*a;k=np.argmax(np.linalg.norm(radial,axis=1));N=radial[k]/np.linalg.norm(radial[k]);c=e[k]+r.rad*N;off=np.zeros(7);off[-1]=.15;test('rotating_capsule_tangency',np.stack([q-off,q+off]),c,N,'grazing_or_unresolved')
    rng=np.random.default_rng(404);ratios=[];lever=levers(r,r.g)
    for _ in range(300):
        q=rng.uniform(*r.lim.T);q2=np.clip(q+rng.uniform(-.02,.02,7),*r.lim.T);d=rng.normal(size=3);d/=np.linalg.norm(d);point=d*r.rad+[0,0,rng.uniform(-r.half,r.half)];pos=[]
        for v in (q,q2):r.set(v);pos.append(r.pos()+r.d.geom_xmat[r.g].reshape(3,3)@point)
        ratios.append(np.linalg.norm(pos[1]-pos[0])/(lever@abs(q2-q)+1.e-18))
    rs.append(dict(case='300_seeded_FK_material_points',status='empirical_bound_check',expected='<=1',max_displacement_ratio=max(ratios),passed=int(max(ratios)<=1+1.e-10)));write(LOCAL/'first_contact_controls.csv',rs);print([(r['case'],r['status'],r['passed']) for r in rs]);assert all(r['passed'] for r in rs)
if __name__=='__main__':check()
