from contact04 import *
import mujoco as mj
from itertools import combinations

class Safety:
    def __init__(self,r,mesh,skin=None,obs=None,obrad=0):
        self.r=r;self.mesh=mesh;self.skin=skin;self.obs=obs;self.obrad=obrad;m=r.m;self.ids=np.r_[r.other,r.g];self.weights={g:levers(r,g) for g in self.ids};self.pairs=[];self.nodes=0
        for a,b in combinations(self.ids,2):
            A,B=[m.body_weldid[m.geom_bodyid[g]] for g in (a,b)]
            if A==B or (A and B and (m.body_weldid[m.body_parentid[A]]==B or m.body_weldid[m.body_parentid[B]]==A)):continue
            if not ((m.geom_contype[a]&m.geom_conaffinity[b]) or (m.geom_contype[b]&m.geom_conaffinity[a])):continue
            x,y=self.weights[a],self.weights[b];relative=np.where((x>0)&(y>0),0,x+y);self.pairs.append((a,b,relative,min(-.0005,r.static.get(tuple(sorted((a,b))),0)-.0005)))
    def clearance(self,q,delta):
        r=self.r;m=r.m;r.set(q);pos=r.d.geom_xpos;box=m.geom_rbound
        weights=self.weights
        if r.collision():return 'self_collision',False
        unclear=False
        for a,b,w,baseline in self.pairs:
            move=w@delta
            if np.linalg.norm(pos[a]-pos[b])-box[a]-box[b]>move+.00001:continue
            dist=mj.mj_geomDistance(m,r.d,a,b,max(.01,move+.002),None)
            if dist < baseline-1.e-7:return 'self_collision_distance',False
            if dist-baseline<move+1.e-7:unclear=True
        if self.obs is not None:
            p=r.pos();ax=r.axis();signed=np.array([np.linalg.norm(pos[g]-self.obs)-box[g]-self.obrad for g in r.other]+[near_axis(p,ax,self.obs[None],r.half)[0]-r.rad-self.obrad])
            for g,v in zip(self.ids,signed):
                if v<=0:return 'obstacle_guard',False
                if v<=weights[g]@delta+1.e-8:unclear=True
        if self.skin is not None:
            ds,_=self.skin.nearest(pos[r.other]);ds-=box[r.other]
            for g,x in zip(r.other,ds):
                if x<=0:return 'other_link_bounding_guard',False
                if x<=weights[g]@delta+1.e-8:unclear=True
        else:
            for g in r.other:
                move=weights[g]@delta;p=pos[g];lb=np.linalg.norm(np.maximum(np.maximum(self.mesh.lo-p,p-self.mesh.hi),0))-box[g]
                if lb>move+.00002:continue
                typ={2:0,3:1,6:2}[m.geom_type[g]];gap,_,_=self.mesh.gap(typ,m.geom_size[g],p,r.d.geom_xmat[g].reshape(3,3))
                if gap<=.00002:return 'non_target_coupon_or_uncertain',False
                if gap<=move+.00002:unclear=True
        return 'clear',not unclear
    def certify(self,a,b,depth=0):
        self.nodes+=1;state,ok=self.clearance((a+b)/2,np.abs(b-a)/2)
        if state!='clear' or ok:return state
        if depth==16:return 'continuous_guard_uncertain'
        m=(a+b)/2;left=self.certify(a,m,depth+1);return left if left!='clear' else self.certify(m,b,depth+1)

def posik(r,goal,q):
    for _ in range(80):
        r.set(q);p=r.pos();e=goal-p
        if np.linalg.norm(e)<.0004:return q
        mj.mj_jac(r.m,r.d,r.jp,r.jr,p,r.b);J=r.jp[:,r.da];dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*1.e-5,e);q=np.clip(q+dq/max(1.,np.max(abs(dq))/.09),*r.lim.T)
    return None

def fixture():
    z=np.load(S1/'representative_cases/reachable_fixture/path.npz');r=Robot(XML);p0=r.pos().copy();c=np.r_[float(z['plane_x']),p0[1:]];sq=float(z['coupon_halfwidth']);V=np.array([c+[0,a,b] for a,b in [(-sq,-sq),(sq,-sq),(sq,sq),(-sq,sq)]]);F=np.array([[0,1,2],[0,2,3]]);mesh=Mesh(V,F);sk=Skin(W/'TouchPrompt_GitHub',V,F);safety=Safety(r,mesh,obs=z['obstacle_center'],obrad=float(z['obstacle_radius']));out=[];d=LOCAL/'fixture';d.mkdir(exist_ok=True)
    for n,pre in enumerate(z['prepose_base_m'][:2]):
        for method in ['direct','intermediate','existing_OMPL']:
            row=dict(scene='known_coupon',identity='fixture',state='',command=n+1,method=method,oracle='known_engineering_geometry',status='unavailable_not_attempted',reason='installed OMPL runtime and Xleo executable not found',effective_hit='',target_error_mm='')
            if method=='existing_OMPL':out.append(row);continue
            q=r.home[r.a].copy();r.set(q);nominal=np.r_[c[0],pre[1:]];Q=[q.copy()];tip=[r.pos()];waypoints=([pre+[0,.004,.004]] if method=='intermediate' else [])+[pre];st='complete_miss';ev={};aim=None;guard_nodes=safety.nodes
            initial,cert=safety.clearance(q,np.zeros(7));assert cert or initial!='clear';
            if initial!='clear':st='initial_'+initial
            else:
                for k,goal in enumerate(waypoints+[pre+[.002*i,0,0] for i in range(1,31)]):
                    probe=k>=len(waypoints);nextq=posik(r,goal,q.copy())
                    if nextq is None:st='ik_failure';break
                    check=safety.certify(q,nextq)
                    if check!='clear':st=check;break
                    # A normal-plane support function bounds the whole capsule, including the edges of the finite coupon.
                    def gap(fr):
                        r.set(q+fr*(nextq-q));return c[0]-r.pos()[0]-r.half*abs(r.axis()[0])-r.rad
                    motion=levers(r,r.g)@abs(nextq-q);found=None
                    def scan(a,b):
                        nonlocal found
                        m=(a+b)/2
                        if gap(m)>motion*(b-a)/2+1.e-9:return
                        if motion*(b-a)<1.e-7:
                            if found is None:found=[a,None]
                            if gap(b)<-1.e-9:found[1]=b
                            return
                        scan(a,m)
                        if found is None or found[1] is None:scan(m,b)
                    scan(0.,1.)
                    if found is not None:
                        a,b=found
                        if b is None:st='grazing_uncertain';break
                        qend=q+(nextq-q)*b;r.set(qend);p=r.pos();ax=r.axis();ep=p+ax*r.half*np.sign(ax[0]);aim=np.r_[c[0],ep[1:]];err=np.linalg.norm(aim-nominal);delta=motion*(b-a);inside=np.max(abs(aim[1:]-c[1:]))+delta<sq;st='verified_contact' if probe and inside and err<=.005 and delta<=.001 else 'target_or_transit_not_accepted';Q.append(qend);tip.append(p);ev=dict(contact_base=aim,independent_target=nominal,bracket_q=np.stack([q+a*(nextq-q),qend]),probe_axis=ax,probe_center=p);break
                    q=nextq;r.set(q);Q.append(q.copy());tip.append(r.pos())
            row.update(status=st,reason='',effective_hit=int(st=='verified_contact'),target_error_mm=np.linalg.norm(aim-nominal)*1000 if aim is not None else '',checked_intervals=safety.nodes-guard_nodes,end_samples=len(Q));np.savez_compressed(d/f'cmd{n+1}_{method}.npz',Q=Q,tip=tip,coupon=V,faces=F,obstacle=z['obstacle_center'],obstacle_radius=z['obstacle_radius'],command=pre,**ev);out.append(row);print(n+1,method,st,flush=True)
    sk.close();write(d/'attempts.csv',out);write(OUT/'robot_oracle_results.csv',out)
if __name__=='__main__':fixture()
