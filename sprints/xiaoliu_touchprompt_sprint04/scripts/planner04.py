from fixed04 import *
import ctypes as ct,time

def main():
    root=LOCAL/'fixture';rr=rows(OUT/'robot_oracle_results.csv');r=Robot(XML);model=np.load(S1/'representative_cases/reachable_fixture/path.npz');lib=ct.CDLL(str(LOCAL/'ompl_build/libfixture_rrt.so'));P=ct.POINTER(ct.c_double);CB=ct.CFUNCTYPE(ct.c_int,P,P);lib.solve_fixture.argtypes=[P,P,P,P,CB,P,ct.c_int];lib.solve_fixture.restype=ct.c_int;pointer=lambda a:a.ctypes.data_as(P);results=[]
    for n in (1,2):
        z=np.load(root/f'cmd{n}_direct.npz');m=Mesh(z['coupon'],z['faces']);sk=Skin(W/'TouchPrompt_GitHub',m.v,m.f);safe=Safety(r,m,obs=z['obstacle'],obrad=float(z['obstacle_radius']));X=z['Q'];start=X[0].copy();goal=X[1].copy();plane=float(model['plane_x']);lever=levers(r,r.g);rej=Counter();calls=0;technical=[]
        def safe_tip(a,b,depth=0):
            r.set((a+b)/2);gap=plane-r.pos()[0]-r.half*abs(r.axis()[0])-r.rad
            if gap<=1.e-8:return False
            if gap>.5*lever@abs(b-a)+1.e-8:return True
            if depth>=16:return False
            mid=(a+b)/2;return safe_tip(a,mid,depth+1) and safe_tip(mid,b,depth+1)
        def edge(a,b):
            why=safe.certify(a,b)
            if why!='clear':rej[why]+=1;return 0
            if not safe_tip(a,b):rej['premature_coupon_or_uncertain']+=1;return 0
            return 1
        @CB
        def test(x,y):
            nonlocal calls
            calls+=1
            try:return edge(np.ctypeslib.as_array(x,(7,)).copy(),np.ctypeslib.as_array(y,(7,)).copy())
            except Exception as e:technical.append(str(e));return 0
        lo,hi=(v.copy() for v in r.lim.T);buf=np.empty((1024,7));t0=time.monotonic();count=lib.solve_fixture(pointer(lo),pointer(hi),pointer(start),pointer(goal),test,pointer(buf),len(buf));elapsed=time.monotonic()-t0;status='planner_no_exact_solution';err='';save={};q=buf[:max(0,count)].copy();assert not technical,technical
        if count>0:
            np.testing.assert_allclose(q[0],start,atol=1.e-9);np.testing.assert_allclose(q[-1],goal,atol=1.e-9);assert all(edge(a,b) for a,b in zip(q[:-1],q[1:]));Q=np.concatenate([q,X[2:]],axis=0);tips=[]
            for x in Q:r.set(x);tips.append(r.pos())
            assert all(safe.certify(a,b)=='clear' for a,b in zip(Q[:-1],Q[1:]));R,info=run_trace(r,Q,sk,m,z['command'],np.array([1.,0,0]),np.array(tips));status=R['status'];save.update(Q=Q,tip=tips,coupon=m.v,faces=m.f,nominal_target=z['independent_target'],**{k:v for k,v in info.items() if k not in ['Q','tip']})
            if status=='pass':
                r.set(info['bracket_Q'][0]);bb=np.array([witness(m,r.pos(),r.axis(),r.half,r.rad,R['motion_width_mm']/1000,z['independent_target'],u) for u in np.eye(3)]);err=1000*np.linalg.norm(np.max(abs(bb),axis=1));status='verified_contact' if err<=5 else 'target_not_certified';save['target_error_box_m']=bb
        sk.close();np.savez_compressed(root/f'cmd{n}_OMPL.npz',planner_Q=q,**save);result=dict(scene='known_coupon',identity='fixture',state='',command=str(n),method='existing_OMPL',oracle='known_engineering_geometry',status=status,reason='vendored OMPL RRTConnect, 7 right joints, all edges use continuous guard; fixed original probe stroke',effective_hit=int(status=='verified_contact'),target_error_mm=err,planner_seconds=elapsed,planner_nodes_returned=count,collision_callbacks=calls,rejections=str(dict(rej)),start_equals_goal=int(np.allclose(start,goal)));results.append(result);print('OMPL fixture',n,status,count,elapsed,err)
    write(root/'ompl_attempts.csv',results);it={r['command']:r for r in results};write(OUT/'robot_oracle_results.csv',[it[r['command']] if r['method']=='existing_OMPL' else r for r in rr]);
if __name__=='__main__':
    from collections import Counter
    main()
