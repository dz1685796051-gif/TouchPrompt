from base05 import *
from contact04 import Robot
from scipy.spatial import cKDTree

def main():
    z=np.load(case(130)/'V1_shin_workspace_01/layout.npz');a=np.load(S2/'local_evidence/workspace.npz');r=Robot(XML);B=z['B'];d=B[:3,2];Q=a['q_arm'];p=a['p_base'];v=a['axis_base'];idx=np.flatnonzero(a['collision_free']);tree=cKDTree(p[idx]);rows=[]
    for j,t in enumerate(z['oracle_targets']):
        o=(t-[0,0,.07])@B[:3,:3].T+B[:3,3];_,kk=tree.query(o,k=64);c=idx[kk];rank=np.argsort(np.linalg.norm(p[c]-o,axis=1)+.1*(1-v[c]@d));seeds=[r.home[r.a].copy()]
        for m in c[rank]:
            if all(np.linalg.norm(s-Q[m])>.3 for s in seeds):seeds.append(Q[m]);
            if len(seeds)==5:break
        for k,s in enumerate(seeds):
            q,res,ang=r.ik(o,d,s,70);coll='';
            if q is not None:r.set(q);coll=int(r.collision())
            rows.append(dict(command=j+1,seed_rank=k,solved=int(q is not None),endpoint_self_collision=coll,residual_m=res,axis_deg=ang,scope='endpoint_only_no_execution'))
    write(Figs/'secondary_endpoint_seeds.csv',rows);print('distinct endpoints solved',len({r['command'] for r in rows if r['solved']}))
if __name__=='__main__':main()
