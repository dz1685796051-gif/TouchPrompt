from common41 import *
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(REPO));from touchprompt.geometry import ray,native
F=np.load(D/'faces.npy');cached=('static','rigid5','rigid15','rigid30','shrug');MOT=['static']+[f'{s}{v:+d}' for s,nums in [('axial',(-50,-30,-15,-5,5,15,30,50)),('perp',(-30,-15,-5,5,15,30)),('yaw',(-10,-5,-3,3,5,10))] for v in nums]+['shrug','mix_pos','mix_neg','rigid5','rigid15','rigid30'];SPEED=.05;TOL=.00025

def rays(v,o,d,L):
    j,b=ray(v,F,o,d);pts=(v[F[j.clip(0)]]*b[:,:,None]).sum(1);s=((pts-o)*d).sum(1);return np.where((j>=0)&(s>=0)&(s<=L),s,np.nan)
def rot(axis,deg):
    a=np.deg2rad(deg);x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]);return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
def inverse_rays(v,o,d,L,Q,t):return rays(v,(o-t)@Q,d@Q,L)
def fixed_oracle(v,g):
    v=v[::24].astype(float);g=g[::24].astype(float);u,_,w=np.linalg.svd((v-v.mean(0)).T@(g-g.mean(0)));Q=(u@np.diag([1,1,np.sign(np.linalg.det(u@w))])@w).T;return Q,g.mean(0)-v.mean(0)@Q.T

def job(arg):
    i,pn,oc=arg;seq=D/f'M{i:03}'/f'p{pn:02}'/f'o{oc}';p=seq/'static';
    with np.load(p/'commands.npz') as q:o,d,L=[q[k] for k in ('origin','direction','max_travel')];assert np.allclose(L,.44)
    with np.load(p/'eval_only.npz') as q:g=q['v']
    with np.load(p/'frame.npz') as q:v=q['prior'];R=q['T_optical_from_base'][:3,:3];ids=[7774,8021,6724,6889];axis=R[:,1];perp=R[:,0];vert=R[:,2];pivot=v[ids].mean(0);assert np.allclose(abs(d@axis),1,atol=1e-5);historic=rays(v,o,d,L);record=[]
    for code,mode in enumerate(MOT):
        Q=np.eye(3);t=np.zeros(3);current=comp=np.full(4,np.nan);has=mode in cached;regok=False
        if has:
            with np.load(seq/mode/'eval_only.npz') as q:gt=q['v'];oracle=q['oracle_rigid'];Q=oracle[:3,:3];t=oracle[:3,3]
            actual=rays(gt,o,d,L)
            if mode=='shrug':Q,t=fixed_oracle(g,gt)
            with np.load(seq/mode/'frame.npz') as q:current=rays(q['prior'],o,d,L)
            reg=json.loads((seq/mode/'registration.json').read_text())['matrix'];regok=reg is not None;reg=np.array(reg) if regok else np.eye(4);comp=inverse_rays(v,o,d,L,reg[:3,:3],reg[:3,3]);
        else:
            if mode.startswith('axial'):t=axis*int(mode[5:])*.001
            elif mode.startswith('perp'):t=perp*int(mode[4:])*.001
            elif mode.startswith('yaw'):Q=rot(vert,int(mode[3:]));t=pivot-Q@pivot
            else:
                sg=1 if mode=='mix_pos' else -1;Q=rot(vert,sg*5);t=pivot-Q@pivot+sg*(.015*axis+.015*perp)
            actual=inverse_rays(g,o,d,L,Q,t)
            if i==130 and pn==0 and oc==0:
                direct=rays(g@Q.T+t,o,d,L);assert np.allclose(direct,actual,atol=2e-6,equal_nan=True)
        ora=inverse_rays(v,o,d,L,Q,t)
        for side in (0,1):
            pair=np.arange(2*side,2*side+2);s=actual[pair];hit=np.isfinite(s);progress=float(np.min(s[hit])) if hit.any() else float(L[pair].min()); event='none' if not hit.any() else 'simultaneous' if hit.all() and abs(s[0]-s[1])<=TOL else 'single' if hit.sum()==1 else 'sequential';first=int(np.argmin(np.where(hit,s,np.inf))) if event in ('sequential','single') else -1;second=(1-first) if first>=0 else -1;remaining=(float(s[second]-progress) if event=='sequential' else 0. if event=='simultaneous' else np.nan);assert not np.isfinite(remaining) or remaining>=0
            record.append(dict(key=[i,pn,oc,code,side],event=['none','single','simultaneous','sequential'].index(event),first=first,progress=progress,time=progress/SPEED,remaining=remaining,actual=s,old=historic[pair],origin=o[pair],direction=d[pair],L=L[pair],available=int(has),regok=int(regok),current=current[pair],comp=comp[pair],oracle=ora[pair],angle_axis_projection=float(d[pair[0]]@axis)))
    return {k:np.asarray([r[k] for r in record]) for k in record[0]}

def main():
    native();arr=[];jobs=[(int(i),j,k) for i in list(TRAIN)+list(DEV) for j in range(10) for k in (0,1)];
    with ProcessPoolExecutor(max_workers=5) as pool:
        for j,s in enumerate(pool.map(job,jobs,chunksize=3)):
            arr.append(s)
            if j%200==0:print(j,flush=True)
    data={k:np.concatenate([z[k] for z in arr]) for k in arr[0]};assert len(data['key'])==len(jobs)*len(MOT)*2;np.savez_compressed(OUT/'B_events_private.npz',**data);save(OUT/'B_design.json',dict(modes=MOT,history='static t0 RGB-D only; freeze both t1 origin/direction; t2 movement completed and held constant throughout t3-t5; alternative worlds, no interpolation or moving-during-approach claim',speed_m_s=SPEED,simultaneous_tolerance_m=TOL,axial='robot base Y',perpendicular='robot base X (one orthogonal direction)',rotation='base Z around t0 visually predicted shoulder center',mixed='signed 15 mm on base X and Y plus signed 5 deg rotation',current_available=cached,oracle='known rigid transform of visual mesh; for shrug whole-body best fit rigid GT-to-GT diagnostic only',statuses=['none','single','simultaneous','sequential']))
if __name__=='__main__':main()
