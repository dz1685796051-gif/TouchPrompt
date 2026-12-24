from measure import *


def multi(p,F):
    f=np.load(p/'frame.npz');v=f['prior'];gt=np.load(p/'eval_only.npz')['v']; oo,dd,LL=rays(v);masks=get_masks(F);result=[];audit=[]
    for side in (0,1):
        k=2*side;uvs=IDS[k:k+2];order=np.array([k,k+1,k,k+1,k]);o=oo[order].copy();direc=dd[order];lim=LL[order]; tangent=T[:3,2];tangent=unit(tangent-direc[0]*(direc[0]@tangent));o+=np.array([0,0,.018,-.018,-.018])[:,None]*tangent
        plan,va,_,_,_=query(v,F,o,direc,lim);hit,ok,_,_,travel=query(gt,F,o,direc,lim);rs=np.random.default_rng(SEED+side+int(digest(o)[:7],16));noise=rs.normal(0,.005,(5,3));template=np.load(OUT/'pilot/M001/p00/o0/static/eval_only.npz')['v'] if os.environ.get('TP_V3_FULL')=='1' else np.load(OUT/'topology/seated_check.npz')['vertices'];dist=np.linalg.norm(template[:,None]-template[uvs][None],axis=2).min(1);zone=np.flatnonzero(masks[side][0]&(dist>.065));assert len(zone)>0
        for n in (2,3,5):
            keep=va[:n]&ok[:n]; audit.extend(dict(side=side,budget=n,ordinal=h,hit=int(ok[h]),valid_command=int(va[h]),origin_x=o[h,0],origin_y=o[h,1],origin_z=o[h,2],dx=direc[h,0],dy=direc[h,1],dz=direc[h,2],max_travel=lim[h],actual_travel=travel[h] if ok[h] else lim[h]) for h in range(n));contact=hit[:n][keep];planned=plan[:n][keep]; contamination=np.linalg.norm(gt[zone,None]-contact,axis=2).min() if len(contact) else np.inf
            for sigma in (0,5):
                ds=contact+(noise[:n][keep] if sigma else 0)-planned;vv=v[zone];preds={'RGBD':vv,'translation':vv+(ds.mean(0) if len(ds) else 0)};preds['RBF']=vv
                if len(ds):
                    phi=lambda a,b:np.exp(-np.sum((a[:,None]-b[None])**2,axis=2)/(2*.11**2));preds['RBF']=vv+phi(vv,planned)@np.linalg.solve(phi(planned,planned)+.02*np.eye(len(ds)),ds)
                for name,val in preds.items():result.append(dict(frame='/'.join(p.parts[-4:]),side=side,budget=n,noise_mm=sigma,method=name,valid_hits=int(keep.sum()),fixed_vertices=len(zone),contam20=int(contamination<.02),contam30=int(contamination<.03),contam50=int(contamination<.05),fixed_other_pve_mm=np.linalg.norm(val-gt[zone],axis=1).mean()*1000))
    table(p/'auxiliary_commands.csv',audit);table(p/'auxiliary.csv',result)

def run(mode):
    d=OUT/mode;F=np.load(d/'faces.npy');paths=sorted(f.parent for f in d.glob('M*/p*/o*/static/frame.json'));done=0
    for p in paths:
        if not (p/'auxiliary.csv').exists():multi(p,F);done+=1
    print('auxiliary static scenes:',len(paths),'new:',done,flush=True)
if __name__=='__main__':run(sys.argv[1])
