from common04 import *
from vision04 import bootstrap
from touchprompt.geometry import raster

def main():
    torch=bootstrap();rig=torch.jit.load(str(AS/'assets/mhr_model.pt'),map_location='cpu').eval();angles=np.load(S3/'local_evidence/training_proposals.npz')['angles'];assert angles.shape==(64,8);rs=[]
    for i in range(130,134):
        d=path(i);z=np.load(d/'scene.npz');F,G,Y=z['faces'],z['truth'],z['gt_joint'];h=np.load(S2/f'local_evidence/M{i}/metric.npz')['hidden_idx']
        for lev in range(4):
            for st in [0,1]:
                a=np.load(d/f'V{lev}_s{st}.npz');dep=a['visible_depth'];edge=int(z['edges'][lev]);p=a['pose'];s=a['shape'];t=a['t0']+a['shift'];base=a['raw']+a['shift'];vlist=[];jlist=[];accept=[]
                def visible(v):
                    pr,_=raster(v,F);A=pr[:edge];B=dep[:edge];u=(A>0)|(B>0);m=(A>0)&(B>0);return np.sum(m)/max(1,np.sum(u)),abs(A[m]-B[m]).mean() if m.any() else np.inf
                io,ma=visible(base)
                for angle in angles:
                    pp=p.copy();pp[IDX]=angle;v,j,_=dec(rig,s,pp,t);si,md=visible(v);accept.append(si>=io-.01 and md<=ma+.002 and np.isfinite(md));vlist.append(v.astype('f'));jlist.append(j.astype('f'))
                np.savez_compressed(d/f'V{lev}_s{st}_pool.npz',pose_indices=IDX,training_angles=angles,accepted=accept,joints=jlist,shape=s,pose=p,t_m=t,mesh_reconstruction='frozen MHR, FLIP then translation; unchanged 64 training draws');ids=np.flatnonzero(accept);J=np.array(jlist);V=np.array(vlist);ends=np.linalg.norm(J[:,[20,4]]-Y[st,[20,4]],axis=2).max(1);hidden=np.linalg.norm(V[:,h]-G[st,h],axis=2).mean(1);bh=np.linalg.norm(base[h]-G[st,h],axis=1).mean();be=np.linalg.norm((a['jraw']+a['shift'])[[20,4]]-Y[st,[20,4]],axis=1).max();rs.append(dict(identity=f'M{i}',state=st,level=f'V{lev}',K=64,retained=len(ids),g1_worst_ankle_mm=1000*be,g1_historical_hidden_pve_mm=1000*bh,best_joint_worst_ankle_mm=1000*ends[ids].min() if len(ids) else '',joint_coverage_pass=int(np.any((ends[ids]<=.145)&(hidden[ids]<bh))),proposal='unchanged_training_draws',selection='visible_silhouette_and_depth'))
        print('B3',i,flush=True)
    write(OUT/'figure_assets/hypothesis64.csv',rs)
if __name__=='__main__':(OUT/'figure_assets').mkdir(exist_ok=True);main()
