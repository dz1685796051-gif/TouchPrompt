from common04 import *
import argparse,time
from touchprompt.geometry import raster,nearest

def bootstrap():
    sys.path.insert(0,str(W/'FAST 3DB/results/run02/A0/_overlay'))
    for k in ['02_anatomy/phys4d_anatomy','FAST 3DB/phys4d_fast3db']:sys.path.append(str(W/k/'lib/python3.10/site-packages'))
    import torch
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    return torch

def main(only):
    torch=bootstrap();from scipy.spatial.transform import Rotation;from touchprompt.upstream import build;from touchprompt.bridge import cache_rgb
    rig=torch.jit.load(str(AS/'assets/mhr_model.pt'),map_location='cpu').eval();net=None
    base=np.load(W/'TouchPrompt_Phase3C/data/M000/visible/eval_only.npz');rest=base['pose'];v0=base['v'];j0=base['j'];mask=np.flatnonzero(np.minimum(segment(v0,j0[19,:3],j0[20,:3]),segment(v0,j0[3,:3],j0[4,:3]))<=.075);assert len(mask)>50
    vis=[];errors=[]
    for i in only:
        d=path(i);old=np.load(OLD/f'M{i}_data.npz');pred=np.load(OLD/f'M{i}_rgb.npz');met=np.load(S2/f'local_evidence/M{i}/metric.npz');angles=np.load(W/f'touchprompt_v2_2/data/M{i}_data.npz')['p0_angle'];F=met['faces'];G=met['truth'];Y=met['gt_joint'];Rgt=np.load(S2/f'local_evidence/M{i}/root_frames.npz')['gt'];j=Y[0];y=256+635*j[:,1]/j[:,2];hip,knee,ankle=[max(y[a],y[b]) for a,b in [(2,18),(3,19),(4,20)]];edges=[512,int(round((knee+ankle)/2)),int(round((hip+knee)/2)),int(old['edge'])];assert 0<edges[3]<edges[2]<edges[1]<512
        np.savez_compressed(d/'scene.npz',truth=G,gt_joint=Y,gt_root=Rgt,faces=F,leg_idx=mask,K=K,edges=edges);memo={}
        for st in (0,1):
            rgb,face,dep=render(G[st],F);pix=face>=0;yy,xx=np.nonzero(pix);g=G[st];ygt=Y[st];uv=256+635*ygt[:,:2]/ygt[:,2:];uvv=256+635*g[:,:2]/g[:,2:];patch=[np.flatnonzero(np.linalg.norm(g-q,axis=1)<=.075) for q in ygt[[1,18,2,19,3,20,4]]]
            for level,edge in enumerate(edges):
                tag=f'V{level}';rgb2=rgb.copy();rgb2[edge:]=[80,92,104];dt=dep.copy();dt[edge:]=0;historical_delta=int(np.any(rgb2!=old['rgb'],axis=2).sum()) if level==3 else '';image=old['rgb'] if level==3 else rgb2;h=digest(image);name=d/f'{tag}_s{st}.npz';observed=np.unique(F[np.unique(face[:edge][pix[:edge]])]);land={}
                for k,p,u in zip(['root','Rhip','Lhip','Rknee','Lknee','Rankle','Lankle'],patch,uv[[1,18,2,19,3,20,4]]):land[k+'_in_unmasked_frame']=int(0<=u[0]<512 and 0<=u[1]<edge);land[k+'_patch_visible']=int(bool(len(np.intersect1d(p,observed))))
                if level==3:
                    assert str(pred['rgb_hash'])==h;s,p,t,raw=[pred[k] for k in ['s','p','t0','v']];source='archived_V3'
                elif name.exists():
                    with np.load(name) as zz:assert str(zz['image_hash'])==h;s,p,t,raw=[zz[k] for k in ['shape','pose','t0','raw']];source='new_scene_cache'
                elif h in memo:s,p,t,raw=memo[h];source='identical_new_rgb'
                else:
                    if net is None:net=build(AS,'cuda')
                    c=cache_rgb(net,image,K,None);out=c['output'];arr=lambda x:x[0].detach().cpu().numpy().copy();s,p,t=map(arr,[out['shape'],out['mhr_model_params'],out['pred_cam_t']]);raw=arr(out['pred_vertices'])+t;del c,out;memo[h]=(s,p,t,raw);source='new_frozen_SAM'
                v,j,R=dec(rig,s,p,t);assert np.max(abs(v-raw))<.002
                if level==3:shift=met['G1_matrix'][:3,3];assert np.allclose(raw,met['raw'],atol=.002);overlap=len(met['sample_uv']);dt=met['depth']
                else:
                    rd,_=raster(raw,F);ys,xs=np.nonzero((dt>0)&(rd>0));overlap=len(xs);k=np.linspace(0,max(0,overlap-1),min(512,overlap)).astype(int);xx0,yy0=xs[k],ys[k];dire=np.c_[(xx0+.5-256)/635,(yy0+.5-256)/635,np.ones(len(k))];shift=np.median(dire*(dt[yy0,xx0]-rd[yy0,xx0])[:,None],axis=0) if overlap>=32 else np.zeros(3)
                vis.append(dict(identity=f'M{i}',state=st,level=tag,edge_px=edge,occluded_body_fraction=(yy>=edge).mean(),body_vertices_in_frame_fraction=np.all((uvv>=0)&(uvv<512),axis=1).mean(),visible_pixels=int(pix[:edge].sum()),historical_render_diff_pixels=historical_delta,cache_source=source,image_hash=h,g1_overlap_or_archived_sample_count=overlap,g1_fallback=int(overlap<32),**land));np.savez_compressed(name,image=image,image_hash=h,visible_depth=dt,shape=s,pose=p,t0=t,raw=raw,jraw=j,root_R=R,shift=shift,observed_vertices=observed)
                def score(method,vv,jj,rr,oracle):
                    ee=np.linalg.norm(vv[mask]-g[mask],axis=1);re=np.linalg.norm((vv[mask]-jj[1])-(g[mask]-ygt[1]),axis=1);jr=np.linalg.norm(jj-ygt,axis=1);jrrel=np.linalg.norm((jj-jj[1])-(ygt-ygt[1]),axis=1);ii,b=nearest(g,F,vv[mask]);surface=np.linalg.norm(vv[mask]-(g[F[ii]]*b[:,:,None]).sum(1),axis=1);errors.append(dict(identity=f'M{i}',state=st,level=tag,method=method,oracle=int(oracle),root_mm=jr[1]*1000,pelvis_midhip_mm=np.linalg.norm((jj[[18,2]]-ygt[[18,2]]).mean(0))*1000,hips_mm=jr[[18,2]].mean()*1000,root_deg=np.degrees(Rotation.from_matrix(Rgt[st].T@rr).magnitude()),knees_mm=jr[[19,3]].mean()*1000,ankles_mm=jr[[20,4]].mean()*1000,relative_hip_mm=jrrel[[18,2]].mean()*1000,relative_knee_mm=jrrel[[19,3]].mean()*1000,relative_ankle_mm=jrrel[[20,4]].mean()*1000,local_pve_mm=ee.mean()*1000,relative_local_pve_mm=re.mean()*1000,leg_pred_to_gt_surface_mm=surface.mean()*1000))
                score('G0',raw,j,R,0);v=raw+shift;j=j+shift;score('G1',v,j,R,0);D=Rgt[st]@R.T;ds=ygt[1]-j[1];hs=(ygt[[18,2]]-j[[18,2]]).mean(0);score('GT_root_position',v+ds,j+ds,R,1);score('GT_pelvis_translation_proxy',v+hs,j+hs,R,1);score('GT_root_rotation',(v-j[1])@D.T+j[1],(j-j[1])@D.T+j[1],Rgt[st],1)
                for nm,ii in [('GT_hip_pose',range(6)),('GT_knee_pose',[6,7]),('GT_root_hip_knee',range(8))]:
                    pp=p.copy();inds=np.array(list(ii));pp[np.array(IDX)[inds]]=angles[st,inds];vv,jj,rr=dec(rig,s,pp,t+shift)
                    if nm=='GT_root_hip_knee':rot=Rgt[st]@rr.T;vv=(vv-jj[1])@rot.T+ygt[1];jj=(jj-jj[1])@rot.T+ygt[1];rr=Rgt[st]
                    score(nm,vv,jj,rr,1)
        write(d/'visibility.csv',vis[-8:]);write(d/'errors.csv',errors[-64:]);print(f'M{i} frozen visual and repairs completed',flush=True)
    write(OUT/'visibility_ladder_results.csv',vis);write(OUT/'visual_error_decomposition.csv',errors)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--first',type=int,default=130);a.add_argument('--last',type=int,default=149);x=a.parse_args();main(range(x.first,x.last+1))
