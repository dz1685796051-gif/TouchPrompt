"""One historical development image; compare the archived default box to the explicit Sprint01 box."""
import sys,argparse,os,json,hashlib
from pathlib import Path
import numpy as np

def main(w,o):
    sys.path[:0]=[str(w/'touchprompt_v2_2'),str(w/'FAST 3DB/results/run02/A0/_overlay')];from common22 import torch,K,Rig;from touchprompt.upstream import build;from touchprompt.bridge import cache_rgb
    old=w/'touchprompt_v2/dataset/sprint_cache_headpanel';a=np.load(old/'M130_data.npz');z=np.load(old/'M130_rgb.npz');img=a['rgb'];assert hashlib.sha256(img.tobytes()).hexdigest()==str(z['rgb_hash']);net=build(w/'assets/local/sam3d_dinov3','cuda');rig=Rig();out=[];save={}
    with torch.inference_mode():
        for variant,box in [('default_without_detector',None),('explicit_511',np.array([0,0,511,511],'f'))]:
            cache=cache_rgb(net,img,K,box);v=cache['output'];t=v['pred_cam_t'];mesh=(v['pred_vertices']+t[:,None])[0].cpu().numpy();rigv,_,_=rig(v['shape'],v['mhr_model_params'],t);aff=cache['batch']['affine_trans'].reshape(-1,2,3)[0].cpu().numpy();actualK=cache['batch']['cam_int'].reshape(-1,3,3)[0].cpu().numpy();np.testing.assert_allclose(actualK,K,atol=1e-4);diff=np.linalg.norm(mesh-z['v'],axis=1);corner=np.c_[[0,511,0,511],[0,0,511,511],np.ones(4)];out.append(dict(case='M130 historical RGB',box=variant,supplied_K_max_abs=float(np.max(abs(K-actualK))),max_corner_shift_from_archived_crop_px=float(np.linalg.norm(corner@(aff-z['affine']).T,axis=1).max()),camera_t_shift_from_cache_mm=float(np.linalg.norm(t.cpu().numpy()[0]-z['t0'])*1000),mesh_shift_from_cache_mm=float(diff.mean()*1000),mhr_redecode_max_mm=float(np.linalg.norm(rigv[0].cpu().numpy()-mesh,axis=1).max()*1000)));save[variant+'_affine']=aff;save[variant+'_t']=t.cpu().numpy();
    (o/'figure_assets/crop_audit.json').write_text(json.dumps(out,indent=2));np.savez_compressed(o/'local_evidence/crop_boundary.npz',K=K,**save);print(out)
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.workspace.resolve(),a.out.resolve())
