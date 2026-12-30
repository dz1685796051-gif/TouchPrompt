"""Consume actual finite-probe attempt tokens with the frozen TouchPrompt model on the fixed dev case."""
import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np

def main(w,o):
    for rel in ('02_anatomy/phys4d_anatomy','FAST 3DB/phys4d_fast3db'):sys.path.append(str(w/rel/'lib/python3.10/site-packages'))
    sys.path[:0]=[str(w/'touchprompt_v2_3'),str(w/'FAST 3DB/results/run02/A0/_overlay')];os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MOMENTUM_ENABLED='0');from residual23 import Rig,Chain;from touchprompt.upstream import build;from touchprompt.bridge import cache_rgb,metric_inputs;import torch;from PIL import Image
    rig=Rig(); est=build(w/'assets/local/sam3d_dinov3','cuda');case=o/'representative_cases/M130'; rob=o/'representative_cases/reachable_M130';f=np.load(case/'frame.npz',allow_pickle=False);p=np.load(rob/'path.npz',allow_pickle=False);proof=json.loads((o/'local_evidence/ideal_lock.json').read_text());rows=[];bud=[0,1,3,5,10];events=p['token_optical'];assert events.shape==(10,10);np.testing.assert_allclose(events[:,:7],f['events'][:,:7]);xx=np.stack([np.concatenate([events[:b],np.zeros((10-b,10))]) for b in bud]); X=torch.as_tensor(xx,device='cuda',dtype=torch.float32);family=torch.zeros(len(bud),device='cuda',dtype=torch.long)
    with torch.inference_mode():
        c=cache_rgb(est,np.asarray(Image.open(case/'rgb.png').convert('RGB')),f['K'],np.array([0,0,511,511],np.float32));r=c['output'];q,_=metric_inputs(est.model,c,'P2-Hybrid');pose=r['mhr_model_params'];base=r['pred_vertices']+r['pred_cam_t'][:,None];as_metric=lambda vv:float(f['common_scale'])*vv@f['common_R_row']+f['common_t'];replayed=as_metric(base[0].cpu().numpy());np.testing.assert_allclose(replayed,f['rgbd_mesh'],atol=3e-4);mask=f['hidden_mask'];gt=f['gt_mesh']
        for seed in (7201,7202,7203):
            weight=w/f'touchprompt_v2_3/checkpoints/K2long_{seed}.pt';assert hashlib.sha256(weight.read_bytes()).hexdigest()==proof[weight.name];net=Chain('K2').cuda().eval();net.load_state_dict(torch.load(weight,weights_only=True)); t=time.perf_counter(); assert q.ndim==2 and q.shape[0]==1; pred=net(q.expand(len(bud),-1),X,family,pose.expand(len(bud),-1),rig)[0]; vv,_,_=rig(r['shape'].expand(len(bud),-1),pred,r['pred_cam_t'].expand(len(bud),-1));torch.cuda.synchronize();ms=1000*(time.perf_counter()-t)/len(bud)
            for k,b in enumerate(bud):
                native=as_metric(vv[k].cpu().numpy());n=int(xx[k,:,9].sum());v=native if n else f['rgbd_mesh'];err=lambda v:float(np.linalg.norm(v[mask]-gt[mask],axis=1).mean()*1000);rows.append(dict(identity='M130',scope='kinematic_development_only',seed=seed,budget=b,valid=n,measured_hits=int((xx[k,:,8]*xx[k,:,9]).sum()),returned='network' if n else 'shared_RGBD_prior',hidden_abs_pve_mm=err(v),raw_ungated_hidden_mm=err(native),forward_batch_amortized_ms=ms))
    with (rob/'frozen_K2_replay.csv').open('w',newline='') as file:ww=csv.DictWriter(file,fieldnames=rows[0]);ww.writeheader();ww.writerows(rows)
    print('K2 actual-token forward rows',len(rows),'valid',sum(r['valid'] for r in rows))
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.workspace.resolve(),a.out.resolve())
