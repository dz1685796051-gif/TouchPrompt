"""Asset-free integration checks. Random/no-op weights do not establish reconstruction accuracy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from fixture import Estimator
from touchprompt.model import TouchAdapter,MetricAdapter
from touchprompt.bridge import cache_rgb,conditioned_metric
from touchprompt.hardware import same_pixel_events,split_branches
from touchprompt.train import closest
from touchprompt.simulation import proxy
from plot_results import summarize


def main():
    torch.manual_seed(1);torch.set_num_threads(1)
    est=Estimator();K=np.array([[300,0,128],[0,300,128],[0,0,1]],float);aff=np.eye(2,3);c=cache_rgb(est,np.zeros((256,256,3),np.uint8),K);v,f=proxy();ev,plan,mask=same_pixel_events(v,f,K,aff,(256,256),np.array([[0,0,3.3]]),[.9],[[1.8e-5]*3]);assert mask.tolist()==[True] and ev.shape==(1,15) and np.isclose(ev[0,6],3.3-plan[0,2]);base=TouchAdapter('P2-Hybrid');ad=MetricAdapter(base);n=sum(p.numel() for p in base.parameters());m=sum(p.numel() for p in ad.parameters() if p.requires_grad);assert (n,m)==(515843,202115)
    for arr in (np.empty((0,15),'f'),np.zeros((1,15),'f')):
        out,d=conditioned_metric(est.model,c,ad,torch.from_numpy(arr[None]));assert out is c['output'] and not d.any()
    out,d=conditioned_metric(est.model,c,ad,torch.tensor(ev[None]));assert torch.allclose(out['pred_vertices'],c['output']['pred_vertices']) and not d.any();(d-.1).square().sum().backward();assert torch.isfinite(ad.metric_camera[-1].bias.grad).all() and ad.metric_camera[-1].bias.grad.abs().sum()>0
    vv=torch.tensor(v,dtype=torch.float32,requires_grad=True); target=vv.detach()[[0]]+torch.tensor([[0.,0.,.02]]);near=closest(vv,f,target);(near-target).square().sum().backward();assert vv.grad is not None and torch.isfinite(vv.grad).all()
    delta=np.array([.001,.002,.003]);pieces=split_branches(v,v+delta,delta);assert np.allclose(pieces['pose_only'],v)
    rows=[dict(status='short_contacts',index=i,method='A',requested_n=5,sequence=s,error=x) for i,(s,x) in enumerate([('a',0),('a',2),('b',8)])];assert summarize(rows,'error','PROX')['A',5]==4.5 and np.isclose(summarize(rows,'error','3DPW')['A',5],10/3)
    print('PASS: parameter counts, valid/empty event paths, same-pixel probe, branch split, training gradients, aggregation.')

if __name__=='__main__':main()
