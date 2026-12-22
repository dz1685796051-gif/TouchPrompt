"""Run the frozen public estimator on one RGB image and optional externally measured events."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from touchprompt.bridge import cache_rgb, conditioned_metric
from touchprompt.checkpoints import load_adapter
from touchprompt.upstream import build


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sam-assets',required=True,type=Path); p.add_argument('--image',required=True,type=Path)
    p.add_argument('--intrinsics',required=True,type=Path,help='3x3 .npy optical pinhole matrix')
    p.add_argument('--events',type=Path,help='Optional N x 15 .npy in estimator crop coordinates')
    p.add_argument('--device',default='cuda'); a=p.parse_args()
    import cv2
    image=cv2.imread(str(a.image),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None: p.error('Could not read RGB image')
    K=np.load(a.intrinsics,allow_pickle=False).astype('f')
    e=np.load(a.events,allow_pickle=False).astype('f') if a.events else np.empty((0,15),'f')
    if e.ndim!=2 or e.shape[1]!=15 or K.shape!=(3,3) or not np.isfinite(e).all() or not np.isfinite(K).all(): p.error('Invalid input dimensions or values')
    est=build(a.sam_assets,a.device); adapter=load_adapter('P2-Hybrid-Metric',device=a.device)
    with torch.no_grad():
        cache=cache_rgb(est,image[:,:,::-1].copy(),K)
        out,delta=conditioned_metric(est.model,cache,adapter,torch.tensor(e[None],device=a.device))
    print('vertices',tuple(out['pred_vertices'].shape),'translation_delta_mm',(1000*delta[0]).tolist())

if __name__=='__main__': main()
