"""Build a frozen estimator from user-supplied SAM 3D Body DINOv3 resources."""
from pathlib import Path
from unittest.mock import patch
import torch
from .bridge import CpuMHR


def build(assets, device):
    assets=Path(assets)
    cfgfile, mhr, weights, dino = [assets/p for p in ('model_config.yaml','assets/mhr_model.pt','model.ckpt','dinov3')]
    for p in (cfgfile,mhr,weights,dino/'hubconf.py'):
        if not p.is_file(): raise FileNotFoundError(f'Missing external SAM resource: {p.name}')
    from sam_3d_body import SAM3DBodyEstimator
    from sam_3d_body.models.meta_arch import SAM3DBody
    from sam_3d_body.utils.config import get_config
    cfg=get_config(str(cfgfile)); cfg.defrost()
    cfg.TRAIN.USE_FP16=False
    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH=str(mhr.resolve()); cfg.freeze()
    hub=torch.hub.load
    def local(repo,name,*args,**kwargs):
        if 'dinov3' not in str(repo).lower(): raise ValueError('Unsupported SAM backbone')
        return hub(str(dino.resolve()),name,*args,source='local',pretrained=False)
    with patch.object(torch.hub,'load',local): model=SAM3DBody(cfg)
    ck=torch.load(weights,weights_only=True,map_location='cpu',mmap=True)
    external=('head_pose.mhr.','head_pose_hand.mhr.')
    derived={'backbone.encoder.mask_token','head_pose.hand_pose_comps_ori','head_pose_hand.hand_pose_comps_ori','prompt_encoder.all_point_embeddings.weight'}
    state=ck.get('state_dict',ck)
    missing,extra=model.load_state_dict({k:v for k,v in state.items() if not k.startswith(external)},strict=False)
    if extra or any(k not in derived and not k.startswith(external) for k in missing): raise ValueError('Incompatible SAM checkpoint')
    model.requires_grad_(False).eval().to(device)
    if torch.device(device).type=='cuda':
        for head in (model.head_pose,model.head_pose_hand): head.mhr=CpuMHR(head.mhr)
    return SAM3DBodyEstimator(model,cfg)
