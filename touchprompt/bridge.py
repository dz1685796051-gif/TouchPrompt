import numpy as np
import torch
from .model import PoseOnly
from .geometry import projection

class Capture:
    def __init__(self, model):
        self.model = model
        self.token = None
        self.branch = None
        self.handles = [model.decoder.norm_final.register_forward_hook(self.norm), model.register_forward_hook(lambda *args: None)]
        self.original = model.forward_pose_branch
        def branch(batch):
            out = self.original(batch)
            self.branch = out
            self.batch = batch
            return out
        model.forward_pose_branch = branch

    def norm(self, module, inputs, output):
        self.token = output[:, 0].detach().clone()

    def close(self):
        for h in self.handles:
            h.remove()
        self.model.forward_pose_branch = self.original

class CpuMHR(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module.cpu()

    def forward(self, shape, pose, expression):
        outputs = self.module(shape.cpu(), pose.cpu(), expression.cpu())
        return tuple(x.to(shape.device) for x in outputs)

def replay(model, q, batch):
    model._initialize_batch(batch)
    out = model.head_pose(q, model.init_pose.weight.expand(len(q), -1))
    out['pred_cam'] = model.head_camera(q, model.init_camera.weight.expand(len(q), -1))
    return model.camera_project(out, batch)
def set_batch(model,batch):
    model._initialize_batch(batch)
    model.body_batch_idx=torch.arange(batch['img'].shape[0]*batch['img'].shape[1],device=model.device)
    model.hand_batch_idx=torch.empty(0,dtype=torch.long,device=model.device)

def dummy(features):
    p=features.new_zeros((len(features),1,3));p[...,2]=-2;return p

class BoundaryCapture(Capture):
    def __init__(self,model):
        super().__init__(model);self.boundary=None
        self.handles.append(model.decoder.layers[3].register_forward_pre_hook(self.capture_boundary))
    def capture_boundary(self,module,args):
        self.boundary=tuple(a.detach().clone() if isinstance(a,torch.Tensor) else a for a in args)

def lora_hooks(model,adapter):
    hs=[]
    for name in adapter.lora_names:
        branch=adapter.loras[name.replace('.','__')]
        def hook(m,args,out,branch=branch):return out+branch(args[0])
        hs.append(model.get_submodule(name).register_forward_hook(hook))
    return hs

def middle_delta(model,adapter,x,events):
    q=x[:,0]
    raw=torch.cat([model.head_pose.proj(q)+model.init_pose.weight,model.head_camera(q,model.init_camera.weight)],-1)
    return adapter(x,raw,events)

def suffix_forward(model,cache,adapter=None,events=None):
    set_batch(model,cache['batch']);decoder=model.decoder;original=decoder.forward
    state={'final':False};hs=[]
    if adapter is not None:hs=lora_hooks(model,adapter)
    def camhook(m,args,out):
        if state['final']:return out+state['camera']
    if adapter is not None:hs.append(model.head_camera.proj.register_forward_hook(camhook))
    def suffix(token,image,token_pe=None,image_pe=None,mask=None,channel_first=True,token_to_pose_output_fn=None,keypoint_token_update_fn=None,**kw):
        x,context,xpe,cpe,xmask=cache['boundary'];delta=x.new_zeros(1)
        if adapter is not None:
            local,state['camera']=middle_delta(model,adapter,x,events)
            delta=torch.cat([local.flatten(),state['camera'].flatten()])
            x=x+local
        preds=[]
        for index in range(3,len(decoder.layers)):
            x,context=decoder.layers[index](x,context,xpe,cpe,xmask)
            state['final']=index==len(decoder.layers)-1
            curr=token_to_pose_output_fn(decoder.norm_final(x),prev_pose_output=preds[-1] if preds else None,layer_idx=index)
            state['final']=False;preds.append(curr)
            if index<len(decoder.layers)-1:x,xpe,_,_=keypoint_token_update_fn(x,xpe,curr,index)
        cache['_last_delta']=delta
        return decoder.norm_final(x),preds
    decoder.forward=suffix
    try:
        _,out=model.forward_decoder(cache['features'],keypoints=dummy(cache['features']),condition_info=cache['condition'],batch=cache['batch'])
        return out[-1],cache.pop('_last_delta')
    finally:
        decoder.forward=original
        for h in hs:h.remove()

def conditioned(model,cache,adapter,events):
    set_batch(model,cache['batch'])
    if events.shape[1]==0 or not bool((events[...,-1]>.5).any()):return cache['output'],cache['q'].new_zeros(1)
    if adapter.kind!='P1':return suffix_forward(model,cache,adapter,events)
    delta,_=adapter(cache['q'],cache['rawparams'],events)
    npose=model.init_pose.weight.shape[-1]
    hs=[model.head_pose.proj.register_forward_hook(lambda m,i,o:o+delta[:,:npose]),model.head_camera.proj.register_forward_hook(lambda m,i,o:o+delta[:,npose:])]
    try:return replay(model,cache['q'],cache['batch']),delta
    finally:
        for h in hs:h.remove()
def metric_inputs(model, cache, kind):
    if kind == 'P1':
        return cache['q'], cache['rawparams'][:, :-3]
    q = cache['boundary'][0][:, 0]
    pose = model.head_pose.proj(q) + model.init_pose.weight
    return q, pose

def reproject_metric(model, out, batch, translation):
    def perspective_projection(x, K):
        return ((x / x[..., 2:]) @ K.transpose(-1, -2))[..., :2]
    result = dict(out)
    result['pred_cam_t'] = translation
    intrinsics = model._flatten_person(batch['cam_int'].unsqueeze(1).expand(
        -1, batch['img'].shape[1], -1, -1).contiguous())[model.body_batch_idx]
    points = result['pred_keypoints_3d'] + translation[:, None]
    result['pred_keypoints_2d'] = perspective_projection(points, intrinsics)
    result['pred_keypoints_2d_depth'] = points[..., 2]
    result['pred_keypoints_2d_verts'] = perspective_projection(result['pred_vertices'] + translation[:, None], intrinsics)
    if 'pred_keypoints_2d_cropped' in result:
        result['pred_keypoints_2d_cropped'] = model._full_to_crop(batch, result['pred_keypoints_2d'], model.body_batch_idx)
    result.pop('pred_cam', None)
    return result

def conditioned_metric(model, cache, adapter, events):
    if events.shape[1] == 0 or not bool((events[..., -1] > .5).any()):
        return cache['output'], cache['q'].new_zeros((1, 3))
    with torch.no_grad():
        pose_out, _ = conditioned(model, cache, PoseOnly(adapter.base), events)
        q, raw = metric_inputs(model, cache, adapter.kind)
    delta = adapter.translation(q, raw, events)
    return reproject_metric(model, pose_out, cache['batch'], cache['output']['pred_cam_t'] + delta), delta

def cache_rgb(est, rgb, K, box=None):
    cap = BoundaryCapture(est.model)
    try:
        with torch.no_grad():
            raw, = est.process_one_image(rgb, bboxes=None if box is None else box[None].astype('f'),
                                        cam_int=torch.tensor(K[None], dtype=torch.float32), inference_type='body')
            branch = cap.branch
            out = branch['mhr']
            assert np.array_equal(raw['pred_vertices'], out['pred_vertices'][0].cpu().numpy())
            params = torch.cat([est.model.head_pose.proj(cap.token) + est.model.init_pose.weight,
                                est.model.head_camera(cap.token, est.model.init_camera.weight)], -1)
            return dict(q=cap.token, rawparams=params, features=branch['image_embeddings'],
                        condition=branch['condition_info'], boundary=cap.boundary, batch=cap.batch, output=out)
    finally:
        cap.close()

def image_only_box(v0, K, width, height, rgb=None, synthetic=False):
    if synthetic:
        assert rgb is not None
        foreground = (rgb != [225, 232, 237]).any(-1) & (rgb != [80, 92, 104]).any(-1)
        yy, xx = np.nonzero(foreground)
        if len(xx) >= 16:
            lo, hi = np.array([xx.min(), yy.min()]), np.array([xx.max(), yy.max()])
        else:
            return np.array([0, 0, width - 1, height - 1], dtype='f'), 'full_frame_no_RGB_foreground'
        provenance = 'RGB_color_foreground_only_no_GT_mask'
    else:
        visible = v0[np.isfinite(v0).all(1) & (v0[:, 2] > .01)]
        if len(visible) < 16:
            return np.array([0, 0, width - 1, height - 1], dtype='f'), 'full_frame_no_positive_M0'
        uv = projection(visible, K)
        lo, hi = uv.min(0), uv.max(0)
        provenance = 'RGB_only_fullframe_M0_projected_surface_foreground_box_no_GT'
    lo = np.maximum(lo - 9, [0, 0])
    hi = np.minimum(hi + 9, [width - 1, height - 1])
    if np.any(hi - lo < 32):
        return np.array([0, 0, width - 1, height - 1], dtype='f'), 'full_frame_degenerate_image_only_box'
    return np.r_[lo, hi].astype('f'), provenance
