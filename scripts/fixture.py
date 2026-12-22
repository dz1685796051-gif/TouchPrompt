"""Small, parameter-free visual host for interface tests. Not SAM, MHR, or a body predictor."""
from types import SimpleNamespace
import torch
from torch import nn
from touchprompt.simulation import proxy


class Resize(nn.Module):
    def __init__(self,width): super().__init__(); self.width=width
    def forward(self,x):
        return x.repeat_interleave(2,-1)[...,:self.width] if x.shape[-1]<self.width else x[...,:self.width]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn=nn.ModuleDict({k:Resize(n) for k,n in [('q_proj',512),('k_proj',512),('v_proj',512),('proj',1024)]})
    def forward(self,x,c,*unused):
        a=self.cross_attn
        return x+0.01*a.proj(a.q_proj(x)+a.k_proj(c).mean(1,keepdim=True)+a.v_proj(c).mean(1,keepdim=True)),c


class Camera(nn.Module):
    def __init__(self): super().__init__(); self.proj=Resize(3)
    def forward(self,x,bias): return self.proj(x)+bias


class Decoder(nn.Module):
    def __init__(self):
        super().__init__(); self.layers=nn.ModuleList([nn.Identity() for _ in range(3)]+[Layer() for _ in range(3)]); self.norm_final=nn.Identity()
    def forward(self,x,c,token_to_pose_output_fn,keypoint_token_update_fn,**unused):
        for layer in self.layers[3:]: x,c=layer(x,c,None,None,None)
        x=self.norm_final(x)
        return x,[token_to_pose_output_fn(x)]


class Host(nn.Module):
    device=torch.device('cpu')
    def __init__(self,v):
        super().__init__(); self.decoder=Decoder(); self.head_pose=nn.Module(); self.head_pose.proj=Resize(519); self.head_camera=Camera()
        self.init_camera=SimpleNamespace(weight=torch.zeros(1,3)); self.init_pose=SimpleNamespace(weight=torch.zeros(1,519))
        self.surface=torch.as_tensor(v-[0,0,3.2],dtype=torch.float32)[None]; self.token=torch.linspace(-.1,.1,2048).reshape(1,2,1024)
    def _initialize_batch(self,batch): pass
    def _flatten_person(self,x): return x.flatten(0,1)
    def forward_decoder(self,features,**unused):
        def output(x,**unused):
            v=self.surface+.001*x[:,:1,:3]; cam=self.head_camera(x[:,0],self.init_camera.weight)+torch.tensor([[0.,0.,3.2]])
            return {'pred_vertices':v,'pred_keypoints_3d':v[:,:7],'pred_cam_t':cam}
        return self.decoder(self.token,features,token_to_pose_output_fn=output,keypoint_token_update_fn=lambda x,p,*a:(x,p,None,None))
    def forward_pose_branch(self,batch):
        features=torch.zeros(1,3,1280); _,outs=self.forward_decoder(features)
        return dict(mhr=outs[-1],image_embeddings=features,condition_info=None)


class Estimator:
    def __init__(self):
        v,self.faces=proxy(); self.model=Host(v)
    def process_one_image(self,rgb,bboxes,cam_int,inference_type):
        assert bboxes is None and inference_type=='body' and rgb.ndim==3
        batch={'cam_int':cam_int,'img':torch.zeros(1,1,3,2,2),'affine_trans':torch.eye(2,3)[None,None]}
        out=self.model.forward_pose_branch(batch)['mhr']
        return [{'pred_vertices':out['pred_vertices'][0].numpy()}]
