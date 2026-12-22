import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class LoRA(nn.Module):
    def __init__(self,inputs,outputs,rank=4):
        super().__init__()
        self.A=nn.Parameter(torch.empty(rank,inputs))
        self.B=nn.Parameter(torch.zeros(outputs,rank))
        nn.init.kaiming_uniform_(self.A,a=5**.5)
    def forward(self,x):
        return F.linear(F.linear(x,self.A),self.B)

class TouchAdapter(nn.Module):
    def __init__(self,kind,nraw=522,hidden=128,width=128):
        super().__init__()
        self.kind=kind
        self.encoder=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.query=nn.Sequential(nn.Linear(1024+nraw,width),nn.LayerNorm(width))
        self.attn=nn.MultiheadAttention(width,4,batch_first=True)
        self.output=nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,nraw if kind=='P1' else 1024))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
        if kind!='P1':
            self.camera=nn.Sequential(nn.Linear(width,32),nn.GELU(),nn.Linear(32,3))
            nn.init.zeros_(self.camera[-1].weight);nn.init.zeros_(self.camera[-1].bias)
        self.loras=nn.ModuleDict()
        self.lora_names=[]
        if kind=='P2-Hybrid':
            targets=json.loads(Path(__file__).with_name('lora_targets.json').read_text())
            for r in targets:
                self.lora_names.append(r['path'])
                self.loras[r['path'].replace('.','__')]=LoRA(r['in_features'],r['out_features'])
        self.register_buffer('scales',torch.tensor([1.,1.,1.,10.,10.,10.,10.,1.,1.,1.,1.,1e5,1e5,1e5,1.]))

    def forward(self,q,raw,events):
        q=q[:,None] if q.ndim==2 else q
        length=q.shape[1]
        valid=events[...,-1]>.5
        assert len(q)==1,'microbatch1; no ambiguous mixed-valid LoRA gate'
        if not events.shape[1] or not bool(valid.any()):
            local=q.new_zeros((len(q),length,self.output[-1].out_features))
            return (local[:,0],q.new_zeros(1,3)) if self.kind=='P1' else (local,q.new_zeros(1,3))
        query=self.query(torch.cat([q,raw[:,None].expand(-1,length,-1)],-1))
        z=self.encoder(events*self.scales)
        value,_=self.attn(query,z,z,key_padding_mask=~valid,need_weights=False)
        local=self.output(value)
        camera=self.camera(value[:,0]) if self.kind!='P1' else q.new_zeros(1,3)
        return (local[:,0] if self.kind=='P1' else local),camera

class MetricAdapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.kind = base.kind
        device = next(base.parameters()).device
        self.camera_query = nn.Sequential(nn.Linear(1024 + 519, 128), nn.LayerNorm(128)).to(device)
        with torch.no_grad():
            self.camera_query[0].weight.copy_(base.query[0].weight[:, :-3])
            self.camera_query[0].bias.copy_(base.query[0].bias)
            self.camera_query[1].load_state_dict(base.query[1].state_dict())
        self.metric_camera = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 3)).to(device)
        nn.init.zeros_(self.metric_camera[-1].weight)
        nn.init.zeros_(self.metric_camera[-1].bias)

    def translation(self, q, pose_raw, events):
        assert q.shape == (1, 1024) and pose_raw.shape == (1, 519)
        valid = events[..., -1] > .5
        if events.shape[1] == 0 or not bool(valid.any()):
            return q.new_zeros((1, 3))
        query = self.camera_query(torch.cat([q, pose_raw], -1))[:, None]
        encoded = self.base.encoder(events * self.base.scales)
        value, _ = self.base.attn(query, encoded, encoded, key_padding_mask=~valid, need_weights=False)
        return self.metric_camera(value[:, 0])

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith('base.')}

class PoseOnly(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.kind = base.kind
        self.lora_names = base.lora_names
        self.loras = base.loras

    def forward(self, q, raw, events):
        safe_raw = torch.cat([raw[:, :-3], torch.zeros_like(raw[:, -3:])], -1)
        local, _ = self.base(q, safe_raw, events)
        if self.kind == 'P1':
            local = torch.cat([local[:, :-3], torch.zeros_like(local[:, -3:])], -1)
        return local, q.new_zeros((1, 3))
