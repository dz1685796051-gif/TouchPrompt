import torch
from torch import nn

class ProbeNet(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;self.visual=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,64),nn.GELU());din=14;self.enc=nn.Sequential(nn.Linear(din,80),nn.GELU(),nn.Linear(80,64),nn.GELU());self.ordered=nn.Sequential(nn.Linear(din*10,128),nn.GELU(),nn.Linear(128,128));self.fusion=nn.Sequential(nn.Linear(194,96),nn.GELU(),nn.Linear(96,64),nn.GELU());self.pred=nn.Linear(64,3)
    def tokens(self,obs,hit_only=False):
        mask=obs[...,9]>0.5
        if hit_only:mask=mask&(obs[...,8]>.5)
        xy=obs[...,:2];ray=obs[...,3:6];hit=obs[...,8:9];travel=obs[...,7:8];end=obs[...,:3]+ray*travel
        x=torch.cat([xy*4,(obs[...,2:3]-1.7),ray,(obs[...,6:7]-2.8),(travel-1.4)*hit*3,hit,obs[...,9:10],end[...,:2]*hit*4,(end[...,2:3]-3)*hit*3,torch.sign(xy[...,:1])],-1);return x*mask[...,None],mask
    def forward(self,q,obs,family,hit_only=False):
        x,mask=self.tokens(obs,hit_only);h=self.enc(x)*mask[...,None];pooled=torch.cat([h.sum(1)/4,h.max(1).values],1);v=self.visual(q)
        if self.name=='B0':pooled=torch.zeros_like(pooled)
        if self.name in ('B1','B2'):v=torch.zeros_like(v)
        if self.name=='B1':pooled=self.ordered(x.flatten(1))
        y=self.pred(self.fusion(torch.cat([v,pooled,torch.nn.functional.one_hot(family,2).float()],1)));return y[:,0],y[:,1:]

class V2(ProbeNet):
    def __init__(self):
        super().__init__('V2');del self.pred,self.fusion,self.ordered
        self.query=nn.Linear(66,64);self.attn=nn.MultiheadAttention(64,4,batch_first=True);self.norm=nn.LayerNorm(64);self.dec=nn.Sequential(nn.Linear(128,96),nn.GELU(),nn.Linear(96,2));nn.init.zeros_(self.dec[-1].weight);nn.init.zeros_(self.dec[-1].bias)
    def forward(self,q,obs,family,hit_only=False):
        x,valid=self.tokens(obs,hit_only);z=self.enc(x);v=self.query(torch.cat([self.visual(q),nn.functional.one_hot(family,2).float()],1));empty=~valid.any(1);safe=valid.clone();safe[:,0]|=empty;att,_=self.attn(v[:,None],z,z,key_padding_mask=~safe,need_weights=False);h=self.norm(v+att[:,0]);delta=2.6*torch.tanh(self.dec(torch.cat([h,(z*valid[...,None]).sum(1)/4],1)));return delta.masked_fill(empty[:,None],0)
