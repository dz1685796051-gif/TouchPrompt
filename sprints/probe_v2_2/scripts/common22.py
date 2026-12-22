from pathlib import Path
import os,sys,csv,json,hashlib
SRC=Path(__file__).resolve().parents[3]; D=Path(os.environ['SPRINT22_OUTPUT']).expanduser().resolve(); mf=Path(os.environ['SPRINT_MANIFEST']).expanduser().resolve(strict=True)
if D.is_relative_to(SRC):raise ValueError('SPRINT22_OUTPUT must be external to the checkout')
records=json.loads(mf.read_text()); entries={int(r['group']):r for r in records}; TRAIN=tuple(sorted(i for i,r in entries.items() if r['split']=='train'));VAL=tuple(sorted(i for i,r in entries.items() if r['split']=='validation'))
if len(entries)!=len(records) or len(records)!=120 or (len(TRAIN),len(VAL))!=(100,20) or min(entries)<0 or max(entries)>32767:raise ValueError('expected the development-only 100/20 V2 cache manifest')
RES=D/'results';WORK=D/'work';DATA=D/'data';CK=D/'checkpoints'
for directory in (RES,WORK,DATA,CK):directory.mkdir(parents=True,exist_ok=True)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MOMENTUM_ENABLED='0',HF_HUB_OFFLINE='1');sys.path[:0]=[str(SRC/'sprints/probe_v2/scripts'),str(SRC)];import numpy as np,torch
from collections import defaultdict
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from probe_net import V2
from touchprompt.geometry import ray,native
from build_pairs import render,K
GROUPS=TRAIN+VAL;SEEDS=(7201,7202,7203);FAM=('knee','elbow');IDX=[[50,51,52,59,60,61,53,62],[33,34,35,43,44,45,36,46]];PAR=[[18,2],[39,75]];END=[[20,4],[42,78]];MID=[[19,3],[40,76]];FLIP=np.float32([.01,-.01,-.01]);MHR=Path(os.environ['SPRINT_MHR_MODEL']).expanduser();BASE=Path(os.environ['SPRINT_BASE_NPZ']).expanduser();torch.set_num_threads(1)
def T(x,device='cuda'):return torch.as_tensor(x,device=device)
def A(x):return x.detach().cpu().numpy()
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def put(p,rows):
    if not rows:raise ValueError(p)
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def load(i,what,old=False):
    if i not in GROUPS:raise ValueError('sealed group')
    path=mf.parent/entries[i][what] if old or what=='rgb' else DATA/f'M{i:03}_{what}.npz'
    with np.load(path) as z:return {k:z[k] for k in z.files}
def netquat(q):
    q=F.normalize(q,dim=-1);x,y,z,w=q.unbind(-1);return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(*q.shape[:-1],3,3)
def info(x,y):return (((x[...,9]>.5)&(y[...,9]>.5))&((x[...,8]!=y[...,8])|((x[...,8]>.5)&(abs(x[...,7]-y[...,7])>.006)))).any(-1)
class Rig:
    def __init__(self,device='cuda'):
        self.dev=device;self.m=torch.jit.load(str(MHR),map_location=device).eval();self.flip=T(FLIP,device);self.limit=self.m.get_parameter_limits()[T(IDX,device)].contiguous();self.idx=T(IDX,device)
        for p in self.m.parameters():p.requires_grad_(False)
    def __call__(self,s,p,t):
        v,j=self.m(s,p,p.new_zeros(len(p),72));return v*self.flip+t[:,None],j[:,:,:3]*self.flip+t[:,None],j[:,:,3:7]
    def orient(self,q,f):return torch.diag(torch.sign(self.flip))@netquat(q[torch.arange(len(f),device=f.device)[:,None],T(PAR,self.dev)[f]])
    def apply(self,p,f,z):
        ids=self.idx[f];lim=self.limit[f];mid=lim.mean(-1);half=(lim[...,1]-lim[...,0])*.5;anchor=((p.gather(1,ids)-mid)/half).clamp(-.93,.93).atanh();return p.scatter(1,ids,mid+half*(anchor+z).tanh())
