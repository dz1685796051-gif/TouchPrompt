from pathlib import Path
import os,sys,csv,json,hashlib
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; PUB=ROOT/'sprints/probe_v2/scripts'
output=Path(os.environ['SPRINT21_OUTPUT']).expanduser().resolve(); manifest=Path(os.environ['SPRINT_MANIFEST']).expanduser().resolve(strict=True)
if output.is_relative_to(ROOT): raise ValueError('use an external SPRINT21_OUTPUT')
RES=output/'results'; WORK=output/'work'; NEW=output/'checkpoints'; CK=Path(os.environ['SPRINT_V2_WEIGHTS']).expanduser().resolve(); BASE=Path(os.environ['SPRINT_BASE_NPZ']).expanduser().resolve()
for folder in (RES,WORK,NEW): folder.mkdir(parents=True,exist_ok=True)
records=json.loads(manifest.read_text()); entries={int(r['group']):r for r in records}
if len(entries)!=len(records) or any(r['split'] not in ('train','validation') for r in records):raise ValueError('only unique development training/validation groups are supported')
TRAIN=tuple(sorted(i for i,r in entries.items() if r['split']=='train'));VAL=tuple(sorted(i for i,r in entries.items() if r['split']=='validation'))
if (len(TRAIN),len(VAL))!=(100,20) or min(entries)<0 or max(entries)>32767:raise ValueError('V2.1 protocol requires 100 train and 20 validation groups with nonnegative int16 keys')
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MOMENTUM_ENABLED='0',HF_HUB_OFFLINE='1');sys.path.insert(0,str(PUB));import numpy as np, torch
from torch.nn import functional as F
from probe_net import V2
from scipy.spatial.transform import Rotation
from collections import defaultdict
SEEDS=(7201,7202,7203);FAM=('knee','elbow');IDX=[[53,62],[36,46]];PAR=[[18,2],[39,75]];END=[[20,4],[42,78]];CHAINS=[list(range(50,54))+list(range(59,63)),list(range(6,24))+list(range(30,37))+list(range(40,47))];FLIP=np.float32([.01,-.01,-.01]);MHR=Path(os.environ['SPRINT_MHR_MODEL']).expanduser();torch.set_num_threads(1)
def tensor(x,device='cuda'):return torch.as_tensor(x,device=device)
def arr(x):return x.detach().cpu().numpy()
def read(i):
    if i not in TRAIN+VAL:raise ValueError('not a development group')
    with np.load(manifest.parent/entries[i]['data']) as z:d={k:z[k] for k in z.files}
    with np.load(manifest.parent/entries[i]['rgb']) as z:r={k:z[k] for k in z.files}
    return d,r
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def put(p,rows):
    if not rows:raise ValueError(p)
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def loadcsv(p):
    with p.open() as h:return list(csv.DictReader(h))
def model(seed):
    m=V2().cuda().eval();m.load_state_dict(torch.load(CK/f'V2_full_{seed}.pt',weights_only=True));return m
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Rig:
    def __init__(self):
        self.m=torch.jit.load(str(MHR),map_location='cuda').eval();self.flip=tensor(FLIP)
        for param in self.m.parameters():param.requires_grad_(False)
    def __call__(self,s,p,t,ext=None):
        v,j=self.m(s,p,torch.zeros(len(p),72,device=p.device));v=v*self.flip;pos=j[:,:,:3]*self.flip
        if ext is not None:v=v@ext.transpose(-1,-2);pos=pos@ext.transpose(-1,-2)
        return v+t[:,None],pos+t[:,None],j[:,:,3:7]
def scatter(p,idx,a):return p.scatter(1,idx,a)
def informative(x,y):
    ok=(x[...,9]>.5)&(y[...,9]>.5);return (ok&((x[...,8]!=y[...,8])|((x[...,8]>.5)&(abs(x[...,7]-y[...,7])>.006)))).any(-1)
def scores(values):
    a=np.array(values,float);ix=np.random.default_rng(2101).integers(len(a),size=(3000,len(a)));lo,hi=np.quantile(a[ix].mean(1),[.025,.975]);return float(a.mean()),float(lo),float(hi)
