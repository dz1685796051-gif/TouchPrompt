from pathlib import Path
import sys,os,json,csv,time
HERE=Path(__file__).resolve().parent;ROOT23=HERE.parents[1];V22=ROOT23/'probe_v2_2/scripts';V21=ROOT23/'probe_v2_1/scripts';sys.path.insert(0,str(V22));os.environ['PYTHONUTF8']='1'
from train22 import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
external=Path(os.environ['SPRINT23_OUTPUT']).expanduser().resolve()
reserved=(SRC,Path(os.environ['SPRINT21_OUTPUT']).expanduser().resolve(),Path(os.environ['SPRINT22_OUTPUT']).expanduser().resolve())
if any(external.is_relative_to(p) or p.is_relative_to(external) for p in reserved):raise ValueError('V2.3 needs a separate external experiment directory')
OUT=external/'results';TMP=external/'work';WEIGHTS=external/'checkpoints'
for dr in (OUT,TMP,WEIGHTS):dr.mkdir(parents=True,exist_ok=True)
METRICS=('hidden_mm','untouched_mm','endpoint_mm','parent_deg','camera_mm','visible_degradation_mm','angle_mae_deg'); MODES=('correct','swapped','shuffled','null');BUD=(1,3,5,10);BOOT=np.random.default_rng(23001).integers(20,size=(4000,20))
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v))))+'\n',encoding='utf8')
def cint(v):
    v=np.asarray(v,dtype=float).reshape(-1);ix=BOOT if len(v)==20 else np.random.default_rng(23001).integers(len(v),size=(4000,len(v)));return (float(v.mean()),*map(float,np.quantile(v[ix].mean(1),[.025,.975])))
def byid(b,x,mask):
    return np.asarray([np.mean(x[q],axis=0) for i in VAL if np.any(q:=(mask&(b[:,0]==i)))])
def prior(net,rig,r,f):
    with torch.no_grad():
        xx=torch.zeros(1,10,10,device='cuda');xx[:,0,9]=1;return net(T(r['q'][None]),xx,T([f]),T(r['p'][None]),rig)[0][0]
def oldnet(kind,seed):
    if kind=='M2':
        sys.path.insert(0,str(V21));from paired import Net;m=Net('spatial',True).cuda().eval();path=Path(os.environ['SPRINT21_OUTPUT']).expanduser()/'checkpoints'/f'M2_{seed}.pt'
    else:m=Chain(kind).cuda().eval();path=Path(os.environ['SPRINT22_OUTPUT']).expanduser()/'checkpoints'/f'{kind}_{seed}.pt'
    m.load_state_dict(torch.load(path,weights_only=True));return m

def saveweights(net,filename):
    with filename.open('xb') as fp:torch.save(net.state_dict(),fp)

def offsets(p,delta,ff,rig):
    # Smooth, sign-specific slack from the frozen prior to each anatomical bound. Zero residual is exactly the prior.
    ix=rig.idx[ff];a=p.gather(1,ix);lo,hi=rig.limit[ff].unbind(-1);room=torch.where(delta>=0,hi-a,a-lo).clamp_min(1e-6);return p.scatter(1,ix,a+room*torch.tanh(delta/room))

def replication_methods():
    kept=list(json.loads((OUT/'shortlist.json').read_text())['train'])
    if 'R3' in kept and 'R2' not in kept:kept.append('R2')
    return kept
