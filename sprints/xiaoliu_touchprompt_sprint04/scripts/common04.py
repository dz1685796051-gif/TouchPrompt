import csv,hashlib,os,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[1]; LOCAL=OUT/'local_evidence';LOCAL.mkdir(exist_ok=True)
DESK=Path(os.environ.get('TP_DESKTOP',str(Path.home()/'桌面')));W=DESK/'VT3Dbody';S2=DESK/'Xiaoliu_TouchPrompt_Sprint02';S3=DESK/'Xiaoliu_TouchPrompt_Sprint03';S1=DESK/'Xiaoliu_TouchPrompt_Sprint01';XML=DESK/'tactile-Guided/hardware/models/xleo/xleo.xml'; OLD=W/'touchprompt_v2/dataset/sprint_cache_headpanel'; AS=W/'assets/local/sam3d_dinov3'; IDX=[50,51,52,59,60,61,53,62];K=np.array([[635.,0,256],[0,635,256],[0,0,1]]);FLIP=np.array([.01,-.01,-.01]);sys.path.insert(0,str(W/'TouchPrompt_GitHub'))
if not (W/'TouchPrompt_GitHub/touchprompt/geometry.py').is_file():sys.path.insert(0,str(LOCAL/'redraw_runtime'))
def write(p,rs):
    assert rs
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def render(v,F):
    from touchprompt.geometry import raster,fnorm,unit
    z,ids=raster(v,F);ok=ids>=0;rgb=np.tile(np.uint8([225,232,237]),(512,512,1));shade=.46+.54*np.abs(fnorm(v,F)@unit(np.array([-.4,-.6,-.75])));rgb[ok]=(shade[ids[ok],None]*[162,144,122]).astype('uint8');return rgb,ids,z

def segment(v,a,b):
    d=b-a;t=np.clip(((v-a)@d)/(d@d),0,1);return np.linalg.norm(v-a-t[:,None]*d,axis=1)
def path(i):
    assert 130<=i<150;d=LOCAL/f'M{i}';d.mkdir(exist_ok=True);return d
def dec(rig,s,p,t):
    import torch
    from scipy.spatial.transform import Rotation
    pp=torch.tensor(p[None],dtype=torch.float32);vv,jj=rig(torch.tensor(s[None],dtype=torch.float32),pp,pp.new_zeros(1,72));v=vv[0].detach().numpy()*FLIP+t;j=jj[0,:,:3].detach().numpy()*FLIP+t;R=np.diag([1.,-1.,-1.])@Rotation.from_quat(jj[0,1,3:7].detach().numpy()).as_matrix();return v,j,R
