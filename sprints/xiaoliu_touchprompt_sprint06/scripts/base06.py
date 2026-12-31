import csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parents[1];L=O/'local_evidence';F=O/'figure_assets';L.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
D=Path(os.getenv('TP_DESKTOP',str(Path.home()/'桌面')));W=D/'VT3Dbody';S2=D/'Xiaoliu_TouchPrompt_Sprint02';S4=D/'Xiaoliu_TouchPrompt_Sprint04';S5=D/'Xiaoliu_TouchPrompt_Sprint05';E4=S4/'local_evidence';E5=S5/'local_evidence';XML=D/'tactile-Guided/hardware/models/xleo/xleo.xml';sys.path[:0]=[str(W/'touchprompt_v2_2'),str(S5/'scripts'),str(S4/'scripts'),str(W/'TouchPrompt_GitHub')];IDS=[f'M{i}' for i in range(130,150)];REG=['all','visible','hidden','external_hidden','task','uncontacted'];BUDGETS=(0,1,3,5,10);K=np.array([[635.,0,256],[0,635,256],[0,0,1]]);IDX=[50,51,52,59,60,61,53,62]
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rs):
    assert rs
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native_eventbank():
    sys.path.insert(0,str(S5/'scripts'));from base05 import make_eventbank;return make_eventbank()
def check(rng=606,n=2000):return np.random.default_rng(rng).integers(0,20,(n,20))
def ci(v,draw):return np.percentile(v[draw].mean(1),[2.5,97.5])
