import csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parents[1];L=O/'local_evidence';Figs=O/'figure_assets';L.mkdir(exist_ok=True);Figs.mkdir(exist_ok=True)
D=Path(os.getenv('TP_DESKTOP',str(Path.home()/'桌面')));W=D/'VT3Dbody';S1=D/'Xiaoliu_TouchPrompt_Sprint01';S2=D/'Xiaoliu_TouchPrompt_Sprint02';S3=D/'Xiaoliu_TouchPrompt_Sprint03';S4=D/'Xiaoliu_TouchPrompt_Sprint04';E4=S4/'local_evidence';XML=D/'tactile-Guided/hardware/models/xleo/xleo.xml';sys.path[:0]=[str(S4/'scripts'),str(W/'TouchPrompt_GitHub')];SEEDS=(7201,7202,7203);budgets=(0,1,3,5,10)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rs):
    assert rs
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def case(i):
    assert 130<=i<=149;d=L/f'M{i}';d.mkdir(exist_ok=True);return d

def make_eventbank():
    src=read(S4/'ideal_probe_observability.csv');bank={}
    for i in range(130,150):
        for lev in ('V0','V1'):
            cz=np.load(E4/f'M{i}'/(lev+'_commands.npz'));orig,d,Lm=[cz[k] for k in ['origin','direction','limit_m']];assert np.allclose(np.linalg.norm(d,axis=1),1)
            for geom in ('ray','capsule'):
                rr=sorted([r for r in src if r['identity']==f'M{i}' and r['level']==lev and r['geometry']==geom],key=lambda x:int(x['command']));assert [int(r['command']) for r in rr]==list(range(1,11));x=np.zeros((2,10,10),dtype=float);x[:,:,:3]=orig;x[:,:,3:6]=d;x[:,:,6]=Lm
                for st in (0,1):
                    for j,r in enumerate(rr):
                        k=f'GT{st}_';x[st,j,8:10]=int(r[k+'hit']),int(r[k+'valid']);x[st,j,7]=.5*(float(r[k+'range_lo_m'])+float(r[k+'range_hi_m'])) if x[st,j,9] else 0.
                np.testing.assert_array_equal(x[0,:,:7],x[1,:,:7]);bank[i,lev,geom]=x
    return bank

def variant(pair,st,n,condition):
    x=pair[st].copy();x[:,7:]=pair[1-st if condition=='swapped' else st,:,7:];x[n:]=0
    if condition=='no_contact':x[:]=0
    if condition in ('command_valid','hit_valid'):x[:,7]=0
    if condition=='command_valid':x[:,8]=0
    return x
