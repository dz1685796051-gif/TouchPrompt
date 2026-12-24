from pathlib import Path
import sys, json, hashlib, os
import numpy as np
import torch
from PIL import Image, ImageDraw

SRC = Path(__file__).resolve().parent
ROOT = Path(os.environ['TOUCHPROMPT_DATA_ROOT']).expanduser().resolve()
OUT = Path(os.environ['TOUCHPROMPT_OUTPUT_ROOT']).expanduser().resolve()
P = Path(os.environ.get('TOUCHPROMPT_PERCEPTION_ROOT', ROOT.parent/'TAIHRI-xiao6-sense')).resolve()
ASSETS = Path(os.environ.get('TOUCHPROMPT_SAM_ASSETS', ROOT/'assets/local/sam3d_dinov3')).resolve()
TP = SRC.parents[2]
sys.path[:0] = [str(SRC/'protocol'), str(TP)]
from shoulder import INDEX, check_topology
from touchprompt.geometry import raster, fnorm, unit


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def inspect():
    torch.set_num_threads(2)
    cfg=json.loads((P/'predefined_action_new.json').read_text())['massage_shoulder_right']['points']
    idx=np.array([[p['robot_left_index'],p['robot_right_index']] for p in cfg]); assert np.array_equal(idx,list(INDEX.values()))
    prod=torch.load(P/'assets/character_torch__mesh__faces.pt',map_location='cpu',weights_only=True).numpy()
    state=torch.load(ASSETS/'model.ckpt',weights_only=True,mmap=True,map_location='cpu'); state=state.get('state_dict',state); research=state['head_pose.faces'].numpy(); assert np.equal(research,research.astype(np.int32)).all(); research=research.astype(np.int32)
    with np.load(ROOT/'TouchPrompt_Phase3B/data/M133/visible/eval_only.npz') as z: pose,shape,F=z['pose'],z['shape'],z['F']
    check_topology(prod,research,18439); check_topology(prod,F,18439); assert prod.shape==(36874,3) and prod.max()==18438 and prod.min()==0
    m=torch.jit.load(str(ASSETS/'assets/mhr_model.pt'),map_location='cpu').eval(); meta=json.loads((ROOT/'TouchPrompt_Phase3B/results/mhr_parameter_metadata.json').read_text()); names=meta['joint_names']; pars=meta['parameter_names']
    def rig(p):
        with torch.no_grad(): v,j=m(torch.tensor(shape[None]),torch.tensor(p[None]),torch.zeros(1,72))
        return v[0].numpy()*[.01,-.01,-.01],j[0,:,:3].numpy()*[.01,-.01,-.01]
    v,j=rig(pose); assert v.shape==(18439,3)
    distances=np.linalg.norm(v[idx][:,:,None,:]-j[[names.index('r_uparm'),names.index('l_uparm')]],axis=-1); shifts=[]
    for side in ['r','l']:
        moved=[]
        for axis in 'xyz':
            slot=pars.index(side+'_clavicle_r'+axis); p=pose.copy(); p[slot]=np.clip(p[slot]+.12,*meta['limits'][slot]); v1,_=rig(p); moved.append(np.linalg.norm(v1[idx]-v[idx],axis=-1))
        shifts.append((np.max(moved,axis=0)*1000).tolist())
    colors=[(224,63,53),(255,145,25),(40,130,225),(65,205,220)]; W,H=550,650; panel=Image.new('RGB',(W*4,H),(249,249,249)); draw=ImageDraw.Draw(panel)
    pivot=v[idx.ravel()].mean(0); light=unit(np.array([-.3,-.55,-1.]))
    for c,(label,yaw) in enumerate([('Front',0),('Back',180),('Side I',90),('Side II',-90)]):
        a=np.radians(yaw); R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); vv=(v-pivot)@R.T; vv[:,2]+=2.2; vv[:,1]+=.03; f=1150; dep,ids=raster(vv,F,W,H,f); fg=ids>=0; shade=.42+.55*abs(fnorm(vv,F)@light); rgb=np.full((H,W,3),248,np.uint8); rgb[fg]=shade[ids[fg],None]*np.array([195,198,202]); panel.paste(Image.fromarray(rgb),(c*W,0))
        uv=vv[idx.ravel(),:2]/vv[idx.ravel(),2,None]*f+[W/2,H/2]; uv[:,0]+=W*c
        for g in range(2):
            q=uv[2*g:2*g+2]; draw.line([tuple(p) for p in q],fill=colors[g*2],width=2); x,y=q.mean(0); draw.rectangle([x-3,y-3,x+3,y+3],fill='black')
        for k,(x,y) in enumerate(uv):
            draw.ellipse([x-5,y-5,x+5,y+5],fill=colors[k],outline='black'); draw.text((x+6,y+(-16 if k%2==0 else 6)),str(idx.ravel()[k]),fill='black')
        draw.text((W*c+12,12),label+' | projected markers, incl. hidden points',fill='black')
    d=OUT/'topology'; d.mkdir(exist_ok=True); panel.save(d/'four_points_views.png'); np.savez(d/'seated_check.npz',idx=idx,vertices=v,faces=F,joints=j,shape=shape,pose=pose)
    near=distances.argmin(-1); anatomical=bool(np.array_equal(near,[[0,0],[1,1]])); shift=np.array(shifts); unilateral=bool(np.all(shift[0,0]>shift[0,1].max()) and np.all(shift[1,1]>shift[1,0].max())); result=dict(production_config=str(P/'predefined_action_new.json'),model=str(ASSETS),research_baseline='f7c1e90cb71e',review_baseline='b36a6ba4f360',synthetic_id='M133',indices=idx.tolist(),face_sha256=digest(prod),equal_face_arrays=True,vertices=len(v),faces=len(F),distance_to_R_L_uparm_mm=(distances*1000).round(2).tolist(),clavicle_perturbation_max_displacements_mm=shifts,nearest_named_joint_pass=anatomical,unilateral_response_pass=unilateral,pass_gate=anatomical and unilateral)
    (d/'audit.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result)); return result

if __name__=='__main__':
    if not inspect()['pass_gate']: raise SystemExit('Shoulder mapping gate failed: suspend index-dependent experiments')
