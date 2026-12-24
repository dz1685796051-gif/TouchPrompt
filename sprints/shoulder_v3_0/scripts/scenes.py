import os,sys,ast,json,time
from pathlib import Path
from typing import Optional
from topology import ROOT,OUT,SRC,P,ASSETS,TP,digest
os.environ.update(MOMENTUM_ENABLED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
fast=ROOT/'FAST 3DB'; sys.path.insert(1,str(fast/'results/run02/A0/_overlay')); sys.path.extend(str(p/'lib/python3.10/site-packages') for p in (fast/'phys4d_fast3db',ROOT/'02_anatomy/phys4d_anatomy'))
import numpy as np, torch, cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from touchprompt.geometry import raster,fnorm,projection,unit,ray
from touchprompt.bridge import cache_rgb
from touchprompt.upstream import build
from shoulder import first_hit

IDS=np.array([7774,8021,6724,6889]); PILOT=(1,5,130,131); TRAIN=tuple(range(100)); DEV=tuple(range(130,150)); ALL=TRAIN+DEV
T=np.array(json.loads((ROOT/'xiao6_pipeline/results/hand_eye_T_base_to_cam.json').read_text())['T_base_to_cam']); K=np.ascontiguousarray(np.load(ROOT/'xiao6_pipeline/results/200859_blanket_no_touch/P.npy')[:,:3],dtype='f'); W,H=1280,720
FLIP=np.float32([.01,-.01,-.01]); motions=('static','rigid5','rigid15','rigid30','shrug'); mmdeg=[(0,0),(5,1),(15,3),(30,5),(0,0)]; ts=np.array([0.,.1,.1,.1,.1]); versions=json.loads((ROOT/'xiao6_pipeline/results/rgb_prior.json').read_text())['weights_sha256']; SEED=7201

def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def geom(v,F):
    w=v.copy(); w[:,0]=(K[0,0]*v[:,0]+(K[0,2]-W/2)*v[:,2])/K[0,0];w[:,1]=(K[1,1]*v[:,1]+(K[1,2]-H/2)*v[:,2])/K[0,0];return raster(w,F,W,H,float(K[0,0]))
def pack(path,**kw):
    tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,**kw);tmp.replace(path)
def same_source(fn, file):
    tree=ast.parse(file.read_text()); node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==fn); ns=dict(np=np,torch=torch,Optional=Optional,F=torch.nn.functional);exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns);return ns[fn]
filter_fg=same_source('_filter_rgb_by_depth_gpu',P/'xiao6_perception.py')

def cpu(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return type(x)(cpu(v) for v in x)
    return x

def draw(v,F,occ):
    dep,ids=geom(v,F); fg=ids>=0;rgb=np.full((H,W,3),[225,232,237],np.uint8); shade=.44+.55*np.abs(fnorm(v,F)@unit(np.array([-.4,-.6,-.75])));rgb[fg]=(shade[ids[fg],None]*[178,151,130]).astype('uint8');dep[~fg]=3.
    if occ:
        mask=np.zeros((H,W),np.uint8);cv2.line(mask,(30,440),(576,328),1,54);cv2.ellipse(mask,(595,322),(70,36),-15,0,360,1,-1); cut=(mask>0)&(dep>.78);rgb[cut]=[84,96,114];dep[cut]=.78
    return rgb,dep

def visibility(pts,depth,tol=.025):
    xy=projection(pts,K);x,y=np.rint(xy).astype(int).T; ok=(x>=0)&(x<W)&(y>=0)&(y<H)&(pts[:,2]>0);z=depth[np.clip(y,0,H-1),np.clip(x,0,W-1)];return ok&(z>0)&(np.abs(pts[:,2]-z)<=tol)

def bbox(rgb):
    y,x=np.where(np.max(rgb.astype(int),2)-np.min(rgb.astype(int),2)>24);return np.float32([max(0,x.min()-15),max(0,y.min()-15),min(W-1,x.max()+15),min(H-1,y.max()+15)]) if len(y)>20 else np.float32([0,0,W-1,H-1])

def feval(est,v,F,j,pose,shape,occ,path,extra):
    rgb,dep=draw(v,F,occ);fgr=filter_fg(rgb,dep,1.5);box=bbox(rgb);t=time.perf_counter();c=cache_rgb(est,np.ascontiguousarray(fgr),K,box); out=c['output'];raw=(out['pred_vertices'][0]+out['pred_cam_t'][0]).detach().cpu().numpy();md,_=geom(raw,F);ok=(md>1e-6)&(dep>1e-6); assert ok.sum()>100; lo,hi=np.quantile(md[ok],[.30,.70]); mask=ok&(md>=lo)&(md<=hi);scale=float(np.median(dep[mask]/md[mask]));assert np.isfinite(scale) and scale>0;prior=(raw*scale).astype('f');aff=c['batch']['affine_trans'].detach().cpu().numpy().reshape(-1,2,3)[0];path.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(path/'rgb.png');Image.fromarray(fgr).save(path/'input.png');pack(path/'frame.npz',prior=prior,raw=raw,K=K,T_optical_from_base=T,affine=aff,box=box,scale=scale,depth=dep,**{k:out[k][0].detach().cpu().numpy() for k in ['pred_cam_t','mhr_model_params','shape']});pack(path/'eval_only.npz',v=v,j=j,pose=pose,shape=shape,target_visible=visibility(v[IDS],dep),**extra);torch.save(cpu({k:x for k,x in c.items() if k!='output'}),path/'cache.pt');dump(path/'frame.json',dict(rgb_sha=digest(rgb),depth_sha=digest(dep),K_sha=digest(K),box=box.tolist(),model=versions,scale=scale,scale_valid_pixels=int(mask.sum()),render='synthetic MHR flat shaded; 2D projected arm/hand occluder proxy',observations='RGB and registered rendered depth; fixed archived K and optical_from_base; RGB color-only bbox proxy',elapsed_s=time.perf_counter()-t));return prior

def subj(i):
    assert i in ALL
    with np.load(ROOT/f'TouchPrompt_Phase3C/data/M{i:03}/visible/eval_only.npz') as z:return z['shape']

def run(mode='pilot',limit=None):
    assert json.loads((OUT/'topology/audit.json').read_text())['pass_gate'];torch.set_num_threads(3); torch.manual_seed(SEED); np.random.seed(SEED); est=build(ASSETS,'cuda'); F=np.asarray(est.faces,np.int32);assert digest(F)==json.loads((OUT/'topology/audit.json').read_text())['face_sha256'];m=torch.jit.load(str(ASSETS/'assets/mhr_model.pt'),map_location='cpu').eval();meta=json.loads((ROOT/'TouchPrompt_Phase3B/results/mhr_parameter_metadata.json').read_text());lim=np.array(meta['limits']);names=meta['parameter_names'];
    with np.load(ROOT/'TouchPrompt_Phase3C/data/M001/visible/eval_only.npz') as z: base=z['pose']
    def rig(s,p):
        with torch.no_grad():v,j=m(torch.tensor(s[None]),torch.tensor(p[None]),torch.zeros(1,72))
        return v[0].numpy()*FLIP,j[0,:,:3].numpy()*FLIP
    d=OUT/mode;d.mkdir(exist_ok=True); np.save(d/'faces.npy',F); ids=PILOT if mode=='pilot' else ALL; counters=0
    for i in ids:
        s=subj(i);vref,jref=rig(s,base);center=jref[[38,74,35]].mean(0); yaw=Rotation.from_euler('y',58+((i*7)%21),degrees=True).as_matrix(); place=np.array([.0,-.035,1.22]);
        for k in range(3 if mode=='pilot' else 10):
            p=base.copy(); rng=np.random.default_rng(SEED+100*i+k); shift=[0,.18,-.10,.12,.04][k%5]; vals={'spine_bend0':shift,'spine_lean1':(k%3-1)*.08,'spine_twist1':(k%4)*.05,'r_clavicle_rz':(k%3)*.06,'l_clavicle_rz':-(k%2)*.06};
            for name,val in vals.items(): ix=names.index(name);p[ix]=np.clip(p[ix]+val+rng.uniform(-.02,.02),*lim[ix]);
            for o in (0,1):
                for t,name in enumerate(motions):
                    path=d/f'M{i:03}/p{k:02}/o{o}'/name
                    if (path/'frame.json').exists():continue
                    if mode!='pilot' and os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize < 48*1024**3:raise RuntimeError('Disk guard: under 48 GiB free; keep completed frames and stop')
                    pp=p.copy();
                    if name=='shrug': pp[32]=np.clip(pp[32]+.20,*lim[32]);pp[42]=np.clip(pp[42]-.14,*lim[42]);
                    vv,jj=rig(s,pp);v=(vv-center)@yaw.T+place;j=(jj-center)@yaw.T+place;mm,deg=mmdeg[t];rot=Rotation.from_euler('y',deg,degrees=True).as_matrix();trans=place-rot@place+np.array([mm*.001,0,0]);oracle=np.eye(4);oracle[:3,:3]=rot;oracle[:3,3]=trans;v=v@rot.T+trans;j=j@rot.T+trans;feval(est,v.astype('f'),F,j.astype('f'),pp,s,o,path,dict(sim_time_s=ts[t],oracle_rigid=oracle,nonrigid=t==4));counters+=1
                    if counters%10==1:print(mode,i,k,o,name,counters,flush=True)
                    if limit and counters>=limit:return
    dump(d/'scenes_done.json',dict(identities=list(ids),frames=len(ids)*(3 if mode=='pilot' else 10)*2*len(motions),model=str(ASSETS),rng_seed=SEED,baseline='SAM frozen overlay; production foreground function, depth scale formula; image box and renderer proxy, not live Fast TRT'))

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'pilot',int(sys.argv[2]) if len(sys.argv)>2 else None)
