"""Select hypotheses from visual data only, serialize the selection, then evaluate GT."""
import argparse,csv,hashlib,itertools,json,sys,time
from pathlib import Path
import numpy as np
import torch

OUT=Path(__file__).resolve().parents[1]; LOCAL=OUT/'local_evidence'
IDX=[50,51,52,59,60,61,53,62]

def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def scores(v,faces,depth,edge,raster):
    rendered,_=raster(v,faces); a=rendered[:edge];b=depth[:edge];u=(a>0)|(b>0);m=(a>0)&(b>0)
    return np.count_nonzero(m)/max(1,np.count_nonzero(u)),float(np.abs(a[m]-b[m]).mean()) if m.any() else float('inf')

def generate(work,archive):
    sys.path.insert(0,str(work/'TouchPrompt_GitHub'));from touchprompt.geometry import raster
    rep=archive/'reproduction_inputs';rig=torch.jit.load(str(rep/'assets/local/sam3d_dinov3/assets/mhr_model.pt'),map_location='cpu').eval();torch.set_num_threads(1)
    candidates=list(itertools.product(range(100),range(4),range(2)));rng=np.random.default_rng(303130);draw=rng.choice(len(candidates),64,replace=False)
    provenance=[candidates[k] for k in draw]; angles=[]
    for i,p,s in provenance:
        with np.load(work/'touchprompt_v2_2/data'/f'M{i:03}_data.npz',allow_pickle=False) as z:angles.append(z[f'p{p}_angle'][s])
    np.savez_compressed(LOCAL/'training_proposals.npz',indices=IDX,training_keys=provenance,angles=angles)
    for i in range(130,134):
        name=f'M{i}';start=time.monotonic()
        with np.load(rep/'touchprompt_v2/dataset/sprint_cache_headpanel'/f'{name}_rgb.npz') as z:s,p,t,ref=(z[k] for k in ('s','p','t0','v'))
        with np.load(archive/name/'metric.npz') as z:H,F,dep,edge=(z[k] for k in ['G1_matrix','faces','depth','panel_edge'])
        P=np.repeat(p[None],65,axis=0);P[1:,IDX]=angles;verts=[];joints=[];timings=[];ious=[];errors=[]
        with torch.inference_mode():
            for pose in P:
                v,j=rig(torch.tensor(s[None]),torch.tensor(pose[None]),torch.zeros(1,72));v=v[0].numpy()*[.01,-.01,-.01]+t;j=j[0,:,:3].numpy()*[.01,-.01,-.01]+t
                if not verts and np.max(abs(v-ref))>=.002:raise AssertionError(name+' baseline decode mismatch')
                v=v@H[:3,:3].T+H[:3,3];j=j@H[:3,:3].T+H[:3,3];iou,err=scores(v,F,dep,int(edge),raster);ious.append(iou);errors.append(err);verts.append(v.astype('f'));joints.append(j.astype('f'));timings.append(time.monotonic()-start)
        ok=(np.asarray(ious)>=ious[0]-.01)&(np.asarray(errors)<=errors[0]+.002)&np.isfinite(errors)
        np.savez_compressed(LOCAL/(name+'_visual_pool.npz'),vertices=verts,joints=joints,accepted=ok,silhouette_iou=ious,visible_depth_mae_m=errors,elapsed_s=timings)
        print(name,'64 proposals;',ok[1:].sum(),'retained',flush=True)

def evaluate(archive):
    rows=[]
    for i in range(130,134):
        name=f'M{i}'
        with np.load(LOCAL/(name+'_visual_pool.npz')) as z:v,j,ok,iou,dep,ts=[z[k] for k in ['vertices','joints','accepted','silhouette_iou','visible_depth_mae_m','elapsed_s']]
        with np.load(archive/name/'metric.npz') as z:G,Y,h=[z[k] for k in ['truth','gt_joint','hidden_idx']]
        for st in (0,1):
            hidden=np.linalg.norm(v[:,h]-G[st,h],axis=-1).mean(1);knee=np.linalg.norm(j[:,[19,3]]-Y[st,[19,3]],axis=-1);end=np.linalg.norm(j[:,[20,4]]-Y[st,[20,4]],axis=-1)
            for n in [16,32,64]:
                ids=np.flatnonzero(ok[1:n+1])+1; opt=ids[hidden[ids].argmin()] if len(ids) else -1
                bilat=ids[end[ids].max(1).argmin()] if len(ids) else -1
                diversity=np.mean([np.linalg.norm(j[a,[20,4]]-j[b,[20,4]],axis=1).mean() for a,b in itertools.combinations(ids,2)]) if len(ids)>1 else np.nan
                rows.append(dict(identity=name,state=st,K=n,retained=len(ids),empty=int(len(ids)==0),baseline_hidden_mm=1000*hidden[0],best_whole_hidden_mm=1000*hidden[opt] if opt>=0 else '',same_candidate_knee_mean_mm=1000*knee[opt].mean() if opt>=0 else '',same_candidate_end_mean_mm=1000*end[opt].mean() if opt>=0 else '',best_bilateral_max_endpoint_mm=1000*end[bilat].max() if bilat>=0 else '',baseline_silhouette_iou=iou[0],min_retained_iou=iou[ids].min() if len(ids) else '',baseline_visible_depth_mae_mm=1000*dep[0],max_retained_depth_mae_mm=1000*dep[ids].max() if len(ids) else '',pairwise_end_diversity_mm=1000*diversity,elapsed_s=ts[n],joint_coverage_pass=int(np.any((hidden[ids]<hidden[0])&(end[ids].max(1)<=.145)))))
    dump(OUT/'hypothesis_coverage.csv',rows);passed=[f'M{i}' for i in range(130,134) if all(r['joint_coverage_pass'] for r in rows if r['identity']==f'M{i}' and r['K']==64)]; print('coverage gate identities:',passed)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('workspace',type=Path);a.add_argument('archive',type=Path);args=a.parse_args();generate(args.workspace,args.archive);evaluate(args.archive)
