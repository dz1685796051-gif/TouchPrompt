"""Complement whole-mesh best fit with the actual synthetic MHR root-joint orientation diagnostic."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
from metric import dump

def main(w,o):
    sys.path.insert(0,str(w/'touchprompt_v2_2'));from common22 import Rig,torch,Rotation,IDX
    rig=Rig();pack=np.load(w/'TouchPrompt_Phase3C/data/M000/visible/eval_only.npz');rest=pack['pose'];flip=np.diag([1.,-1.,-1.]);results={}
    def qry(s,p,t):
        with torch.no_grad():_,j,q=rig(*[torch.as_tensor(x[None],device='cuda') for x in (s,p,t)]);return j[0].cpu().numpy(),q[0].cpu().numpy()
    for i in range(130,150):
        id=f'M{i:03}';d=o/'local_evidence'/id;z=np.load(d/'metric.npz');old=w/'touchprompt_v2/dataset/sprint_cache_headpanel';r=np.load(old/(id+'_rgb.npz'));h=np.load(old/(id+'_data.npz'));u=np.load(w/'touchprompt_v2_2/data'/(id+'_data.npz'));j,q=qry(r['s'],r['p'],r['t0']);np.testing.assert_allclose(j,z['jraw'],atol=1e-5);pred=flip@Rotation.from_quat(q[1]).as_matrix();gt=[]
        for st in (0,1):
            p=rest.copy();p[IDX[0]]=u['p0_angle'][st];jj,qq=qry(h['shape'],p,np.zeros(3,'f'));np.testing.assert_allclose(jj@h['rot'].T+h['cam'],z['gt_joint'][st],atol=2e-5);gt.append(h['rot']@flip@Rotation.from_quat(qq[1]).as_matrix());
            for g in ('G0','G1','G2','G3','G4','Oracle'):
                A=z[g+'_matrix'][:3,:3];R=A/np.cbrt(np.linalg.det(A));results[id,st,g]=float(np.degrees(Rotation.from_matrix(gt[-1].T@R@pred).magnitude()))
        np.savez_compressed(d/'root_frames.npz',pred_native=pred,gt=gt,convention='joint[1], optical proper rotation',gt_scene_R=h['rot'])
    path=o/'metric_alignment_results.csv';rows=list(csv.DictReader(path.open()));
    for r in rows:r['root_joint_rotation_error_deg']=results[r['identity'],int(r['state']),r['method']]
    dump(path,rows);print('实际 MHR root joint quaternion + scene R 交叉核对',len(rows))
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.workspace.resolve(),a.out.resolve())
