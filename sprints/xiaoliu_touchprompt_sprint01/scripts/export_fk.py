"""Reconstruct full SE(3) end-effector/probe frames from recorded qpos, never from commands."""
import argparse
from pathlib import Path
import numpy as np
import mujoco as m

def main(robot,root):
    model=m.MjModel.from_xml_path(str(robot));d=m.MjData(model);g=model.geom('col_LINK_F0_R2').id;b=int(model.geom_bodyid[g]);T=lambda R,p:np.block([[R.reshape(3,3),p.reshape(3,1)],[np.array([[0.,0.,0.,1.]])]])
    for name in ('reachable_M130','reachable_fixture'):
        case=root/'representative_cases'/name; z=np.load(case/'path.npz',allow_pickle=False);body=[];probe=[]
        for q in z['qpos']:
            d.qpos[:]=q;m.mj_forward(model,d);body.append(T(d.xmat[b],d.xpos[b]));probe.append(T(d.geom_xmat[g],d.geom_xpos[g]))
        pose=np.stack(probe);np.testing.assert_allclose(pose[:,:3,3],z['centre_base_m'],atol=2e-7);extras={}
        if 'T_base_from_optical' in z:extras['T_optical_from_probe']=np.linalg.inv(z['T_base_from_optical'])@pose
        np.savez_compressed(case/'end_effector_se3.npz',T_base_from_endlink=body,T_base_from_probe=pose,qpos=z['qpos'],offsets=z['offsets'],**extras)
        print(name,len(body),'FK frames verified')
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('robot',type=Path);p.add_argument('root',type=Path);a=p.parse_args();main(a.robot,a.root)
