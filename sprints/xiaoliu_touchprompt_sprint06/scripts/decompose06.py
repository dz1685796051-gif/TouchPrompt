"""Pose / camera-translation decomposition for the M130 s0 correct-10 frozen control."""
from base06 import *

def main():
    z=np.load(L/'parameter_increments.npz');rows=[r for r in read(O/'local_prompt_results.csv') if r['identity']=='M130' and r['state']=='0' and r['budget']=='10' and r['condition']=='correct']
    assert len(rows)==11
    out=[]
    for r in rows:
        m=r['method'];cam=z[m+'_camera'];pose=z[m+'_pose'];joints=z[m+'_joints']
        d=dict(method=m,camera_dx_mm=float(cam[0]*1000),camera_dy_mm=float(cam[1]*1000),camera_dz_mm=float(cam[2]*1000),
               camera_increment_norm_mm=float(np.linalg.norm(cam)*1000),mhr_pose_dim=int(pose.size),pose_increment_norm=float(np.linalg.norm(pose)),
               shape_increment_norm=float(np.linalg.norm(z[m+'_shape'])),root_orientation_proxy_deg=float(z[m+'_orientation_proxy_deg']),
               joint_change_linearized_mm=float(r['joint_change_linearized_mm']),joint_count=int(len(joints)),
               translation_increment_mm=float(r['translation_increment_mm']),pose_param_delta_norm=float(r['pose_param_delta_norm']),
               global_orientation_proxy_deg=float(r['global_orientation_proxy_deg']),
               learned_camera_delta_mm=float(r['learned_camera_delta_mm']),camera_replay_residual_mm=float(r['camera_replay_residual_mm']),
               status=r['status'],compute_ms=float(r['compute_ms']))
        for k in REG:d[k+'_mm']=float(r[k+'_mm'])
        out.append(d)
    c=z['P2Hybrid_learned_camera'];out.append(dict(method='P2-Hybrid learned camera delta (separate 3-vector)',
        camera_dx_mm=float(c[0]*1000),camera_dy_mm=float(c[1]*1000),camera_dz_mm=float(c[2]*1000),
        camera_increment_norm_mm=float(np.linalg.norm(c)*1000),mhr_pose_dim=int(z['P2Hybrid_vs_poseonly_pose'].size),
        pose_increment_norm=float(np.linalg.norm(z['P2Hybrid_vs_poseonly_pose'])),
        shape_increment_norm=0.,note='A1 is not equivalent to historical P2-Hybrid; A3 uses the pose-only P2 base plus metric head.'))
    write(O/'pose_translation_decomposition.csv',out);print('decomposition rows',len(out))
if __name__=='__main__':main()
