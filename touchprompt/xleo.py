"""Forward kinematics only; no robot commands, assets, or human-part labels."""
import numpy as np


def rigid(T):
    T = np.asarray(T, dtype=float)
    if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(T[:3,:3]),1):
        raise ValueError('Expected a proper rigid transform')
    return T


def optical_points(T_world_from_optical, T_world_from_tip, tip_points_m):
    xyz = np.asarray(tip_points_m,float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Expected N x 3 fingertip-local positions in metres')
    T = np.linalg.solve(rigid(T_world_from_optical),rigid(T_world_from_tip))
    return xyz@T[:3,:3].T+T[:3,3]


def mujoco_taxels(model, data, qpos, T_world_from_optical, side, finger, active):
    """Map measured active taxel indices to optical-metre geom centres (not contact patch estimates)."""
    import mujoco
    if side not in ('L','R') or finger not in (0,1,2): raise ValueError('Unknown fingertip')
    idx=np.asarray(active)
    if idx.ndim!=1 or (idx.size and (idx.dtype.kind not in 'iu' or idx.min()<0 or idx.max()>=85)):
        raise ValueError('Expected indices 0..84')
    q=np.asarray(qpos,float)
    if q.shape!=(model.nq,) or not np.isfinite(q).all(): raise ValueError('Invalid qpos')
    gids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'LINK_F{finger}_{side}2_TAXEL_{i}') for i in idx]
    if any(g<0 for g in gids): raise ValueError('Missing XLeO taxel geom')
    data.qpos[:]=q
    mujoco.mj_forward(model,data)
    return optical_points(T_world_from_optical,np.eye(4),data.geom_xpos[np.asarray(gids,int)])
