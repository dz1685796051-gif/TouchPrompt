import numpy as np
import torch
from .geometry import rotation_matrix
from .geometry import nearest, fnorm
from . import solver

def icp(v0, kp0, F, depth, iterations=24):
    v = v0.astype(float).copy()
    kp = kp0.astype(float).copy()
    Rtotal = np.eye(3)
    ttotal = np.zeros(3)
    history = []
    for iteration in range(iterations):
        ids, w = nearest(v, F, depth)
        tri = F[ids]
        near = (v[tri] * w[..., None]).sum(1)
        normal = fnorm(v, F)[ids]
        residual = ((near - depth) * normal).sum(1)
        weights = np.minimum(1., .015 / np.maximum(abs(residual), 1e-12))
        jac = np.c_[normal, np.cross(near, normal)]
        J = jac * np.sqrt(weights[:, None])
        r = residual * np.sqrt(weights)
        step = -np.linalg.solve(J.T @ J + np.eye(6) * 1e-4, J.T @ r)
        step /= max(1., np.linalg.norm(step[:3]) / .2, np.linalg.norm(step[3:]) / .2)
        old = np.where(abs(residual) < .015, residual ** 2, 2 * .015 * abs(residual) - .015 ** 2).mean()
        accepted = False
        for factor in [1., .5, .25, .1]:
            R = rotation_matrix(step[3:] * factor)
            t = step[:3] * factor
            proposed = near @ R.T + t
            rr = ((proposed - depth) * normal).sum(1)
            cost = np.where(abs(rr) < .015, rr ** 2, 2 * .015 * abs(rr) - .015 ** 2).mean()
            if cost < old:
                v = v @ R.T + t
                kp = kp @ R.T + t
                Rtotal = R @ Rtotal
                ttotal = ttotal @ R.T + t
                accepted = True
                history.append([iteration, float(old), float(cost), factor])
                break
        if not accepted:
            break
    return v.astype('f'), kp.astype('f'), {'history': history, 'rotation': Rtotal.tolist(), 'translation': ttotal.tolist(), 'objective': 'same robust point-to-plane in normal equations and fixed-correspondence line search'}

class MAPBaseline:
    def __init__(self, model, mhr_path):
        self.solver = solver
        self.mhr = torch.jit.load(str(mhr_path), map_location='cpu').eval()
        for p in self.mhr.parameters():
            p.requires_grad_(False)
        self.sc = model.head_pose.scale_comps.detach().cpu()
        self.mapping = model.head_pose.keypoint_mapping[:70].detach().cpu()
        if self.mapping.layout != torch.strided:
            self.mapping = self.mapping.to_dense()

    def run(self, cache, F, points, directions):
        out = cache['output']
        base = {'p': out['mhr_model_params'][0].detach().cpu().numpy(), 's': out['shape'][0].detach().cpu().numpy(), 'cam': out['pred_cam_t'][0].detach().cpu().numpy()}
        body = self.solver.Body(self.mhr, self.sc, base)
        result = self.solver.fit(body, F, (points, directions, np.empty((0, 3)), .002), 'B4-MAP', mode='surface', subspace='expanded', prior=3., delta=3., tol=.001, cap=12, diagnose=False)
        mapped = (self.mapping @ torch.tensor(np.concatenate([result['mesh'], result['joint']]), dtype=torch.float32)).numpy()
        meta = {'hist': result['hist'], 'status': result['status'], 'fit_s': result['fit_s'], 'scope': 'original locked Phase2 B4-MAP solver, same touch-only information as P1/P2; depth baselines separate', 'raw_delta_l2': float(np.linalg.norm(result['q']))}
        return result['mesh'].astype('f'), mapped.astype('f'), meta
