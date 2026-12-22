"""Sprint mesh metrics. Inputs are optical-camera metres with matching MHR topology."""
import argparse
import json
from pathlib import Path
import sys
import weakref

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from touchprompt.geometry import P, ar, checkmesh, native


class Surface:
    def __init__(self, v, f):
        self.v, self.f = checkmesh(v, f)
        self.lib = native()
        self.h = self.lib.make_tree(P(self.v), len(self.v), P(self.f), len(self.f))
        if not self.h:
            raise MemoryError('native triangle tree')
        self.close = weakref.finalize(self, self.lib.drop_tree, self.h)

    def distances(self, y):
        y = ar(y)
        if y.ndim != 2 or y.shape[1] != 3 or not np.isfinite(y).all():
            raise ValueError('invalid surface queries')
        if not len(y):
            return np.empty(0)
        ids, w = np.empty(len(y), 'i'), np.empty((len(y), 3))
        self.lib.nearest(self.h, P(y), len(y), 1, P(ids), P(w))
        if not np.all((ids >= 0) & (ids < len(self.f))):
            raise ValueError('invalid nearest triangle')
        return np.linalg.norm(y - (self.v[self.f[ids]] * w[:, :, None]).sum(1), axis=1) * 1000


def hits(obs):
    take = (obs[:, 9] > .5) & (obs[:, 8] > .5)
    return (obs[take, :3] + obs[take, 3:6] * obs[take, 7:8]).astype(float)


def untouched(vg, hidden, correct_hits):
    if not len(correct_hits):
        return hidden
    return hidden[cKDTree(correct_hits).query(vg[hidden])[0] > .05]


def score_mesh(v, j, vg, jg, v0, j0, hid, unt, seen, jj, surface=None):
    dv = (v - j[1]) - (vg - jg[1])
    d0 = (v0 - j0[1]) - (vg - jg[1])
    def mm(a):
        return float(np.linalg.norm(a, axis=-1).mean() * 1000)
    hidden, visible = mm(dv[hid]), mm(dv[seen])
    return dict(hidden_root_PVE_mm=hidden, untouched_hidden_PVE_mm=mm(dv[unt]) if len(unt) else None,
                hidden_joint_mm=mm((j[jj] - j[1]) - (jg[jj] - jg[1])), visible_root_PVE_mm=visible,
                visible_degradation_mm=visible-mm(d0[seen]), minus_RGB_hidden_mm=hidden-mm(d0[hid]),
                cam_pred_to_ref_stride32_mm=float(surface.distances(v[::32]).mean()) if surface else None)


def main():
    parser = argparse.ArgumentParser(description='Score one external mesh prediction without SAM, MHR or checkpoints.')
    parser.add_argument('npz', help='v,j,vg,jg,v0,j0,F,hidden,seen,joint_ids,correct_hits (Nx3 metres)')
    parser.add_argument('--camera-surface', action='store_true', help='include the secondary camera-space distance')
    args = parser.parse_args()
    with np.load(args.npz, allow_pickle=False) as z:
        h = z['hidden']; u = untouched(z['vg'], h, z['correct_hits'])
        result = score_mesh(*(z[k] for k in ('v','j','vg','jg','v0','j0')), h, u, z['seen'], z['joint_ids'],
                            Surface(z['vg'], z['F']) if args.camera_surface else None)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
