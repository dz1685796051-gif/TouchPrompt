import ctypes as ct
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PTR = ct.c_void_p
LIB = ct.CDLL(str(HERE.parent / 'local_evidence' / 'triangle_gap.so'))
LIB.nearest_triangle.argtypes = [ct.c_int, PTR, PTR, ct.c_int, PTR]
LIB.nearest_triangle.restype = ct.c_int


class Mesh:
    def __init__(self, vertices, faces):
        self.v = np.asarray(vertices, dtype=float)
        self.f = np.asarray(faces, dtype=int)
        self.tri = self.v[self.f]
        self.c = self.tri.mean(axis=1)
        self.r = np.linalg.norm(self.tri - self.c[:, None], axis=2).max(axis=1)
        self.tree = cKDTree(self.c)
        self.rmax = self.r.max()
        self.lo, self.hi = self.v.min(0), self.v.max(0)
        edges = np.vstack([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]])
        ordered, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.closed = bool(np.all(counts == 2) and len(np.unique(edges, axis=0)) == 2 * len(ordered))

    def winding(self, p):
        if np.any(p < self.lo) or np.any(p > self.hi):
            return 0.
        a, b, c = (self.tri-p).transpose(1, 0, 2)
        x, y, z = [np.linalg.norm(t, axis=1) for t in (a, b, c)]
        dot = lambda u, v: np.einsum('ij,ij->i', u, v)
        return float(np.arctan2(dot(a, np.cross(b, c)), x*y*z + dot(a,b)*z + dot(b,c)*x + dot(c,a)*y).sum() / (2*math.pi))

    def gap(self, kind, size, p, rot):
        size = np.ascontiguousarray(size, dtype='d')
        radius = (size[0], size[0]+size[1], np.linalg.norm(size))[kind]
        d, _ = self.tree.query(p)
        ids = np.array(self.tree.query_ball_point(p, d+radius+self.rmax+1.e-8), dtype=int)
        ids = ids[np.linalg.norm(self.c[ids]-p, axis=1)-self.r[ids]-radius <= d+1.e-8]
        ids.sort()
        tri = np.ascontiguousarray((self.tri[ids]-p) @ rot, dtype='d')
        out = np.empty(4, dtype='d')
        hit = LIB.nearest_triangle(kind, size.ctypes.data, tri.ctypes.data, len(ids), out.ctypes.data)
        if hit < 0 or not np.isfinite(out).all():
            raise ArithmeticError(f'unresolved GJK query: {hit}')
        return float(out[0]), int(ids[hit]), p + rot @ out[1:]


def sweep(gap, length, speed_bound=1., tol=0.00003, budget=256):
    """Advance only by a Lipschitz-safe distance. Return separated/contact bracket, never guess grazing."""
    t = 0.
    for _ in range(budget):
        g = gap(t)
        if g < -tol:
            return ('initial_overlap' if t == 0 else 'unbracketed', t, t)
        if g <= tol * 1.01:
            end = min(length, t + .0008 / speed_bound)
            if gap(end) < -tol:
                return 'bracket', t, end
            return 'indeterminate', t, end
        step = (g - tol) / speed_bound
        if t + step >= length:
            return 'clear', length, length
        t += step
    return 'indeterminate', t, t
