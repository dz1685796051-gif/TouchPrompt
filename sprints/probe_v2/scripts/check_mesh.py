"""Independent analytic fixtures for the mesh scorer; no human data, weights or GPU."""
import numpy as np
from mesh_metrics import Surface, hits, score_mesh, untouched


def main():
    vg = np.array([[0.,0.,0.], [.05,0.,0.], [.10,0.,0.], [0.,1.,0.]])
    f = np.array([[0,2,3]]); hidden = np.array([0,1,2]); seen = np.array([3]); jj = [0,2]
    jg = np.zeros((3,3)); jg[1] = [.2,.3,.4]
    obs = np.zeros((3,10)); obs[:,5] = 1; obs[:,6] = 3
    obs[0,[2,7,8,9]] = [-1,1,1,1]; obs[1,[7,9]] = [3,1]; obs[2,8] = 1
    y = hits(obs); np.testing.assert_array_equal(y, [[0.,0.,0.]])
    u = untouched(vg,hidden,y); np.testing.assert_array_equal(u, [2])
    np.testing.assert_array_equal(untouched(vg,hidden,hits(obs[1:])), hidden)
    shift = np.array([1.,2.,3.]); v = vg + shift; j = jg + shift
    base = vg.copy(); base[hidden,0] += .01; base[seen,0] += .002
    v[hidden,1] += [.003,.006,.009]; v[seen,1] += .004; j[jj,2] += [.010,.030]
    score = score_mesh(v,j,vg,jg,base,jg,hidden,u,seen,jj)
    for key, expected in dict(hidden_root_PVE_mm=6, untouched_hidden_PVE_mm=9, hidden_joint_mm=20,
                              visible_root_PVE_mm=4, visible_degradation_mm=2, minus_RGB_hidden_mm=-4).items():
        np.testing.assert_allclose(score[key],expected,atol=1e-10,rtol=0)
    assert score['cam_pred_to_ref_stride32_mm'] is None
    surface = Surface(vg,f)
    np.testing.assert_allclose(surface.distances([[.02,.02,.01]]), [10.], atol=1e-10)
    moved = vg + [0,0,.01]; moved_j = jg + [0,0,.01]
    rigid = score_mesh(moved,moved_j,vg,jg,vg,jg,hidden,u,seen,jj,surface)
    np.testing.assert_allclose([rigid['hidden_root_PVE_mm'],rigid['hidden_joint_mm'],rigid['cam_pred_to_ref_stride32_mm']], [0,0,10],atol=1e-10)
    assert score_mesh(v,j,vg,jg,base,jg,hidden,u[:0],seen,jj)['untouched_hidden_PVE_mm'] is None
    print('Passed: hit/miss/invalid, strict 50 mm mask, empty regions, root-relative vertices and joints, RGB differences, one-way triangle distance and mm units.')


if __name__ == '__main__':
    main()
