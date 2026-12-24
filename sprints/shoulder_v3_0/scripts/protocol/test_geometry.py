import unittest
import numpy as np
from shoulder import first_hit,fit_motion,transform,project,score,check_topology
from smoke import movement, LANDMARKS, mesh, C, K

class GeometryChecks(unittest.TestCase):
    def test_motion(self):
        T=movement(30,5)
        hat=fit_motion(LANDMARKS,transform(T,LANDMARKS))
        np.testing.assert_allclose(hat,T,atol=1e-10)
        np.testing.assert_allclose(transform(np.linalg.inv(T),transform(T,LANDMARKS)), LANDMARKS,atol=1e-10)

    def test_two_points_not_pose(self):
        for p in [LANDMARKS[:2],np.eye(3)*0,np.arange(12).reshape(4,3)]:
            with self.assertRaises(ValueError):
                fit_motion(p,p)

    def test_uv_current_frame(self):
        T=np.eye(4)
        T[0,3]=.125
        uv,crop,inside=project(C,T,K,(640,480),np.array([[1,0,-64],[0,1,16]]))
        np.testing.assert_allclose(uv,[400,240])
        np.testing.assert_allclose(crop,[336/512,.5])
        self.assertTrue(inside)
        self.assertFalse(project([2,0,1],T,K,(640,480))[2])
        with self.assertRaises(ValueError):
            project(-C,T,K,(640,480))

    def test_opposite_surfaces(self):
        v,f=mesh()
        a=first_hit(v,f,C-[0,0,.2],[0,0,1],.5)[0]
        b=first_hit(v,f,C+[0,0,.2],[0,0,-1],.5)[0]
        self.assertAlmostEqual(np.linalg.norm(a-b),.16)
        np.testing.assert_allclose(project(a,np.eye(4),K,(640,480))[0],project(b,np.eye(4),K,(640,480))[0])
        self.assertIsNone(first_hit(v,f,C-[0,0,.2],[0,0,1],.05))
        with self.assertRaises(ValueError):
            first_hit(v,f,C,[0,0,0],.3)

    def test_distinct_measures(self):
        a=np.array([[0.,0,1.],[0,0,1.1]])
        b=a+np.array([[0,0,-.01],[0,0,.01]])
        self.assertAlmostEqual(score(b,a,1)['center_mm'],0)
        self.assertAlmostEqual(score(b,a,1)['span_mm'],20.)
        self.assertAlmostEqual(score(a+[0,0,.01],a,1)['untouched_mm'],10.)

    def test_topology(self):
        f=np.array([[7774,8021,6724],[6724,6889,7774]])
        check_topology(f,f,8022)
        with self.assertRaises(ValueError):
            check_topology(f,f[::-1],8022)
        with self.assertRaises(ValueError):
            check_topology(f,f,8021)

if __name__=='__main__':
    unittest.main()
