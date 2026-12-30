import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from geometry03 import Mesh, sweep

OUT = Path(__file__).resolve().parents[1]

def run():
    vertices = np.array([[-.3,-.3,0],[.3,-.3,0],[.3,.3,0],[-.3,.3,0]])
    plane = Mesh(vertices, [[0,1,2],[0,2,3]])
    I = np.eye(3); rows = []
    def add(name, measured, reference, limit, status='static', allowed=True):
        err = abs(measured-reference) if np.isfinite(measured) else np.nan
        rows.append(dict(case=name,scope='analytic_fixture',kind=status,expected_m=reference,measured_m=measured,error_m=err,tolerance_m=limit,passed=int(allowed and np.isfinite(err) and err <= limit)))
    def static(name,mesh,k,size,p,R,expected):
        g,_,_ = mesh.gap(k,np.array(size),np.array(p),R);add(name,g,expected,.0005)
    for kind,size in enumerate(([.012,0,0],[.012,.010,0],[.01,.02,.03])):
        for a,b in [(0,0),(35,0),(35,21)]:
            R=Rotation.from_euler('xy',[a,b],degrees=True).as_matrix()
            span = (size[0],size[0]+abs(R[2,2])*size[1],np.abs(R[2])@size)[kind]
            for i,g in enumerate([.012,0.,-.003]):
                static(f'plane_{kind}_rotation_{a}_{b}_gap{i}',plane,kind,size,[.057,-.031,span+g],R,g)
    tri = Mesh(np.array([[0.,0.,0.],[.1,0,0],[0,.1,0]]),[[0,1,2]])
    for name,p,d in [('face',[.02,.02,.02],.02),('edge',[.03,-.012,.016],.02),('vertex',[-.009,-.012,.02],.025)]:
        static('sphere_triangle_'+name,tri,0,[.01,0,0],p,I,d-.01)
    thin=Mesh(np.array([[.0085,-.001,.009],[.0085,.001,.009],[.0085,0,.012]]),[[0,1,2]])
    static('capsule_between_legacy_samples',thin,1,[.01,.14,0],[0.,0,0],I,-.0015)
    from scipy.spatial import ConvexHull
    n=128;phi=np.arange(1,32)*np.pi/32;theta=np.arange(n)*2*np.pi/n
    vs=np.vstack(([0,0,.05],np.c_[(.05*np.sin(phi)[:,None]*np.cos(theta)).ravel(),(.05*np.sin(phi)[:,None]*np.sin(theta)).ravel(),np.repeat(.05*np.cos(phi),n)],[0,0,-.05]))
    sphere=Mesh(vs,ConvexHull(vs).simplices)
    static('sphere_target_pole_sphere',sphere,0,[.012,0,0],[0.,0.,.072],I,.01)
    static('sphere_target_pole_capsule',sphere,1,[.012,.010,0],[0.,0.,.082],I,.01)
    for name,mesh,p,d,L,expected,want in [
        ('normal_plane',plane,[.03,-.04,.072],[0,0,-1],.1,.05,'bracket'),
        ('oblique_plane',plane,[.03,-.04,.072],[.6,0,-.8],.11,.0625,'bracket'),
        ('normal_sphere',sphere,[0,0,.112],[0,0,-1],.10,.04,'bracket'),
        ('complete_miss',plane,[.02,.03,.072],[1,0,0],.10,.10,'clear'),
        ('initial_overlap',plane,[.03,-.04,.020],[0,0,-1],.08,0.,'initial_overlap')]:
        p=np.array(p);d=np.array(d);fn=lambda t:mesh.gap(1,[.012,.010,0],p+t*d,I)[0]
        status,lo,hi=sweep(fn,L);add(name,(hi+lo)/2,expected,.001,status,status==want and lo-1.e-6<=expected<=hi+1.e-6 and hi-lo<=.001)
    with (OUT/'collision_validation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    failed=[(r['case'],r['kind'],r['error_m']) for r in rows if not r['passed']]; print(len(rows),'analytic cases;',len(failed),'failures:',failed)
    return not failed

if __name__=='__main__': run()
