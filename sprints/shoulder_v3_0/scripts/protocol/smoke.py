"""Analytic proxy only. No human mesh, SAM inference, physical controller or real data."""
import csv
from pathlib import Path
import numpy as np
from shoulder import transform,fit_motion,first_hit,project,score

K=np.array([[640,0,320],[0,630,240],[0,0,1.]])
C=np.array([0.,0.,1.0])
LANDMARKS=C+np.array([[-.15,.2,0],[.15,.2,.01],[.12,.04,-.02],[-.12,.03,0],[0.,.15,.04]])
def mesh():
    n,m=24,12
    points=[[0.,0.,-1.]]
    faces=[]
    for j in range(1,m):
        lat=np.pi*j/m
        for i in range(n):
            a=2*np.pi*i/n
            points.append([np.sin(lat)*np.cos(a),np.sin(lat)*np.sin(a),-np.cos(lat)])
    points.append([0.,0.,1.])
    for i in range(n):
        k=(i+1)%n
        faces.extend([(0,i+1,k+1),(len(points)-1,len(points)-2-i,len(points)-2-k)])
        for j in range(m-2):
            a,b=1+i+j*n,1+k+j*n
            faces.extend([(a,b,a+n),(a+n,b,b+n)])
    return np.array(points)*[.095,.07,.08]+C,np.array(faces)

def movement(mm,deg):
    t=np.deg2rad(deg)
    c,s=np.cos(t),np.sin(t)
    R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    T=np.eye(4)
    T[:3,:3]=R
    T[:3,3]=C-R@C+np.array([.001*mm,0,0])
    return T

def run():
    V,F=mesh()
    # Predetermined rays derived from a nominal work volume, never from measured intersections.
    commands=[(C+[0,0,-.2],[0,0,1]),(C+[0,0,.2],[0,0,-1])]
    true_pair=V[[0,-1]]
    rng=np.random.default_rng(2303)
    rows=[]
    for mm,deg in [(0,0),(5,1),(15,3),(30,5)]:
        oracle=movement(mm,deg)
        for i,(o,d) in enumerate(commands):
            contact,_=first_hit(V,F,o,d,.32)
            np.testing.assert_allclose(contact,true_pair[i],atol=1e-10)
            for trial in range(10):
                # Simulated noisy 3D torso observations. No SAM model here.
                prev=LANDMARKS+rng.normal(0,.001,LANDMARKS.shape)
                curr=transform(oracle,LANDMARKS)+rng.normal(0,.001,LANDMARKS.shape)
                est=fit_motion(prev,curr)
                B=transform(oracle,true_pair)
                # Artificial prior with both translation and shape bias.
                prior=B+np.array([.004,-.002,.008])+np.array([[0,0,-.003],[0,0,.003]])
                obs=contact+rng.normal(0,.001,3)
                for name,T in [('prior',None),('stale',np.eye(4)),('estimated',est),('oracle',oracle)]:
                    pred=prior.copy()
                    uv_err=''
                    if T is not None:
                        point=transform(T,obs)
                        uv,_,inside=project(point,np.eye(4),K,(640,480))
                        assert inside
                        uv_err=np.linalg.norm(uv-project(B[i],np.eye(4),K,(640,480))[0])
                        pred+=point-prior[i]
                    rows.append(dict(source='ellipsoid_sanity_only',trial=trial,translation_mm=mm,rotation_deg=deg,
                                     contact=i,heldout=1-i,method=name,uv_error_px=uv_err,**score(pred,B,1-i)))
    assert len(rows)==320
    for j in range(0,len(rows),4):
        group=rows[j:j+4]
        np.testing.assert_allclose([r['span_mm'] for r in group],group[0]['span_mm'],atol=1e-9)
        if group[0]['translation_mm']==0:
            np.testing.assert_allclose(group[1]['untouched_mm'],group[3]['untouched_mm'])
    with Path('proxy_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("320 proxy checks / 80 synthetic events, including repeated noise draws. No MHR inference.")

if __name__=='__main__':
    run()
