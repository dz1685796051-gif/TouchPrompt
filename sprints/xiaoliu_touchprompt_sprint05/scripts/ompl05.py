from base05 import *
import ctypes as ct
from contact04 import levers

def transit(safe,sk,start,goal):
    r=safe.r;w=levers(r,r.g);P=ct.POINTER(ct.c_double);CB=ct.CFUNCTYPE(ct.c_int,P,P);lib=ct.CDLL(str(E4/'ompl_build/libfixture_rrt.so'));fn=lib.solve_fixture;fn.argtypes=[P,P,P,P,CB,P,ct.c_int];fn.restype=ct.c_int;errors=[];count=0
    def probe(a,b,depth=0):
        r.set((a+b)/2);p=r.pos();ax=r.axis();ds,_=sk.nearest(p+np.linspace(-r.half,r.half,15)[:,None]*ax);gap=ds.min()-r.rad-r.half/14
        if gap<=0:return False
        if gap>.5*w@abs(b-a)+1.e-8:return True
        return depth<15 and probe(a,(a+b)/2,depth+1) and probe((a+b)/2,b,depth+1)
    @CB
    def edge(x,y):
        nonlocal count
        try:
            count+=1;a=np.ctypeslib.as_array(x,(7,)).copy();b=np.ctypeslib.as_array(y,(7,)).copy();return int(safe.certify(a,b)=='clear' and probe(a,b))
        except Exception as ex:errors.append(str(ex));return 0
    lo,hi=[x.copy() for x in r.lim.T];out=np.empty((1024,7));ptr=lambda x:x.ctypes.data_as(P);n=fn(ptr(lo),ptr(hi),ptr(start),ptr(goal),edge,ptr(out),len(out));assert not errors,errors
    if n>0:np.testing.assert_allclose(out[0],start,atol=1e-8);np.testing.assert_allclose(out[n-1],goal,atol=1e-8)
    return out[:max(0,n)].copy(),count
