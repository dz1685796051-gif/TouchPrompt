from base06 import *
def run():
    rows=read(S5/'figure_assets/by_identity.csv');draw=check();out=[]
    lookup={}
    for r in rows:
        if (r['level'],r['geometry'])!=('V1','ray') or r['budget']!='10' or r['condition']!='correct':continue
        lookup[(r['identity'],r['method'])]=r
    methods=['SAM_G1','P2-Hybrid','P2-Hybrid-Metric','KinematicMAP','SurfaceMAP','K2long']
    for region in REG:
        for name in methods:
            v=np.array([float(lookup[(i,name)][region+'_mm']) for i in IDS]);out.append(dict(scope='V1_ray_10_correct',region=region,method=name,mean_mm=v.mean(),median_mm=np.median(v),worst_mm=v.max(),n=len(v)))
        for a,b in [('P2-Hybrid-Metric','KinematicMAP'),('P2-Hybrid-Metric','SAM_G1'),('KinematicMAP','SAM_G1'),('P2-Hybrid','P2-Hybrid-Metric')]:
            x,y=[np.array([float(lookup[(i,m)][region+'_mm']) for i in IDS]) for m in (a,b)];d=y-x;lo,hi=ci(d,draw);out.append(dict(scope='direct_paired_bootstrap',region=region,method=a+' vs '+b,mean_mm=d.mean(),ci_low_mm=lo,ci_high_mm=hi,median_mm=np.median(d),worst_mm=d.min(),n=len(d)))
    write(O/'paired_model_vs_map.csv',out);print('A3-A5 uncontacted CI',[r for r in out if r.get('region')=='uncontacted' and r.get('method')=='P2-Hybrid-Metric vs KinematicMAP'])
if __name__=='__main__':run()
