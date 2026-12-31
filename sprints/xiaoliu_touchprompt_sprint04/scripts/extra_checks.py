from contact04 import *
from touchprompt.geometry import raster

def main():
    A=rows(OUT/'robot_oracle_results.csv');rz=Robot(XML);w=levers(rz,rz.g);ft=LOCAL/'fixture';out=[]
    for a in A:
        if a['identity']!='fixture' or a['status']!='verified_contact':continue
        n=a['command'];method=a['method'];key='OMPL' if method=='existing_OMPL' else method;z=np.load(ft/f'cmd{n}_{key}.npz');v=z['coupon'];f=z['faces'];q=z['Q'];tips=z['tip'];ref=np.load(ft/f'cmd{n}_direct.npz')['independent_target'];m=Mesh(v,f);sk=Skin(W/'TouchPrompt_GitHub',v,f);R,I=run_trace(rz,q,sk,m,ref,np.array([1,0,0]),tips);sk.close();assert R['status']=='pass';qlo,qhi=I['bracket_Q'];width=R['motion_width_mm'];rz.set(qlo);ax=rz.axis();surf=rz.pos()+ax*rz.half*np.sign(ax[0])+np.array([rz.rad,0,0]);surf[0]=ref[0];e=np.linalg.norm(surf-ref)*1000;assert abs(ax[0])>abs(qhi-qlo).sum()+1e-9;upper=e+width;assert upper<=5;a.update(target_error_mm=upper,target_point_estimate_mm=e,target_error_metric='conservative_upper_3D_mm',range_width_mm=R['surface_range_width_mm']);out.append(dict(command=n,method=method,point_estimate_mm=e,upper_mm=upper,range_width_mm=R['surface_range_width_mm'],arm_path_rad=np.linalg.norm(np.diff(q,axis=0),axis=1).sum(),fk_path_m=np.linalg.norm(np.diff(tips,axis=0),axis=1).sum()))
    for a in A:
        if a['identity']=='M130' and a['target_error_mm']:a['target_error_metric']='conservative_upper_3D_mm'
    write(OUT/'robot_oracle_results.csv',A);write(OUT/'figure_assets/fixture_comparison.csv',out);V=rows(OUT/'visibility_ladder_results.csv');rr=[]
    for i in range(130,150):
        d=path(i);z=np.load(d/'scene.npz');yy,xx=np.indices((512,512));
        for s,(g,j) in enumerate(zip(z['truth'],z['gt_joint'])):
            dep,_=raster(g,z['faces']);uv=256+635*j[:,:2]/j[:,2:];
            for row in [r for r in V if r['identity']==f'M{i}' and r['state']==str(s)]:
                edge=int(row['edge_px']);res={}
                for nm,k in zip(['root','Rhip','Lhip','Rknee','Lknee','Rankle','Lankle'],[1,18,2,19,3,20,4]):
                    disk=(xx-uv[k,0])**2+(yy-uv[k,1])**2<=(635*.035/j[k,2])**2;body=disk&(dep>0);val=body[:edge].sum()/body.sum() if body.any() else '';row[nm+'_front_pixel_window_retained']=val;res[nm]=val
                rr.append(dict(identity=f'M{i}',state=s,level=row['level'],**res))
    write(OUT/'visibility_ladder_results.csv',V);write(OUT/'figure_assets/landmark_window_retained.csv',rr);print('standardized fixture upper mm',[(u['method'],u['command'],round(u['upper_mm'],3)) for u in out])
    ix=lambda r:(r['identity'],r['level'],r['geometry'],r['command'])
    ev={(ix(r),r['source']):r for r in rows(LOCAL/'probe_events.csv')};pairs=rows(OUT/'ideal_probe_observability.csv')
    for pair in pairs:
        for source in ['reference_prior','GT0','GT1']:
            r=ev[ix(pair),source];pair.update({source+'_'+k:r[k] for k in ['status','valid','hit','range_lo_m','range_hi_m']})
    write(OUT/'ideal_probe_observability.csv',pairs)
if __name__=='__main__':main()
