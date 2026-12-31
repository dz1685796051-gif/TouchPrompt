from base05 import *
from contact04 import Robot,levers

def pose(r,q):
    r.set(q);T=np.eye(4);T[:3,:3]=r.d.geom_xmat[r.g].reshape(3,3);T[:3,3]=r.pos();return T

def estimate(r,Q,o,d,stroke):
    """Only encoder poses, a negative-to-positive sample pair, and command. No object, GT point or planned skin point."""
    assert len(Q)>=2 and np.isclose(d@d,1);a,b=Q[-2:];w=levers(r,r.g);segment_bound=w@abs(b-a);n=max(1,int(np.ceil(segment_bound/.0001)));dt=segment_bound/(2*n);mids=np.array([pose(r,a+(b-a)*f)[:3,3] for f in (np.arange(n)+.5)/n]);v=mids-o;z=v@d;lo,hi=z.min()-dt,z.max()+dt;cross=np.linalg.norm(v-z[:,None]*d,axis=1).max()+dt;P0,P1=pose(r,a),pose(r,b);progress=(P1[:3,3]-P0[:3,3])@d;monotone_samples=bool(np.min(np.diff(np.r_[(P0[:3,3]-o)@d,z,(P1[:3,3]-o)@d]))>=-1e-8);ok=bool(monotone_samples and progress>=0 and lo>=0 and hi<=stroke and hi-lo<=.006 and cross<=.005);return dict(center_lo_m=lo,center_hi_m=hi,center_range_est_m=(lo+hi)/2,center_interval_mm=1000*(hi-lo),transverse_upper_mm=1000*cross,forward_samples=int(monotone_samples),surface_ball_radius_mm=1000*(r.rad+r.half+segment_bound),measurement_valid=int(ok)),np.stack([P0,P1])

def main():
    r=Robot(XML);assert np.allclose([r.rad,r.half],[.012,.010]);D4=E4/'oracle_M130';arc=np.load(D4/'commands.npz');B=arc['B'];assert np.allclose(B[:3,:3].T@B[:3,:3],np.eye(3));out=[];poses=[];tokens=[];keys=[];truth=[]
    for old in read(S4/'robot_oracle_results.csv'):
        if old['identity']!='M130':continue
        n,s=int(old['command']),int(old['state']);k=list(arc['id']).index(n);o,d,stroke=arc['origin'][k],arc['direction'][k],arc['travel'][k];z=np.load(D4/f's{s}_cmd{n}.npz');Q=z['Q'];oo=(o-B[:3,3])@B[:3,:3];dd=d@B[:3,:3];assert np.allclose(B[:3,:3]@oo+B[:3,3],o);contact=int(old['actual_contact']);status=old['status'];row=dict(identity='M130',scene='S04_fixed',state=s,command=n,actual_geometric_contact=contact,old_status=status,old_target_pass=old['effective_hit'],target_error_lo_mm=old.get('target_error_lower_mm',''),target_error_hi_mm=old['target_error_mm'],guard_stop=int('guard' in status),non_target_collision='not_confirmed_by_guard' if 'guard' in status else 'none_reported',real_measurement='not_recorded',real_surface_point='unavailable',measurement_valid=0,point_localized_5mm=0,oracle_witness_lo_mm=old['surface_range_lo_mm'],oracle_witness_hi_mm=old['surface_range_hi_mm'],ideal_ray_range_m=float((z['independent_target']-o)@d) if np.isfinite(z['independent_target']).all() else '');event=np.r_[oo,dd,stroke,0.,0.,0.];T=np.full((2,4,4),np.nan);GT=np.full((2,4,4),np.nan)
        if contact:
            v,T=estimate(r,Q,o,d,stroke);row.update(v);GT=np.array([pose(r,q) for q in z['bracket_Q']]);actual=(GT[:,:3,3]-o)@d;row['audit_oracle_center_mid_m']=actual.mean();assert actual.min()>=v['center_lo_m']-1e-5 and actual.max()<=v['center_hi_m']+1e-5
            if v['measurement_valid']:event[7:]=[v['center_range_est_m'],1,1]
        elif status=='complete_miss':row['measurement_valid']=1;event[7:]=[stroke,0,1]
        row['invalid_or_ambiguous']=1-row['measurement_valid'];row['detection_source']='S04_sim_sampled_binary_status_not_taxel';out.append(row);poses.append(T);tokens.append(event);keys.append([s,n]);truth.append(GT)
    write(O/'measurement_audit.csv',out);np.savez_compressed(L/'archived_fk_events.npz',keys=keys,measurement_T_base_from_probe=poses,oracle_first_contact_T=truth,events10=tokens,radius_m=r.rad,half_axis_m=r.half,T_base_from_optical=B)
    pr=[]
    for n in range(1,11):
        a,b=sorted([v for v in out if v['command']==n],key=lambda x:x['state']);valid=a['measurement_valid'] and b['measurement_valid'];gap=max(0,a['center_lo_m']-b['center_hi_m'],b['center_lo_m']-a['center_hi_m'])*1000 if valid and a['actual_geometric_contact'] and b['actual_geometric_contact'] else None;pr.append(dict(command=n,joint_valid=int(valid),center_difference_lower_mm=gap,reliable=int(bool(valid and (a['actual_geometric_contact']!=b['actual_geometric_contact'] or gap is not None and gap>6)))))
    write(Figs/'archived_pair_measurement.csv',pr);print('historical geometric / target / sim measurement hits / jointly valid',sum(x['actual_geometric_contact'] for x in out),sum(int(x['old_target_pass']) for x in out),sum(x['measurement_valid']*x['actual_geometric_contact'] for x in out),sum(x['joint_valid'] for x in pr))
if __name__=='__main__':main()
