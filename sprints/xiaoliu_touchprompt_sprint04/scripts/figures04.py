from common04 import *
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion
from touchprompt.geometry import raster

F=OUT/'figure_assets';private=LOCAL/'figures';private.mkdir(exist_ok=True)

def aggregates():
    rs=[x for x in rows(OUT/'first_contact_validation.csv') if x['duplicate']=='0'];labels=[r['unique_record'].replace('M130_','s').replace('_',' / ') for r in rs];y=np.arange(len(rs));fig,(a,b)=plt.subplots(1,2,figsize=(11,3.6));old=[float(r['former_motion_width_mm']) for r in rs];nw=[float(r['surface_range_width_mm']) for r in rs];a.barh(y+.18,old,.32,color='#b9c5cd',label='S03: probe motion bound');a.barh(y-.18,nw,.32,color='#167c82',label='S04: skin range enclosure');a.axvline(1,ls='--',color='black',label='1 mm gate');a.set_yticks(y,labels);a.set_xlabel('Width (mm); different bound types');a.legend(fontsize=7);a.set_title('Four unique archive trajectories')
    for k,r in enumerate(rs):
        for lo,hi,offset,col in [('surface_range_lo_mm','surface_range_hi_mm',-.12,'#17666e'),('center_range_lo_mm','center_range_hi_mm',.12,'#b85525')]:
            l,h=map(float,[r[lo],r[hi]]);b.plot([l,h],[k+offset]*2,color=col,lw=3);b.plot((l+h)/2,k+offset,'o',color=col,ms=3)
    b.set_yticks(y,labels);b.set_xlabel('Projected range relative to command origin (mm)');b.set_title('Skin witness (teal) vs probe centre (orange)');fig.tight_layout();fig.savefig(F/'first_contact_intervals.png',dpi=155);plt.close(fig)
    data=[r for r in rows(F/'probe_by_identity.csv') if r['geometry']=='capsule'];ss=[r for r in rows(F/'ladder_summary.csv') if r['geometry']=='capsule'];fig,axs=plt.subplots(1,4,figsize=(12,3.4),sharex=True,sharey=True)
    for ax,lev in zip(axs,['V0','V1','V2','V3']):
        sub=[x for x in data if x['level']==lev];x=[float(r['leg_surface_mm']) for r in sub];y=[int(r['hits'])/20 for r in sub];rho=float(next(r for r in ss if r['level']==lev)['within_level_identity_spearman_rho']);ax.scatter(x,y,alpha=.78,c='#126576',edgecolors='white',s=43);ax.set_title(f'{lev}  |  rho = {rho:.2f}');ax.set_xlabel('Surface error (mm)');ax.axvline(70,color='#999',ls='--',lw=1);ax.grid(alpha=.16)
    axs[0].set_ylabel('GT finite-probe hits / 20');axs[0].set_ylim(-.04,1.04);fig.suptitle('Within-level, identity-level association; no robot IK');fig.tight_layout();fig.savefig(F/'vision_vs_hits.png',dpi=155);plt.close(fig)

def bodies():
    d=LOCAL/'M130';sc=np.load(d/'scene.npz');G=sc['truth'][0];faces=sc['faces'];full,idx,_=render(G,faces);M=idx>=0;fig,axs=plt.subplots(3,4,figsize=(9,8.1));bg=np.array([242,245,246]);
    for k in range(4):
        a=np.load(d/f'V{k}_s0.npz');pred=a['raw']+a['shift'];im,idx2,_=render(pred,faces);N=idx2>=0;overlay=np.tile(bg.astype('uint8'),(512,512,1));overlay[M]=[88,143,170];overlay[N]=[221,144,79];overlay[M&N]=[126,140,132];overlay[M&~binary_erosion(M)]=[31,80,121];overlay[N&~binary_erosion(N)]=[150,61,27]
        for ax,image in zip(axs[:,k],[a['image'],im,overlay]):ax.imshow(image);ax.set_xlim(125,395);ax.set_ylim(470,45);ax.set_xticks([]);ax.set_yticks([])
        axs[0,k].set_title(f'V{k}')
    for ax,label in zip(axs[:,0],['Input RGB','Frozen SAM + G1','GT / G1 overlay']):ax.set_ylabel(label)
    fig.suptitle('M130, posture 0 | same camera and ground truth; only the panel changes\nBlue: GT only. Orange: prediction only. Muted green: overlap.');fig.tight_layout();fig.savefig(private/'visibility_mesh_comparison.png',dpi=165);plt.close(fig)

def contact():
    os.environ.setdefault('MUJOCO_GL','egl');import mujoco as mj
    base=LOCAL/'oracle_M130';rec=next(r for r in rows(OUT/'robot_oracle_results.csv') if r['identity']=='M130' and r['status']=='verified_contact');s=rec['state'];n=rec['command'];z=np.load(base/f's{s}_cmd{n}.npz');scene=LOCAL/f'render_scene/replay_state{s}.xml';scene=scene if scene.exists() else S2/f'local_evidence/M130_scene/replay_state{s}.xml';model=mj.MjModel.from_xml_path(str(scene));data=mj.MjData(model);model.vis.global_.offwidth=max(model.vis.global_.offwidth,640);model.vis.global_.offheight=max(model.vis.global_.offheight,480);R=mj.Renderer(model,480,640);keys=np.array([model.jnt_qposadr[model.joint('J_'+k).id] for k in ['SHOULDER_R0','SHOULDER_R1','SHOULDER_R2','ELBOW_R0','ELBOW_R1','WRIST_R0','WRIST_R1']]);q=z['bracket_Q'][1];data.qpos[:]=model.qpos0;data.qpos[keys]=q;mj.mj_forward(model,data);g=model.geom('col_LINK_F0_R2').id;pt=z['witness_inside_endpoint'];ref=z['independent_target'];model.geom_rgba[model.geom('dev_body_visual_only').id]=[.56,.70,.75,.75];fig,axs=plt.subplots(1,3,figsize=(13,4),gridspec_kw={'width_ratios':[1.2,1.2,1]})
    for ax,dist,azi,el,targ in [(axs[0],1.75,145,-14,(pt+[0,.10,.06])),(axs[1],.22,130,-24,pt)]:
        cam=mj.MjvCamera();cam.lookat[:]=targ;cam.azimuth=azi;cam.elevation=el;cam.distance=dist;R.update_scene(data,camera=cam)
        for point,rad,col in [(ref,.0025,[.2,.34,1.,1.]),(pt,.002,[1.,.35,.02,1.])]:
            gg=R.scene.geoms[R.scene.ngeom];mj.mjv_initGeom(gg,mj.mjtGeom.mjGEOM_SPHERE,np.array([rad,rad,rad]),point,np.eye(3).ravel(),np.array(col,dtype=np.float32));R.scene.ngeom+=1
        ax.imshow(R.render());ax.axis('off')
        eye=R.scene.camera[0];fw=np.asarray(eye.forward);up=np.asarray(eye.up);right=np.cross(fw,up);focal=240/np.tan(np.deg2rad(model.vis.global_.fovy)/2)
        for point,color,mark in [(pt,'#f66912','o'),(ref,'#2a56fa','+')]:
            vec=point-eye.pos;px=319.5+focal*(vec@right)/(vec@fw);py=239.5-focal*(vec@up)/(vec@fw);ax.plot(px,py,marker=mark,ms=9,color=color,markerfacecolor='none',mew=1.3)
        ax.text(.02,.03,'Projected markers: skin / target',fontsize=7,color='black',transform=ax.transAxes,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
    R.close();axs[0].set_title('Actual FK + GT phantom scene');axs[1].set_title('At bracket upper end (zoom)');ax=axs[2];C=data.geom_xpos[g];axis=data.geom_xmat[g].reshape(3,3)[:,2];direction=z['direction'];side=pt-ref-direction*((pt-ref)@direction);side/=max(1.e-9,np.linalg.norm(side));pr=lambda x:np.stack([(x-ref)@direction,(x-ref)@side],axis=-1)*1000
    T=pr(z['tip']);ax.plot(T[:,0],T[:,1],color='#267389',lw=1,label='Centre trajectory');ends=pr(np.stack([C-.01*axis,C+.01*axis]));ax.plot(ends[:,0],ends[:,1],'-o',c='#40464a',ms=3,label='10 mm half-axis');ax.scatter(0,0,marker='+',s=70,c='blue',label='Independent target');x=pr(pt);ax.scatter(*x,c='orangered',s=23,label='Skin witness');ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('Along command (mm)');ax.set_ylabel('Transverse (mm)');ax.legend(fontsize=6);ax.grid(alpha=.2);fig.suptitle(f'M130 posture {s}, command {n} | GT-targeted simulation, not a physical robot test');fig.tight_layout();fig.savefig(private/'xiaoliu_actual_contact.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--aggregate-only',action='store_true');p=a.parse_args();aggregates();
    if not p.aggregate_only:bodies();contact()
