from base05 import *
import shutil,xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common04 import render

private=L/'figures';private.mkdir(exist_ok=True)

def robot_panels():
    os.environ.setdefault('MUJOCO_GL','egl');import mujoco as mj
    d=case(130)/'V1_shin_workspace_01';lay=np.load(d/'layout.npz');z=np.load(E4/'M130/scene.npz');B=lay['B'];F=z['faces'];scene=L/'redraw_scene';scene.mkdir(exist_ok=True);shutil.copytree(XML.parent/'meshes',scene/'meshes',dirs_exist_ok=True);hit=next(r for r in read(O/'robot_results.csv') if int(r['qualified_hit']));n=hit['command'];ss=int(hit['state']);fig,axs=plt.subplots(1,2,figsize=(11,5));cs=[]
    for st in (0,1):
        ar=np.load(d/f'oracle_s{st}_c{n}.npz');g=z['truth'][st]@B[:3,:3].T+B[:3,3];obj=scene/f'body_s{st}.obj';
        with obj.open('w') as f:np.savetxt(f,g,fmt='v %.8f %.8f %.8f');np.savetxt(f,F+1,fmt='f %d %d %d')
        e=ET.parse(XML);root=e.getroot();ET.SubElement(root.find('asset'),'mesh',name='s05_phantom',file=obj.name);ET.SubElement(root.find('worldbody'),'geom',name='s05_body_visual_only',type='mesh',mesh='s05_phantom',contype='0',conaffinity='0',group='2',rgba='.4 .65 .72 .75');p=scene/f'v1_state{st}.xml';e.write(p,encoding='utf-8');m=mj.MjModel.from_xml_path(str(p));data=mj.MjData(m);ind=[m.jnt_qposadr[m.joint('J_'+k).id] for k in ['SHOULDER_R0','SHOULDER_R1','SHOULDER_R2','ELBOW_R0','ELBOW_R1','WRIST_R0','WRIST_R1']];q=ar['bracket_Q'][1] if st==ss else ar['Q'][-1];data.qpos[:]=m.qpos0;data.qpos[ind]=q;mj.mj_forward(m,data);mid=(g.max(0)+g.min(0))/2;cam=mj.MjvCamera();cam.lookat[:]=mid*.65+.35*np.array([0,0,.7]);cam.azimuth=145;cam.elevation=-20;cam.distance=2.7;m.vis.global_.offwidth=800;m.vis.global_.offheight=560;rr=mj.Renderer(m,560,800);rr.update_scene(data,camera=cam);im=rr.render();axs[st].imshow(im);axs[st].axis('off');axs[st].set_title(f'Posture {st}: '+('certified task contact' if st==ss else 'protected stop'));rr.close()
    fig.suptitle(f'Figure 1 | Same new placement, M130 V1, shared Oracle command {n}\nRobot FK and phantom meshes; no hardware, no support-surface model');fig.tight_layout();fig.savefig(private/'fig1_scene.png',dpi=155);plt.close(fig)
    a=np.load(d/f'oracle_s{ss}_c{n}.npz');o,dr=a['origin'],a['direction'];w=a['witness_inside_endpoint'];ref=a['reference_ray_gt'];axial=a['axis_at_lower'];center=a['centre_at_lower'];side=w-o-dr*((w-o)@dr);side/=max(np.linalg.norm(side),1e-12);project=lambda v:np.stack([(v-o)@dr,(v-o)@side],axis=-1)*1000;fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4));line=project(a['tip']);ax.plot(*line.T,'.-',ms=2,label='sampled FK centre');xy=project(center);ends=project(np.stack([center-.01*axial,center+.01*axial]));angles=np.linspace(0,2*np.pi,200);cloud=np.concatenate([p0+12*np.c_[np.cos(angles),np.sin(angles)] for p0 in ends]);from scipy.spatial import ConvexHull
    hull=ConvexHull(cloud);ax.fill(*cloud[hull.vertices].T,alpha=.20,color='#38687a',label='projected capsule');ax.scatter(*project(w),marker='x',c='#b43d19',label='GT surface witness');ax.scatter(*project(ref),marker='+',c='k',label='ideal ray target');ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('along command (mm)');ax.set_ylabel('transverse projection (mm)');ax.legend(fontsize=8);y=np.arange(3);lo=[float(hit['center_lo_m'])*1000,float(hit['oracle_witness_lo_mm']),float((ref-o)@dr)*1000];hi=[float(hit['center_hi_m'])*1000,float(hit['oracle_witness_hi_mm']),lo[-1]]
    for j in y:bx.plot([lo[j],hi[j]],[j,j],'-o',lw=4,ms=3);bx.text(hi[j]+.5,j,f'{lo[j]:.1f}–{hi[j]:.1f}',va='center',fontsize=8)
    bx.set_yticks(y,labels=['FK trigger interval','GT witness enclosure','Ideal centre ray']);bx.set_ylim(-.6,2.6);bx.set_xlim(min(lo)-5,max(hi)+15);bx.set_xlabel('projected range (mm)');fig.suptitle(f'Figure 2 | M130 V1, posture {ss}, actual simulated contact #{n}');fig.tight_layout();fig.savefig(private/'fig2_trajectory.png',dpi=155);plt.close(fig)

def recon():
    shutil.copy2(E4/'figures/visibility_mesh_comparison.png',private/'fig3_S04_visibility.png');d=case(130);z=np.load(E4/'M130/scene.npz');F=z['faces'];y=np.load(d/'V1_s0_recon.npz');gt=z['truth'][0];forms=[('GT',gt)]+[(name,y['ray_'+k+'_correct']) for name,k in [('G1','SAM_G1'),('Surface MAP','SurfaceMAP'),('Kinematic MAP','KinematicMAP'),('P2 Metric','P2-Hybrid-Metric'),('K2long','K2long')]];mask=np.load(d/'V1_s0_features_masks.npz')['uncontacted'];fig,axs=plt.subplots(1,len(forms),figsize=(12,3.5));
    for ax,(nm,v) in zip(axs,forms):rgb,_,_=render(v,F);ax.imshow(rgb);ax.set_xlim(180,355);ax.set_ylim(480,90);ax.axis('off');ax.set_title(nm+'\n'+(f'{np.linalg.norm(v[mask]-gt[mask],axis=1).mean()*1000:.1f} mm' if nm!='GT' else 'reference'),fontsize=10)
    fig.suptitle('Figure 4 | Same M130 V1 posture 0, 10 correct ideal ray commands\nNumbers: uncontacted shin error. K2long shown at fixed seed 7201, not seed average.');fig.tight_layout();fig.savefig(private/'fig4_ideal_recon.png',dpi=160);plt.close(fig)
if __name__=='__main__':robot_panels();recon()
