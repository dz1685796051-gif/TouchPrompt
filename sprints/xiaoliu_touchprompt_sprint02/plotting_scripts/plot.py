"""Render aggregate charts for public release and restricted body/trajectory plates only inside local_evidence."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm,Normalize
from matplotlib.collections import PolyCollection

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main(o):
    public=o/'figure_assets';root=o/'local_evidence';private=root/'rendered';private.mkdir(exist_ok=True);q=np.load(root/'workspace.npz');pos=q['p_base'];ax=q['axis_base'];free=q['collision_free'];orient=(30,-65);limits=[(-1,1),(-1,.5),(.5,2.15)];
    def decorate(a):
        a.view_init(*orient);a.set(xlim=limits[0],ylim=limits[1],zlim=limits[2],xlabel='base x (m)',ylabel='base y (m)',zlabel='base z (m)');a.set_box_aspect([r[1]-r[0] for r in limits]);
    fig=plt.figure(figsize=(11,4.5),layout='constrained');a=fig.add_subplot(121,projection='3d');a.scatter(*pos[~free][::8].T,s=.8,c='lightgray',alpha=.3,label='collision (every 8th)');dots=a.scatter(*pos[free].T,s=4,c=ax[free,2],cmap='coolwarm',vmin=-1,vmax=1);decorate(a);a.set_title('XLeO right probe | FK positions');fig.colorbar(dots,ax=a,label='probe-axis z component',shrink=.6);a=fig.add_subplot(122);a.hist2d(np.rad2deg(np.arctan2(ax[free,1],ax[free,0])),ax[free,2],bins=[np.linspace(-180,180,9),np.linspace(-1,1,5)],cmap='viridis');a.set(xlabel='base azimuth (deg)',ylabel='axis z',title='Direction occupancy | self-clear samples');fig.savefig(public/'workspace_directions.png',dpi=180);plt.close(fig)
    # Public 4-cm voxel/direction counts, not the robot mesh or individual joint trajectories.
    with (public/'workspace_voxel_direction.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['floor_x_div_04','floor_y_div_04','floor_z_div_04','direction_bin','count']);w.writerows(np.c_[q['voxel_dir'],q['counts']])
    r=read(o/'probing_observability.csv');allr=[x for x in r if x['scope']=='execution' and x['state']=='both'];labels=['effective_hits','complete_misses','collisions','guard_stops'];fig,a=plt.subplots(figsize=(7,4),layout='constrained');start=np.zeros(4)
    for key,color in zip(labels,['#087f8c','#a3d5ce','#cc5a45','#f3ac53']):v=np.array([int(x[key]) for x in allr]);a.bar([x['policy'] for x in allr],v,bottom=start,label=key,color=color);start+=v
    a.bar([x['policy'] for x in allr],np.array([int(x['attempts']) for x in allr])-start,bottom=start,label='IK failure',color='#65738a');a.set(ylabel='All attempts',title='Actual kinematic outcomes | four development identities');a.legend(fontsize=8);fig.savefig(public/'attempt_outcomes.png',dpi=180);plt.close(fig)
    r=read(o/'metric_alignment_results.csv');names=['G0','G1','G2','G3','G4','Oracle'];fig,a=plt.subplots(figsize=(8,4),layout='constrained');
    for key in ['absolute_pve_mm','visible_mm','hidden_mm','root_translation_mm']:a.plot(names,[np.mean([float(x[key]) for x in r if x['method']==n]) for n in names],marker='o',label=key)
    a.axvline(4.5,linestyle=':',c='gray');a.set(ylabel='Error (mm)',title='Metric development ablation | Oracle separate');a.legend(fontsize=8);fig.savefig(public/'metric_development.png',dpi=180);plt.close(fig)
    def plate(a,V,F,err,K,maxerr=600):
        pix=V@K.T;pix=pix[:,:2]/pix[:,2:];order=np.argsort(-V[F,2].mean(1));tri=F[order];a.add_collection(PolyCollection(pix[tri],facecolors=plt.cm.viridis(Normalize(0,maxerr,clip=True)(err[tri].mean(1))),edgecolors='none',rasterized=True));a.set(xlim=(0,512),ylim=(512,0),aspect='equal');a.axis('off')
    m=np.load(root/'M130/metric.npz');fig,axs=plt.subplots(2,6,figsize=(14,6),layout='constrained');
    for st in (0,1):
        for ix,n in enumerate(names):plate(axs[st,ix],m[n+'_mesh'],m['faces'],m[n+'_error_mm'][st],m['K']);axs[st,ix].set_title(n+' / '+str(st))
    fig.suptitle('M130 | optical full-frame | same 0–600 mm PVE scale');fig.savefig(private/'M130_metric_meshes.png',dpi=180);plt.close(fig)
    ids=[130,131,132,133];fig,axs=plt.subplots(1,4,figsize=(11,3.5),layout='constrained');color=['#833e4b','#e0a44c','#157e70'];
    for a,i in zip(axs,ids):
        d=root/f'M{i:03}';heat=np.load(d/'surface_ik.npz');V=np.load(d/'planner.npz')['prior_surface'];K=m['K'];pix=V@K.T;pix=pix[:,:2]/pix[:,2:];a.scatter(*pix[::8].T,s=.28,c='lightgray');pts=pix[heat['vertex_id']];a.scatter(*pts.T,c=np.asarray(color)[heat['status']],s=10);a.set(xlim=(0,512),ylim=(512,0),aspect='equal',title=f'M{i:03}');a.axis('off')
    fig.suptitle('96 sampled surface points each | red: no IK, amber: collision-only, green: endpoint clear');fig.savefig(private/'surface_ik.png',dpi=190);plt.close(fig)
    fig=plt.figure(figsize=(12,6),layout='constrained');d=root/'M130';v=m['truth'];T=q['T_base_from_optical'];plans=np.load(d/'planner.npz');
    for st in (0,1):
        z=np.load(d/f'reach_state{st}.npz');actual=np.load(d/f'trajectory_state{st}.npz')['actual_contact_optical_m'];
        for pi,name in enumerate(('P0','P1','P2','P3')):
            a=fig.add_subplot(2,4,st*4+pi+1,projection='3d');vv=v[st,::80]@T[:3,:3].T+T[:3,3];a.scatter(*vv.T,s=.35,c='gray');
            for step in range(10):
                k=pi*10+step;s,e=z['offsets'][k:k+2];path=z['probe_base'][s:e];a.plot(*path.T,c='#146677',lw=.4);c=plans[name][step];end=(np.array([c[:3],c[:3]+c[6]*c[3:6]])@T[:3,:3].T)+T[:3,3];a.plot(*end.T,c='#d08943',lw=.35,ls='--');
                if np.isfinite(actual[k]).all():contact=actual[k]@T[:3,:3].T+T[:3,3];a.scatter(*contact,c='red',marker='x',s=15)
            decorate(a);a.set_title(f'{name} / pose {st}',fontsize=9)
    fig.suptitle('Recorded FK paths (blue), planned rays (dashed), finite-probe measured hits (red)');fig.savefig(private/'M130_paths.png',dpi=165);plt.close(fig)
    (public/'plot_conventions.json').write_text(json.dumps({'data':'executed simulation; no real robot or human','fixed_identity':'M130','base_axes_range_m':limits,'view_elev_az_deg':orient,'mesh_error_colour_mm':[0,600],'image_viewport_px':[0,512,512,0],'scope':'actual body meshes/heatmaps and paths rendered locally only; workspace aggregate and numeric charts for release'},indent=2))
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
