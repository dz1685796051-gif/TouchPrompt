"""Redraw fixed-view case plates and descriptive budget curves using local evidence."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import cm,colors


def main(root):
    out=root/'figure_assets';out.mkdir(exist_ok=True)
    spec={'camera':'optical XYZ metres, pinhole from frame.K; identical for all methods','unit':'mm','error_range':[0,250],'cmap':'viridis','viewport_px':[0,512,512,0],'mask':'hidden_mask from frame.npz; mixed boundary faces not drawn','preselected':['M130','SI000'],'clip_display_only':True}
    (out/'view.json').write_text(json.dumps(spec,indent=2))
    for ident in spec['preselected']:
        case=root/'representative_cases'/ident
        if not all((case/n).is_file() for n in ('frame.npz','map.npz','touchprompt.npz','rgb.png')):continue
        f=np.load(case/'frame.npz',allow_pickle=False);mapz=np.load(case/'map.npz',allow_pickle=False);tp=np.load(case/'touchprompt.npz',allow_pickle=False);F=f['faces'];K=f['K']; use=f['hidden_mask'][F].all(1); fig,axs=plt.subplots(1,4,figsize=(13,3.9),layout='constrained');axs[0].imshow(plt.imread(case/'rgb.png'));axs[0].set_title('Observed RGB');norm=colors.Normalize(0,250,clip=True)
        for ax,(name,V,err) in zip(axs[1:],[('RGB-D common',f['rgbd_mesh'],f['rgbd_err_mm']),('Contact MAP',mapz['mesh'],mapz['error_mm']),('K2long',tp['mesh'],tp['error_mm'])]):
            ff=F[use]; order=np.argsort(-V[ff,2].mean(1));ff=ff[order];uv=V@K.T;uv=uv[:,:2]/uv[:,2,None];p=PolyCollection(uv[ff],facecolors=cm.viridis(norm(err[ff].mean(1))),edgecolors='none',rasterized=True);ax.add_collection(p);ax.set_title(name)
        for ax in axs:ax.set(xlim=(0,512),ylim=(512,0),aspect='equal');ax.axis('off')
        fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'),ax=list(axs[1:]),label='Absolute error (mm), clipped at 250');fig.suptitle(f'{ident} | synthetic seated knee, state 0 | 10 attempts, optical view');fig.savefig(out/(ident+'_case.png'),dpi=210);plt.close(fig)
    data=root/'ideal_results.csv'
    if not data.is_file():return
    with data.open() as f: rows=[r for r in csv.DictReader(f) if r.get('route')=='B' and r.get('condition')=='correct' and r.get('hidden_abs_pve_mm') not in ('',None)]
    for split in ('development','independent'):
        fig,ax=plt.subplots(figsize=(6,4),layout='constrained'); anyline=False
        for method in ('SAM3D_RGB','RGBD_common','K1long','K2long','R1','robust_surface_MAP'):
            x=[];y=[]
            for b in (0,1,3,5,10):
                sub=[r for r in rows if r['split']==split and r['method']==method and int(r['budget'])==b]; ids={r['identity'] for r in sub}
                if ids:x.append(b);y.append(np.mean([np.mean([float(r['hidden_abs_pve_mm']) for r in sub if r['identity']==i]) for i in ids]))
            if x:ax.plot(x,y,marker='o',label=method);anyline=True
        if anyline:ax.set(xlabel='Scheduled attempts',ylabel='Absolute hidden PVE (mm)',title=f'TP-Ideal B | {split}');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(out/(split+'_budget.png'),dpi=200)
        plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
