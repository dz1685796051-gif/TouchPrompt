from base05 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=['SAM_G1','P2-Hybrid','P2-Hybrid-Metric','K1long','K2long','SurfaceMAP','KinematicMAP']

def load_errors():
    out={}
    for i in range(130,150):
        d=case(i)
        for lv in ('V0','V1'):
            for s in (0,1):
                e=np.load(d/f'{lv}_s{s}_vertex_errors.npz');m=np.load(d/f'{lv}_s{s}_features_masks.npz');ids=m['uncontacted'];
                for key in e.files:
                    geom,rest=key.split('_',1);method,cond=rest.rsplit('_',1);out[(f'M{i}',lv,s,geom,method,cond)]=e[key][ids]
    return out

def main():
    err=load_errors();summary=[];raw=[];packed={}
    for (ident,lv,s,geom,method,cond),v in err.items():
        q=np.percentile(v,[0,10,25,50,75,90,100]);summary.append(dict(identity=ident,level=lv,state=s,geometry=geom,method=method,condition=cond,vertices=len(v),mean_mm=v.mean(),**{f'p{p}_mm':x for p,x in zip((0,10,25,50,75,90,100),q)}));packed[f'{ident}_{lv}_s{s}_{geom}_{method}_{cond}']=v.astype('f')
        if ident=='M130' and lv=='V1' and s==0:
            m=np.load(case(130)/'V1_s0_features_masks.npz')['uncontacted'];
            for j,x in zip(m,v):raw.append(dict(identity=ident,level=lv,state=s,geometry=geom,method=method,condition=cond,vertex_index=int(j),error_mm=float(x)))
    write(Figs/'per_vertex_summary.csv',summary);write(Figs/'per_vertex_M130_V1_s0.csv',raw);np.savez_compressed(L/'per_vertex_uncontacted.npz',**packed)
    keys=[('SAM_G1','G1'),('P2-Hybrid-Metric','P2 Metric'),('SurfaceMAP','Surface MAP'),('KinematicMAP','Kinematic MAP'),('K2long','K2long')];data=[];labels=[]
    for method,label in keys:
        k=('M130','V1',0,'ray',method,'correct');labels.append(label);data.append(err[k])
    fig,ax=plt.subplots(figsize=(8,4.2));parts=ax.violinplot(data,showextrema=True,widths=.75);
    for body in parts['bodies']:body.set_facecolor('#77a9b2');body.set_alpha(.8);body.set_edgecolor('#215866')
    for k,obj in parts.items():
        if k.startswith('c') and hasattr(obj,'set_color'):obj.set_color('#215866')
    ax.set_xticks(range(1,len(labels)+1),labels=labels);ax.set_ylabel('Per-vertex absolute error (mm)');ax.set_xlabel(f'M130 V1 posture 0 · {len(data[0])} uncontacted shin vertices');ax.grid(axis='y',alpha=.25);fig.suptitle('Figure 5 | Per-vertex errors in the uncontacted task region\n10 correct ideal ray commands; identical RGB and shared evaluation vertices');fig.tight_layout();fig.savefig(Figs/'fig5_uncontacted_vertices.png',dpi=155);plt.close(fig);print('per-vertex arrays',len(packed),'M130 rows',len(raw))
if __name__=='__main__':main()
