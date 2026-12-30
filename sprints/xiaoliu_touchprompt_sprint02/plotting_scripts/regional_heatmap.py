"""Aggregate sampled prior-surface IK by closest predicted limb segment; release only binned counts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REGIONS=['R thigh / knee','R shin / foot','L thigh / knee','L shin / foot','other surface']
def main(o,reuse):
    target=o/'figure_assets/region_support.csv'; fdir=o/'figure_assets'; ids=[130,131,132,133]
    if not reuse:
        method=json.loads((o/'local_evidence/metric_gate.json').read_text())['selected'];rows=[]
        for i in ids:
            d=o/'local_evidence'/f'M{i:03}';z=np.load(d/'metric.npz');h=z[method+'_matrix'];jj=z['jraw']@h[:3,:3].T+h[:3,3];g=np.load(d/'surface_ik.npz');v=g['optical'];dist=[]
            for a,b in ((18,19),(19,20),(2,3),(3,4)):
                vec=jj[b]-jj[a];t=np.clip((v-jj[a])@vec/(vec@vec),0,1);dist.append(np.linalg.norm(v-jj[a]-t[:,None]*vec,axis=1))
            dist=np.stack(dist,axis=1);reg=np.argmin(dist,axis=1);reg[dist.min(1)>.14]=4
            for k,region in enumerate(REGIONS):
                raw=g['status'][reg==k];rows.append(dict(identity=f'M{i:03}',region=region,sampled=len(raw),no_ik=int((raw==0).sum()),collision_only=int((raw==1).sum()),endpoint_clear=int((raw==2).sum())))
        with target.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with target.open() as f:rows=list(csv.DictReader(f))
    x=np.full((len(ids),len(REGIONS)),np.nan);fig,a=plt.subplots(figsize=(7.8,3.4),layout='constrained')
    for r in rows:
        i=ids.index(int(r['identity'][1:]));k=REGIONS.index(r['region']);n=int(r['sampled']);c=int(r['endpoint_clear']);x[i,k]=c/n if n else np.nan;a.text(k,i,f'{c}/{n}' if n else 'n/a',ha='center',va='center',color='white' if not n or c/n<.45 else 'black',fontsize=11)
    im=a.imshow(x,vmin=0,vmax=1,cmap='viridis',aspect='auto');a.set_xticks(range(len(REGIONS)),REGIONS,rotation=14);a.set_yticks(range(4),[f'M{i:03}' for i in ids]);a.set_title('Oriented endpoint IK support | not a path success rate');fig.colorbar(im,ax=a,label='self-clear / sampled');fig.savefig(fdir/'region_reachability.png',dpi=185);plt.close(fig)
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--from-public-counts',action='store_true');a=p.parse_args();main(a.out,a.from_public_counts)
