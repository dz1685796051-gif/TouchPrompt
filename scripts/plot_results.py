"""Plot budget curves from eval_3dpw.py / eval_prox.py outputs; no archived data required."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def summarize(rows,metric,dataset):
    groups=defaultdict(lambda:defaultdict(list));seen=set()
    for row in rows:
        if row['status']=='insufficient_depth':continue
        key=(row['method'],int(row['requested_n'])); unique=(*key,row['index'])
        if unique in seen:raise ValueError('Duplicate frame and budget')
        seen.add(unique);val=float(row[metric]);
        if not np.isfinite(val):raise ValueError('Invalid metric')
        groups[key][row['sequence'] if dataset=='PROX' else 'all'].append(val)
    return {key:float(np.mean([np.mean(g) for g in seq.values()])) for key,seq in groups.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('output',type=Path);p.add_argument('--dataset',required=True,choices=('PROX','3DPW'));p.add_argument('--metric',default='Cam_P2S_untouched_mm',choices=('Cam_P2S_untouched_mm','PA_MPJPE_mm'));a=p.parse_args()
    if a.dataset=='PROX' and a.metric=='PA_MPJPE_mm':p.error('No PROX joint correspondence')
    if a.output.exists():p.error('Choose a new output filename')
    with a.csv.open() as f:points=summarize(csv.DictReader(f),a.metric,a.dataset)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3));
    for method in sorted({m for m,_ in points}):
        pairs=sorted((n,val) for (m,n),val in points.items() if m==method);ax.plot(*zip(*pairs),marker='o',label=method)
    ax.set(xlabel='Requested contact budget',ylabel=a.metric.replace('_',' '),title=a.dataset);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(a.output);plt.close(fig)

if __name__=='__main__':main()
