import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
with (root/'figure_assets/p2_archived_stops.csv').open() as f:stops=list(csv.DictReader(f))
with (root/'hypothesis_coverage.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['K']=='64']
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={'width_ratios':[1.4,1]})
y=np.arange(len(stops));miss=np.array([int(r['ideal_ray_miss']) for r in stops]);hits=np.array([int(r['ideal_ray_hit']) for r in stops]);ax.barh(y,miss,label='Ideal ray misses',color='#c4ced5');ax.barh(y,hits,left=miss,label='Ideal ray hits',color='#096673',hatch='///');ax.set_yticks(y,labels=['Endpoint IK failed','Transit: self collision','Transit: link guard','Probe: self collision','Probe: link guard','Probe: capsule guard','Completed miss','Finite-probe hit']);ax.invert_yaxis();ax.set_xlabel('Archived attempts');ax.set_title('P2: 80 attempts, partitioned by first stop');ax.legend(loc='lower right',fontsize=8)
for i,(m,h) in enumerate(zip(miss,hits)):ax.text(m+h+.25,i,str(m+h),va='center',fontsize=8)
x=np.arange(4)
for s,offset,marker in [(0,-.10,'o'),(1,.10,'s')]:
    vals=[float(r['best_bilateral_max_endpoint_mm']) for r in rows if r['state']==str(s)];bx.scatter(x+offset,vals,marker=marker,s=55,label=f'Posture {s}')
bx.axhline(145,ls='--',color='#494949',label='Stroke: 145 mm');bx.set_xticks(x,labels=['M130','M131','M132','M133']);bx.set_ylabel('Best worst-side endpoint error (mm)');bx.set_title('64 visual-compatible hypotheses');bx.legend(fontsize=8);bx.grid(axis='y',alpha=.25)
fig.tight_layout();fig.savefig(root/'figure_assets/diagnosis.png',dpi=150);plt.close(fig)
