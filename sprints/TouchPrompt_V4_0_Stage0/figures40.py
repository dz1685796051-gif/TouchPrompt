from statistics40 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D

def main():
    dest=A/'figures';dest.mkdir(exist_ok=True);a,p,valid=get();kk=a['key'];mods=list(p['methods']);i6=mods.index('B6');ib=mods.index('B1');iv=mods.index('Vfree');i8=mods.index('B8');x=a['res']*1000;y=(a['y']-a['v_dist'])*1000;ok=(kk[:,5]==0)&(a['first_status']==2)&np.isfinite(y);dist=lambda i:np.abs(p['travel'][i]-a['y'])*1000
    def save(fig,name):fig.tight_layout();fig.savefig(dest/name,dpi=150,bbox_inches='tight');plt.close(fig)
    f,axs=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
    for j,ax in enumerate(axs):
        for motion,col,mark in [(0,'#225588','o'),(1,'#777777','.'),(2,'#397849','.'),(3,'#bd7134','.'),(4,'#93385d','x')]:
            use=ok&(kk[:,4]%2==j)&(kk[:,3]==motion);ax.scatter(x[use],y[use],s=8,marker=mark,color=col,alpha=.38,label=states[motion]);
        ax.axhline(0,color='.5',lw=.6);ax.axvline(0,color='.5',lw=.6);ax.set_title(('A to B','B to A')[j]);ax.set_xlabel('First signed travel residual (mm)');ax.grid(alpha=.15)
    axs[0].set_ylabel('Next GT minus visual travel (mm)');axs[1].legend(fontsize=8);save(f,'01_residual_scatter.png')
    f,ax=plt.subplots(figsize=(8,5));
    for j,m in enumerate(mods):
        z=np.sort(dist(j)[np.isfinite(a['y'])]);ax.plot(z,np.arange(1,len(z)+1)/len(z),label=m,linestyle=['-','--',':','-.'][j//3%4],lw=2 if m=='B6' else 1.1)
    ax.set_xscale('symlog',linthresh=1);ax.set_xlabel('Absolute next-travel error (mm; symmetric log scale)');ax.set_ylabel('Cumulative fraction of target hits');ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2);save(f,'02_error_distributions.png')
    idx=np.flatnonzero(ok&(kk[:,3]==0));gain=dist(i8)-dist(i6);med=idx[np.argsort(gain[idx])[len(idx)//2]];idn,pn,oc,m,k,n=kk[med];path=D/f'M{idn:03}'/f'p{pn:02}'/f'o{oc}'/states[m];gtmesh=np.load(path/'eval_only.npz')['v'];center=a['gt_center'][med];surf=gtmesh[np.linalg.norm(gtmesh-center,axis=1)<.145];f=plt.figure(figsize=(11,5));case=[]
    for h,(label,sem,t) in enumerate([('Visual + zero residual (B8)',p['sem'][i8,med],p['travel'][i8,med]),('Same weights + correct contact (B6)',p['sem'][i6,med],p['travel'][i6,med])]):
        ax=f.add_subplot(1,2,h+1,projection='3d');local=lambda v:(v-center)*1000;u=local(surf[::4]);ax.scatter(*u.T,s=3,color='.75',alpha=.3);ax.plot(*local(a['gt'][med]).T,'ko-',label='GT semantic endpoints');ax.plot(*local(sem).T,'b^--',label='Predicted endpoints');pt=a['o'][med,1]+t*a['d'][med,1];ax.scatter(*local(pt),c='#cc6622',marker='x',s=65,label='Predicted ray hit');ax.scatter(*local(a['gt_surface'][med]),c='black',marker='+',s=55,label='Actual next hit');ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title=label);ax.view_init(20,-58);ax.set_box_aspect((1,1,1));ax.legend(fontsize=6)
    save(f,'03_shoulder_before_after.png');case.append(dict(type='near_median_static_gain',identity=idn,pose=pn,occluder=oc,motion=states[m],k=k,noise=n,b8_error=dist(i8)[med],b6_error=dist(i6)[med]))
    rr=list(csv.DictReader((R/'paired_gains.csv').open()));f,ax=plt.subplots(figsize=(7,4));
    for h,(ref,marker) in enumerate([('B1','o'),('B7','s'),('Vfree','^')]):
        zz=[next(z for z in rr if z['candidate']=='B6' and z['reference']==ref and z['condition']==f'sem_visible_{i}' and z['metric']=='mae') for i in (2,1,0)];vals=np.array([float(z['gain']) for z in zz]);l=np.array([float(z['lo95']) for z in zz]);u=np.array([float(z['hi95']) for z in zz]);ax.errorbar(np.arange(3)+.045*(h-1),vals,yerr=[vals-l,u-vals],marker=marker,label=f'{ref} minus B6',capsize=3)
    ax.axhline(0,color='black',lw=.7);ax.set_xticks([0,1,2],['Both visible','One visible','Neither visible']);ax.set_ylabel('Next travel MAE gain (mm), identity 95% CI');ax.set_xlabel('Semantic endpoint visibility');ax.legend();save(f,'04_visibility_gain.png')
    good=idx[np.argmax(gain[idx])];bad=idx[np.argmin(gain[idx])];f,axs=plt.subplots(1,2,figsize=(10,4));
    for ax,j,title in zip(axs,[good,bad],['Largest improvement','Largest deterioration']):
        data=[a['y'][j],a['v_dist'][j],p['travel'][i8,j],p['travel'][i6,j]];ax.bar(range(4),1000*np.array(data),color=['black','.6','#6180a4','#da8626']);ax.set_xticks(range(4),['Truth','RGB-D','B8: zero','B6: correct']);ax.set_ylabel('Next first-hit travel (mm)'); ax.set_title(title+f'\nB8 minus B6 error: {gain[j]:+.1f} mm');idn,pn,oc,m,k,n=kk[j];case.append(dict(type=title,identity=idn,pose=pn,occluder=oc,motion=states[m],k=k,noise=n,b8_error=dist(i8)[j],b6_error=dist(i6)[j]))
    save(f,'05_success_failure.png');csvout(R/'case_selection.csv',case)
    scores=list(csv.DictReader((R/'scores.csv').open()));f,ax=plt.subplots(figsize=(9,4));selected=['B0','B1','B4','B5','B6','B7','Vfree'];
    for t,cond in enumerate(['A_to_B','B_to_A']):
        z=[next(y for y in scores if (y['method'],y['condition'],y['metric'])==(m,cond,'mae')) for m in selected];v=np.array([float(y['estimate']) for y in z]);ax.bar(np.arange(len(z))+.35*(t-.5),v,.34,yerr=[v-[float(y['lo95']) for y in z],[float(y['hi95']) for y in z]-v],capsize=2,label=cond,color=('#497dad','#de984b')[t]);
    ax.set_xticks(np.arange(len(selected)),selected);ax.set_ylabel('Next travel MAE (mm), identity 95% CI');ax.legend();save(f,'06_direction_comparison.png')
if __name__=='__main__':main()
