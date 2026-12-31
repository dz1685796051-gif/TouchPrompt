"""Redrawable figure assets for Sprint06. Pure CSV/NPZ input, no GT-based selection."""
from base06 import *
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

C={'A0':'#4c72b0','A1':'#55a868','A2':'#c44e52','A3':'#8172b2','A4':'#ccb974','A6':'#64b5cd',
   'L0':'#8172b2','L1':'#dd8452','L2':'#937860','L3':'#8c8c8c','L4':'#da8bc3'}

def bar(ax,x,vals,errs,labels,title,y):
    for xx,v,e,m in zip(x,vals,errs,labels):
        ax.bar(xx,v,yerr=e,color=C.get(m,'#666666'),width=.7,capsize=3,alpha=.9)
    ax.set_xticks(list(x));ax.set_xticklabels(labels,rotation=35,ha='right');ax.set_ylabel(y);ax.set_title(title);ax.grid(axis='y',alpha=.3)

def main():
    rows=read(O/'local_prompt_results.csv');summ=read(O/'figure_assets'/'method_summary06.csv');gate=read(O/'figure_assets'/'gate_evaluation.csv');null=read(O/'figure_assets'/'null_reliability.csv');ws=read(O/'robot_workspace_feasibility.csv')
    methods=['A0','A1','A2','A3','A4','A6','L0','L1','L2','L3','L4']
    key=lambda r,m,reg:m==r['method'] and reg==r['region']
    x=np.arange(len(methods))
    f,ax=plt.subplots(figsize=(9,4.6))
    for reg,off,col in [('uncontacted',-.22,'#4c72b0'),('task',0.,'#c44e52'),('visible',.22,'#55a868')]:
        v=[next(float(r['mean_mm']) for r in summ if key(r,m,reg)) for m in methods]
        ax.bar(x+off,v,width=.2,label=reg,color=col)
    ax.set_xticks(x);ax.set_xticklabels(methods);ax.set_ylabel('mean per-vertex error (mm)');ax.set_title('Figure 1. Frozen-weight controls, V1 correct-10 identity means');ax.legend();ax.grid(axis='y',alpha=.3);f.tight_layout();f.savefig(O/'figure_assets'/'fig1_controls.png',dpi=150);plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.6))
    m2=['A0','A1','A2','A3','A4','A6'];v=[next(float(r['mean_mm']) for r in summ if key(r,m,'uncontacted')) for m in m2]
    bar(ax,np.arange(len(m2)),v,[0.]*len(m2),m2,'Figure 2. Contribution decomposition, uncontacted task region','mean per-vertex error (mm)');f.tight_layout();f.savefig(O/'figure_assets'/'fig2_contribution.png',dpi=150);plt.close(f)
    budgets=sorted({int(r['budget']) for r in rows if r['condition']=='correct'});f,ax=plt.subplots(figsize=(8,4.6))
    for m in ['L0','L1','L2','L3','L4','A6']:
        y=[np.mean([float(r['uncontacted_mm']) for r in rows if r['method']==m and r['condition']=='correct' and int(r['budget'])==b]) for b in budgets]
        ax.plot(budgets,y,'o-',label=m,color=C[m])
    ax.set_xlabel('contact budget (commands)');ax.set_ylabel('uncontacted mean error (mm)');ax.set_title('Figure 3. Local prompt vs equal-budget MAP across contact budgets');ax.legend(ncol=3);ax.grid(alpha=.3);f.tight_layout();f.savefig(O/'figure_assets'/'fig3_budget.png',dpi=150);plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.6));conds=['no_contact','invalid','low_reliability','swapped'];w=.25
    for j,m in enumerate(['A3','L3','L4']):
        y=[next(float(r['change_rate']) for r in null if r['method']==m and r['condition']==c) for c in conds]
        ax.bar(np.arange(len(conds))+(j-1)*w,y,width=w,label=m,color=C[m])
    ax.set_xticks(range(len(conds)));ax.set_xticklabels(conds);ax.set_ylabel('fraction of rows with parameter changes');ax.set_title('Figure 4. Null-condition reliability (unsupported body changes)');ax.legend();ax.grid(axis='y',alpha=.3);f.tight_layout();f.savefig(O/'figure_assets'/'fig4_null_reliability.png',dpi=150);plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.6))
    for m in ['A6','L3']:
        q=[r for r in rows if r['method']==m and r['condition']=='correct']
        ok=[r for r in q if r['status']=='ok'];rej=[r for r in q if r['status']!='ok']
        ax.scatter([float(r['pre_filter_visible_depth_mae_mm']) for r in ok],[float(r['contact_residual_mm']) for r in ok],s=12,alpha=.6,label=m+' accepted',color=C[m])
        ax.scatter([float(r['pre_filter_visible_depth_mae_mm']) for r in rej],[float(r['contact_residual_mm']) for r in rej],s=12,marker='x',alpha=.6,label=m+' rejected',color=C[m])
    ax.set_xlabel('pre-filter visible depth MAE (mm)');ax.set_ylabel('contact residual (mm)');ax.set_title('Figure 5. Visual consistency filter on MAP candidates');ax.legend(ncol=2);ax.grid(alpha=.3);f.tight_layout();f.savefig(O/'figure_assets'/'fig5_visual_consistency.png',dpi=150);plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.6));cmds=[int(r['command']) for r in ws];d=[float(r['nearest_free_FK_endpoint_mm']) for r in ws]
    ax.bar(cmds,d,color='#4c72b0');ax.axhline(50,color='#c44e52',linestyle='--',label='50 mm endpoint tolerance');ax.set_xlabel('candidate command');ax.set_ylabel('nearest self-collision-free FK endpoint (mm)');ax.set_title('Figure 6. S06 workspace screen, endpoint feasibility');ax.legend();ax.grid(axis='y',alpha=.3);f.tight_layout();f.savefig(O/'figure_assets'/'fig6_workspace.png',dpi=150);plt.close(f)
    files=sorted((O/'figure_assets').glob('fig*.png'))
    write(O/'figure_assets'/'figure_manifest.csv',[dict(file=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in files])
    print('figures',len(files))
if __name__=='__main__':main()
