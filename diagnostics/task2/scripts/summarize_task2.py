"""Validate paired tables, then summarize by development group, never by event row."""
from protocol import PACKAGE as O, BUDGET, MULT, np, output, read, table
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    budgets=BUDGET[1:];multi=MULT
    dest=output();(dest/'figures').mkdir(exist_ok=True)
    rows=read(O/'variance_sensitivity.csv'); by={(r['group'],int(r['requested_n']),float(r['multiplier']) if r['multiplier'] else None):r for r in rows}
    groups={d:sorted({r['group'] for r in rows if r['domain']==d}) for d in ('synthetic','real')}
    assert all(len(gs)==5 for gs in groups.values())
    assert len(rows)==len(by)==370
    jac=read(O/'attention_degeneracy.csv'); assert len(jac)==48
    with np.load(O/'attention_jacobians.npz') as z:
        assert len(z.files)==32
        for r in jac:
            for suffix,dim,field in [('q',1024,'Jq_fro_m'),('raw',519,'Jpose_fro_m')]:
                a=z[f"{r['variant']}_{r['n']}_{r['events']}_{suffix}"];assert a.shape==(3,dim)
                np.testing.assert_allclose(np.linalg.norm(a),float(r[field]),rtol=1e-12,atol=1e-24)
    quality=read(O/'uncertainty_distribution.csv')
    assert all(int(r['unique'])==1 and float(r['std'])==0 for r in quality if r['scope'].startswith('stage2_'))
    rng=np.random.default_rng(22122026); summary=[]; metrics=['delta_change_vs_1x_mm','local_mean_change_vs_1x_mm','Cam_P2S_minus_1x_mm','Cam_P2S_untouched_mm','delta_norm_mm','Cam_P2S_minus_rgb_mm','encoder_linear_rms','encoder_rms','encoder_change_rms','metric_attn_change_rms','local_tokens_change_rms']
    for domain,gs in groups.items():
        gs=sorted(gs); idx=rng.integers(len(gs),size=(10000,len(gs)))
        for n in budgets:
            for k in multi:
                block=[by[g,n,k] for g in gs]; assert all(int(r['actual_n'])==n and r['domain']==domain for r in block)
                for g,r in zip(gs,block):
                    base=by[g,n,1]; b0=by[g,0,None]
                    for fld,ref in [('Cam_P2S_minus_1x_mm',base),('Cam_P2S_minus_rgb_mm',b0)]:
                        np.testing.assert_allclose(float(r[fld]),float(r['Cam_P2S_untouched_mm'])-float(ref['Cam_P2S_untouched_mm']),atol=1e-10)
                    d=lambda t:np.array([float(t['delta_'+ax+'_mm']) for ax in 'xyz'])
                    np.testing.assert_allclose(np.linalg.norm(d(r)-d(base)),float(r['delta_change_vs_1x_mm']),rtol=1e-6,atol=1e-5)
                entry=dict(domain=domain,n=n,multiplier=k,groups=len(gs))
                for metric in metrics:
                    a=np.array([float(r[metric]) for r in block]); boot=a[idx].mean(1);lo,hi=np.quantile(boot,[.025,.975]);entry.update({metric+'_mean':a.mean(),metric+'_median':np.median(a),metric+'_lo95':lo,metric+'_hi95':hi})
                entry.update(worse_than_1x=sum(float(r['Cam_P2S_minus_1x_mm'])>0 for r in block),worse_than_rgb=sum(float(r['Cam_P2S_minus_rgb_mm'])>0 for r in block));summary.append(entry)
    table(dest/'variance_sensitivity_summary.csv',summary)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained');plots=[(metrics[0],'Translation vector change'),(metrics[1],'Local vertex displacement'),(metrics[2],'Untouched Cam-P2S change')]
    for ax,(metric,title) in zip(axes,plots):
        for d,style,label in [('synthetic','o-','Synthetic'),('real','s--','3DPW images, simulated touch')]:
            rr=[r for r in summary if r['domain']==d and r['n']==10];x=[r['multiplier'] for r in rr]; y=[r[metric+'_mean'] for r in rr];line,=ax.plot(x,y,style,ms=4,label=label);ax.fill_between(x,[r[metric+'_lo95'] for r in rr],[r[metric+'_hi95'] for r in rr],color=line.get_color(),alpha=.12)
        ax.set_xscale('log',base=2);ax.set_xticks([.5,1,2,4,8,16,32,64],labels=['0.5','1','2','4','8','16','32','64']);ax.axhline(0,color='.45',lw=.6);ax.set(xlabel='Variance multiplier',ylabel='mm relative to 1x',title=title);ax.grid(axis='y',alpha=.25)
    axes[0].legend(fontsize=8);fig.suptitle('10 fixed contacts | five development groups per domain | paired bootstrap 95% intervals');fig.savefig(dest/'figures/variance_sensitivity.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
