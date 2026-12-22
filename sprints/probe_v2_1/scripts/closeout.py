from summarize import *

def closeout():
    famrows=[];strict=[];diff=[];metrics={};groups=None
    for m in ('M0','M1','M2','M3','Hits','Count','NewRec','M1_fixed','M2_fixed'):
        seeds=SEEDS if m in ('M0','M1','M2','M3','Hits','Count') else (7201,); series=[]
        for seed in seeds:
            b,x,inf,cnt=data(m,seed);series.append(x)
        x=np.mean(series,axis=0);pos=b[:,4]>0;metrics[m]=x
        if len(seeds)==1:
            for f in ('both',0,1):
                sel=pos if f=='both' else pos&(b[:,1]//4==f);y=avg_id(b,x,sel).reshape(-1,4,3);strict.append(dict(method=m,seed=7201,family=f if f=='both' else FAM[f],hidden_correct_mm=y[:,0,0].mean(),correct_minus_swap_mm=(y[:,0,0]-y[:,1,0]).mean(),angle_deg=y[:,0,2].mean()))
        for f in (0,1):
            for sub,mask in [('all',pos),('distinguishable',pos&inf),('indistinguishable',pos&~inf),('valid_no_hit',pos&(cnt[:,0]==0)&(cnt[:,1]>0))]:
                keep=mask&(b[:,1]//4==f);y=avg_id(b,x,keep).reshape(-1,4,3);v,lo,hi=scores(y[:,0,0]-y[:,1,0]);famrows.append(dict(method=m,seeds=len(seeds),family=FAM[f],subset=sub,identities=len(y),target_trials=int(keep.sum()),correct_mm=y[:,0,0].mean(),swapped_mm=y[:,1,0].mean(),shuffled_mm=y[:,2,0].mean(),null_mm=y[:,3,0].mean(),correct_minus_swap_mm=v,lo95=lo,hi95=hi,correct_angle_MAE_deg=y[:,0,2].mean()))
    for m,n in [('M2','M1'),('M1','M3'),('M1','M0')]:
        a=metrics[m];z=metrics[n]
        for f in ('both',0,1):
            keep=pos if f=='both' else pos&(b[:,1]//4==f);y=avg_id(b,a[:,0,0]-z[:,0,0],keep)[:,0];v,lo,hi=scores(y);gain=avg_id(b,(a[:,0,0]-a[:,1,0])-(z[:,0,0]-z[:,1,0]),keep)[:,0];mean,ll,hh=scores(gain);diff.append(dict(left=m,right=n,family=f if f=='both' else FAM[f],diff_correct_mm=v,lo95=lo,hi95=hi,diff_correct_minus_swap_mm=mean,contrast_lo95=ll,contrast_hi95=hh))
    put(RES/'family_primary.csv',famrows);put(RES/'fixed_decoder_pilot.csv',strict);put(RES/'primary_contrasts.csv',diff)
    lines=['','## 按姿态族及严格冻结解码器复核','','|模型|姿态|正确 PVE mm|正确减互换 mm [95%]|正确角 MAE °|','|---|---|---:|---:|---:|'];
    for r in famrows:
        if r['method'] in ('M0','M1','M2','M3') and r['subset']=='all':lines.append(f"|{r['method']}|{r['family']}|{r['correct_mm']:.2f}|{r['correct_minus_swap_mm']:+.2f} [{r['lo95']:+.2f}, {r['hi95']:+.2f}]|{r['correct_angle_MAE_deg']:.2f}|")
    for r in diff:
        if r['family']=='both':lines.append(f"{r['left']} − {r['right']} 的正确输入 PVE 差 {r['diff_correct_mm']:+.2f} [{r['lo95']:+.2f}, {r['hi95']:+.2f}] mm；两者的（正确−互换）差 {r['diff_correct_minus_swap_mm']:+.2f} [{r['contrast_lo95']:+.2f}, {r['contrast_hi95']:+.2f}] mm。")
    lines+=['','另以 7201 做严格固定上游的对照，网络结构、采样和预算不变：']+[f"- {r['method']}：隐藏 PVE {r['hidden_correct_mm']:.2f} mm，正确−互换 {r['correct_minus_swap_mm']:+.2f} mm，角 MAE {r['angle_deg']:.2f}°。" for r in strict if r['family']=='both']+['以上三个试点依次为只用原监督、增加角监督、再增加配对监督。不能把单一种子当成新验证身份。建议保留修正上游的 M1 为最小主方案；保留 M2 为更强反事实响应的研究对照，不作为已证明更准确的替代方案。']
    p=RES/'report_zh.md';body=p.read_text().split('\n## 按姿态族及严格冻结解码器复核')[0];p.write_text(body.rstrip()+'\n'+'\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    old_weights=old_tables=0
    if os.getenv('SPRINT_V2_VERIFICATION'):
        path=Path(os.environ['SPRINT_V2_VERIFICATION']);old=json.loads(path.read_text());assert all(digest(CK/k)==v for k,v in old['checkpoint_sha256'].items()) and all(digest(path.parent/k)==v for k,v in old['outputs'].items());old_weights=len(old['checkpoint_sha256']);old_tables=len(old['outputs'])
    names=['decoder_oracle.csv','error_decomposition.csv','gradient_saturation.csv','paired_learning_results.csv','angle_accuracy.csv','fair_hit_miss_results.csv','per_seed_results.csv','qualitative_mesh_comparison.png','report_zh.md']; assert all((RES/n).stat().st_size>0 for n in names);dump(RES/'verification.json',dict(base_commit='3a8c15d8c7f5',official_or_reserved_opened=False,old_weights_verified=old_weights,old_tables_verified=old_tables,new_training_checkpoints=len(list(NEW.glob('*.pt'))),development_prediction_rows=sum(len(np.load(f)['metrics']) for f in WORK.glob('pred_*.npz')),new_outputs={n:digest(RES/n) for n in names},status='development simulation only; human verification pending'))
if __name__=='__main__':closeout()
