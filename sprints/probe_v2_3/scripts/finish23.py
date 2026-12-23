from analysis23 import *
from delivery23 import draw

def finish():
    conv=rows(OUT/'training_convergence.csv');per=[r for r in rows(OUT/'per_seed_results.csv') if not r['method'].endswith('long')];counter=[r for r in rows(OUT/'counterfactual_results.csv') if not r['method'].endswith('long')];out=[];details=[];stats={};rp=rows(OUT/'decision_metrics.csv');residual=json.loads((OUT/'decision.json').read_text())['go'];
    for m in ('K1long','K2long'):
        packs=[result(m,s) for s in SEEDS];b=packs[0][0];vv=np.mean([w[1] for w in packs],0);aa=np.mean([np.linalg.norm(w[2][:,0]-w[2][:,1],axis=1) for w in packs],0);base=np.mean([result('R0',s)[1] for s in SEEDS],0);eq=np.mean([result('K1long',s)[1] for s in SEEDS],0);rgb=result('RGB',7201)[1]
        for f in FAM:
            for n in BUD:
                mask=subset(b,f,n=n);y=byid(b,vv,mask);r0=byid(b,base,mask);control=byid(b,eq,mask);adv=cint(y[:,1,0]-y[:,0,0]);gain=cint(r0[:,0,0]-y[:,0,0]);paired=cint(control[:,0,0]-y[:,0,0]);prior_pv=float(r0[:,0,0].mean());row=dict(method=m,family=f,budget=n,correct_mm=y[:,0,0].mean(),advantage_mm=adv[0],adv_lo95=adv[1],adv_hi95=adv[2],gain_over_frozen_mm=gain[0],prior_lo95=gain[1],prior_hi95=gain[2],frozen_relative_gain_pct=100*gain[0]/prior_pv,matched_K1_gain_mm=paired[0],matched_K1_lo95=paired[1],matched_K1_hi95=paired[2],matched_K1_gain_pct=100*paired[0]/control[:,0,0].mean(),visible_minus_frozen_mm=(y[:,0,5]-r0[:,0,5]).mean(),visible_minus_matched_mm=(y[:,0,5]-control[:,0,5]).mean(),pose_swap_L2_rad=aa[mask].mean(),untouched_mm=y[:,0,1].mean(),endpoint_mm=y[:,0,2].mean(),parent_deg=y[:,0,3].mean(),camera_mm=y[:,0,4].mean());out.append(row);stats[m,f,n]=row
                for s,p in zip(SEEDS,packs):
                    sy=byid(b,p[1],mask);br=byid(b,result('R0',s)[1],mask);v=cint(sy[:,1,0]-sy[:,0,0]);g=(br[:,0,0]-sy[:,0,0]).mean();per.append(dict(method=m,seed=s,family=f,budget=n,correct_mm=sy[:,0,0].mean(),gain_mm=g,gain_pct=100*g/br[:,0,0].mean(),adv_mm=v[0],adv_lo95=v[1],adv_hi95=v[2],pose_swap_L2_rad=np.linalg.norm(p[2][mask,0]-p[2][mask,1],axis=1).mean()))
                for proto in ('A1','A2'):
                    for pol in ('random','distributed'):
                        for sub in ('all','distinguishable','indistinguishable'):
                            take=subset(b,f,proto,pol,n,sub)
                            if not take.any():continue
                            y0=byid(b,vv,take);vr=byid(b,base,take);header=dict(method=m,seeds=3,family=f,protocol=proto,policy=pol,budget=n,subset=sub,identities=len(y0),observations=int(take.sum()),pose_swap_L2_rad=aa[take].mean());
                            for j,mode in enumerate(MODES):
                                r=dict(**header,mode=mode);r['gain_over_prior_mm'],r['gain_lo95'],r['gain_hi95']=cint(vr[:,0,0]-y0[:,j,0]);
                                for h,k in enumerate(METRICS):r[k],r[k+'_lo95'],r[k+'_hi95']=cint(y0[:,j,h])
                                details.append(r)
                                if j:
                                    d,lo,hi=cint(y0[:,j,0]-y0[:,0,0]);counter.append(dict(**header,contrast=mode+'_minus_correct',advantage_mm=d,lo95=lo,hi95=hi))
    put(OUT/'long_matched_results.csv',out);put(OUT/'long_reconstruction.csv',details);put(OUT/'per_seed_results.csv',per);put(OUT/'counterfactual_results.csv',counter);go={}
    for f in FAM:
        r=stats['K2long',f,10];se=[v for v in per if v['method']=='K2long' and v['family']==f and int(v['budget'])==10]; useful=all(stats['K2long',f,l]['advantage_mm']>=stats['K2long',f,k]['advantage_mm']-.5 for k,l in zip(BUD,BUD[1:]));go[f]=bool(r['frozen_relative_gain_pct']>=10 and r['advantage_mm']>=10 and r['adv_lo95']>0 and r['prior_lo95']>0 and r['matched_K1_lo95']>0 and r['visible_minus_frozen_mm']<=1 and useful and all(v['gain_mm']>0 and v['adv_mm']>0 for v in se));
    status={f:go[f] or bool(residual[f]) for f in FAM};decision='GO：仅膝部开发证据，建议膝部聚焦论文；肘部 NO-GO' if status['knee'] and not status['elbow'] else ('NO-GO：两族均未通过' if not any(status.values()) else 'GO：仅限通过开发门槛的姿态族');lines=['# TouchPrompt V2.3：恢复样本特异探测信息','',f'**最终决策：{decision}。** 不用于部署。独立残差系列与原架构长训练是两项不同实验；未把单种子好结果当成通过。','','## 长训练试点入围后的匹配确认','','K2 在 6000 步试点的膝部同时跨过绝对和配对门槛，因此对其复训 7202/7203，并训练三个相同 6000 步预算的 RGB-only K1；无额外架构搜索。K1long 与 K2long 使用 V2.2 原始 gate，无有效读数时回退冻结 RGB；R 系列则回退 K1。新重训练 300 步与已归档权重非逐位相同，故跨评估使用归档检查点，收敛趋势用同一连续运行的四个快照，不拼接两条曲线。','','|家族|K2long 正确 PVE|相对冻结 K1 降幅|相对等预算 K1 收益 mm（95%）|互换−正确 mm（95%）|可见相对冻结 K1 mm|','|---|---:|---:|---:|---:|---:|'];
    for f in FAM:
        r=stats['K2long',f,10];lines.append(f"|{f}|{r['correct_mm']:.2f}|{r['frozen_relative_gain_pct']:.2f}%|{r['matched_K1_gain_mm']:.2f} [{r['matched_K1_lo95']:.2f},{r['matched_K1_hi95']:.2f}]|{r['advantage_mm']:.2f} [{r['adv_lo95']:.2f},{r['adv_hi95']:.2f}]|{r['visible_minus_frozen_mm']:+.3f}|");lines.append('') if False else None
    for f in FAM:
        vals=[stats['K2long',f,n]['advantage_mm'] for n in BUD]; per_seed=[v['adv_mm'] for v in per if v['method']=='K2long' and v['family']==f and int(v['budget'])==10];lines.append(f"- {f} 1/3/5/10 次交换优势："+' / '.join(f'{v:.2f}' for v in vals)+' mm；10 次三个种子：'+' / '.join(f'{v:.2f}' for v in per_seed)+' mm。')
    lines+=['','`long_matched_results.csv` 和 `long_reconstruction.csv` 分开报告等预算控制和各条件误差；全部种子与反事实对照同时纳入两张主表。试点阶段的 300–6000 步梯度及连续学习能力见下文。',''];report=OUT/'report_zh.md';body=report.read_text(encoding='utf8').split('## 主比较：十次尝试，所有尝试纳入',1)[1];lines+=['## 冻结先验＋独立残差系列（单独决策）','','此系列门槛：膝 '+(', '.join(residual['knee']) or 'NO-GO')+'；肘 '+(', '.join(residual['elbow']) or 'NO-GO')+'。','',body];report.write_text('\n'.join(lines),encoding='utf8');dump(OUT/'project_decision.json',dict(project=decision,long_K2_go=go,frozen_prior_residual_go=residual,development_only=True));
    if go['knee'] or go['elbow']:
        import shutil
        shutil.copyfile(OUT/'qualitative_comparison.png',OUT/'residual_qualitative_comparison.png');shutil.copyfile(OUT/'figure_cases.csv',OUT/'residual_figure_cases.csv');draw('K2long')
    print(decision,flush=True)
if __name__=='__main__':finish()
