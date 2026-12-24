from common41 import S, OUT, read
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run():
    def source(name): return read(OUT/(name+'.csv'))
    a,ag,ac,s,g,c,rel,cl=map(source,['A_scores','A_gains','A_gate_contribution','B_scores','B_gains','B_coverage','B_relation','B_classification_gains_pp'])
    def at(rows,**kw):return next(r for r in rows if all(r[k]==v for k,v in kw.items()))
    def fmt(r,ci=True):return ('—' if not r['value'] else f"{float(r['value']):.3f}"+(f" [{float(r['lo95']):.3f}, {float(r['hi95']):.3f}]" if ci else ''))
    A=lambda n,m='distance_MAE',p='all':at(a,model=n,group=p,metric=m)
    AG=lambda n,v,m='distance_MAE':fmt(at(ag,candidate=n,reference=v,group='all',metric=m))
    B=lambda n,p='all':at(s,method=n,condition=p)
    G=lambda ref,p='all':fmt(at(g,reference=ref,condition=p))
    audit=json.loads((OUT/'A_audit.json').read_text()); bc=json.loads((OUT/'B_controls.json').read_text()); modes=json.loads((OUT/'B_design.json').read_text())['modes']; integrity=json.loads((OUT/'B_integrity.json').read_text())
    names=['H0','H1','H2','H3','H3_visual','H3_zero','H3_shuffle']; dest=S/'figures'; dest.mkdir(exist_ok=True)
    def figsave(fig,name):fig.tight_layout();fig.savefig(dest/name,dpi=150,metadata={'Software':'Matplotlib'});plt.close(fig)
    def forest(ax,rows,labels,title):
        val,lo,hi=np.array([[float(r[k]) for r in rows] for k in ['value','lo95','hi95']]); ax.errorbar(val,np.arange(len(rows)),xerr=[val-lo,hi-val],fmt='o',capsize=3);ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis();ax.axvline(0,color='.35',lw=.8);ax.set_xlabel('Paired MAE reduction (mm), 95% identity CI');ax.set_title(title);ax.grid(axis='x',alpha=.25)
    fig,ax=plt.subplots(figsize=(8,4)); prs=[('H1','B6'),('H1','H2'),('H3','H0'),('H3','H3_visual'),('H3','H3_zero'),('H3','H3_shuffle')];forest(ax,[at(ag,candidate=n,reference=v,group='all',metric='distance_MAE') for n,v in prs],[f'{n} vs {v}' for n,v in prs],'A: fallback and measurement are separate comparisons');figsave(fig,'A_paired.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True);styles=[('T1','o--'),('T3','x:'),('T6','s-'),('MatchedVisual','^-.')]
    for ax,pre,unit in zip(axs,['axial','perp','yaw'],['mm','mm','degrees']):
        xs=sorted([int(m[len(pre):]) for m in modes if m.startswith(pre)]+[0]);
        for n,st in styles:ax.plot(xs,[float(B(n,'static' if x==0 else f'{pre}{x:+d}')['value']) for x in xs],st,label=n,markersize=4)
        ax.set_xlabel(f'{pre} ({unit})');ax.grid(alpha=.25)
    axs[0].set_ylabel('Remaining travel MAE (mm)');axs[-1].legend(fontsize=8);fig.suptitle('B: signed motion; zero = shared static condition');figsave(fig,'B_motion.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4));
    for ax,p in zip(axs,['history_only','cached_now']):
        refs=['T1','T5','T7','MatchedVisual']+(['CurrentVfree'] if p=='cached_now' else []);forest(ax,[at(g,reference=v,condition=p) for v in refs],refs,'T6 vs reference: '+p)
    figsave(fig,'B_paired.png')
    lines=['# TouchPrompt V4.1：同一肩另一端的剩余接触行程','', '**决策：保留事件时刻的轻量行程预测，本轮不进入完整模型训练。** 以下是离线合成开发集的结果，不是硬件验证；没有使用独立测试集。单位除另注外均为 mm。区间为 20 个开发身份等权的 4,000 次 bootstrap（种子 7201）；配对改善 = 同行对照绝对误差 − 候选绝对误差，正值为好。按运动的区间为描述性，未作多重比较校正。','', '## 五个决策问题','',
        f"1. **门控是否掩盖收益？部分是。** 只换未命中回退，H1 比旧 B6 改善 {AG('H1','B6')}；固定回退，H1 比 H2 改善 {AG('H1','H2')}。H3 比 H0 改善 {AG('H3','H0')}，比同容量视觉残差网络改善 {AG('H3','H3_visual')}，但对 H1 仅 {AG('H3','H1')}。不能把换回退全部算作触觉收益。",
        f"2. **首触后能否更好预测对侧剩余行程？相对陈旧视觉可以。** 仅有历史视觉时，T6 对 T1 改善 {G('T1','history_only')}。这是在共同首触事件上，学习更新相对历史预测减去共享进度的收益，不是有/无首触信息的随机试验。有当前缓存时，T6 对当前视觉 CurrentVfree 的配对改善为 {G('CurrentVfree','cached_now')}；负值表示更新反而更差。",
        f"3. **显式残差是否优于共享信息？行程上未证实。** T6 对 MatchedVisual 总体改善 {G('MatchedVisual')}；对同权重打乱 T7 为 {G('T7')}。共享首触行程、赢家和历史视觉行程可确定残差。即便分类错误率相对 MatchedVisual 减少 {fmt(at(cl,reference='MatchedVisual',condition='all'))} 个百分点，也只是表示方式/有限训练预算的差别，不是额外的独立观测。",
        f"4. **简单几何够吗？测试的规则总体不够。** T6 对固定跨度、反向残差、腕距代理分别改善 {G('T2')}、{G('T3')}、{G('T4')}。线性更新 T5 有竞争力，但总体仍落后 T6 {G('T5')}。T8 将特权刚体变换施于历史预测表面，不修复历史表面误差；它不是剩余行程误差的理论下界。",
        '5. **是否值得完整训练？本轮不值得。** 强共享对照已达到相近的行程精度，正确残差没有稳定胜过打乱，有当前图像时冻结视觉更好。沿轴大位移的结果支持保留低成本事件更新，不足以支持完整人体网格模型、任意运动辨识或真人/真机部署。','', '## Stage A：回退、测量与尾部误差','',
        f"训练首触有效 {audit['source_training_valid']:,}/{audit['source_training_rows']:,}（{audit['source_training_valid']/audit['source_training_rows']:.2%}），开发 {audit['dev_valid']:,}/{audit['dev_rows']:,}（{audit['dev_valid']/audit['dev_rows']:.2%}）；2,430 次有效 miss，0 次无效命令。五折均为 80 个拟合身份、20 个留出身份、重叠为 0。冻结视觉重放最大差 {audit['correct_replay_max_m']:.2g} m。H0 是冻结视觉；H1/H2 分别在有触觉时使用 B6/B1，否则用 H0；H3 只在有效观测上更新折外视觉基底。置零、打乱复用 H3 权重；H3_visual 独立同预算训练。",'',
        '|首触分组|方法|行程 MAE [95% CI]|行程 P90 / P95|未触端语义误差|行程 / 语义样本数|','|---|---|---:|---:|---:|---:|']
    for p in ['all','valid','invalid_or_miss']:
        for n in names:lines.append(f"|{p}|{n}|{fmt(A(n,p=p))}|{fmt(A(n,'P90',p),False)} / {fmt(A(n,'P95',p),False)}|{fmt(A(n,'semantic_mm',p),False)}|{A(n,p=p)['n']} / {A(n,'semantic_mm',p)['n']}|")
    lines+=['','P90/P95 先在每个身份内计算，再按身份等权。行程只计目标有首交者，语义误差计所有尝试。两端都命中的行程样本为 11,128 条。', '', '|候选 / 对照（全开发集）|行程配对改善 [95% CI]|语义配对改善 [95% CI]|','|---|---:|---:|']
    for r in ag:
        if r['group']=='all' and r['metric']=='distance_MAE':n,v=r['candidate'],r['reference'];lines.append(f"|{n} / {v}|{fmt(r)}|{AG(n,v,'semantic_mm')}|")
    def contr(n,k):return float(at(ac,model=n,group='invalid_or_miss')[k])
    lines+=['',f"2,430 条首侧 miss 对整体行程 MAE 的贡献从 B6 的 {contr('B6','all_target_hit_MAE_contribution_mm'):.3f} 降为 H1 的 {contr('H1','all_target_hit_MAE_contribution_mm'):.3f}；对应语义误差贡献从 {contr('B6','all_scene_semantic_contribution_mm'):.3f} 降为 {contr('H1','all_scene_semantic_contribution_mm'):.3f}。这是对全组均值的加权贡献，不是该子集的条件 MAE。",'', '## Stage B：事件、分母与公平比较','',f"共 {integrity['rows']:,} 个唯一事件键：训练 {integrity['train_rows']:,}、开发 {integrity['dev_rows']:,}；训练用 {bc['train_rows']:,} 个单侧触发。t0 RGB-D 锁定同一肩两条射线；人体完成运动后固定，双侧以 0.05 m/s 接近。首端停止后，以 0.25 mm（5 ms）确认近同时触；在窗口末、对侧尚未接触时预测，给所有方法相同的赢家、位姿、时刻、进度及尚未接触条件。对侧进度止于命令上限。真值是此时到对侧真实首交的剩余行程，不用未来触点作输入。",'', '|开发条件|全部|均未触|单触后对侧未命中|近同时触|先后触 / 距离分母|分类分母|','|---|---:|---:|---:|---:|---:|---:|']
    for p in ['all','history_only','cached_now','registered_now']:
        r=at(c,condition=p);lines.append('|'+p+'|'+ '|'.join(r[k] for k in ['total','both_miss','only_one','simultaneous','sequential','other_not_yet_hit_rows'])+'|')
    lines+=['','未触/近同时触没有单侧预测触发；单触后对侧未命中只计分类，不补距离。误报 miss 不从距离分母删除。学习视觉基底训练侧复用 A 的按身份折外预测，开发侧使用原冻结 Vfree。T5 线性；T6/MatchedVisual 同为 32–32 MLP、同初始化、同 700 步采样表，唯一输入差异是显式残差列。T7 只在跨身份匹配成功的行打乱该列，仍用真实进度，不是物理反事实。', '', '|方法|全可用 MAE [95% CI]（n）|仅历史 MAE|有当前缓存 MAE|','|---|---:|---:|---:|']
    for n in ['T0','T1','T2','T3','T4','T5','T6','T7','T8','MatchedVisual','CurrentRGBD','VisualComp','CurrentVfree']:
        r=B(n);lines.append(f"|{n}|{fmt(r)}（{r['n']}）|{fmt(B(n,'history_only'),False)}|{fmt(B(n,'cached_now'),False)}|")
    cf=B('T6'); lines+=['',f"当前 RGB-D、配准及冻结当前视觉仅在 5 个缓存条件可用；其余 22 个条件不填值。VisualComp 含配准失败回退（34/4,000 次）；`registered_now` 单列成功子集。T7 的共同距离分母为 {B('T7')['n']}，同一分母上 T6/T7 分别为 {fmt(B('T6','shuffle_matched'),False)} / {fmt(B('T7'),False)}。T6 分类 TP/FN/FP/TN = {cf['TP']}/{cf['FN']}/{cf['FP']}/{cf['TN']}。几何命中要求交点仍在剩余区间；Vfree 的概率是冻结的全程基线，非重新训练的条件概率。",'', '## 哪些运动可辨？哪些条件失败？','',
        f"沿射线轴 ±50 mm 时，T6 相对 T1 的改善很大（−50：{G('T1','axial-50')}；+50：{G('T1','axial+50')}），但 +5 mm 为 {G('T1','axial+5')}。垂轴 ±30 mm 的区间都跨零；绕 Z 的 ±10° 有预测改善，却不能从一个标量唯一反演旋转或把它与平移分开。一个首交观测不是完整六自由度运动。",
        f"失效例（条件均值，不公开单例）：正向混合运动对 T1 为 {G('T1','mix_pos')}，反向为 {G('T1','mix_neg')}；静止时为 {G('T1','static')}。不能把大位移结果推广到静止、小位移或混合运动。首侧行程残差与对侧真实剩余行程减 T0 预测的身份内 Pearson 总体为 {fmt(at(rel,condition='all',first_member='either'))}，静止为 {fmt(at(rel,condition='static',first_member='either'))}；相关量包含有限行程裁剪，不是局部表面位移的因果效应。", '', '|运动条件|T1|T3|T6|MatchedVisual|T6 对 T1 配对改善 [95% CI]|','|---|---:|---:|---:|---:|---:|']
    for p in modes:lines.append('|'+p+'|'+'|'.join(fmt(B(n,p),False) for n in ('T1','T3','T6','MatchedVisual'))+'|'+G('T1',p)+'|')
    lines+=['','## 图、核验与复现边界','','- `figures/A_paired.png`：回退、视觉和测量消融的配对区间。`figures/B_motion.png`：轴向/垂轴平移、偏航幅度误差曲线。`figures/B_paired.png`：分别在仅历史与有当前缓存条件下比较 T6。均为汇总图。','- A 来源：`results/A_audit.json`、`A_scores.csv`、`A_gains.csv`、`A_gate_contribution.csv`。B 来源：`results/B_integrity.json`、`B_controls.json`、`B_design.json`、`B_coverage.csv`、`B_scores.csv`、`B_gains.csv`、`B_relation.csv`、`B_classification_gains_pp.csv`。表内提供有效事件数及身份数；空值表示不可估，不是零。','- 有本地授权缓存时运行 `stage_a.py`、`temporal_data.py`、`verify_events.py`、`stage_b.py`；仅从公开汇总重建本报告及三张图只需 `report41.py`（NumPy、Matplotlib）。不发布逐条事件、逐身份表、点云、权重、私有缓存或相机标定。','- V4.0 的历史首侧输入与本阶段的当前竞速首触不是同一时序，不直接横比两版绝对 MAE。单一合成划分、单种子、等速无噪声、接近期间人体静止；结论仅限本模拟。报告为机器核验的研究记录，非临床、控制性能或人工审签声明。','', '**A、B 到此结束。不启动完整模型训练或硬件实验。**']
    (S/'决策报告_zh.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':run()
