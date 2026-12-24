import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S=Path(__file__).resolve().parent; R=S/'results'

def run():
    read=lambda n:list(csv.DictReader((R/(n+'.csv')).open()));scores,gains,cov,inf,times=map(read,['scores','paired','coverage','influence','timing']);audit=json.loads((R/'audit.json').read_text());cfg=json.loads((S/'protocol.json').read_text());names=sorted(audit['parameters']); modes=cfg['conditions']; dest=S/'figures';dest.mkdir(exist_ok=True)
    def row(rows,**match):return next(x for x in rows if all(x[k]==v for k,v in match.items()))
    def at(m,k='MAE_mm',group='all'):return row(scores,model=m,group=group,metric=k)
    def pair(c,r,k='MAE_mm',group='all'):return row(gains,candidate=c,reference=r,group=group,metric=k)
    def fmt(a,ci=True):return (f"{float(a['estimate']):.3f}"+(f" [{float(a['lo95']):.3f}, {float(a['hi95']):.3f}]" if ci else '')) if a['estimate'] else '—'
    P=lambda c,r,k='MAE_mm',g='all':fmt(pair(c,r,k,g)); fig,ax=plt.subplots(figsize=(8,4));pp=cfg['primary']+[['F5','F4'],['F3','F0']];y=np.arange(len(pp));vals,lo,hi=np.array([[float(pair(c,r)[k]) for c,r in pp] for k in ('estimate','lo95','hi95')]);ax.errorbar(vals,y,xerr=[vals-lo,hi-vals],fmt='o',capsize=3);ax.set_yticks(y,[f'{c} vs {r}' for c,r in pp]);ax.invert_yaxis();ax.axvline(0,lw=1,color='black');ax.set_xlabel('Reference minus candidate MAE (mm); 95% paired identity CI');ax.set_title('All sequential contacts');fig.tight_layout();fig.savefig(dest/'paired.png',dpi=150,metadata={'Software':'Matplotlib'});plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4));
    for ax,groups,labels in [(axs[0],modes,modes),(axs[1],['visible_0','visible_1','visible_2'],['0 (n=1289)','1 (n=1469)','2 (n=14)'])]:
        for n,mark in zip(names,['o','s','x','D','^','v']):ax.plot(range(len(groups)),[float(at(n,group=g)['estimate']) for g in groups],marker=mark,label=n,linestyle='--' if n in ['F0','F1','F2'] else '-')
        ax.set_xticks(range(len(groups)),labels);ax.grid(alpha=.22);ax.set_ylabel('Identity-weighted remaining MAE (mm)')
    axs[0].set_title('All five cached conditions');axs[1].set_title('Visible prior endpoints (distance samples)');axs[1].legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(dest/'strata.png',dpi=150,metadata={'Software':'Matplotlib'});plt.close(fig)
    a=row(inf,candidate='F3',reference='F1'); a0=row(inf,candidate='F3',reference='F0');confidence=audit['gate_confidence_p10_median_p90']; strongest=min(['F0','F1'],key=lambda n:float(at(n)['estimate'])); assert strongest=='F0'
    def pass_mae(n):return all(float(pair(n,v)['lo95'])>0 and all(float(pair(n,v,group=g)['estimate'])>0 for g in modes) and float(row(inf,candidate=n,reference=v)['trim_abs1_mm'])>0 for v in ['F0','F1'])
    assert not any(pass_mae(n) for n in ('F3','F4','F5'))
    lines=['# TouchPrompt V4.2｜当前视觉下，首次接触是否值得融合？','', '**结论：F3 的平均行程误差最低，但没有稳定胜过最强视觉基线。本次不进入独立仿真测试或假人验证。** 这是单种子、单开发划分的离线仿真，不等于证明首触无效。', '', '## 四个决策问题','',
        f"1. **当前视觉下是否仍有首触价值？有条件地有。** 接触前已看历史及当前 RGB-D 的 F1 与 F3 同预算、同目标、同容量；增加事件状态后，F3 的行程 MAE 改善 {P('F3','F1')} mm。相对更强的冻结当前视觉 F0，改善仅 {P('F3','F0')} mm。五种运动点估计均有利，但后一总体区间跨零，未达到稳定优于视觉的判据。",
        f"2. **是否由少数异常事件驱动？F3 对 F1 的平均改善不是。** {float(a['event_win_pct']):.1f}% 事件和 {a['identity_wins']}/20 个身份改善；每人去掉绝对配对差最大的 1% 后仍改善 {float(a['trim_abs1_mm']):.3f} [{float(a['trim_abs_lo']):.3f}, {float(a['trim_abs_hi']):.3f}] mm。即使专删最有利的 1%，仍为 {float(a['trim_best1_mm']):.3f} mm。逐个留出开发身份后的均值范围 {float(a['loo_min_mm']):.3f}–{float(a['loo_max_mm']):.3f} mm。对 F0 仅 {a0['identity_wins']}/20 个身份改善，不能据 F1 对照外推。",
        f"3. **尾部是否降低？未证实。** F3 对 F0 的 P90、P95 配对改善分别为 {P('F3','F0','P90_mm')} 和 {P('F3','F0','P95_mm')} mm；P90 点估计略差、P95 略好。对 F1 的 P95 为 {P('F3','F1','P95_mm')} mm，也跨零。分类错误率上 F3 对 F0 的改善为 {P('F3','F0','class_error_pct')} 个百分点。",
        '4. **是否升级验证？不升级。** 预设门槛要求相对 F0、F1 的总体 MAE 改善下界均为正、五条件点估计同向且裁剪敏感性方向保持。没有融合模型全部通过；也没有建立 P95 改善。保留 F3 的轻量结果，不运行独立仿真测试、假人或真机。','', '## 数据和公平性','',
        '- 基线 `'+cfg['baseline']+'`。仅静止、既有刚体 5/15/30 三档、耸肩五组；每组 800 个开发事件，绝不按表现筛组。100 个训练身份的 20,000 个事件、20 个开发身份的 4,000 个事件；2,772 次先后触计距离，另有 1,221 次仅首端命中，共 3,993 次单侧触发计分类。7 次近同时触保留但不预测；没有双 miss。所有方法使用同一分母，不因预测 miss 删除距离误差。',
        '- V4.1 的 0.25 mm / 5 ms 同时触确认窗保留：首端停止、对端继续至窗末，预测其剩余行程。双端按固定顺序构造，视觉基线在确认后只选择未触端、减去实际进度并裁剪。预测形式为冻结视觉行程加修正，最终限制在指令允许的剩余区间。仿真腕位由锁定射线、两端实际进度计算，不是假定可得的真人皮肤坐标。',
        '- F0 是冻结 CurrentVfree，F2 是原 T6，直接复用其开发集剩余行程与概率。它们不是同预算重新训练：T6 原训练涵盖更多运动；本轮只评价指定五组。F0 的分类概率仍是全射线视觉概率。F1 在首触前预测两端整程和命中概率，网络不接收赢家、进度或对端状态。F3 加入赢家、进度、双腕位和对侧未触；F4 再显式给出实测首触与当前视觉预测首交的有号差及绝对差。此差可由 F3 输入推导，不是独立的测量通道。',
        '- 新头用同一冻结视觉基底、相同 32–32 结构、700 步 AdamW、种子 7201；每步同样的 128 个训练事件，每个事件都监督两端：有真实首交才有距离损失，命中分类覆盖两端。事件特征仅在单侧触发的对端槽生效，其他槽为纯视觉辅助监督；F1/F3/F4/F5 的采样与标签完全一致。四头分别独立训练，无开发校准或早停。新头参数 F1/F3/F4 均 5,506，F5 为 5,516。',
        '- 训练视觉距离与命中概率按身份五折获取。原归档只保存折外距离，故完全按原训练头、原采样与各折 scaler 重放来补齐概率；距离对原归档最大差为 0 m。开发视觉基底来自未改动的冻结权重。原始先验几何、配准变换和预测点与观测深度的一致性可用，不输入 GT 可见性、运动类型/幅度、帧时间或未来接触结果。运动名称只用于缓存连接和结果分组。',
        '- F5 使用 sigmoid 置信度乘事件修正后加至当前视觉预测；行程在米域加，分类在 log-odds 域加。门控仅使用可观测配准成功标志（粗粒度质量，不是 GT 或运动标签）、全幅深度中有限正深度比例、双端历史/当前视觉预测差异、首端预测/实测差异和视觉命中概率。门控不直接使用结局。相同输入在 F4 已可获得。事件修正权重与置信度联合训练，置信度不可解释为校准概率。', '', '## 开发集总体结果','', '|方法|MAE mm [95% CI]|P90 mm|P95 mm|命中分类错误率 %|头部耗时 µs|缓存模块路径 µs（中位 / P90）|','|---|---:|---:|---:|---:|---:|---:|']
    for n in names:
        t=row(times,model=n);lines.append(f"|{n}|{fmt(at(n))}|{fmt(at(n,'P90_mm'),False)}|{fmt(at(n,'P95_mm'),False)}|{fmt(at(n,'class_error_pct'),False)}|{float(t['head_median_us']):.1f}|{float(t['cached_path_median_us']):.1f} / {float(t['cached_path_p90_us']):.1f}|")
    lines+=['','统计单位是身份而非帧。P90/P95 先在各身份内部求分位数，再等权汇总；配对尾部改善是同一身份的两个分位数之差。所有区间在身份上有放回抽样 4,000 次，未经多重比较调整。分类阈值为 0.5。', '', '计时为 CPU 单线程、预热 30 次、每块 100 次、11 个块；表中 P90 是块均值的 P90。输入形状固定、单事件，实测已加载的预测头；缓存模块路径另含所需冻结视觉头调用与距离/概率读出，但不含实际场景特征组装、配准、RGB-D/SAM、I/O 或控制。F1 可在接触前预计算，本表不代表首触后的控制延迟。','', '## 主要配对与机制归因','', '|候选 / 对照|MAE 改善 mm [95% CI]|P95 改善 mm [95% CI]|分类改善百分点 [95% CI]|','|---|---:|---:|---:|']
    for n,v in cfg['primary']+[['F5','F4'],['F3','F0']]:lines.append(f"|{n} / {v}|{P(n,v)}|{P(n,v,'P95_mm')}|{P(n,v,'class_error_pct')}|")
    lines+=['',f"正数均表示候选误差更小。**事件状态**由 F3/F1 隔离。**显式编码**由 F4/F3 隔离：不仅未提高，还使 MAE 增加。**可靠性门控**由 F5/F4 隔离（不能只看 F5/F3）；其 MAE 改善为 {P('F5','F4')} mm，没有证实额外收益。门控在触发事件上的 P10/中位/P90 为 {confidence[0]:.3f}/{confidence[1]:.3f}/{confidence[2]:.3f}，并非全开或全关。",'', '## 运动与当前视觉可见程度','', '|分组|距离 / 分类条数|F0|F1|F2|F3|F4|F5|F3 对 F0 改善 mm [95% CI]|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in modes+['visible_0','visible_1','visible_2']:
        c=row(cov,group=g);lines.append('|'+g+f"|{c['sequential']} / {c['classified']}|"+'|'.join(fmt(at(n,group=g),False) for n in names)+'|'+P('F3','F0',g=g)+'|')
    lines+=['','中间六列为 MAE（mm）。可见程度指当前视觉先验双端中与深度一致的预测点数，不是真实表面可见性。双可见组仅 14 条距离记录，不能据此判断总体效果。五种运动中 `rigid30` 的 F3/F0 增益最小；保留所有组。完整分组尾部、分类和配对区间见下列 CSV。','', '## 产物及复现','', '- `protocol.json` 固定范围、预算和判据；`results/scores.csv` 为六方法全指标；`paired.csv` 为主比较及机制对照；`coverage.csv` 列分母；`influence.csv` 列异常值敏感性；`timing.csv` 是计时；`audit.json` 记录模型与数据核验。图 `figures/paired.png` 显示整体配对区间，`figures/strata.png` 展示全部运动和可见性分组。', '- 使用获准的本地合成缓存：`TP_V3_FULL` 指向既有帧缓存，`TP_V4_RESULTS` 和 `TP41_RESULTS` 指向相应版本完整本地 results。`TP42_PRIVATE` 指定未发布私有中间产物目录。按 `python prepare42.py depth`、`python prepare42.py visual`、`python fusion42.py`、`python evaluate42.py`、`python report42.py` 执行。视觉重放/训练需要 CPU PyTorch 和 NumPy；最后一步只需公开汇总、NumPy 与 Matplotlib。', '- 无官方测试身份、无新数据或 SAM 推理、无生产控制改动。此机器生成并核对的决策报告不构成人工复核、硬件性能或临床声明。到此停止。']
    (S/'决策报告_zh.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':run()
